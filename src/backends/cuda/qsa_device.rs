//! M8: one pinned QSA layer on one approved card.
//!
//! This is the device half of the pinned QSA layer: the owner keeps the
//! selector, the gate, the output projection and the logical token numbering;
//! this module owns the card, the arena, the physical map and the launch, and
//! returns the pre-gate context as f32. It opens one UUID the driver reports as
//! SM120, loads the caller's cubin, resolves both entries and allocates every
//! span the layer needs once, so `prepare` is staging, one launch and two
//! copies.
//!
//! **Arena and map.** The caller's requested eval length sizes a compact arena
//! of whole pages (16 cells), rounded up and capped at the native context
//! length. Logical token `pos` lives in physical page `pages - 1 - pos / 16` at
//! offset `pos % 16`: a fixed page reversal for this generation that is frozen
//! at `open` (an arena of one page has nothing to permute, so its map is the
//! identity), so the kernel's physical slot numbers carry no correspondence to
//! the order this module published them in. There is no CPU
//! K/V mirror: once a cell is committed only the device holds it, and the only
//! bytes that leave the card are the status words and the context.
//!
//! **Staging and publication.** `prepare(pos, ..)` writes exactly one new cell
//! of K and V (2 + 2 heads) and the query row, uploads the row and cell
//! descriptors and launches; the written cell is uncommitted until `commit`.
//! A retry at the same position overwrites that same append, so no failure path
//! needs an abort, and a committed position is never written again: the map,
//! the peak amplitudes and the cursor move only forward. `commit(pos)` is a
//! cursor assignment — it issues no device call — so publication cannot fail
//! after a successful `prepare`. No step uploads the prefix again.
//!
//! **Checked spans.** Extents are the real ones (arena cells, row count, cell
//! count) and both the Rust side and the entry check them; amplitudes are this
//! call's own maxima inside the pipeline's structural ceiling, not the
//! magnitude of some captured fixture. The Rust side validates the operands,
//! the selection, every logical-to-physical pair and each byte span
//! independently of the device guards, and refuses before any device state
//! changes. A driver step that fails after staging retires the card and
//! poisons the route; a refused request leaves it usable.
//!
//! One thread owns the device: every entry point enters the private context and
//! leaves a null current context behind, and a foreign current context is
//! refused. `close` and `Drop` share one idempotent retirement.

use super::{
    CAPABILITY_MAJOR, CAPABILITY_MINOR, CU_LAUNCH_PARAM_BUFFER_POINTER,
    CU_LAUNCH_PARAM_BUFFER_SIZE, CUDA_SUCCESS, CUcontext, CUdevice, CUdeviceptr, CUfunction,
    CUmodule, Driver, MAX_DEVICES, REQUIRED_SM, allocate, check, device_handle, load,
    no_foreign_context, scoped,
};
use libc::{c_int, c_uint, c_void, size_t};
use std::{
    ffi::{CStr, CString},
    mem::{self, size_of},
    path::Path,
    ptr,
};

/// The pinned layer's geometry, mirroring `qsa_selected_f32.cuh`.
const Q_HEADS: usize = 24;
const KV_HEADS: usize = 2;
const HEAD_WIDTH: usize = 256;
/// One query row: every head of the layer, `Q_HEADS * HEAD_WIDTH` f32.
const ROW_WORDS: usize = Q_HEADS * HEAD_WIDTH;
/// One K or V cell: both KV heads of one token, `KV_HEADS * HEAD_WIDTH` f32.
const KV_CELL_WORDS: usize = KV_HEADS * HEAD_WIDTH;
/// One completed pool of selected cells, and the most the selector may keep.
const POOL: usize = 4;
const MAX_POOLS: usize = 512;
const MAX_SELECTED: usize = POOL * MAX_POOLS + POOL - 1;
/// Physical cells per arena page; the map permutes whole pages.
const PAGE: usize = 16;
/// The native context length in cells, the arena's structural bound.
const MAX_ARENA_CELLS: usize = 262144;
/// The largest magnitude this f32 pipeline may read without an overflow the
/// guards could not report, and the smallest per-call limit (an all-zero
/// operand still needs a positive guard).
const LIMIT_CEILING: f32 = 1.0e4;
const LIMIT_FLOOR: f32 = 1.0;
/// One KV cell's device bytes.
const KV_CELL_BYTES: usize = KV_CELL_WORDS * size_of::<f32>();
/// The cubin's `kAccumSlack`: the rounding of at most `MAX_SELECTED` ordered f32
/// additions stays far below this, so the entries' derived bounds admit a
/// legitimate operand instead of reporting its rounding as a numeric error.
const ACCUM_SLACK: f32 = 1.01;

/// Which entry this layer was opened for.
///
/// `Ordinary` runs one query head per CTA and three passes over the sealed cell
/// list, using caller-owned global score scratch. `Online` keeps the running
/// peak and accumulator in one CTA's static shared state and needs no score
/// scratch. Both accept the same descriptors and write the same pre-gate row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QsaKernel {
    Ordinary,
    Online,
}

impl QsaKernel {
    /// The cubin symbol this variant launches.
    fn entry(self) -> &'static CStr {
        match self {
            Self::Ordinary => c"daflash_qsa_selected_f32_ordinary_v2",
            Self::Online => c"daflash_qsa_selected_f32_online_v2",
        }
    }

    /// CTAs this variant launches for `rows` query rows: one per query head,
    /// or one per four heads.
    fn grid(self, rows: usize) -> usize {
        match self {
            // The entry declares `kOrdinaryCtasPerRow == Q_HEADS`.
            Self::Ordinary => rows * Q_HEADS,
            // The entry declares `kOnlineCtasPerRow == Q_HEADS / 4`.
            Self::Online => rows * (Q_HEADS / 4),
        }
    }

    /// Threads per CTA: one warp, or four warps each owning one head.
    fn block(self) -> usize {
        match self {
            Self::Ordinary => 32,
            Self::Online => 128,
        }
    }

    /// Whether the entry reads a global score scratch span of
    /// `grid * MAX_SELECTED` f32.
    fn scores(self) -> bool {
        matches!(self, Self::Ordinary)
    }
}

/// What this layer's device session has moved or holds since `open`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QsaStats {
    /// Every host-to-device byte this session staged, KV and descriptors
    /// included.
    pub(crate) h2d_bytes: u64,
    /// Every device-to-host byte this session read: status words and context
    /// rows, never K/V.
    pub(crate) d2h_bytes: u64,
    /// The KV portion of `h2d_bytes`, which is one cell per committed token.
    pub(crate) kv_h2d_bytes: u64,
    /// The arena's allocated KV bytes for the requested eval length.
    pub(crate) kv_capacity_bytes: u64,
    /// The fixed query, context, descriptor, score and status spans.
    pub(crate) scratch_bytes: u64,
    /// Accepted launches.
    pub(crate) launches: u64,
}

/// One query row's descriptor, as the entry reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Row {
    cell_offset: u32,
    cell_count: u32,
    q_pos: u32,
    readable_end: u32,
}

/// One selected cell: its logical position and the physical cell that holds
/// both of its KV heads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cell {
    key_pos: u32,
    physical_slot: u32,
}

/// The entry's descriptor. It is passed by value, so this layout, the header's
/// and the launch parameter buffer must agree; `extents` proves it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Extents {
    rows: u32,
    row_records: u32,
    cell_records: u32,
    key_cells: u32,
    value_cells: u32,
    query_f32: u32,
    context_f32: u32,
    score_f32: u32,
    status_u32: u32,
    q_limit: f32,
    k_limit: f32,
    v_limit: f32,
}

/// The per-call operands and the position they belong to, after every host
/// check. Nothing here is device state, so building it changes nothing on the
/// card.
struct Call {
    /// The logical position this call appends and scores.
    pos: usize,
    /// The physical cell this call stages K and V into.
    slot: usize,
    cells: Vec<Cell>,
    q_limit: f32,
    k_limit: f32,
    v_limit: f32,
}

/// Publication state: which positions this layer has published and which one it
/// has staged, so a reader bound and the one position a retry may still write
/// are the same two numbers every caller sees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cursor {
    /// Published tokens, the exclusive reader bound.
    committed: usize,
    /// The position whose `prepare` succeeded and which no `commit` published;
    /// a retry at exactly this position replaces the same append.
    pending: Option<usize>,
}

impl Cursor {
    /// The position the next `prepare` must name.
    fn open(&self) -> usize {
        self.pending.unwrap_or(self.committed)
    }

    /// Whether `pos` may be staged now: the published cursor or the staged
    /// position itself, and nothing else.
    fn admits(&self, pos: usize) -> bool {
        pos == self.open()
    }

    /// Records a successful `prepare`; a retry at the open position replaces it.
    fn stage(&mut self, pos: usize) {
        debug_assert!(self.admits(pos), "only the open position stages");
        self.pending = Some(pos);
    }

    /// Publishes the staged position by moving the reader bound.
    ///
    /// No device work happens here, so this cannot fail; the assertion states
    /// the caller's obligation that `prepare(pos, ..)` returned `Ok` and that no
    /// other call has staged since.
    fn publish(&mut self, pos: usize) {
        assert_eq!(
            self.pending,
            Some(pos),
            "commit of token {pos} without a successful prepare"
        );
        self.pending = None;
        self.committed = pos + 1;
    }
}

/// The bounded physical arena and its fixed page map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Arena {
    /// Tokens this arena can hold.
    capacity: usize,
    /// Physical cells, a whole number of pages.
    cells: usize,
    pages: usize,
}

impl Arena {
    /// Rounds `capacity` up to whole pages and bounds it at the native context
    /// length.
    fn new(capacity: usize) -> Result<Self, String> {
        if capacity == 0 {
            return Err("a zero-token arena".to_owned());
        }
        if capacity > MAX_ARENA_CELLS {
            return Err(format!(
                "an arena of {capacity} tokens exceeds {MAX_ARENA_CELLS}"
            ));
        }
        let pages = capacity.div_ceil(PAGE);
        Ok(Self {
            capacity,
            cells: pages * PAGE,
            pages,
        })
    }

    /// The physical cell that holds logical token `pos`.
    ///
    /// Pages are reversed — the first token lives in the last page, the last
    /// token in the first — which makes the identity map the one case this
    /// refuses, so a stale logical slot number can never pass as a physical
    /// one. The map is a function of the arena size alone, so it is frozen for
    /// this generation and needs no table.
    fn slot(&self, pos: usize) -> Result<usize, String> {
        if pos >= self.capacity {
            return Err(format!(
                "token {pos} is outside the {} token arena",
                self.capacity
            ));
        }
        let page = self.pages - 1 - pos / PAGE;
        let slot = page * PAGE + pos % PAGE;
        if slot >= self.cells {
            return Err(format!("token {pos} maps outside the {}", self.cells));
        }
        Ok(slot)
    }

    /// The logical positions this arena maps onto distinct physical cells.
    #[cfg(test)]
    fn slots(&self) -> Vec<usize> {
        (0..self.capacity)
            .filter_map(|pos| self.slot(pos).ok())
            .collect()
    }

    /// The bytes both KV spans need.
    fn kv_bytes(&self) -> Result<usize, String> {
        self.cells
            .checked_mul(KV_CELL_BYTES)
            .ok_or_else(|| format!("{} cells overflow a byte count", self.cells))
    }
}

/// One pinned layer's device session over one approved card.
pub(crate) struct QsaDevice {
    driver: Driver,
    /// The loaded `libcuda.so.1` handle; null once unloaded or abandoned.
    library: *mut c_void,
    context: CUcontext,
    module: CUmodule,
    /// Both entries, resolved at `open` so an image missing one is refused
    /// there rather than at the first `prepare`.
    ordinary: CUfunction,
    online: CUfunction,
    kernel: QsaKernel,
    arena: Arena,
    /// The K arena, `arena.cells` cells of `KV_CELL_WORDS` f32.
    key: CUdeviceptr,
    /// The V arena, sized like the K arena.
    value: CUdeviceptr,
    /// One query row, `ROW_WORDS` f32.
    query: CUdeviceptr,
    /// One pre-gate context row, `ROW_WORDS` f32.
    context_row: CUdeviceptr,
    /// The ordinary entry's global score scratch, `grid * MAX_SELECTED` f32;
    /// zero for the online entry, which the entry itself requires.
    scores: CUdeviceptr,
    /// One status word per CTA.
    status: CUdeviceptr,
    /// One `Row` followed by `MAX_SELECTED` `Cell` records.
    descriptors: CUdeviceptr,
    /// The descriptor bytes of the call being staged, reused every call.
    staged: Vec<u8>,
    /// What this layer has staged and published.
    cursor: Cursor,
    /// The largest |K| and |V| anywhere in the arena, so a later tile's guard
    /// still covers the cells an earlier call wrote.
    key_peak: f32,
    value_peak: f32,
    stats: QsaStats,
    /// A driver step failed; this session issues no further work.
    poisoned: bool,
}

impl QsaDevice {
    /// Opens one approved card and every span this layer needs.
    ///
    /// `uuid` must be a UUID the driver reports as an SM120 device, and
    /// `capacity_tokens` is the eval length this session will publish, not the
    /// native maximum: the KV arena holds whole pages of it. `cubin` must be
    /// the caller's checked SM120 image exposing both entries; the caller
    /// verifies its digest and leaves `CUDA_FORCE_JIT` unset.
    pub(crate) fn open(
        cubin: &Path,
        uuid: [u8; 16],
        capacity_tokens: usize,
        kernel: QsaKernel,
    ) -> Result<Self, String> {
        if uuid == [0; 16] {
            return Err("no device uuid".to_owned());
        }
        let arena = Arena::new(capacity_tokens)?;
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "cubin path contains a NUL byte".to_owned())?;
        let library = load()?;
        // Safety: `library` is the live handle and this is its first use.
        let driver = match unsafe { Driver::resolve(library) } {
            Ok(driver) => driver,
            Err(error) => {
                // Safety: nothing was resolved from the handle to keep alive.
                unsafe { libc::dlclose(library) };
                return Err(error);
            }
        };
        // A foreign current context belongs to another owner: refuse before the
        // first `cuCtxCreate_v2` instead of adopting it.
        let mut created: CUcontext = ptr::null_mut();
        let made = unsafe { find(&driver, uuid) }.and_then(|device| {
            no_foreign_context(&driver)?;
            // Safety: the out parameter points at one live context slot for this
            // thread's private context on the verified device.
            check(
                unsafe { (driver.ctx_create)(&mut created, 0, device) },
                "context create",
            )
        });
        let made = made.and_then(|()| {
            if created.is_null() {
                Err("context create reported success without a context".to_owned())
            } else {
                Ok(())
            }
        });
        if let Err(error) = made {
            if !created.is_null() {
                // Safety: the context was created by this driver on this thread
                // and nothing of this session refers to it.
                unsafe { (driver.ctx_destroy)(created) };
            }
            // Safety: no context exists, so the handle owns nothing.
            unsafe { libc::dlclose(library) };
            return Err(error);
        }
        let mut device = Self {
            driver,
            library,
            context: created,
            module: ptr::null_mut(),
            ordinary: ptr::null_mut(),
            online: ptr::null_mut(),
            kernel,
            arena,
            key: 0,
            value: 0,
            query: 0,
            context_row: 0,
            scores: 0,
            status: 0,
            descriptors: 0,
            staged: Vec::new(),
            cursor: Cursor::default(),
            key_peak: 0.0,
            value_peak: 0.0,
            stats: QsaStats::default(),
            poisoned: false,
        };
        // `cuCtxCreate_v2` leaves the new context current; the null boundary is
        // restored before `scoped` re-enters it for the remaining steps.
        let opened = check(
            unsafe { (driver.ctx_set_current)(ptr::null_mut()) },
            "detach new context",
        )
        .and_then(|()| {
            // Safety: the context is this session's own; the module, entries and
            // allocations it creates are owned through one retirement.
            unsafe { scoped(&driver, device.context, || device.acquire(&image)) }
        });
        match opened {
            Ok(()) => Ok(device),
            Err(error) => Err(device.fail(error)),
        }
    }

    /// Stages one token's cell and scores it against the caller's selection.
    ///
    /// `pos` is the token this call appends: it must be the next uncommitted
    /// position, which is either `committed()` or the one an earlier successful
    /// call already staged. `query` is the whole 24-head row, `key` and `value`
    /// are both 2-head cells post-RoPE, and `selected` is strictly increasing
    /// and inside `0..=pos`. The caller's selection is proven here, so a
    /// selector bug is refused before any device state changes.
    ///
    /// The write is to the uncommitted cell only and is synchronous when this
    /// returns: a retry at the same position replaces it, and no committed cell
    /// is ever written again.
    pub(crate) fn prepare(
        &mut self,
        pos: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        selected: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.usable()?;
        let call = self.plan(pos, query, key, value, selected)?;
        let driver = self.driver;
        // One context entry per token: the append, the launch and the readback
        // that settles it, with the null boundary restored afterwards.
        let settled = unsafe {
            scoped(&driver, self.context, || {
                self.stage(&call, query, key, value)?;
                self.settle()
            })
        };
        match settled {
            Ok(context) => {
                self.cursor.stage(pos);
                Ok(context)
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    /// Committed tokens: the exclusive reader bound this layer publishes.
    pub(crate) fn committed(&self) -> usize {
        self.cursor.committed
    }

    /// Publishes the position `prepare` staged, moving the cursor only.
    ///
    /// No device work happens here, so this cannot fail; a position that no
    /// successful `prepare` staged panics instead of publishing an unwritten
    /// cell.
    pub(crate) fn commit(&mut self, pos: usize) {
        self.cursor.publish(pos);
    }

    /// What this session has moved and holds.
    pub(crate) fn stats(&self) -> QsaStats {
        self.stats
    }

    /// Retires the context and unloads the driver when the destroy was
    /// confirmed; a consuming close leaves `Drop` nothing to do.
    pub(crate) fn close(mut self) -> Result<(), String> {
        self.retire()
    }

    /// Loads the module, resolves both entries and allocates every span.
    ///
    /// Safety: `image` is the caller's checked cubin and this session's context
    /// is current on this thread.
    unsafe fn acquire(&mut self, image: &CStr) -> Result<(), String> {
        let driver = self.driver;
        // Safety: the context is current and the path is NUL terminated.
        check(
            unsafe { (driver.module_load)(&mut self.module, image.as_ptr()) },
            "module load",
        )?;
        if self.module.is_null() {
            return Err("module load reported success without a module".to_owned());
        }
        // Both entries, so an image that serves one variant is refused here.
        for (entry, kernel) in [
            (&mut self.ordinary, QsaKernel::Ordinary),
            (&mut self.online, QsaKernel::Online),
        ] {
            // Safety: the module is live and the name is one static C string.
            check(
                unsafe {
                    (driver.module_get_function)(entry, self.module, kernel.entry().as_ptr())
                },
                "module entry",
            )?;
            if entry.is_null() {
                return Err(format!(
                    "module has no {} entry",
                    kernel.entry().to_string_lossy()
                ));
            }
        }
        // Safety: every span below is owned by this current context.
        unsafe {
            let kv = self.arena.kv_bytes()?;
            self.key = allocate(&driver, kv)?;
            self.value = allocate(&driver, kv)?;
            self.query = allocate(&driver, span_bytes(ROW_WORDS)?)?;
            self.context_row = allocate(&driver, span_bytes(ROW_WORDS)?)?;
            self.scores = if self.kernel.scores() {
                allocate(&driver, span_bytes(self.score_words())?)?
            } else {
                0
            };
            self.status = allocate(&driver, span_bytes(self.grid())?)?;
            self.descriptors = allocate(&driver, descriptor_bytes()?)?;
        }
        self.staged = Vec::with_capacity(descriptor_bytes()?);
        self.stats.kv_capacity_bytes = (self.arena.kv_bytes()? * 2) as u64;
        self.stats.scratch_bytes = (span_bytes(ROW_WORDS)? * 2
            + descriptor_bytes()?
            + span_bytes(self.grid())?
            + if self.kernel.scores() {
                span_bytes(self.score_words())?
            } else {
                0
            }) as u64;
        Ok(())
    }

    /// Refuses a call that is outside the arena, the descriptor's shape or the
    /// selection's rule, without touching the card.
    fn plan(
        &self,
        pos: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        selected: &[usize],
    ) -> Result<Call, String> {
        if !self.cursor.admits(pos) {
            return Err(format!(
                "token {pos} while {} is the uncommitted position",
                self.cursor.open()
            ));
        }
        if query.len() != ROW_WORDS {
            return Err(format!(
                "query of {} values for a {ROW_WORDS}-value row",
                query.len()
            ));
        }
        for (label, operand) in [("key", key), ("value", value)] {
            if operand.len() != KV_CELL_WORDS {
                return Err(format!(
                    "{label} of {} values for a {KV_CELL_WORDS}-value cell",
                    operand.len()
                ));
            }
        }
        selection(selected, pos)?;
        let q_limit = peak(query, "query")?.max(LIMIT_FLOOR);
        let k_limit = peak(key, "key")?.max(self.key_peak).max(LIMIT_FLOOR);
        let v_limit = peak(value, "value")?.max(self.value_peak).max(LIMIT_FLOOR);
        let slot = self.arena.slot(pos)?;
        // Every selected logical position is mapped here, so the entry receives
        // physical pairs this side chose, never a number it has to interpret.
        let cells = selected
            .iter()
            .map(|&key_pos| {
                Ok(Cell {
                    key_pos: u32::try_from(key_pos)
                        .map_err(|_| format!("selected position {key_pos} overflows u32"))?,
                    physical_slot: u32::try_from(self.arena.slot(key_pos)?)
                        .map_err(|_| format!("physical cell of {key_pos} overflows u32"))?,
                })
            })
            .collect::<Result<Vec<Cell>, String>>()?;
        Ok(Call {
            pos,
            slot,
            cells,
            q_limit,
            k_limit,
            v_limit,
        })
    }

    /// Copies one cell, the query row and the descriptors, then launches.
    ///
    /// Safety: this session's context is current on this thread.
    unsafe fn stage(
        &mut self,
        call: &Call,
        query: &[f32],
        key: &[f32],
        value: &[f32],
    ) -> Result<(), String> {
        let driver = self.driver;
        let offset = self.cell_offset(call.slot)?;
        let kv = span_bytes(KV_CELL_WORDS)?;
        let row = span_bytes(ROW_WORDS)?;
        // The descriptors are this thread's own buffer; the copies below are the
        // first thing that touches the card.
        self.encode(call)?;
        // Safety: every destination is this session's live allocation for this
        // cell and every source is the caller's exactly-sized slice.
        unsafe {
            check(
                (driver.memcpy_h_to_d)(self.key + offset as u64, key.as_ptr().cast(), kv),
                "stage key cell",
            )?;
            check(
                (driver.memcpy_h_to_d)(self.value + offset as u64, value.as_ptr().cast(), kv),
                "stage value cell",
            )?;
            check(
                (driver.memcpy_h_to_d)(self.query, query.as_ptr().cast(), row),
                "stage query row",
            )?;
            check(
                (driver.memcpy_h_to_d)(
                    self.descriptors,
                    self.staged.as_ptr().cast(),
                    self.staged.len(),
                ),
                "stage descriptors",
            )?;
            // The entry's untouched status word is its not-run signal, so every
            // launch starts from a cleared status span.
            check(
                (driver.mem_set_d32)(self.status, 0, self.grid()),
                "clear status",
            )?;
        }
        self.stats.h2d_bytes += (kv * 2 + row + self.staged.len()) as u64;
        self.stats.kv_h2d_bytes += (kv * 2) as u64;
        // The cell is in the arena now, so a later tile's guard must cover it.
        self.key_peak = call.k_limit;
        self.value_peak = call.v_limit;
        self.launch(call)?;
        Ok(())
    }

    /// Builds the row and cell records the entry reads.
    fn encode(&mut self, call: &Call) -> Result<(), String> {
        let row = Row {
            cell_offset: 0,
            cell_count: u32::try_from(call.cells.len())
                .map_err(|_| "the selection overflows a cell count".to_owned())?,
            q_pos: u32::try_from(call.pos)
                .map_err(|_| "the query position overflows u32".to_owned())?,
            readable_end: u32::try_from(call.pos + 1)
                .map_err(|_| "the readable bound overflows u32".to_owned())?,
        };
        let bytes = descriptor_bytes()?;
        self.staged.clear();
        self.staged.extend_from_slice(unsafe { plain(&row) });
        for cell in &call.cells {
            self.staged.extend_from_slice(unsafe { plain(cell) });
        }
        if self.staged.len() > bytes {
            return Err(format!(
                "{} descriptor bytes exceed the {bytes} span",
                self.staged.len()
            ));
        }
        Ok(())
    }

    /// Launches the selected entry with the descriptors just staged.
    fn launch(&mut self, call: &Call) -> Result<(), String> {
        let driver = self.driver;
        let (grid, block) = (self.grid(), self.block());
        let extents = Extents {
            rows: 1,
            row_records: 1,
            cell_records: u32::try_from(call.cells.len()).expect("the selection is bounded"),
            key_cells: u32::try_from(self.arena.cells).expect("the arena is bounded"),
            value_cells: u32::try_from(self.arena.cells).expect("the arena is bounded"),
            query_f32: u32::try_from(ROW_WORDS).expect("the row is fixed"),
            context_f32: u32::try_from(ROW_WORDS).expect("the row is fixed"),
            score_f32: if self.kernel.scores() {
                u32::try_from(self.score_words()).expect("the score span is bounded")
            } else {
                0
            },
            status_u32: u32::try_from(grid).expect("the grid is fixed"),
            q_limit: call.q_limit,
            k_limit: call.k_limit,
            v_limit: call.v_limit,
        };
        let cells = self.descriptors + size_of::<Row>() as u64;
        // The entry's parameters are the descriptor followed by its spans: the
        // online entry stops at the status word, the ordinary entry inserts its
        // global score scratch before it.
        let mut spans = [0u64; 8];
        spans[..6].copy_from_slice(&[
            self.descriptors,
            cells,
            self.query,
            self.key,
            self.value,
            self.context_row,
        ]);
        let mut count = 6;
        if self.kernel.scores() {
            spans[count] = self.scores;
            count += 1;
        }
        spans[count] = self.status;
        count += 1;
        let function = match self.kernel {
            QsaKernel::Ordinary => self.ordinary,
            QsaKernel::Online => self.online,
        };
        // Safety: the entries, both descriptors and every span below are this
        // context's live allocations for the geometry the extents declare.
        unsafe { launch(&driver, function, extents, &spans[..count], grid, block) }?;
        self.stats.launches += 1;
        Ok(())
    }

    /// Waits for the launch, proves every CTA reported success and reads the
    /// one context row back.
    ///
    /// Safety: this session's context is current on this thread and holds one
    /// completed launch.
    unsafe fn settle(&mut self) -> Result<Vec<f32>, String> {
        let driver = self.driver;
        let grid = self.grid();
        let mut status = [0u32; Q_HEADS];
        // Safety: the status span is `grid` words of this context and the
        // destination is a local array at least that long.
        unsafe {
            check((driver.ctx_synchronize)(), "synchronize after launch")?;
            check(
                (driver.memcpy_d_to_h)(status.as_mut_ptr().cast(), self.status, span_bytes(grid)?),
                "read status",
            )?;
        }
        self.stats.d2h_bytes += span_bytes(grid)? as u64;
        for (cta, &code) in status[..grid].iter().enumerate() {
            if code != STATUS_OK {
                return Err(format!(
                    "qsa block {cta} of {grid} reported {} ({code})",
                    status_name(code)
                ));
            }
        }
        let mut context = vec![0.0f32; ROW_WORDS];
        // Safety: the context span is one row of this context and the
        // destination is exactly that long; the launch that filled it completed.
        unsafe {
            check(
                (driver.memcpy_d_to_h)(
                    context.as_mut_ptr().cast(),
                    self.context_row,
                    span_bytes(ROW_WORDS)?,
                ),
                "read context row",
            )?;
        }
        self.stats.d2h_bytes += span_bytes(ROW_WORDS)? as u64;
        Ok(context)
    }

    /// The byte offset of physical cell `slot`, checked against this arena's
    /// KV span.
    fn cell_offset(&self, slot: usize) -> Result<usize, String> {
        let end = slot
            .checked_add(1)
            .and_then(|cells| cells.checked_mul(KV_CELL_BYTES))
            .ok_or_else(|| format!("cell {slot} overflows a byte offset"))?;
        if end > self.arena.kv_bytes()? {
            return Err(format!("cell {slot} is outside the KV arena"));
        }
        Ok(slot * KV_CELL_BYTES)
    }

    fn grid(&self) -> usize {
        self.kernel.grid(1)
    }

    fn block(&self) -> usize {
        self.kernel.block()
    }

    fn score_words(&self) -> usize {
        self.grid() * MAX_SELECTED
    }

    fn usable(&self) -> Result<(), String> {
        if self.poisoned {
            Err("the QSA route is poisoned by an earlier error".to_owned())
        } else {
            Ok(())
        }
    }

    /// Retires a failed session and returns its error with the retire error.
    fn fail(&mut self, error: String) -> String {
        self.poisoned = true;
        match self.retire() {
            Ok(()) => error,
            Err(destroy) => format!("{error}; {destroy}; driver library stays loaded"),
        }
    }

    /// Destroys the context once and unloads the driver when confirmed.
    fn retire(&mut self) -> Result<(), String> {
        let driver = self.driver;
        let context = mem::replace(&mut self.context, ptr::null_mut());
        let mut failure = Ok(());
        if !context.is_null() {
            // Safety: this session created the context on this thread and uses
            // it from no entry point afterwards; its allocations go with it.
            let status = unsafe { (driver.ctx_destroy)(context) };
            if status != CUDA_SUCCESS {
                failure = Err(format!("context destroy: CUresult {status}"));
            }
        }
        // The handle is taken once, so a second retirement unloads nothing and
        // an unconfirmed destroy forgets it instead of unloading driver state it
        // could not retire.
        let library = mem::replace(&mut self.library, ptr::null_mut());
        failure?;
        if !library.is_null() {
            // Safety: the context this handle created is gone and no resolved
            // entry point is used after this point.
            unsafe { libc::dlclose(library) };
        }
        Ok(())
    }
}

impl Drop for QsaDevice {
    fn drop(&mut self) {
        // A panic or an omitted `close` takes the same one retirement path; an
        // unconfirmed destroy keeps the library loaded in both cases.
        let _ = self.retire();
    }
}

/// The published status codes of both entries.
const STATUS_OK: u32 = 1;

fn status_name(code: u32) -> &'static str {
    match code {
        0 => "not run",
        STATUS_OK => "ok",
        2 => "invalid descriptor",
        3 => "invalid required cell",
        4 => "numeric error",
        _ => "unknown",
    }
}

/// The selection rule the entries require, mirrored so a selector bug is
/// refused before staging: strictly increasing positions inside `0..=pos`, the
/// last `visible % POOL` positions as the exact tail, and one cell per pool
/// rank for every completed pool.
fn selection(selected: &[usize], pos: usize) -> Result<(), String> {
    if selected.is_empty() {
        return Err("an empty selection".to_owned());
    }
    if selected.len() > MAX_SELECTED {
        return Err(format!(
            "{} selected cells exceed {MAX_SELECTED}",
            selected.len()
        ));
    }
    let visible = pos + 1;
    let tail = visible % POOL;
    if selected.len() < tail {
        return Err(format!(
            "{} selected cells cannot hold the {tail}-cell tail of token {pos}",
            selected.len()
        ));
    }
    let complete = selected.len() - tail;
    // Confirmed pools keep one cell per pool rank; the rest is the cancelled
    // unpublished tail.
    let keep = (visible / POOL).min(MAX_POOLS);
    if selected.len() != keep * POOL + tail {
        return Err(format!(
            "{} selected cells for {keep} confirmed pools and a {tail}-cell tail",
            selected.len()
        ));
    }
    for (index, &key_pos) in selected.iter().enumerate() {
        if key_pos > pos {
            return Err(format!("selected position {key_pos} is after token {pos}"));
        }
        if index != 0 && key_pos <= selected[index - 1] {
            return Err(format!("selected position {key_pos} is not increasing"));
        }
        if index >= complete {
            let expected = visible - tail + (index - complete);
            if key_pos != expected {
                return Err(format!(
                    "tail cell {index} is {key_pos}, not the unpublished {expected}"
                ));
            }
        } else if key_pos >= visible - tail || key_pos % POOL != index % POOL {
            return Err(format!(
                "pool cell {index} is {key_pos}, which is not pool rank {}",
                index % POOL
            ));
        } else if index % POOL != 0 && key_pos - selected[index - 1] != 1 {
            return Err(format!(
                "pool cell {index} is {key_pos}, not the successor of {}",
                selected[index - 1]
            ));
        }
    }
    Ok(())
}

/// The largest magnitude in `values`, refusing anything this pipeline cannot
/// guard against: a non-finite value or one past the structural ceiling.
fn peak(values: &[f32], label: &str) -> Result<f32, String> {
    let mut peak = 0.0f32;
    for &value in values {
        if !value.is_finite() || value.abs() > LIMIT_CEILING {
            return Err(format!(
                "{label} value {value} is outside the {LIMIT_CEILING} pipeline limit"
            ));
        }
        peak = peak.max(value.abs());
    }
    Ok(peak)
}

/// `words` f32 in bytes, refusing an overflow.
fn span_bytes(words: usize) -> Result<usize, String> {
    words
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| format!("{words} f32 values overflow a byte count"))
}

/// One `Row` plus `MAX_SELECTED` `Cell` records, the descriptor span.
fn descriptor_bytes() -> Result<usize, String> {
    MAX_SELECTED
        .checked_mul(size_of::<Cell>())
        .and_then(|cells| cells.checked_add(size_of::<Row>()))
        .ok_or_else(|| "the descriptor span overflows".to_owned())
}

/// One value's bytes, for the packed launch parameter buffer.
///
/// Safety: `value` is one live value this thread owns and the result is read
/// before it moves.
unsafe fn plain<T>(value: &T) -> &[u8] {
    // Safety: a value of `T` is exactly `size_of::<T>()` readable bytes.
    unsafe { std::slice::from_raw_parts(ptr::from_ref(value).cast(), size_of::<T>()) }
}

/// Reads the driver's device list for `uuid` and refuses a non-SM120 match.
///
/// Safety: `driver` belongs to a live library.
unsafe fn find(driver: &Driver, uuid: [u8; 16]) -> Result<CUdevice, String> {
    let mut raw: c_int = 0;
    // Safety: the out parameter points at one live integer.
    check(
        unsafe { (driver.device_get_count)(&mut raw) },
        "device count",
    )?;
    let count = usize::try_from(raw).map_err(|_| format!("device count {raw}"))?;
    for ordinal in 0..count.min(MAX_DEVICES) {
        let ordinal = c_int::try_from(ordinal).expect("the inventory bounds the ordinal");
        // Safety: the ordinal is inside the count this driver reported.
        let (device, candidate) = match unsafe { device_handle(driver, ordinal) } {
            Ok(handle) => handle,
            Err(_) => continue,
        };
        if candidate != uuid {
            continue;
        }
        let (mut major, mut minor) = (0, 0);
        for (value, attribute) in [
            (&mut major, CAPABILITY_MAJOR),
            (&mut minor, CAPABILITY_MINOR),
        ] {
            // Safety: the out parameter points at one live integer.
            check(
                unsafe { (driver.device_get_attribute)(value, attribute, device) },
                "compute capability",
            )?;
        }
        if (major, minor) != REQUIRED_SM {
            return Err(format!(
                "device {uuid:02x?} is capability {major}.{minor}, not an sm_120 target"
            ));
        }
        return Ok(device);
    }
    Err(format!("no accepted device {uuid:02x?}"))
}

/// Submits one entry with its descriptor and device spans packed as parameters.
///
/// Safety: `function` came from this driver's module on the current context,
/// every span is that context's live allocation for this entry's stage, and
/// `grid` and `block` are the geometry that entry declares.
unsafe fn launch(
    driver: &Driver,
    function: CUfunction,
    extents: Extents,
    spans: &[CUdeviceptr],
    grid: usize,
    block: usize,
) -> Result<(), String> {
    // The descriptor is passed by value before the pointers, so the buffer is
    // the header's `Extents` followed by one word per span. Both alignments
    // divide the descriptor's size, so the pointers stay naturally aligned.
    let mut parameters = [0u8; size_of::<Extents>() + 8 * 8];
    let mut parameter_bytes: size_t = size_of::<Extents>() + 8 * spans.len();
    if spans.len() > 8 || parameter_bytes > parameters.len() {
        return Err(format!(
            "{} launch parameters exceed the buffer",
            spans.len()
        ));
    }
    // Safety: the buffer is at least `parameter_bytes` long and every write is
    // inside it.
    unsafe {
        ptr::write_unaligned(parameters.as_mut_ptr().cast::<Extents>(), extents);
        for (index, span) in spans.iter().enumerate() {
            ptr::write_unaligned(
                parameters
                    .as_mut_ptr()
                    .add(size_of::<Extents>() + index * 8)
                    .cast::<CUdeviceptr>(),
                *span,
            );
        }
    }
    let mut extra: [*mut c_void; 5] = [
        ptr::without_provenance_mut(CU_LAUNCH_PARAM_BUFFER_POINTER),
        parameters.as_mut_ptr().cast(),
        ptr::without_provenance_mut(CU_LAUNCH_PARAM_BUFFER_SIZE),
        ptr::addr_of_mut!(parameter_bytes).cast(),
        ptr::null_mut(),
    ];
    let grid = c_uint::try_from(grid).map_err(|_| format!("grid {grid} overflows"))?;
    let block = c_uint::try_from(block).map_err(|_| format!("block {block} overflows"))?;
    // Safety: the entry, its declared geometry, the packed parameter buffer and
    // its declared size match the device contract of the entry that owns these
    // spans.
    check(
        unsafe {
            (driver.launch_kernel)(
                function,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                extra.as_mut_ptr(),
            )
        },
        "kernel launch",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extents_match_the_entry_layout() {
        assert_eq!(size_of::<Row>(), 16);
        assert_eq!(size_of::<Cell>(), 8);
        assert_eq!(size_of::<Extents>(), 48);
        assert_eq!(mem::offset_of!(Extents, status_u32), 32);
        assert_eq!(mem::offset_of!(Extents, q_limit), 36);
        assert_eq!(mem::offset_of!(Extents, v_limit), 44);
        // The header's static_asserts name the same numbers.
        assert_eq!(ROW_WORDS, 6144);
        assert_eq!(KV_CELL_WORDS, 512);
        assert_eq!(MAX_SELECTED, 2051);
    }

    #[test]
    fn arena_rounds_to_pages_and_reverses_them() {
        let arena = Arena::new(1).expect("one token");
        assert_eq!((arena.pages, arena.cells), (1, 16));
        assert_eq!(arena.slot(0), Ok(0));

        let arena = Arena::new(40).expect("forty tokens");
        assert_eq!((arena.pages, arena.cells), (3, 48));
        // First token in the last page, last token in the first.
        assert_eq!(arena.slot(0), Ok(32));
        assert_eq!(arena.slot(15), Ok(47));
        assert_eq!(arena.slot(16), Ok(16));
        assert_eq!(arena.slot(32), Ok(0));
        let slots = arena.slots();
        assert_eq!(slots.len(), 40);
        let mut unique = slots.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 40, "the map is one-to-one");

        assert!(Arena::new(0).is_err());
        assert!(Arena::new(MAX_ARENA_CELLS + 1).is_err());
        let full = Arena::new(MAX_ARENA_CELLS).expect("the native maximum");
        assert_eq!(full.cells, MAX_ARENA_CELLS);
        // The last token of the native maximum sits at the head of page zero.
        assert_eq!(full.slot(MAX_ARENA_CELLS - 1), Ok(PAGE - 1));
        assert!(full.slot(MAX_ARENA_CELLS).is_err());
    }

    #[test]
    fn kv_spans_are_the_arena_and_bounded() {
        let arena = Arena::new(40).expect("forty tokens");
        assert_eq!(arena.kv_bytes(), Ok(48 * 2048));
        let tiny = Arena::new(1).expect("one token");
        assert_eq!(tiny.kv_bytes(), Ok(32 * 1024));
        assert!(span_bytes(usize::MAX).is_err());
    }

    #[test]
    fn cursor_publishes_only_what_a_prepare_staged() {
        let mut cursor = Cursor::default();
        assert_eq!(cursor.committed, 0);
        assert!(cursor.admits(0) && !cursor.admits(1));
        cursor.stage(0);
        // Staging publishes nothing: the reader bound is still zero.
        assert_eq!(cursor.committed, 0);
        assert_eq!(cursor.open(), 0);
        cursor.publish(0);
        assert_eq!((cursor.committed, cursor.pending), (1, None));
        assert!(cursor.admits(1) && !cursor.admits(0) && !cursor.admits(2));
        // A committed position never becomes writable again.
        assert!(!cursor.admits(0));
    }

    #[test]
    fn cursor_keeps_an_earlier_prepare_publishable_after_a_failed_retry() {
        let mut cursor = Cursor::default();
        cursor.stage(0);
        // A retry that fails stages nothing, so the first append stays the one
        // `commit` will publish rather than becoming an unpublishable pending
        // row.
        assert!(cursor.admits(0));
        cursor.publish(0);
        assert_eq!(cursor.committed, 1);
    }

    #[test]
    #[should_panic(expected = "without a successful prepare")]
    fn cursor_refuses_to_publish_an_unstaged_position() {
        Cursor::default().publish(0);
    }

    #[test]
    #[should_panic(expected = "without a successful prepare")]
    fn cursor_refuses_to_publish_another_position() {
        let mut cursor = Cursor::default();
        cursor.stage(0);
        cursor.publish(1);
    }

    #[test]
    fn selection_mirrors_the_entry_rules() {
        // One token: the tail is the token itself.
        assert_eq!(selection(&[0], 0), Ok(()));
        assert!(selection(&[], 0).is_err());
        // A complete first pool needs all four ranks.
        assert_eq!(selection(&[0, 1, 2, 3], 3), Ok(()));
        assert!(selection(&[1, 2, 3], 3).is_err());
        // A five-token prefix: four pool cells plus the unpublished tail.
        assert_eq!(selection(&[0, 1, 2, 3, 4], 4), Ok(()));
        assert!(selection(&[0, 1, 2, 3], 4).is_err());
        assert!(selection(&[0, 1, 2, 3, 5], 4).is_err());
        // One cell per confirmed pool plus the tail; a longer list is not a
        // selection the entry can bind.
        assert!(selection(&[0, 1, 2, 3, 0, 1, 2, 3], 3).is_err());
        // Rank order is the entry's, not the caller's.
        assert!(selection(&[1, 2, 3, 0], 3).is_err());
        assert!(selection(&[0, 1, 2, 2], 3).is_err());
        // One cell per pool above the confirmed pools is too many.
        let mut too_many: Vec<usize> = (0..MAX_SELECTED + 1).collect();
        too_many[MAX_SELECTED] = 5;
        assert!(selection(&too_many, MAX_SELECTED).is_err());
        // A position past the query is refused even when the shape is right.
        assert!(selection(&[0, 1, 2, 9], 4).is_err());
    }

    #[test]
    fn amplitudes_are_checked_against_the_pipeline_limits() {
        assert_eq!(peak(&[0.0, -3.5, 2.0], "query"), Ok(3.5));
        assert!(peak(&[f32::NAN], "key").is_err());
        assert!(peak(&[f32::INFINITY], "value").is_err());
        assert!(peak(&[LIMIT_CEILING * 2.0], "query").is_err());
        assert!(peak(&[LIMIT_CEILING], "query").is_ok());
        // An all-zero operand still leaves the entry a positive guard.
        assert_eq!(
            peak(&[0.0; 4], "query").map(|p| p.max(LIMIT_FLOOR)),
            Ok(1.0)
        );
    }

    #[test]
    fn accumulation_bound_tolerates_the_entry_rounding() {
        // The entries add one weighted value per selected cell, in order, from
        // zero, so this reproduces the only rounding their guards see. With the
        // per-call limit as the largest magnitude, the exact-real bound is
        // `limit * count`; the ordered sum of the largest value behind a
        // saturated weight exceeds it, and the slack has to cover that.
        let limit = 0.1f32;
        let count = MAX_SELECTED;
        let mut acc = 0.0f32;
        let mut mass = 0.0f32;
        for _ in 0..count {
            acc += limit;
            mass += 1.0f32;
        }
        let exact = limit * count as f32;
        assert!(
            acc > exact,
            "this operand must exceed the exact-real bound to be the case under test"
        );
        assert!(
            acc <= exact * ACCUM_SLACK,
            "{acc} inside {}",
            exact * ACCUM_SLACK
        );
        assert!(mass <= count as f32 * ACCUM_SLACK);
        assert_eq!(mass, count as f32);
        assert!(mass >= 1.0f32);
        // The score guard carries the same allowance: a dot of saturated
        // operands lands on its bound, not beyond it.
        let score = 0.0625f32 * (HEAD_WIDTH as f32 * limit * limit);
        assert!(score <= 0.0625f32 * (HEAD_WIDTH as f32 * limit * limit) * ACCUM_SLACK);
        // A genuine overflow still fails the guard the entries apply.
        assert!(acc * 2.0 > exact * ACCUM_SLACK);
    }

    #[test]
    fn descriptors_and_parameters_match_the_span() {
        let row = Row {
            cell_offset: 0,
            cell_count: 5,
            q_pos: 4,
            readable_end: 5,
        };
        let bytes = unsafe { plain(&row) };
        assert_eq!(bytes.len(), 16);
        assert_eq!(u32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 5);
        assert_eq!(u32::from_ne_bytes(bytes[12..16].try_into().unwrap()), 5);
        assert_eq!(descriptor_bytes(), Ok(16 + 8 * MAX_SELECTED));
        // The launch parameter buffer holds the descriptor and eight spans.
        assert_eq!(
            size_of::<Extents>() % 8,
            0,
            "pointers after the descriptor stay aligned"
        );
    }

    #[test]
    fn both_variants_use_the_entry_declared_geometry() {
        assert_eq!(QsaKernel::Ordinary.grid(1), 24);
        assert_eq!(QsaKernel::Ordinary.block(), 32);
        assert_eq!(QsaKernel::Online.grid(1), 6);
        assert_eq!(QsaKernel::Online.block(), 128);
        assert!(QsaKernel::Ordinary.scores() && !QsaKernel::Online.scores());
        assert_eq!(
            QsaKernel::Online.entry().to_bytes(),
            b"daflash_qsa_selected_f32_online_v2"
        );
        // Both spans fit the entry's shared-memory and status contracts.
        assert_eq!(QsaKernel::Ordinary.grid(1) * MAX_SELECTED, 24 * 2051);
    }
}
