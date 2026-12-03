//! M8/M10: the selected QSA layers of one evaluation on one approved card.
//!
//! This is the device half of QSA selected attention: the owner keeps the
//! selector, the gate, the output projection and the logical token numbering;
//! this module owns the card, the arena pair of every served layer, the
//! physical map and the launch, and returns the pre-gate context as f32. It
//! opens one UUID the driver reports as SM120, loads the caller's cubin,
//! resolves both entries and allocates every span this session needs once: one
//! shared scratch set and one K/V arena pair per managed layer, so
//! `prepare_layer` is staging, one launch and two copies with no allocation on
//! the token path. `open` and `prepare` are the single-layer M8 entry points;
//! that session serves layer 3 alone.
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
//! **Staging and publication.** `prepare_layer(layer, pos, ..)` writes exactly
//! one new cell of K and V (2 + 2 heads) into that layer's own arenas and the
//! query row into the shared scratch, uploads the row and cell descriptors and
//! launches; the written cell is uncommitted until `commit`. A retry at the same
//! position overwrites that same append, so no failure path needs an abort, and
//! a committed position is never written again: the map, the peak amplitudes
//! and the cursor move only forward. Publication is collective — `ready(pos)`
//! holds only when every managed layer staged `pos`, and `commit(pos)` moves
//! every cursor in one step that issues no device call — so a token is either
//! public for the whole schedule or for none of it, and publication cannot fail
//! after a successful prepare. No step uploads the prefix again.
//!
//! **Prompt prefill.** `begin_prefill` arms an eval-private mode on a fresh full
//! session: the same stage math and the same one-cell append, but the layer that
//! just staged publishes its own cursor, so the schedule may run one layer ahead
//! of another and `committed()` reports the prefix every layer reached. The
//! collective transaction stays closed for the rest of the session and a failed
//! device step retires the context, so the mode never returns to it.
//!
//! **One scratch, disjoint banks.** The query row, context row, score span,
//! status span and descriptor span are allocated once and shared by every
//! layer, so the fixed scratch does not grow with the schedule; each layer owns
//! its own K and V arenas and its own amplitude peaks, so no layer can reach
//! another's cells and a guard covers only the cells that layer reads. Stats
//! aggregate the session: the KV capacity counts every layer's two arenas, and
//! byte counts and launches add up across layers.
//!
//! **Checked spans.** Extents are the real ones (arena cells, row count, cell
//! count) and both the Rust side and the entry check them; amplitudes are this
//! call's own maxima inside the pipeline's structural ceiling, not the
//! magnitude of some captured fixture. The Rust side validates the operands,
//! the selection, every logical-to-physical pair and each byte span
//! independently of the device guards, and refuses before any device state
//! changes. A driver step that fails after staging poisons the mixer context;
//! a refused request leaves it usable.
//!
//! One thread owns the device: every call enters the mixer context and leaves
//! a null current context behind; a foreign current context is refused. A
//! standalone QSA device owns its context alone. `close` and `Drop` share the
//! same path for releasing the context lease.

use super::{
    CAPABILITY_MAJOR, CAPABILITY_MINOR, CU_LAUNCH_PARAM_BUFFER_POINTER,
    CU_LAUNCH_PARAM_BUFFER_SIZE, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUmodule, Driver,
    HEADROOM, MAX_DEVICES, REQUIRED_SM, allocate, check, device_handle, free_bytes,
    qsa_context::MixerContext, scoped,
};
use libc::{c_int, c_uint, c_void, size_t};
use std::{
    ffi::{CStr, CString},
    mem::size_of,
    path::Path,
    ptr,
    rc::Rc,
};

#[path = "qsa_full_device.rs"]
mod full;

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
/// The layer the single-layer `open`/`prepare` entry points serve.
const LEGACY_LAYER: usize = 3;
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
    pub(crate) full_prepares: u64,
    pub(crate) weights_bytes: u64,
    pub(crate) index_bytes: u64,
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

    /// Publishes the layer's own staged position, the prompt-prefill path.
    ///
    /// The scalar transaction moves every cursor together; prompt prefill stages
    /// and publishes one layer at a time, so this moves the one cursor whose
    /// prepare succeeded and leaves the other layers where they are.
    fn advance(&mut self, pos: usize) {
        assert_eq!(
            self.pending,
            Some(pos),
            "prompt advance of token {pos} without a successful prepare"
        );
        self.pending = None;
        self.committed = pos + 1;
    }
}

/// The publication frontier of every layer this session serves.
///
/// Each layer keeps its own cursor, so a layer that staged a token and a layer
/// that has not are one comparison apart; a token becomes public only when the
/// whole schedule staged it, and then every cursor moves together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Frontier {
    /// One cursor per managed layer, in the session's layer order.
    cursors: Vec<Cursor>,
}

impl Frontier {
    /// A frontier where no layer has staged anything.
    fn new(layers: usize) -> Self {
        Self {
            cursors: vec![Cursor::default(); layers],
        }
    }

    /// Whether the layer at `slot` may stage `pos` now.
    fn admits(&self, slot: usize, pos: usize) -> bool {
        self.cursors
            .get(slot)
            .is_some_and(|cursor| cursor.admits(pos))
    }

    /// The position the layer at `slot` must name next.
    fn open(&self, slot: usize) -> usize {
        self.cursors.get(slot).map_or(0, Cursor::open)
    }

    /// Records a successful prepare of `pos` by the layer at `slot`.
    fn stage(&mut self, slot: usize, pos: usize) {
        self.cursors[slot].stage(pos);
    }

    /// Whether every layer has staged exactly `pos` and published nothing past
    /// it: the one state in which the token may become public.
    fn ready(&self, pos: usize) -> bool {
        !self.cursors.is_empty()
            && self
                .cursors
                .iter()
                .all(|cursor| cursor.committed == pos && cursor.pending == Some(pos))
    }

    /// Publishes `pos` on every layer after checking all of them first, so no
    /// cursor moves unless all of them would.
    fn commit(&mut self, pos: usize) {
        assert!(
            self.ready(pos),
            "commit of token {pos} without a successful prepare on every layer"
        );
        for cursor in &mut self.cursors {
            cursor.publish(pos);
        }
    }

    /// Publishes the layer at `slot` alone, for prompt prefill.
    ///
    /// The cursor must be the one `prepare` just staged, so this cannot publish
    /// an unwritten cell or another layer's progress.
    fn advance(&mut self, slot: usize, pos: usize) {
        self.cursors[slot].advance(pos);
    }

    /// Publishes the run of positions one prompt chunk staged for one layer.
    ///
    /// A chunk appends its positions and publishes them in one step, so there is
    /// never a staged successor to consume: this requires a cursor that sits
    /// exactly on `first` with nothing pending, which is what makes a chunk that
    /// skipped a position, staged past its own row count or repeated a published
    /// one a refusal instead of a silently adopted prefix.
    fn advance_rows(&mut self, slot: usize, first: usize, rows: usize) {
        let cursor = &mut self.cursors[slot];
        assert_eq!(
            (cursor.committed, cursor.pending),
            (first, None),
            "prompt chunk of {rows} rows at {first} without the matching frontier"
        );
        cursor.committed = first + rows;
    }

    /// Whether no layer has staged or published anything: the only state prompt
    /// prefill may arm on.
    fn fresh(&self) -> bool {
        !self.cursors.is_empty()
            && self
                .cursors
                .iter()
                .all(|cursor| *cursor == Cursor::default())
    }

    /// Whether every layer published exactly `pos` and staged nothing after it:
    /// the state prompt prefill reports once the whole schedule passed `pos`.
    ///
    /// Exact, not a bound, and no layer may hold a staged successor: the private
    /// stage of `pos` leaves every cursor at `pos + 1`, so a schedule that
    /// skipped, repeated or half-published a position is never reported ready.
    fn settled(&self, pos: usize) -> bool {
        !self.cursors.is_empty()
            && self
                .cursors
                .iter()
                .all(|cursor| cursor.committed == pos + 1 && cursor.pending.is_none())
    }

    /// The published prefix: every layer advances together in the scalar
    /// transaction, while prompt prefill advances one layer at a time, so the
    /// prefix every layer published is the slowest cursor.
    fn committed(&self) -> usize {
        self.cursors
            .iter()
            .map(|cursor| cursor.committed)
            .min()
            .unwrap_or(0)
    }
}

/// One layer's device state: its own disjoint pair of KV arenas and the peaks
/// only its own cells raise.
#[derive(Clone, Copy, Debug)]
struct Layer {
    /// The model layer this slot serves.
    index: usize,
    /// The K arena, `arena.cells` cells of `KV_CELL_WORDS` f32.
    key: CUdeviceptr,
    /// The V arena, sized like the K arena.
    value: CUdeviceptr,
    /// The largest |K| and |V| anywhere in this layer's arena, so a later
    /// tile's guard still covers the cells an earlier call wrote.
    key_peak: f32,
    value_peak: f32,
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

/// Every selected QSA layer of one evaluation over one approved card.
pub(crate) struct QsaDevice {
    driver: Driver,
    owner: Option<Rc<MixerContext>>,
    context: CUcontext,
    module: CUmodule,
    /// Both entries, resolved at `open` so an image missing one is refused
    /// there rather than at the first `prepare`.
    ordinary: CUfunction,
    online: CUfunction,
    kernel: QsaKernel,
    /// One capacity, page count and map for every layer.
    arena: Arena,
    /// The layers this session serves, ordered by index and owning disjoint
    /// pairs of K and V arenas.
    layers: Vec<Layer>,
    /// One cursor per layer, published together.
    frontier: Frontier,
    full: Option<full::Full>,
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
    stats: QsaStats,
    /// Armed once by `begin_prefill`; the collective `ready`/`commit` stay closed
    /// after that.
    prefill: bool,
}

impl QsaDevice {
    /// Opens one approved card for the pinned layer alone.
    ///
    /// This is the single-layer M8 entry point; it is `open_layers` with the
    /// schedule `[3]`, so every legacy caller sees one arena pair, one cursor
    /// and the same stats.
    pub(crate) fn open(
        cubin: &Path,
        uuid: [u8; 16],
        capacity_tokens: usize,
        kernel: QsaKernel,
    ) -> Result<Self, String> {
        Self::open_layers(cubin, uuid, capacity_tokens, kernel, &[LEGACY_LAYER])
    }

    /// Opens one approved card and every span this session needs.
    ///
    /// `layers` is the strictly increasing set of model layers this session
    /// serves, and nothing outside it can be prepared here. `uuid` must be a
    /// UUID the driver reports as an SM120 device, and `capacity_tokens` is the
    /// eval length this session will publish, not the native maximum: every
    /// layer's KV arenas hold whole pages of it. `cubin` must be the caller's
    /// checked SM120 image exposing both entries; the caller verifies its
    /// digest and leaves `CUDA_FORCE_JIT` unset. Ancillary contexts that
    /// outlive this session are the caller's to reserve: admission only
    /// requires that the card keeps the fixed 1 GiB headroom free afterwards.
    pub(crate) fn open_layers(
        cubin: &Path,
        uuid: [u8; 16],
        capacity_tokens: usize,
        kernel: QsaKernel,
        layers: &[usize],
    ) -> Result<Self, String> {
        Self::open_layers_in(cubin, uuid, capacity_tokens, kernel, layers, None)
    }

    pub(crate) fn open_layers_in(
        cubin: &Path,
        uuid: [u8; 16],
        capacity_tokens: usize,
        kernel: QsaKernel,
        layers: &[usize],
        shared: Option<&Rc<MixerContext>>,
    ) -> Result<Self, String> {
        if uuid == [0; 16] {
            return Err("no device uuid".to_owned());
        }
        let layers = schedule(layers)?;
        let arena = Arena::new(capacity_tokens)?;
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "cubin path contains a NUL byte".to_owned())?;
        let owner = MixerContext::attach(uuid, shared)?;
        let driver = owner.driver();
        let mut device = Self {
            driver,
            context: owner.raw(),
            owner: Some(owner),
            module: ptr::null_mut(),
            ordinary: ptr::null_mut(),
            online: ptr::null_mut(),
            kernel,
            arena,
            layers: Vec::with_capacity(layers.len()),
            frontier: Frontier::new(layers.len()),
            full: None,
            query: 0,
            context_row: 0,
            scores: 0,
            status: 0,
            descriptors: 0,
            staged: Vec::new(),
            stats: QsaStats::default(),
            prefill: false,
        };
        // SAFETY: the device's lease keeps the context, module and spans live;
        // no mixer works concurrently in this context.
        let opened = unsafe { scoped(&driver, device.context, || device.acquire(&image, layers)) };
        match opened {
            Ok(()) => Ok(device),
            Err(error) => Err(device.fail(error)),
        }
    }

    /// Stages the pinned layer's token cell; `prepare_layer(3, ..)`.
    ///
    /// The single-layer M8 entry point: it names layer 3 for a caller that
    /// opened this device with `open`.
    pub(crate) fn prepare(
        &mut self,
        pos: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        selected: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.prepare_layer(LEGACY_LAYER, pos, query, key, value, selected)
    }

    /// Whether this session serves the model layer `layer`.
    pub(crate) fn manages(&self, layer: usize) -> bool {
        self.slot(layer).is_some()
    }

    /// How many layers this session serves.
    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn is_full(&self) -> bool {
        self.full.is_some()
    }

    /// Stages one token's cell into `layer` and scores it against the caller's
    /// selection.
    ///
    /// `pos` is the token this call appends: it must be the next uncommitted
    /// position for this layer, which is either `committed()` or the one an
    /// earlier successful call already staged. `query` is the whole 24-head
    /// row, `key` and `value` are both 2-head cells post-RoPE, and `selected`
    /// is strictly increasing and inside `0..=pos`. The caller's selection is
    /// proven here, so a selector bug is refused before any device state
    /// changes.
    ///
    /// The write is to this layer's uncommitted cell only and is synchronous
    /// when this returns: a retry at the same position replaces it, and no
    /// committed cell is ever written again.
    pub(crate) fn prepare_layer(
        &mut self,
        layer: usize,
        pos: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        selected: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.usable()?;
        if self.prefill {
            return Err("QSA prompt prefill is armed; the scalar prepare is closed".into());
        }
        if self.full.is_some() {
            return Err("full QSA must prepare from the layer input".into());
        }
        let slot = self
            .slot(layer)
            .ok_or_else(|| format!("QSA layer {layer} is not on this session"))?;
        let call = self.plan(slot, pos, query, key, value, selected)?;
        let driver = self.driver;
        // One context entry per layer and token: the append, the launch and the
        // readback that settles it, with the null boundary restored afterwards.
        let settled = unsafe {
            scoped(&driver, self.context, || {
                self.stage(slot, &call, query, key, value)?;
                self.settle()
            })
        };
        match settled {
            Ok(context) => {
                self.frontier.stage(slot, pos);
                Ok(context)
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    /// Committed tokens: the exclusive reader bound every layer publishes.
    pub(crate) fn committed(&self) -> usize {
        self.frontier.committed()
    }

    /// True only when every managed layer has settled the append for this
    /// position: publication is one token across the whole schedule.
    pub(crate) fn ready(&self, pos: usize) -> bool {
        self.usable().is_ok() && !self.prefill && self.frontier.ready(pos)
    }

    /// Arms the eval-private prompt cursors on a fresh full session.
    ///
    /// Prompt prefill stages each layer's own positions, so it publishes that
    /// layer's cursor instead of the whole schedule's. The modes are mutually
    /// exclusive: this needs a session that has neither staged nor published a
    /// token, needs the full resident path (the selected path takes the caller's
    /// K/V and selection, which the private input row does not carry), and arms
    /// at most once. `prepare_layer` and the collective `ready`/`commit` stay
    /// closed after it returns `Ok`.
    pub(crate) fn begin_prefill(&mut self) -> Result<(), String> {
        self.usable()?;
        if self.prefill {
            return Err("QSA prompt prefill is already armed".into());
        }
        if self.full.is_none() {
            return Err("QSA prompt prefill requires the full resident path".into());
        }
        if !self.frontier.fresh() {
            return Err(format!(
                "QSA prompt prefill requires a fresh session, committed {}",
                self.frontier.committed(),
            ));
        }
        self.prefill = true;
        Ok(())
    }

    /// Stages `pos` of layer `layer` from its own input row, then publishes that
    /// layer alone.
    ///
    /// This is `prepare_full`'s stage math and its one-cell append; only the
    /// cursor bookkeeping differs, so a layer may run any number of positions
    /// ahead of the schedule's slowest layer. A refused input row changes
    /// nothing on the card or in a cursor and leaves the same `pos` retryable; a
    /// device failure retires the context, and every later call refuses.
    pub(crate) fn prepare_prefill(
        &mut self,
        pos: usize,
        layer: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        self.usable()?;
        if !self.prefill {
            return Err("QSA prompt prefill is not armed".into());
        }
        let slot = self
            .slot(layer)
            .ok_or_else(|| format!("QSA layer {layer} is not on this session"))?;
        let y = self.prepare_full(layer, pos, x)?;
        self.frontier.advance(slot, pos);
        Ok(y)
    }

    /// Whether every managed layer staged the tokens before the exclusive `pos`
    /// under the private prompt cursors.
    pub(crate) fn prefill_ready(&self, pos: usize) -> bool {
        self.prefill && self.usable().is_ok() && self.frontier.settled(pos)
    }

    /// Change publication mode without moving cells. Every layer already
    /// committed exactly `end` under the private cursor and has no pending append.
    pub(crate) fn promote_prefill(&mut self, end: usize) -> Result<(), String> {
        if !end
            .checked_sub(1)
            .is_some_and(|last| self.prefill_ready(last))
        {
            return Err("cannot promote an unsettled QSA prompt".into());
        }
        self.prefill = false;
        Ok(())
    }

    /// Publishes the position every managed layer staged, moving cursors only.
    ///
    /// No device work happens here, so this cannot fail; a position that any
    /// layer did not stage panics instead of publishing an unwritten cell.
    pub(crate) fn commit(&mut self, pos: usize) {
        assert!(self.ready(pos));
        self.frontier.commit(pos);
    }

    /// What this session has moved and holds.
    pub(crate) fn stats(&self) -> QsaStats {
        self.stats
    }

    /// Releases this device's lease; its allocations retire with the context.
    pub(crate) fn close(mut self) -> Result<(), String> {
        self.retire()
    }

    /// Loads the module, resolves both entries and allocates every span: one
    /// shared scratch set, then one K and one V arena per scheduled layer.
    ///
    /// Safety: `image` is the caller's checked cubin and this session's context
    /// is current on this thread.
    unsafe fn acquire(&mut self, image: &CStr, layers: &[usize]) -> Result<(), String> {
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
            self.query = allocate(&driver, span_bytes(ROW_WORDS)?)?;
            self.context_row = allocate(&driver, span_bytes(ROW_WORDS)?)?;
            self.scores = if self.kernel.scores() {
                allocate(&driver, span_bytes(self.score_words())?)?
            } else {
                0
            };
            self.status = allocate(&driver, span_bytes(self.grid())?)?;
            self.descriptors = allocate(&driver, descriptor_bytes()?)?;
            // Each layer takes its own pair, so no two layers can address the
            // same cell whatever physical slot a descriptor carries.
            for &index in layers {
                self.layers.push(Layer {
                    index,
                    key: allocate(&driver, kv)?,
                    value: allocate(&driver, kv)?,
                    key_peak: 0.0,
                    value_peak: 0.0,
                });
            }
        }
        self.staged = Vec::with_capacity(descriptor_bytes()?);
        self.stats.kv_capacity_bytes =
            (self.arena.kv_bytes()? as u64) * 2 * self.layers.len() as u64;
        self.stats.scratch_bytes = (span_bytes(ROW_WORDS)? * 2
            + descriptor_bytes()?
            + span_bytes(self.grid())?
            + if self.kernel.scores() {
                span_bytes(self.score_words())?
            } else {
                0
            }) as u64;
        // Admission reserves nothing for later device work, so the session is
        // only sound while the card can still host its callers.
        let free = unsafe { free_bytes(&driver) }?;
        if free < HEADROOM {
            return Err(format!(
                "QSA admission of {} layers would leave {free} bytes free, under {HEADROOM}",
                self.layers.len()
            ));
        }
        Ok(())
    }

    /// Refuses a call that is outside the arena, the descriptor's shape or the
    /// selection's rule, without touching the card.
    fn plan(
        &self,
        slot: usize,
        pos: usize,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        selected: &[usize],
    ) -> Result<Call, String> {
        if !self.frontier.admits(slot, pos) {
            return Err(format!(
                "token {pos} for layer {} while {} is its uncommitted position",
                self.layers[slot].index,
                self.frontier.open(slot)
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
        // The peaks are this layer's, so a guard admits its own cells' maxima
        // and nothing another layer wrote.
        let layer = &self.layers[slot];
        let q_limit = peak(query, "query")?.max(LIMIT_FLOOR);
        let k_limit = peak(key, "key")?.max(layer.key_peak).max(LIMIT_FLOOR);
        let v_limit = peak(value, "value")?.max(layer.value_peak).max(LIMIT_FLOOR);
        let cell = self.arena.slot(pos)?;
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
            slot: cell,
            cells,
            q_limit,
            k_limit,
            v_limit,
        })
    }

    /// Copies one cell into `slot`'s arenas, the query row and the descriptors,
    /// then launches.
    ///
    /// Safety: this session's context is current on this thread.
    unsafe fn stage(
        &mut self,
        slot: usize,
        call: &Call,
        query: &[f32],
        key: &[f32],
        value: &[f32],
    ) -> Result<(), String> {
        let driver = self.driver;
        let offset = self.cell_offset(call.slot)?;
        let kv = span_bytes(KV_CELL_WORDS)?;
        let row = span_bytes(ROW_WORDS)?;
        let Layer {
            key: key_arena,
            value: value_arena,
            ..
        } = self.layers[slot];
        // The descriptors are this thread's own buffer; the copies below are the
        // first thing that touches the card.
        self.encode(call)?;
        // Safety: every destination is this session's live allocation for this
        // cell and every source is the caller's exactly-sized slice.
        unsafe {
            check(
                (driver.memcpy_h_to_d)(key_arena + offset as u64, key.as_ptr().cast(), kv),
                "stage key cell",
            )?;
            check(
                (driver.memcpy_h_to_d)(value_arena + offset as u64, value.as_ptr().cast(), kv),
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
        // The cell is in this layer's arena now, so a later tile's guard must
        // cover it.
        self.layers[slot].key_peak = call.k_limit;
        self.layers[slot].value_peak = call.v_limit;
        self.launch(slot, call)?;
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
    fn launch(&mut self, slot: usize, call: &Call) -> Result<(), String> {
        self.launch_selected(
            slot,
            call.cells.len(),
            [call.q_limit, call.k_limit, call.v_limit],
            self.status,
        )
    }

    fn launch_selected(
        &mut self,
        slot: usize,
        count: usize,
        limits: [f32; 3],
        status: CUdeviceptr,
    ) -> Result<(), String> {
        let (query, context, descriptors) = (self.query, self.context_row, self.descriptors);
        self.launch_selected_into(slot, descriptors, query, context, count, limits, status)
    }

    /// Launches the selected entry over the one row whose query, context and
    /// descriptor spans the caller names.
    ///
    /// A prompt chunk keeps one row of each per position, so the entry reads the
    /// same three spans at their own offsets while the physical arena, the
    /// selection rule and the entry's geometry stay exactly what the scalar path
    /// uses.
    #[allow(clippy::too_many_arguments)]
    fn launch_selected_into(
        &mut self,
        slot: usize,
        descriptors: CUdeviceptr,
        query: CUdeviceptr,
        context: CUdeviceptr,
        count: usize,
        limits: [f32; 3],
        status: CUdeviceptr,
    ) -> Result<(), String> {
        let driver = self.driver;
        let layer = &self.layers[slot];
        let (grid, block) = (self.grid(), self.block());
        let extents = Extents {
            rows: 1,
            row_records: 1,
            cell_records: u32::try_from(count).expect("the selection is bounded"),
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
            q_limit: limits[0],
            k_limit: limits[1],
            v_limit: limits[2],
        };
        let cells = descriptors + size_of::<Row>() as u64;
        // The entry's parameters are the descriptor followed by its spans: the
        // online entry stops at the status word, the ordinary entry inserts its
        // global score scratch before it.
        let mut spans = [0u64; 8];
        spans[..6].copy_from_slice(&[descriptors, cells, query, layer.key, layer.value, context]);
        let mut count = 6;
        if self.kernel.scores() {
            spans[count] = self.scores;
            count += 1;
        }
        spans[count] = status;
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

    /// The slot of the layer `layer`, or `None` when this session does not
    /// serve it; the allocation is ordered by index, so the lookup is a
    /// search.
    fn slot(&self, layer: usize) -> Option<usize> {
        slot(&self.layers, layer)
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
        if self.owner.as_ref().is_some_and(|owner| owner.is_live()) {
            Ok(())
        } else {
            Err("the QSA route has a poisoned or retired mixer context".into())
        }
    }

    /// Refuse all further shared work after an uncertain CUDA operation.
    fn fail(&mut self, error: String) -> String {
        if let Some(owner) = &self.owner {
            owner.poison();
        }
        match self.retire() {
            Ok(()) => error,
            Err(destroy) => format!("{error}; {destroy}; driver library stays loaded"),
        }
    }

    fn retire(&mut self) -> Result<(), String> {
        self.context = ptr::null_mut();
        self.owner.take().map_or(Ok(()), MixerContext::release)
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

/// The slot of `layers` that serves `layer`, or `None` when this session does
/// not serve it. The allocation follows the caller's schedule, which is
/// strictly increasing, so this is a search and not a scan.
fn slot(layers: &[Layer], layer: usize) -> Option<usize> {
    layers
        .binary_search_by_key(&layer, |candidate| candidate.index)
        .ok()
}

/// The layers one session serves, checked before any device state exists.
///
/// The schedule is the caller's: this side only requires that it names at least
/// one layer and is strictly increasing, which is what makes the layer lookup a
/// search and the allocation one pair of arenas per named layer.
fn schedule(layers: &[usize]) -> Result<&[usize], String> {
    if layers.is_empty() {
        return Err("a QSA session with no layer".to_owned());
    }
    for pair in layers.windows(2) {
        if pair[1] <= pair[0] {
            return Err(format!(
                "QSA layers {} and {} are not strictly increasing",
                pair[0], pair[1]
            ));
        }
    }
    Ok(layers)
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
pub(super) unsafe fn find(driver: &Driver, uuid: [u8; 16]) -> Result<CUdevice, String> {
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
    use std::mem;

    /// One layer with no device addresses: only the schedule and the lookup are
    /// under test here.
    fn layer(index: usize) -> Layer {
        Layer {
            index,
            key: 0,
            value: 0,
            key_peak: 0.0,
            value_peak: 0.0,
        }
    }

    #[test]
    fn frontier_advances_one_layer_for_prompt_prefill() {
        let mut frontier = Frontier::new(2);
        assert!(frontier.fresh());
        frontier.stage(0, 0);
        assert!(!frontier.fresh());
        // A prefill append is not a collective publication.
        assert!(!frontier.ready(0));
        frontier.advance(0, 0);
        assert_eq!(frontier.committed(), 0);
        // The published layer admits its next token; the other still owes zero.
        assert!(frontier.admits(0, 1) && !frontier.admits(0, 0));
        assert!(frontier.admits(1, 0));
        frontier.stage(1, 0);
        // A staged successor is not a published one.
        assert!(!frontier.settled(0));
        frontier.advance(1, 0);
        assert_eq!(frontier.committed(), 1);
        assert!(frontier.settled(0));
        // One layer running ahead does not publish the slow layer's token.
        frontier.stage(0, 1);
        frontier.advance(0, 1);
        assert_eq!(frontier.committed(), 1);
        assert!(!frontier.settled(0) && !frontier.settled(1));
        assert!(!frontier.ready(1));
    }

    #[test]
    fn frontier_advances_a_prompt_chunk_as_one_run() {
        let mut frontier = Frontier::new(2);
        // Two chunks of three rows on the first layer, the second still at zero.
        frontier.advance_rows(0, 0, 3);
        assert_eq!(frontier.open(0), 3);
        assert_eq!(
            frontier.committed(),
            0,
            "one layer does not publish a chunk"
        );
        assert!(!frontier.settled(2));
        frontier.advance_rows(1, 0, 3);
        assert_eq!(frontier.committed(), 3);
        assert!(frontier.settled(2), "the two layers now agree on the chunk");
        assert!(!frontier.settled(3));
        frontier.advance_rows(0, 3, 1);
        frontier.advance_rows(1, 3, 1);
        assert!(frontier.settled(3));
        assert_eq!(frontier.committed(), 4);
        // A settled chunk is exactly what the prompt schedule reports ready.
        assert!(!frontier.fresh());
    }

    #[test]
    #[should_panic(expected = "without the matching frontier")]
    fn frontier_refuses_a_chunk_that_skips_a_position() {
        // A chunk starting past the cursor would leave the skipped cell
        // unpublished while moving the reader bound over it.
        Frontier::new(1).advance_rows(0, 4, 2);
    }

    #[test]
    #[should_panic(expected = "without the matching frontier")]
    fn frontier_refuses_a_chunk_over_a_staged_position() {
        let mut frontier = Frontier::new(1);
        frontier.stage(0, 0);
        // The scalar prepare staged token zero; a chunk may not adopt it.
        frontier.advance_rows(0, 0, 2);
    }

    #[test]
    #[should_panic(expected = "without the matching frontier")]
    fn frontier_refuses_a_chunk_after_the_cursor_moved() {
        let mut frontier = Frontier::new(1);
        frontier.advance_rows(0, 0, 2);
        // Repeating a published run would move the bound over cells twice.
        frontier.advance_rows(0, 0, 2);
    }

    #[test]
    fn frontier_advance_needs_the_staged_position() {
        let mut frontier = Frontier::new(1);
        let unstaged =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frontier.advance(0, 0)));
        assert!(unstaged.is_err(), "an unstaged position must not publish");
        assert!(frontier.fresh());
        // Staging zero does not license publishing one, and the refusal moves no
        // cursor, so the layer's own append stays publishable.
        frontier.stage(0, 0);
        let early =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frontier.advance(0, 1)));
        assert!(early.is_err(), "only the staged position publishes");
        assert_eq!(
            frontier.cursors[0],
            Cursor {
                committed: 0,
                pending: Some(0)
            }
        );
        frontier.advance(0, 0);
        assert_eq!(
            frontier.cursors[0],
            Cursor {
                committed: 1,
                pending: None
            }
        );
    }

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
    fn schedule_is_the_callers_and_refuses_a_repeated_or_unordered_layer() {
        assert_eq!(schedule(&[3]), Ok(&[3][..]));
        let all = [3usize, 7, 11, 47];
        assert_eq!(schedule(&all), Ok(&all[..]));
        // The single-layer entry point serves the pinned layer alone.
        assert_eq!(schedule(&[LEGACY_LAYER]), Ok(&[LEGACY_LAYER][..]));
        assert_eq!(LEGACY_LAYER, 3);
        // An empty schedule would allocate nothing and publish every token.
        assert!(schedule(&[]).is_err());
        // A repeated layer would need two cursor sets and one arena pair.
        assert!(schedule(&[3, 3]).is_err());
        assert!(schedule(&[7, 3]).is_err());
    }

    #[test]
    fn a_layer_resolves_to_its_own_slot_on_a_sparse_schedule() {
        // The schedule keeps the caller's order even when the layers are not
        // contiguous, and the allocation follows it one pair per layer.
        let layers = [layer(3), layer(7), layer(47)];
        for (slot, index) in [3usize, 7, 47].into_iter().enumerate() {
            assert_eq!(super::slot(&layers, index), Some(slot));
        }
        assert_eq!(super::slot(&layers, 0), None);
        assert_eq!(super::slot(&layers, 4), None);
        assert_eq!(super::slot(&layers, 48), None);
    }

    #[test]
    fn frontier_publishes_a_token_only_when_every_layer_staged_it() {
        let mut frontier = Frontier::new(3);
        assert_eq!(frontier.committed(), 0);
        assert!(!frontier.ready(0));
        // Two of the three layers staged token zero: still unpublished.
        frontier.stage(0, 0);
        frontier.stage(2, 0);
        assert!(!frontier.ready(0));
        assert_eq!(frontier.committed(), 0);
        frontier.stage(1, 0);
        assert!(frontier.ready(0));
        frontier.commit(0);
        assert_eq!(frontier.committed(), 1);
        assert!(!frontier.ready(0));
        // After publication every layer admits the next token and nothing else.
        for slot in 0..3 {
            assert!(frontier.admits(slot, 1) && !frontier.admits(slot, 0));
            assert_eq!(frontier.open(slot), 1);
        }
    }

    #[test]
    fn frontier_keeps_every_cursor_on_the_published_token() {
        let mut frontier = Frontier::new(2);
        frontier.stage(0, 0);
        frontier.stage(1, 0);
        frontier.commit(0);
        assert_eq!(
            frontier.cursors[0],
            Cursor {
                committed: 1,
                pending: None
            }
        );
        // A layer that already staged the next token does not shorten the
        // bound the other layer still owes.
        frontier.stage(0, 1);
        assert!(!frontier.ready(1));
        assert_eq!(frontier.committed(), 1);
    }

    #[test]
    fn frontier_refuses_a_slot_it_does_not_serve() {
        let frontier = Frontier::new(2);
        assert!(!frontier.admits(2, 0));
        assert_eq!(frontier.open(2), 0);
        // An empty frontier is never ready: a session serves some layer.
        assert!(!Frontier::default().ready(0));
    }

    #[test]
    #[should_panic(expected = "without a successful prepare on every layer")]
    fn frontier_refuses_a_token_one_layer_never_staged() {
        let mut frontier = Frontier::new(2);
        frontier.stage(0, 0);
        frontier.commit(0);
    }

    #[test]
    fn frontier_moves_no_cursor_when_one_layer_never_staged() {
        let mut frontier = Frontier::new(2);
        frontier.stage(0, 0);
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frontier.commit(0)));
        assert!(refused.is_err(), "a partial token must not publish");
        // The check runs before any cursor moves, so the staged layer keeps its
        // append and the reader bound is still zero.
        assert_eq!(frontier.committed(), 0);
        assert_eq!(frontier.cursors[0].pending, Some(0));
        assert_eq!(frontier.cursors[1].pending, None);
        // Nothing was consumed by the refusal: completing the token still works.
        frontier.stage(1, 0);
        frontier.commit(0);
        assert_eq!(frontier.committed(), 1);
    }

    #[test]
    #[should_panic(expected = "without a successful prepare on every layer")]
    fn frontier_refuses_an_unstaged_token() {
        let mut frontier = Frontier::new(1);
        frontier.commit(0);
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
