//! Full resident QSA. Immutable weights and append-only index rows belong to
//! the same context as K/V. One synchronous workspace is shared across layers.
//!
//! **Prompt chunks.** `prefill_chunk` runs the same pipeline over a run of
//! consecutive prompt positions of one layer: one reserved workspace holds the
//! chunk's input, encoded, projected and gated operands, so the three input
//! projections and the output projection are one launch each over every row
//! instead of one launch per row. The stateful entries keep the ascending
//! position order the scalar path has: each position's preprocess appends its
//! own cell and, when it completes a block, its pooled index row from the raw
//! rows the earlier positions of the same chunk already wrote; its select then
//! describes that position's visible prefix, so no launch of the chunk can read
//! a key, pool or score the scalar path would not have produced yet. The
//! workspace is reserved once by `reserve_prefill` and reused by every chunk,
//! and its status words are cleared only at a chunk boundary and read only
//! after the chunk settles, so a partial or refused chunk never publishes.
use super::*;
use crate::{manifest::DType, pack::QfnPack};

const WIDTH: usize = 2560;
const INDEX_WIDTH: usize = 128;
const INDEX_QUERY: usize = 4 * INDEX_WIDTH;
const NORMS: usize = 2 * HEAD_WIDTH + 2 * INDEX_WIDTH;
/// Words of one position's check row: the 31 preprocess CTAs, the selector,
/// then the Q8_K encoder's shared status word.
const CHECK: usize = 33; // preprocess/select [0..32), Q8_K status at 32
/// The check word each preprocess CTA publishes, one per role.
const CHECK_CTAS: usize = 31;
/// The word the selector publishes after it has written a complete cell list.
const CHECK_SELECT: usize = CHECK_CTAS;
/// The word the Q8_K encoder ORs its failures into.
const CHECK_ENCODE: usize = CHECK_SELECT + 1;
const _: () = assert!(CHECK_ENCODE + 1 == CHECK);
// Pad the two status spans to keep both rows aligned to 256 bytes.
const STATUS_PAD: usize = 64;
const PACKET: usize = WIDTH + STATUS_PAD;
const _: () = assert!(CHECK + Q_HEADS <= STATUS_PAD && WIDTH % STATUS_PAD == 0);
const TENSORS: [(&str, &[u64], DType); 10] = [
    ("attn_q", &[2560, 12288], DType::Q6K),
    ("attn_k", &[2560, 512], DType::Q6K),
    ("attn_v", &[2560, 512], DType::Q6K),
    ("indexer.q_proj", &[2560, 512], DType::BF16),
    ("indexer.k_proj", &[2560, 128], DType::BF16),
    ("attn_output", &[6144, 2560], DType::Q6K),
    ("attn_q_norm", &[256], DType::F32),
    ("attn_k_norm", &[256], DType::F32),
    ("indexer.q_norm", &[128], DType::F32),
    ("indexer.k_norm", &[128], DType::F32),
];

#[repr(usize)]
#[derive(Clone, Copy)]
enum Entry {
    EncodeK,
    ProjectK,
    EncodeBf,
    ProjectBf,
    Preprocess,
    Score,
    Select,
    Gate,
}
const SYMBOLS: [&CStr; 8] = [
    c"daflash_gdn_encode_q8k_v1",
    c"daflash_gdn_proj_q6k_v1",
    c"daflash_qsa_encode_bf16_v1",
    c"daflash_qsa_proj_bf16_v1",
    c"daflash_qsa_preprocess_v1",
    c"daflash_qsa_score_v1",
    c"daflash_qsa_select_v1",
    c"daflash_qsa_gate_v1",
];

#[derive(Clone, Copy)]
struct Bank {
    weights: [CUdeviceptr; 6],
    norms: CUdeviceptr,
    raw: CUdeviceptr,
    pooled: CUdeviceptr,
}

#[derive(Clone, Copy)]
struct Scratch {
    input: CUdeviceptr,
    encoded: CUdeviceptr,
    q_gate: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    iq: CUdeviceptr,
    ik: CUdeviceptr,
    index_scores: CUdeviceptr,
    heap: CUdeviceptr,
    checked: CUdeviceptr,
    attention_status: CUdeviceptr,
    gated: CUdeviceptr,
    output: CUdeviceptr,
}

pub(super) struct Full {
    functions: [CUfunction; SYMBOLS.len()],
    q6k_rows_per_block: usize,
    banks: Vec<Bank>,
    scratch: Scratch,
    theta_scale: f32,
    epsilon: f32,
    /// The prompt-chunk workspace, absent until `reserve_prefill`.
    chunk: Option<Prefill>,
}

/// The batched encoder and projection entries of the shared projection cut
/// (`gdn_prefill.cuh`, which the layer image already carries), in the argument
/// order that cut publishes. A chunk names only the four it runs.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkEntry {
    /// Q8_K encode of a run of rows, the packed Q6_K projections' operand.
    EncodeQ8k,
    /// Packed Q6_K projection of a whole chunk.
    ProjectQ6k,
    /// BF16 encode of a run of rows, the index projections' operand.
    EncodeBf16,
    /// Packed BF16 projection of a whole chunk.
    ProjectBf16,
}

/// Every batched entry a reserved chunk workspace resolves.
const CHUNK_ENTRIES: [ChunkEntry; 4] = [
    ChunkEntry::EncodeQ8k,
    ChunkEntry::ProjectQ6k,
    ChunkEntry::EncodeBf16,
    ChunkEntry::ProjectBf16,
];

impl ChunkEntry {
    /// The symbol this entry is resolved under.
    fn symbol(self) -> &'static CStr {
        match self {
            Self::EncodeQ8k => c"daflash_prefill_encode_q8k_v1",
            Self::ProjectQ6k => c"daflash_prefill_proj_q6k_v1",
            Self::EncodeBf16 => c"daflash_prefill_encode_bf16_v1",
            Self::ProjectBf16 => c"daflash_prefill_proj_bf16_v1",
        }
    }

    /// Output rows one projection CTA covers, or `None` for an encoder, which
    /// covers one 256-value group of one row per CTA.
    fn rows_per_cta(self) -> Option<usize> {
        match self {
            Self::ProjectQ6k => Some(32),
            Self::ProjectBf16 => Some(8),
            Self::EncodeQ8k | Self::EncodeBf16 => None,
        }
    }
}

/// The grid and block of one chunk encoder launch over `batch` rows of `width`.
///
/// Q8_K assigns a complete 256-value group to one warp; BF16 assigns one
/// value to each of 256 threads and bounds-checks the last CTA.
fn encode_geometry(
    entry: ChunkEntry,
    width: usize,
    batch: usize,
) -> Result<((usize, usize), usize), String> {
    if width == 0 || batch == 0 {
        return Err("empty prompt encode geometry".into());
    }
    match entry {
        ChunkEntry::EncodeQ8k if width.is_multiple_of(ENCODE_GROUP) => {
            Ok(((width / ENCODE_GROUP, batch), 32))
        }
        ChunkEntry::EncodeQ8k => Err(format!(
            "a {width}-value chunk row is not a whole number of {ENCODE_GROUP}-value blocks"
        )),
        ChunkEntry::EncodeBf16 => Ok(((width.div_ceil(ENCODE_GROUP), batch), ENCODE_GROUP)),
        _ => Err("projection is not a chunk encoder".into()),
    }
}

/// The grid and block of one chunk projection over `batch` rows of `rows`
/// output rows each.
fn project_geometry(
    entry: ChunkEntry,
    rows: usize,
    batch: usize,
) -> Result<((usize, usize), usize), String> {
    let per_cta = entry
        .rows_per_cta()
        .ok_or_else(|| format!("{} is not a projection", entry.symbol().to_string_lossy()))?;
    if batch == 0 {
        return Err("a prompt chunk with no row".to_owned());
    }
    if rows == 0 {
        return Err("a projection of no output row".to_owned());
    }
    Ok(((rows.div_ceil(per_cta), batch.div_ceil(8)), 256))
}

/// Rows the prompt-chunk workspace may hold: the eval's largest chunk.
const PREFILL_MAX_ROWS: usize = 512;
/// Values one encoder CTA covers, and the width of one packed block.
const ENCODE_GROUP: usize = 256;
/// Bytes of one encoded chunk row. It holds the widest encoding a chunk needs
/// (a `ROW_WORDS` Q8_K row is `ROW_WORDS / 256 * 292` bytes) and is a whole
/// number of 256-byte blocks, so every span stays aligned for the projection
/// cut's word-wide reads.
const ENCODED_STRIDE: usize = 7168;
const _: () = assert!(ENCODED_STRIDE.is_multiple_of(ENCODE_GROUP));
const _: () = assert!(ENCODED_STRIDE >= ROW_WORDS / 256 * 292);
const _: () = assert!(ENCODED_STRIDE >= WIDTH / 256 * 292 && ENCODED_STRIDE >= WIDTH * 2);

/// The private page-tiled prompt attention's per-page CTA count and threads,
/// mirroring `qsa_prefill_tiled.cuh`'s `kCtasPerPage` and `kThreads`.
const TILED_CTAS_PER_PAGE: usize = 16;
const TILED_THREADS: usize = 384;
/// The last visible end whose selection the selector keeps whole
/// (`kSupportedVisible` in the cut: every complete pool plus the incomplete tail
/// is the causal prefix up to `kPool * (kMaxPools + 1)`). A chunk whose positions
/// would cross it keeps the per-position path, so no position ever attends a
/// selection this cut cannot reproduce.
const TILED_VISIBLE: usize = POOL * MAX_POOLS + POOL - 1;
/// The cut's one symbol. An image built from `qsa_full.cu` does not carry it, and
/// the tiled path then stays unavailable instead of failing a chunk mid-flight.
const TILED_SYMBOL: &CStr = c"daflash_qsa_prefill_tiled_v1";
/// The driver's "no such symbol", which is how an image without the private cut
/// answers `module_get_function`.
const CUDA_ERROR_NOT_FOUND: c_int = 500;

/// Whether the tiled entry may serve a chunk of `rows` positions starting at
/// `first`: only while the chunk's last position stays inside the causal prefix
/// the selector keeps whole. Overflow-safe, because every branch compares before
/// it adds, and it is the one prelaunch decision `execute_chunk` and its
/// boundary test read.
fn tiled_covers(first: usize, rows: usize) -> bool {
    rows >= 1 && first <= TILED_VISIBLE && rows <= TILED_VISIBLE - first
}

/// The two attention status words one position owns on the tiled path, as offsets
/// inside its `grid`-wide slot.
///
/// The entry writes one word per (KV head, row group) and only from the group that
/// owns the position: `group = (pos - page_lo) / 2` with `page_lo =
/// max(page_start, first)`, which is the decomposition `page_rows` and
/// `group_rows` describe in the cut. The other fourteen words of the slot stay at
/// the owner's zero, so a reader that demanded success from all sixteen would
/// refuse every chunk.
fn tiled_slot_offsets(first: usize, pos: usize) -> [usize; 2] {
    let page_lo = ((pos / PAGE) * PAGE).max(first);
    let group = (pos - page_lo) / 2;
    debug_assert!(group < TILED_CTAS_PER_PAGE / 2);
    [group, TILED_CTAS_PER_PAGE / 2 + group]
}

/// The first word of a tiled position's slot that is not what the entry must
/// publish, with its code: the owner's success in each of its two words and the
/// owner's zero everywhere else in the slot. A missing word and a stray write are
/// both failures, so a launch that did not run cannot pass for one that did.
fn tiled_slot_failure(slot: &[u32], offsets: [usize; 2]) -> Option<(usize, u32)> {
    slot.iter()
        .take(TILED_CTAS_PER_PAGE)
        .enumerate()
        .find_map(|(at, &code)| {
            let expected = if offsets.contains(&at) { STATUS_OK } else { 0 };
            (code != expected).then_some((at, code))
        })
}

/// What a session's prompt chunks will run, and why: the page-tiled cut, or the
/// per-position path this build shipped before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TiledArm {
    /// The tiled entry runs this session's chunks.
    Armed,
    /// The image carries no tiled entry, so the per-position path serves them.
    NoEntry,
    /// The selected variant publishes fewer status words per position than the
    /// tiled entry writes, so the per-position path serves them.
    NarrowStatus,
}

impl TiledArm {
    /// The fallback this verdict records, or `None` when the tiled path is in
    /// use. The dispatch line reports it, so a run says which path it took.
    pub(crate) fn fallback(self) -> Option<&'static str> {
        match self {
            Self::Armed => None,
            Self::NoEntry => Some("no-entry"),
            Self::NarrowStatus => Some("narrow-status"),
        }
    }
}

/// One reserved prompt-chunk workspace: the chunk's operands and its status
/// span, disjoint from every per-token span this session already owns.
#[derive(Clone, Copy)]
struct Prefill {
    /// Rows reserved; a chunk may be shorter and is never longer.
    batch: usize,
    bytes: usize,
    /// The four batched entries, resolved when the workspace was reserved.
    functions: [CUfunction; 4],
    /// The private page-tiled prompt attention's entry, absent when the image
    /// does not carry it.
    tiled: Option<CUfunction>,
    /// Whether the owner armed that path on this workspace.
    tiled_armed: bool,
    /// `batch` input rows of `WIDTH` f32.
    input: CUdeviceptr,
    /// `batch` encoded rows of `ENCODED_STRIDE` bytes.
    encoded: CUdeviceptr,
    /// `batch` fused query/gate rows of `2 * ROW_WORDS` f32.
    q_gate: CUdeviceptr,
    /// `batch` K cells and `batch` V cells of `KV_CELL_WORDS` f32.
    k: CUdeviceptr,
    v: CUdeviceptr,
    /// `batch` index queries of `INDEX_QUERY` f32 and index keys of
    /// `INDEX_WIDTH` f32.
    iq: CUdeviceptr,
    ik: CUdeviceptr,
    /// `batch` normed and rotated query rows of `ROW_WORDS` f32, the selected
    /// entry's operand, and the pre-gate context rows it writes.
    query: CUdeviceptr,
    context: CUdeviceptr,
    /// `batch` gated rows of `ROW_WORDS` f32.
    gated: CUdeviceptr,
    /// `batch` projected output rows of `WIDTH` f32.
    output: CUdeviceptr,
    /// `batch * CHECK` preprocess/select words, then `batch * grid` attention
    /// words, then the batched encoders' shared status word.
    status: CUdeviceptr,
    /// Words `status` holds, the span one reset and one readback cover.
    status_words: usize,
}

impl Prefill {
    /// The batched encoders' shared status word: the last word of the status
    /// span, so a short chunk reads back the same word a full one does.
    fn encode_status(&self) -> CUdeviceptr {
        self.status + ((self.status_words - 1) * size_of::<u32>()) as u64
    }
}

impl QsaDevice {
    /// Widen a fresh selected-context session before it is exposed to eval.
    /// The physical K/V mapping and frontier are not replaced.
    pub(crate) fn bind_full(&mut self, pack: &QfnPack) -> Result<(), String> {
        self.usable()?;
        assert!(self.full.is_none());
        assert_eq!(self.committed(), 0);
        let config = &pack.schema().config;
        let q = &config.qsa;
        if (
            config.embedding_width,
            q.indexer_head_count,
            q.indexer_key_width,
            q.rope_dimensions,
        ) != (WIDTH as u64, 4, INDEX_WIDTH as u64, 64)
            || q.rope_sections[3] != 0
            || q.rope_sections.iter().sum::<u64>() * 2 != q.rope_dimensions
        {
            return Err("unsupported full CUDA QSA geometry".into());
        }
        let driver = self.driver;
        // SAFETY: the module and all new spans belong to this context. Its
        // single retirement frees both base and full allocations on any failure.
        let acquired = unsafe {
            scoped(&driver, self.context, || {
                Full::acquire(
                    self,
                    pack,
                    (q.rope_base as f32).powf(-2.0 / 64.0),
                    config.rms_epsilon as f32,
                )
            })
        };
        match acquired {
            Ok(full) => {
                self.full = Some(full);
                Ok(())
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    pub(crate) fn prepare_full(
        &mut self,
        layer: usize,
        pos: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        self.usable()?;
        if self.full.is_none() || x.len() != WIDTH || x.iter().any(|v| !v.is_finite()) {
            return Err("full QSA requires a bound layer and one finite input row".into());
        }
        let slot = self
            .slot(layer)
            .ok_or_else(|| format!("QSA layer {layer} is not on this session"))?;
        if !self.frontier.admits(slot, pos) {
            return Err(format!(
                "unexpected full QSA position {pos} on layer {layer}"
            ));
        }
        let offset = self.cell_offset(self.arena.slot(pos)?)? as u64;
        let driver = self.driver;
        // SAFETY: host validated the frontier, all physical spans and input.
        // The private synchronous stream completes before another layer can
        // acquire this workspace or the caller can publish the append.
        let settled = unsafe {
            scoped(&driver, self.context, || {
                self.execute_full(slot, pos, offset, x)
            })
        };
        match settled {
            Ok(output) => {
                self.frontier.stage(slot, pos);
                self.stats.full_prepares += 1;
                Ok(output)
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    /// SAFETY: current context, checked slot/frontier/input and byte offset.
    unsafe fn execute_full(
        &mut self,
        slot: usize,
        pos: usize,
        offset: u64,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let full = self.full.as_ref().expect("bound full session");
        let s = full.scratch;
        let b = full.banks[slot];
        let theta = full.theta_scale.to_bits() as u64;
        let epsilon = full.epsilon.to_bits() as u64;
        let driver = self.driver;
        let (key, value) = (
            self.layers[slot].key + offset,
            self.layers[slot].value + offset,
        );
        // SAFETY: bounded, disjoint plane spans. The packed activations and
        // intermediate rows are consumed in stream order before reuse.
        unsafe {
            let mut row = vec![0.0f32; PACKET];
            row[..WIDTH].copy_from_slice(x);
            upload(&driver, s.input, &row)?;
            self.stats.h2d_bytes += (PACKET * 4) as u64;
            let bad_encode = s.checked + 32 * size_of::<u32>() as u64;
            self.full_launch(
                Entry::EncodeK,
                WIDTH / 256,
                32,
                [s.input, s.encoded, bad_encode],
            )?;
            for (idx, output, rows) in [
                (0, s.q_gate, 2 * ROW_WORDS),
                (1, s.k, KV_CELL_WORDS),
                (2, s.v, KV_CELL_WORDS),
            ] {
                self.full_proj(
                    Entry::ProjectK,
                    b.weights[idx],
                    s.encoded,
                    output,
                    WIDTH,
                    rows,
                )?;
            }
            self.full_launch(
                Entry::EncodeBf,
                WIDTH.div_ceil(256),
                256,
                [s.input, s.encoded, WIDTH as u64],
            )?;
            for (idx, output, rows) in [(3, s.iq, INDEX_QUERY), (4, s.ik, INDEX_WIDTH)] {
                self.full_proj(
                    Entry::ProjectBf,
                    b.weights[idx],
                    s.encoded,
                    output,
                    WIDTH,
                    rows,
                )?;
            }
            self.full_launch(
                Entry::Preprocess,
                31,
                256,
                [
                    s.q_gate, s.k, s.v, s.iq, s.ik, b.norms, self.query, key, value, b.raw,
                    b.pooled, s.checked, pos as u64, theta, epsilon,
                ],
            )?;
            let blocks = (pos + 1) / POOL;
            if blocks > MAX_POOLS {
                self.full_launch(
                    Entry::Score,
                    blocks.div_ceil(128),
                    128,
                    [s.iq, b.pooled, s.index_scores, blocks as u64],
                )?;
            }
            self.full_launch(
                Entry::Select,
                1,
                32,
                [
                    s.index_scores,
                    self.descriptors,
                    s.heap,
                    s.checked,
                    pos as u64,
                    self.arena.pages as u64,
                ],
            )?;
            self.launch_selected(
                slot,
                selected_count(pos),
                [LIMIT_CEILING; 3],
                s.attention_status,
            )?;
            self.full_launch(
                Entry::Gate,
                Q_HEADS,
                HEAD_WIDTH,
                [s.q_gate, self.context_row, s.gated],
            )?;
            self.full_launch(
                Entry::EncodeK,
                ROW_WORDS / 256,
                32,
                [s.gated, s.encoded, bad_encode],
            )?;
            self.full_proj(
                Entry::ProjectK,
                b.weights[5],
                s.encoded,
                s.output,
                ROW_WORDS,
                WIDTH,
            )?;

            check((driver.ctx_synchronize)(), "synchronize full QSA layer")?;
            download(&driver, s.checked, &mut row)?;
            self.stats.d2h_bytes += (PACKET * 4) as u64;
            let (checked, attn) = row[..CHECK + self.grid()].split_at(CHECK);
            if checked[..32].iter().any(|code| code.to_bits() != 1)
                || checked[32].to_bits() != 0
                || attn.iter().any(|code| code.to_bits() != STATUS_OK)
            {
                let checked = checked
                    .iter()
                    .map(|code| code.to_bits())
                    .collect::<Vec<_>>();
                let attn = attn.iter().map(|code| code.to_bits()).collect::<Vec<_>>();
                return Err(format!(
                    "QSA layer {} pos {pos}: preprocess/select {checked:?}, attention {attn:?}",
                    self.layers[slot].index
                ));
            }
            row.copy_within(STATUS_PAD.., 0);
            row.truncate(WIDTH);
            if row.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "nonfinite full QSA output at layer {} pos {pos}",
                    self.layers[slot].index
                ));
            }
            Ok(row)
        }
    }

    /// SAFETY: matching projection entry, current context, and live spans.
    unsafe fn full_proj(
        &mut self,
        entry: Entry,
        weight: u64,
        input: u64,
        output: u64,
        width: usize,
        rows: usize,
    ) -> Result<(), String> {
        let rows_per_block = if matches!(entry, Entry::ProjectK) {
            self.full
                .as_ref()
                .expect("bound full session")
                .q6k_rows_per_block
        } else {
            8
        };
        unsafe {
            self.full_launch(
                entry,
                rows.div_ceil(rows_per_block),
                256,
                [weight, input, output, width as u64, rows as u64],
            )
        }
    }

    /// SAFETY: caller provides the entry's declared types, live spans and the
    /// geometry that entry accepts.
    unsafe fn full_launch<const N: usize>(
        &mut self,
        entry: Entry,
        grid: usize,
        block: usize,
        args: [u64; N],
    ) -> Result<(), String> {
        let function = self.full.as_ref().expect("bound full session").functions[entry as usize];
        unsafe { self.launch_2d(function, SYMBOLS[entry as usize], (grid, 1), block, args) }
    }

    /// SAFETY: `function` belongs to this session's module, every argument
    /// value is the entry's declared type for a live span of this context, and
    /// the geometry is one that entry accepts.
    unsafe fn launch_2d<const N: usize>(
        &mut self,
        function: CUfunction,
        name: &CStr,
        grid: (usize, usize),
        block: usize,
        mut args: [u64; N],
    ) -> Result<(), String> {
        // Driver consumes arguments synchronously; on Linux x86-64 scalars
        // read the low 32 bits of their slot, device pointers all 64 bits.
        let mut params = args.each_mut().map(|a| ptr::from_mut(a).cast());
        let (x, y) = grid;
        let (x, y, block) = (
            c_uint::try_from(x).map_err(|_| format!("chunk grid {x} overflows"))?,
            c_uint::try_from(y).map_err(|_| format!("chunk batch grid {y} overflows"))?,
            c_uint::try_from(block).map_err(|_| format!("block {block} overflows"))?,
        );
        check(
            unsafe {
                (self.driver.launch_kernel)(
                    function,
                    x,
                    y,
                    1,
                    block,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            name.to_str().expect("static symbol"),
        )?;
        self.stats.launches += 1;
        Ok(())
    }

    /// Reserves the prompt-chunk workspace on a fresh full session.
    ///
    /// The eval opts in once, before `begin_prefill` and before the first
    /// position is staged, and every `prefill_chunk` then reuses the same spans,
    /// so the per-token path pays for no chunk allocation it never runs.
    /// `capacity` is the largest chunk the caller will submit, in rows; any
    /// chunk from one row up to it is admitted, so a prompt whose last chunk is
    /// short needs one reservation. A second reservation is refused before it
    /// allocates, so this mode has exactly one workspace per session.
    ///
    /// The batched entries are resolved here, before any append: an image built
    /// without the projection cut's chunk entries refuses the mode instead of
    /// failing a chunk after its first positions are already on the card. That
    /// refusal leaves nothing uncertain, but this session cannot serve the mode
    /// it was opened for, so it retires with the caller's error.
    pub(crate) fn reserve_prefill(&mut self, capacity: usize) -> Result<(), String> {
        self.usable()?;
        if self.full.is_none() {
            return Err("QSA prompt prefill requires the full resident path".into());
        }
        // A second reservation would allocate a second workspace and drop the
        // first, and the armed mode already owns one, so both are refused before
        // anything is allocated.
        if self.prefill {
            return Err("QSA prompt prefill is armed; its chunk workspace is reserved".into());
        }
        if let Some(chunk) = self.full.as_ref().and_then(|full| full.chunk.as_ref()) {
            return Err(format!(
                "this session already reserved a {}-row prompt chunk workspace",
                chunk.batch
            ));
        }
        if !self.frontier.fresh() {
            return Err(format!(
                "QSA prompt prefill requires a fresh session, committed {}",
                self.frontier.committed(),
            ));
        }
        if !(1..=PREFILL_MAX_ROWS).contains(&capacity) {
            return Err(format!(
                "a prompt chunk of {capacity} rows is outside 1..={PREFILL_MAX_ROWS}"
            ));
        }
        let driver = self.driver;
        // SAFETY: the new spans and the resolved entries belong to this
        // session's current context; its retirement frees them on failure.
        let reserved = unsafe { scoped(&driver, self.context, || self.reserve_chunk(capacity)) };
        match reserved {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fail(error)),
        }
    }

    /// Free only transient prompt operands, not the physical K/V cells,
    /// indexer history, page tables, or scalar scratch. The caller has promoted
    /// all layers, whose successful readbacks already fenced their writes.
    pub(crate) fn release_prefill(&mut self) -> Result<(), String> {
        self.usable()?;
        if self.prefill || self.committed() == 0 {
            return Err("cannot free QSA chunk scratch before promotion".into());
        }
        let chunk = self
            .full
            .as_mut()
            .and_then(|full| full.chunk.take())
            .ok_or("no QSA chunk scratch to free")?;
        let d = self.driver;
        // SAFETY: these independent allocations belong to this live context
        // and cannot be read after their settled chunk and promotion.
        let freed = unsafe {
            scoped(&d, self.context, || {
                for base in [
                    chunk.input,
                    chunk.encoded,
                    chunk.q_gate,
                    chunk.k,
                    chunk.v,
                    chunk.iq,
                    chunk.ik,
                    chunk.query,
                    chunk.context,
                    chunk.gated,
                    chunk.output,
                    chunk.status,
                ] {
                    check((d.mem_free)(base), "free QSA chunk scratch")?;
                }
                Ok(())
            })
        };
        freed.map_err(|err| self.fail(err))?;
        self.stats.scratch_bytes -= chunk.bytes as u64;
        Ok(())
    }

    /// Runs one layer over a chunk of consecutive prompt positions.
    ///
    /// `first` is the position this layer stages next, `rows` are the chunk's
    /// input rows in ascending position order, each the whole `WIDTH`-wide
    /// residual this layer mixes, and `eps` is the epsilon the layer's weights
    /// were bound with. The result is one mixer output row per input row, in the
    /// same order, and every cursor advances by exactly this chunk.
    ///
    /// The chunk's projections run over all rows at once; the stateful entries
    /// still run one position at a time in ascending order, so the K/V cells,
    /// raw index rows and completed pools a position reads are the ones the
    /// scalar path would have written by then and never a later one. A refused
    /// chunk changes nothing: its checks run before the first upload, and a
    /// device failure retires the context instead of publishing a prefix.
    pub(crate) fn prefill_chunk(
        &mut self,
        layer: usize,
        first: usize,
        rows: &[&[f32]],
        eps: f32,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.usable()?;
        if !self.prefill {
            return Err("QSA prompt prefill is not armed".into());
        }
        let slot = self
            .slot(layer)
            .ok_or_else(|| format!("QSA layer {layer} is not on this session"))?;
        let full = self
            .full
            .as_ref()
            .ok_or("QSA prompt prefill needs a full session")?;
        let batch = match full.chunk.as_ref() {
            Some(chunk) => chunk.batch,
            None => return Err("no prompt chunk workspace was reserved".into()),
        };
        if rows.is_empty() || rows.len() > batch {
            return Err(format!(
                "a prompt chunk of {} rows is outside the {batch} reserved",
                rows.len()
            ));
        }
        if !self.frontier.admits(slot, first) {
            return Err(format!(
                "chunk at {first} while {} is layer {layer}'s uncommitted position",
                self.frontier.open(slot)
            ));
        }
        if eps.to_bits() != full.epsilon.to_bits() {
            return Err(format!(
                "prompt chunk epsilon {eps} is not this session's {}",
                full.epsilon
            ));
        }
        let end = first.checked_add(rows.len()).ok_or_else(|| {
            format!(
                "a chunk of {} rows at {first} overflows a position",
                rows.len()
            )
        })?;
        if end > self.arena.capacity {
            return Err(format!(
                "chunk of {} rows at {first} passes the {} token arena",
                rows.len(),
                self.arena.capacity
            ));
        }
        for (index, row) in rows.iter().enumerate() {
            if row.len() != WIDTH {
                return Err(format!(
                    "chunk row {index} of {} values for a {WIDTH}-value input",
                    row.len()
                ));
            }
            if row.iter().any(|value| !value.is_finite()) {
                return Err(format!("chunk row {index} has a nonfinite input value"));
            }
        }
        let driver = self.driver;
        // SAFETY: every operand above is checked, and the chunk's own spans,
        // its status words and the cells of these positions are this session's
        // live allocations. The single settle below completes before any cursor
        // moves, so no other layer can reach the workspace first.
        let settled = unsafe {
            scoped(&driver, self.context, || {
                self.execute_chunk(slot, first, rows)
            })
        };
        match settled {
            Ok(output) => {
                self.frontier.advance_rows(slot, first, rows.len());
                self.stats.full_prepares += rows.len() as u64;
                Ok(output)
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    /// Resolves the batched entries and allocates the chunk workspace.
    ///
    /// SAFETY: this session's context is current on this thread and its module
    /// is loaded.
    unsafe fn reserve_chunk(&mut self, capacity: usize) -> Result<(), String> {
        let d = self.driver;
        let module = self.module;
        let grid = self.grid();
        let mut functions = [ptr::null_mut(); CHUNK_ENTRIES.len()];
        for (function, entry) in functions.iter_mut().zip(CHUNK_ENTRIES) {
            let name = entry.symbol();
            // SAFETY: one output slot, and the module and static name are live
            // in the current context.
            let status = unsafe { (d.module_get_function)(function, module, name.as_ptr()) };
            check(status, name.to_str().expect("static symbol"))?;
            if function.is_null() {
                return Err(format!(
                    "this full QSA image has no {} entry, so no prompt chunk can run",
                    name.to_string_lossy()
                ));
            }
        }
        // The private tiled cut is optional: an image built from `qsa_full.cu`
        // alone answers "not found" here and every chunk keeps the per-position
        // path. Any other refusal is a real one and fails the reservation.
        let mut tiled = ptr::null_mut();
        // SAFETY: one output slot, and the module and static name are live in the
        // current context.
        let status = unsafe { (d.module_get_function)(&mut tiled, module, TILED_SYMBOL.as_ptr()) };
        let name = TILED_SYMBOL.to_str().expect("static symbol");
        let tiled = if status == CUDA_ERROR_NOT_FOUND {
            None
        } else {
            // Only "no such symbol" degrades to the per-position path. Any other
            // refusal is a real one, and a null function after a successful lookup
            // is a broken module: both fail the reservation rather than arming a
            // path that would fail every chunk.
            check(status, name)?;
            if tiled.is_null() {
                return Err(format!("the image resolved {name} to a null function"));
            }
            Some(tiled)
        };
        let status_words = capacity * CHECK + capacity * grid + 1;
        let encoded_bytes = capacity
            .checked_mul(ENCODED_STRIDE)
            .ok_or_else(|| format!("{capacity} encoded rows overflow a byte count"))?;
        let mut scratch_bytes = encoded_bytes;
        let mut span = |words: usize| -> Result<CUdeviceptr, String> {
            let bytes = span_bytes(words)?;
            scratch_bytes += bytes;
            // SAFETY: every span is owned by this current context and no
            // earlier failure can leak it: the session retires on any error.
            unsafe { allocate(&d, bytes) }
        };
        // SAFETY: the allocations below belong to this current context.
        unsafe {
            let chunk = Prefill {
                batch: capacity,
                bytes: 0,
                functions,
                tiled,
                tiled_armed: false,
                input: span(capacity * WIDTH)?,
                // The encoded rows are a byte span, not a word span.
                encoded: allocate(&d, encoded_bytes)?,
                q_gate: span(capacity * 2 * ROW_WORDS)?,
                k: span(capacity * KV_CELL_WORDS)?,
                v: span(capacity * KV_CELL_WORDS)?,
                iq: span(capacity * INDEX_QUERY)?,
                ik: span(capacity * INDEX_WIDTH)?,
                query: span(capacity * ROW_WORDS)?,
                context: span(capacity * ROW_WORDS)?,
                gated: span(capacity * ROW_WORDS)?,
                output: span(capacity * WIDTH)?,
                status: span(status_words)?,
                status_words,
            };
            let free = free_bytes(&d)?;
            if free < HEADROOM {
                return Err(format!(
                    "a {capacity}-row QSA prompt chunk would leave {free} bytes free, under {HEADROOM}"
                ));
            }
            self.stats.scratch_bytes += scratch_bytes as u64;
            self.full.as_mut().expect("bound full session").chunk = Some(Prefill {
                bytes: scratch_bytes,
                ..chunk
            });
        }
        Ok(())
    }

    /// Arms the page-tiled prompt attention when this session can run it.
    ///
    /// The layer-major prompt path calls this once, after the chunk workspace is
    /// reserved and before the first position is staged, and arms the cut
    /// whenever the image and the selected variant allow it. Two refusals are
    /// ordinary and are reported rather than failed, because both keep the
    /// per-position path that every earlier cut shipped: an image built from
    /// `qsa_full.cu` alone carries no `daflash_qsa_prefill_tiled_v1` entry, and
    /// the online variant's six status words per position cannot hold the
    /// entry's sixteen, where arming would let it overwrite the neighbouring
    /// position's words. Everything else is a session that cannot run what it
    /// admitted -- no full resident path, no reserved workspace, a position
    /// already staged -- so it fails here instead of at the first chunk.
    ///
    /// Arming never changes what a long prompt's later chunks compute: a chunk
    /// whose positions cross `TILED_VISIBLE` stays on the per-position path.
    pub(crate) fn arm_tiled_prefill(&mut self) -> Result<TiledArm, String> {
        self.usable()?;
        if self.full.is_none() {
            return Err("the page-tiled prompt attention requires the full resident path".into());
        }
        let chunk = self
            .full
            .as_ref()
            .and_then(|full| full.chunk.as_ref())
            .ok_or("the page-tiled prompt attention needs a reserved chunk workspace")?;
        if self.committed() != 0 {
            return Err(format!(
                "the page-tiled prompt attention arms before the first position, not at {}",
                self.committed()
            ));
        }
        if chunk.tiled.is_none() {
            return Ok(TiledArm::NoEntry);
        }
        let stride = self.grid();
        if stride < TILED_CTAS_PER_PAGE {
            return Ok(TiledArm::NarrowStatus);
        }
        self.full
            .as_mut()
            .expect("bound full session")
            .chunk
            .as_mut()
            .expect("reserved prompt chunk")
            .tiled_armed = true;
        Ok(TiledArm::Armed)
    }

    /// Runs the chunk's launches and reads its rows back.
    ///
    /// SAFETY: current context, checked slot/first/rows, and the reserved spans
    /// plus this layer's own weights and arenas.
    unsafe fn execute_chunk(
        &mut self,
        slot: usize,
        first: usize,
        rows: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>, String> {
        let batch = rows.len();
        let driver = self.driver;
        let grid = self.grid();
        let layer = self.layers[slot].index;
        let (key, value) = (self.layers[slot].key, self.layers[slot].value);
        let descriptors = self.descriptors;
        let pages = self.arena.pages;
        let full = self.full.as_ref().expect("bound full session");
        let (s, b) = (full.scratch, full.banks[slot]);
        let chunk = *full.chunk.as_ref().expect("reserved prompt chunk");
        let theta = u64::from(full.theta_scale.to_bits());
        let epsilon = u64::from(full.epsilon.to_bits());
        let (row_input, row_fused, row_cell, row_iq, row_ik, row_row) = (
            span_bytes(WIDTH)? as u64,
            span_bytes(2 * ROW_WORDS)? as u64,
            span_bytes(KV_CELL_WORDS)? as u64,
            span_bytes(INDEX_QUERY)? as u64,
            span_bytes(INDEX_WIDTH)? as u64,
            span_bytes(ROW_WORDS)? as u64,
        );
        let check_row = CHECK as u64 * size_of::<u32>() as u64;
        let attention_row = grid as u64 * size_of::<u32>() as u64;
        let at = |base: CUdeviceptr, index: usize, stride: u64| base + index as u64 * stride;
        // Which attention path this chunk takes, decided before any device call:
        // the tiled entry only covers positions whose selection is the causal
        // prefix, so a chunk that would cross that boundary keeps the per-position
        // path whole rather than mixing the two inside one chunk. An armed session
        // whose image lost the entry fails closed here, before its first position
        // is on the card.
        let tiled = if chunk.tiled_armed {
            match chunk.tiled {
                Some(function) if tiled_covers(first, batch) => Some(function),
                Some(_) => None,
                None => {
                    return Err(format!(
                        "this QSA image has no {} entry, so the armed page-tiled attention \
                         cannot run the chunk at {first}",
                        TILED_SYMBOL.to_string_lossy()
                    ));
                }
            }
        } else {
            None
        };
        let mut output = vec![0.0f32; batch * WIDTH];
        // SAFETY: every span below is inside the reservation this session made
        // for `batch` rows, the cells are this layer's own arena, and each entry
        // is launched with the geometry it declares.
        unsafe {
            // One reset for the whole chunk. Nothing reads a status word before
            // the single synchronisation at the end, and the per-token path
            // keeps its own status words, so a chunk never inherits one.
            check(
                (driver.mem_set_d32)(chunk.status, 0, chunk.status_words),
                "clear chunk status",
            )?;
            for (index, row) in rows.iter().enumerate() {
                check(
                    (driver.memcpy_h_to_d)(
                        at(chunk.input, index, row_input),
                        row.as_ptr().cast(),
                        row_input as usize,
                    ),
                    "stage chunk row",
                )?;
            }
            self.stats.h2d_bytes += (batch * row_input as usize) as u64;
            let bad = chunk.encode_status();
            // The three Q6_K input projections of every row of the chunk. They
            // share one encoding, so the rows are projected once between them.
            self.chunk_encode(
                ChunkEntry::EncodeQ8k,
                chunk.input,
                chunk.encoded,
                WIDTH,
                batch,
                WIDTH,
                bad,
            )?;
            for (weight, target, words) in [
                (b.weights[0], chunk.q_gate, 2 * ROW_WORDS),
                (b.weights[1], chunk.k, KV_CELL_WORDS),
                (b.weights[2], chunk.v, KV_CELL_WORDS),
            ] {
                self.chunk_project(
                    ChunkEntry::ProjectQ6k,
                    weight,
                    chunk.encoded,
                    target,
                    WIDTH,
                    words,
                    batch,
                    ENCODED_STRIDE,
                    words,
                )?;
            }
            // The index rows re-encode the same inputs in BF16, so the block
            // stride is the same and only the code width changes.
            self.chunk_encode(
                ChunkEntry::EncodeBf16,
                chunk.input,
                chunk.encoded,
                WIDTH,
                batch,
                WIDTH,
                bad,
            )?;
            for (weight, target, words) in [
                (b.weights[3], chunk.iq, INDEX_QUERY),
                (b.weights[4], chunk.ik, INDEX_WIDTH),
            ] {
                self.chunk_project(
                    ChunkEntry::ProjectBf16,
                    weight,
                    chunk.encoded,
                    target,
                    WIDTH,
                    words,
                    batch,
                    ENCODED_STRIDE,
                    words,
                )?;
            }
            // The stateful entries, one position at a time and in the scalar
            // path's ascending order: the append, the pool this position may
            // complete, its own visible prefix, and the mix that prefix selects.
            for offset in 0..batch {
                let pos = first + offset;
                let checked = chunk.status + offset as u64 * check_row;
                let attention =
                    chunk.status + batch as u64 * check_row + offset as u64 * attention_row;
                // Select translates logical positions through the same reversed
                // page map. Only the raw index row is indexed by logical pos.
                let physical = self.cell_offset(self.arena.slot(pos)?)? as u64;
                let cell = key + physical;
                let cell_value = value + physical;
                self.full_launch(
                    Entry::Preprocess,
                    CHECK_CTAS,
                    256,
                    [
                        at(chunk.q_gate, offset, row_fused),
                        at(chunk.k, offset, row_cell),
                        at(chunk.v, offset, row_cell),
                        at(chunk.iq, offset, row_iq),
                        at(chunk.ik, offset, row_ik),
                        b.norms,
                        at(chunk.query, offset, row_row),
                        cell,
                        cell_value,
                        // Preprocess applies the logical position to this base.
                        b.raw,
                        b.pooled,
                        checked,
                        pos as u64,
                        theta,
                        epsilon,
                    ],
                )?;
                // The tiled path stages every position first and attends the whole
                // chunk in one launch below, so only the per-position path selects,
                // attends and gates here.
                if tiled.is_some() {
                    continue;
                }
                let blocks = (pos + 1) / POOL;
                if blocks > MAX_POOLS {
                    self.full_launch(
                        Entry::Score,
                        blocks.div_ceil(128),
                        128,
                        [
                            at(chunk.iq, offset, row_iq),
                            b.pooled,
                            s.index_scores,
                            blocks as u64,
                        ],
                    )?;
                }
                self.full_launch(
                    Entry::Select,
                    1,
                    32,
                    [
                        s.index_scores,
                        descriptors,
                        s.heap,
                        checked,
                        pos as u64,
                        pages as u64,
                    ],
                )?;
                self.launch_selected_into(
                    slot,
                    descriptors,
                    at(chunk.query, offset, row_row),
                    at(chunk.context, offset, row_row),
                    selected_count(pos),
                    [LIMIT_CEILING; 3],
                    attention,
                )?;
                self.chunk_gate(
                    at(chunk.q_gate, offset, row_fused),
                    at(chunk.context, offset, row_row),
                    at(chunk.gated, offset, row_row),
                )?;
            }
            if let Some(function) = tiled {
                self.chunk_attend_tiled(function, &chunk, first, batch, key, value)?;
                for offset in 0..batch {
                    self.chunk_gate(
                        at(chunk.q_gate, offset, row_fused),
                        at(chunk.context, offset, row_row),
                        at(chunk.gated, offset, row_row),
                    )?;
                }
            }
            // One encoding and one launch for the whole chunk's output, which
            // is the widest projection of the layer.
            self.chunk_encode(
                ChunkEntry::EncodeQ8k,
                chunk.gated,
                chunk.encoded,
                ROW_WORDS,
                batch,
                ROW_WORDS,
                bad,
            )?;
            self.chunk_project(
                ChunkEntry::ProjectQ6k,
                b.weights[5],
                chunk.encoded,
                chunk.output,
                ROW_WORDS,
                WIDTH,
                batch,
                ENCODED_STRIDE,
                WIDTH,
            )?;
            check((driver.ctx_synchronize)(), "synchronize QSA prompt chunk")?;
            // One readback for the chunk: every status word it owns, then the
            // rows it projected.
            let mut words = vec![0u32; chunk.status_words];
            check(
                (driver.memcpy_d_to_h)(
                    words.as_mut_ptr().cast(),
                    chunk.status,
                    span_bytes(chunk.status_words)?,
                ),
                "read chunk status",
            )?;
            self.stats.d2h_bytes += span_bytes(chunk.status_words)? as u64;
            let (checked, rest) = words.split_at(batch * CHECK);
            let (attention, _) = rest.split_at(batch * grid);
            let bad = words[chunk.status_words - 1];
            if let Some(failed) =
                checked
                    .chunks_exact(CHECK)
                    .enumerate()
                    .find_map(|(index, row)| {
                        // The tiled path never launches the selector, so its word
                        // stays at the owner's zero and only the preprocess CTAs
                        // are checked there.
                        (row[..CHECK_CTAS].iter().any(|&code| code != STATUS_OK)
                            || (tiled.is_none() && row[CHECK_SELECT] != STATUS_OK))
                            .then(|| (index, row.to_vec()))
                    })
            {
                let (index, row) = failed;
                return Err(format!(
                    "QSA layer {layer} chunk position {}: preprocess/select {:?}",
                    first + index,
                    row.to_vec()
                ));
            }
            // The tiled entry publishes two words per position and leaves the rest
            // of the slot at the owner's zero; the per-position entry publishes the
            // whole slot. Both are read for exactly what they must contain, so a
            // missing write, a failed one and a stray one all refuse the chunk.
            let width = if tiled.is_some() {
                TILED_CTAS_PER_PAGE
            } else {
                grid
            };
            let failed = attention
                .chunks_exact(grid)
                .enumerate()
                .find_map(|(index, slot)| {
                    if tiled.is_some() {
                        let offsets = tiled_slot_offsets(first, first + index);
                        tiled_slot_failure(slot, offsets).map(|(at, code)| {
                            (index, format!("word {at} of {width} reported {code}"))
                        })
                    } else {
                        slot[..width]
                            .iter()
                            .any(|&code| code != STATUS_OK)
                            .then(|| (index, format!("{:?}", &slot[..width])))
                    }
                });
            if let Some((index, detail)) = failed {
                return Err(format!(
                    "QSA layer {layer} chunk position {}: attention {detail}",
                    first + index
                ));
            }
            if bad != 0 {
                return Err(format!(
                    "QSA layer {layer} chunk at {first}: the {ROW_WORDS}-wide encoder reported {bad:#x}"
                ));
            }
            let bytes = span_bytes(batch * WIDTH)?;
            check(
                (driver.memcpy_d_to_h)(output.as_mut_ptr().cast(), chunk.output, bytes),
                "read chunk rows",
            )?;
            self.stats.d2h_bytes += bytes as u64;
        }
        if output.iter().any(|value| !value.is_finite()) {
            return Err(format!("nonfinite full QSA output in the chunk at {first}"));
        }
        Ok(output.chunks_exact(WIDTH).map(<[f32]>::to_vec).collect())
    }

    /// The gate entry for one staged chunk row: the last per-position launch of a
    /// chunk's attention, whichever path wrote that row's pre-gate context.
    ///
    /// SAFETY: the three spans are this chunk's live rows of `2 * ROW_WORDS`,
    /// `ROW_WORDS` and `ROW_WORDS` values.
    unsafe fn chunk_gate(
        &mut self,
        q_gate: CUdeviceptr,
        context: CUdeviceptr,
        gated: CUdeviceptr,
    ) -> Result<(), String> {
        unsafe { self.full_launch(Entry::Gate, Q_HEADS, HEAD_WIDTH, [q_gate, context, gated]) }
    }

    /// Runs the page-tiled attention for every row of a staged chunk.
    ///
    /// One launch covers the chunk's whole page span. Every position was staged by
    /// the per-position `Preprocess` calls before it, so that launch boundary is
    /// the fence between those cell writes and this read, exactly as it is for the
    /// per-position attention it replaces. The entry writes sixteen status words
    /// per position at this session's selected-variant stride, inside the chunk's
    /// existing attention region.
    ///
    /// SAFETY: current context; the chunk's query and context rows, the layer's
    /// arena and the chunk's attention status region are live, and the geometry is
    /// the one the entry pins.
    unsafe fn chunk_attend_tiled(
        &mut self,
        function: CUfunction,
        chunk: &Prefill,
        first: usize,
        batch: usize,
        key: CUdeviceptr,
        value: CUdeviceptr,
    ) -> Result<(), String> {
        let page_first = first / PAGE;
        let page_count = (first + batch - 1) / PAGE + 1 - page_first;
        let stride = self.grid();
        let status = chunk.status + (batch * CHECK * size_of::<u32>()) as u64;
        let limit = u64::from(LIMIT_CEILING.to_bits());
        unsafe {
            self.launch_2d(
                function,
                TILED_SYMBOL,
                (page_count * TILED_CTAS_PER_PAGE, 1),
                TILED_THREADS,
                [
                    chunk.query,
                    key,
                    value,
                    chunk.context,
                    status,
                    first as u64,
                    batch as u64,
                    page_first as u64,
                    page_count as u64,
                    self.arena.pages as u64,
                    stride as u64,
                    (batch * stride) as u64,
                    limit,
                    limit,
                    limit,
                ],
            )
        }
    }

    /// Encodes `batch` chunk rows of `width` values into the chunk's own
    /// encoded rows.
    ///
    /// SAFETY: `input` is `batch` live rows of `width` f32 and `encoded` holds
    /// `batch` rows of the encoding's own stride, both in this context.
    #[allow(clippy::too_many_arguments)]
    unsafe fn chunk_encode(
        &mut self,
        entry: ChunkEntry,
        input: CUdeviceptr,
        encoded: CUdeviceptr,
        width: usize,
        batch: usize,
        input_stride_words: usize,
        bad: CUdeviceptr,
    ) -> Result<(), String> {
        let function = self.chunk_function(entry)?;
        let ((grid, batch_grid), block) = encode_geometry(entry, width, batch)?;
        // SAFETY: the entry encodes one group per CTA from the row it selects
        // and every span is inside the reservation.
        unsafe {
            self.launch_2d(
                function,
                entry.symbol(),
                (grid, batch_grid),
                block,
                [
                    input,
                    encoded,
                    width as u64,
                    batch as u64,
                    input_stride_words as u64,
                    ENCODED_STRIDE as u64,
                    bad,
                ],
            )
        }
    }

    /// Projects `batch` encoded chunk rows of `width` values through `rows`
    /// packed weight rows into the chunk's own output rows.
    ///
    /// SAFETY: `weight` is a live packed plane of `rows` rows, `encoded` holds
    /// `batch` rows at least `input_stride_bytes` apart and `output` holds
    /// `batch` rows at least `rows` f32 apart, all in this context.
    #[allow(clippy::too_many_arguments)]
    unsafe fn chunk_project(
        &mut self,
        entry: ChunkEntry,
        weight: CUdeviceptr,
        encoded: CUdeviceptr,
        output: CUdeviceptr,
        width: usize,
        rows: usize,
        batch: usize,
        input_stride_bytes: usize,
        output_stride_words: usize,
    ) -> Result<(), String> {
        let function = self.chunk_function(entry)?;
        let ((grid, batch_grid), block) = project_geometry(entry, rows, batch)?;
        // SAFETY: the entry projects one row per warp and tiles the chunk's
        // rows eight at a time; every span is inside the reservation.
        unsafe {
            self.launch_2d(
                function,
                entry.symbol(),
                (grid, batch_grid),
                block,
                [
                    weight,
                    encoded,
                    output,
                    width as u64,
                    rows as u64,
                    batch as u64,
                    input_stride_bytes as u64,
                    output_stride_words as u64,
                ],
            )
        }
    }

    /// The resolved entry a reserved chunk workspace holds.
    fn chunk_function(&self, entry: ChunkEntry) -> Result<CUfunction, String> {
        let chunk = self
            .full
            .as_ref()
            .and_then(|full| full.chunk.as_ref())
            .ok_or("no reserved QSA prompt chunk")?;
        match chunk.functions[entry as usize] {
            function if function.is_null() => Err(format!(
                "unresolved {} entry",
                entry.symbol().to_string_lossy()
            )),
            function => Ok(function),
        }
    }
}

impl Full {
    /// SAFETY: module and allocations owned by the current private context.
    unsafe fn acquire(
        device: &mut QsaDevice,
        pack: &QfnPack,
        theta_scale: f32,
        epsilon: f32,
    ) -> Result<Self, String> {
        let d = device.driver;
        let mut functions = [ptr::null_mut(); SYMBOLS.len()];
        for (function, name) in functions.iter_mut().zip(SYMBOLS) {
            // SAFETY: one output slot, module and static name are live.
            check(
                unsafe { (d.module_get_function)(function, device.module, name.as_ptr()) },
                name.to_str().expect("static symbol"),
            )?;
            if function.is_null() {
                return Err(format!("missing full QSA entry {name:?}"));
            }
        }
        // The new image retains the v1 ABI and adds a different launch
        // geometry for packed Q6_K only. BF16 keeps its original geometry.
        let mut q6k = ptr::null_mut();
        let v2 = c"daflash_gdn_proj_q6k_v2";
        // SAFETY: the module is live in the current context and q6k is one output slot.
        let status = unsafe { (d.module_get_function)(&mut q6k, device.module, v2.as_ptr()) };
        let q6k_rows_per_block = if status == 500 {
            // CUDA_ERROR_NOT_FOUND
            8
        } else {
            check(status, "bind full QSA Q6_K subwarp")?;
            if q6k.is_null() {
                return Err("null full QSA Q6_K subwarp entry".into());
            }
            functions[Entry::ProjectK as usize] = q6k;
            32
        };
        let capacity = device.arena.capacity;
        let raw_bytes = span_bytes(capacity * INDEX_WIDTH)?;
        let pooled_bytes = span_bytes((capacity / POOL).max(1) * INDEX_WIDTH)?;
        let mut banks = Vec::with_capacity(device.layers.len());
        let mut weight_bytes = 0;
        let mut scratch_bytes = 0;
        // SAFETY: allocation and bounded copies all use this current context.
        unsafe {
            for layer in &device.layers {
                let norms = allocate(&d, span_bytes(NORMS)?)?;
                let mut norm_offset = 0;
                let mut weights = [0; 6];
                for (i, &(suffix, shape, dtype)) in TENSORS.iter().enumerate() {
                    let name = format!("blk.{}.{suffix}.weight", layer.index);
                    let view = pack
                        .tensor(&name)
                        .ok_or_else(|| format!("missing {name}"))?;
                    if view.info().dtype != dtype || view.info().shape != shape {
                        return Err(format!("unexpected shape/dtype for full QSA {name}"));
                    }
                    let bytes = view.bytes();
                    let dst = if i < weights.len() {
                        weights[i] = allocate(&d, bytes.len())?;
                        weights[i]
                    } else {
                        let dst = norms + norm_offset;
                        norm_offset += bytes.len() as u64;
                        dst
                    };
                    upload(&d, dst, bytes)?;
                    weight_bytes += bytes.len() as u64;
                }
                banks.push(Bank {
                    weights,
                    norms,
                    raw: allocate(&d, raw_bytes)?,
                    pooled: allocate(&d, pooled_bytes)?,
                });
            }
            let mut scratch = |bytes| {
                scratch_bytes += bytes as u64;
                allocate(&d, bytes)
            };
            // Upload [input, zeroed statuses] and download [statuses, output].
            // Kernels still use disjoint typed spans and both rows are aligned.
            let input = scratch(span_bytes(WIDTH + PACKET)?)?;
            let checked = input + span_bytes(WIDTH)? as u64;
            let attention_status = checked + span_bytes(CHECK)? as u64;
            let output = checked + span_bytes(STATUS_PAD)? as u64;
            let scratch = Scratch {
                input,
                encoded: scratch((ROW_WORDS / 256 * 292).max(WIDTH * 2))?,
                q_gate: scratch(span_bytes(2 * ROW_WORDS)?)?,
                k: scratch(span_bytes(KV_CELL_WORDS)?)?,
                v: scratch(span_bytes(KV_CELL_WORDS)?)?,
                iq: scratch(span_bytes(INDEX_QUERY)?)?,
                ik: scratch(span_bytes(INDEX_WIDTH)?)?,
                index_scores: scratch(span_bytes((capacity / POOL).max(1))?)?,
                heap: scratch(span_bytes(MAX_POOLS)?)?,
                checked,
                attention_status,
                gated: scratch(span_bytes(ROW_WORDS)?)?,
                output,
            };
            let free = free_bytes(&d)?;
            if free < HEADROOM {
                return Err(format!(
                    "full QSA would leave {free} bytes free, under {HEADROOM}"
                ));
            }
            device.stats.weights_bytes = weight_bytes;
            device.stats.index_bytes = ((raw_bytes + pooled_bytes) * banks.len()) as u64;
            device.stats.scratch_bytes += scratch_bytes;
            Ok(Self {
                functions,
                q6k_rows_per_block,
                banks,
                scratch,
                theta_scale,
                epsilon,
                chunk: None,
            })
        }
    }
}

/// Debug witness for an already-settled append. Not linked into release eval.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct FullWitness {
    pub(crate) q_gate: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) ik: Vec<f32>,
    pub(crate) iq: Vec<f32>,
    pub(crate) query: Vec<f32>,
    pub(crate) key: Vec<f32>,
    pub(crate) context: Vec<f32>,
    pub(crate) gated: Vec<f32>,
    pub(crate) selected: Vec<usize>,
}

#[cfg(test)]
impl QsaDevice {
    /// Runs the production score/selector entries across the 512/513 cutoff.
    /// Uses a private, disposable layer's index bank after the operator test.
    pub(crate) fn full_rankout_witness(&mut self) -> Result<(), String> {
        let pos = 4 * 514 + 1;
        let blocks = (pos + 1) / POOL;
        self.arena.slot(pos)?;
        let full = self.full.as_ref().ok_or("no full QSA workspace")?;
        let s = full.scratch;
        let bank = full.banks[0];
        let mut pooled = vec![0.0f32; blocks * INDEX_WIDTH];
        let mut iq = [0.0f32; INDEX_QUERY];
        for n in (0..INDEX_QUERY).step_by(INDEX_WIDTH) {
            iq[n] = 0.25;
        }
        for row in pooled.chunks_exact_mut(INDEX_WIDTH) {
            row[0] = 1.0; // tie across the cutoff
        }
        pooled[0] = -1.0; // loses to all positive blocks
        pooled[513 * INDEX_WIDTH] = 2.0; // displaces the highest tied ID
        let driver = self.driver;
        // SAFETY: all chosen extents fit the disposable bank and the scratch.
        // Work completes before readback; this test never publishes the result.
        unsafe {
            scoped(&driver, self.context, || {
                upload(&driver, bank.pooled, &pooled)?;
                upload(&driver, s.iq, &iq)?;
                // Publish from zero: asserting a word that arrived as 1 would
                // pass even if the selector never wrote its own code.
                upload(&driver, s.checked, &[0u32; CHECK])?;
                self.full_launch(
                    Entry::Score,
                    blocks.div_ceil(128),
                    128,
                    [s.iq, bank.pooled, s.index_scores, blocks as u64],
                )?;
                self.full_launch(
                    Entry::Select,
                    1,
                    32,
                    [
                        s.index_scores,
                        self.descriptors,
                        s.heap,
                        s.checked,
                        pos as u64,
                        self.arena.pages as u64,
                    ],
                )?;
                check((driver.ctx_synchronize)(), "rankout witness sync")?;
                let mut status = [0u32; CHECK];
                download(&driver, s.checked, &mut status)?;
                assert!(
                    status[..31].iter().all(|&code| code == 0),
                    "select wrote outside its status slot"
                );
                assert_eq!(status[31], 1);
                let mut desc = vec![Cell::default(); selected_count(pos)];
                download(
                    &driver,
                    self.descriptors + size_of::<Row>() as u64,
                    &mut desc,
                )?;
                let expected = (4..4 * 512).chain(4 * 513..=pos);
                for (cell, logical) in desc.iter().zip(expected.clone()) {
                    assert_eq!(cell.key_pos as usize, logical);
                    assert_eq!(cell.physical_slot as usize, self.arena.slot(logical)?);
                }
                assert_eq!(desc.len(), expected.count());
                Ok(())
            })
        }
    }

    pub(crate) fn full_witness(&self, layer: usize, pos: usize) -> Result<FullWitness, String> {
        let slot = self.slot(layer).ok_or("test QSA layer")?;
        if !self.frontier.admits(slot, pos) || self.frontier.cursors[slot].pending != Some(pos) {
            return Err("no settled full QSA append for this witness".into());
        }
        let s = self.full.as_ref().ok_or("no full QSA workspace")?.scratch;
        let offset = self.cell_offset(self.arena.slot(pos)?)? as u64;
        let driver = self.driver;
        // SAFETY: the fixture calls immediately after this layer's sync, and
        // the requested position still owns the workspace and append cell.
        unsafe {
            scoped(&driver, self.context, || {
                let row = |address, len| -> Result<Vec<f32>, String> {
                    let mut row = vec![0.0; len];
                    download(&driver, address, &mut row)?;
                    Ok(row)
                };
                let mut desc = vec![Cell::default(); selected_count(pos)];
                download(
                    &driver,
                    self.descriptors + size_of::<Row>() as u64,
                    &mut desc,
                )?;
                let selected = desc
                    .into_iter()
                    .map(|c| {
                        let logical = c.key_pos as usize;
                        assert_eq!(self.arena.slot(logical)?, c.physical_slot as usize);
                        Ok(logical)
                    })
                    .collect::<Result<_, String>>()?;
                Ok(FullWitness {
                    q_gate: row(s.q_gate, 2 * ROW_WORDS)?,
                    k: row(s.k, KV_CELL_WORDS)?,
                    v: row(s.v, KV_CELL_WORDS)?,
                    ik: row(s.ik, INDEX_WIDTH)?,
                    iq: row(s.iq, INDEX_QUERY)?,
                    query: row(self.query, ROW_WORDS)?,
                    key: row(self.layers[slot].key + offset, KV_CELL_WORDS)?,
                    context: row(self.context_row, ROW_WORDS)?,
                    gated: row(s.gated, ROW_WORDS)?,
                    selected,
                })
            })
        }
    }

    /// The pooled keys an already-settled append wrote for its layer's first
    /// `blocks` complete blocks. The branch is append-only, so this reads back
    /// what the production preprocess stored and nothing rewrites it after.
    pub(crate) fn full_pooled_witness(
        &self,
        layer: usize,
        blocks: usize,
    ) -> Result<Vec<f32>, String> {
        let slot = self.slot(layer).ok_or("test QSA layer")?;
        let bank = self.full.as_ref().ok_or("no full QSA workspace")?.banks[slot];
        if blocks == 0 || blocks > (self.arena.capacity / POOL).max(1) {
            return Err(format!("{blocks} pooled keys outside this layer's bank"));
        }
        let driver = self.driver;
        // SAFETY: the bank holds one pooled row per complete block of this
        // arena and every completing append has synchronized.
        unsafe {
            scoped(&driver, self.context, || {
                let mut rows = vec![0.0f32; blocks * INDEX_WIDTH];
                download(&driver, bank.pooled, &mut rows)?;
                Ok(rows)
            })
        }
    }

    /// Runs the production score entry on the caller's post-RoPE index operands
    /// and returns one score per pooled key. The operator loop has finished by
    /// the time this runs, so the probe reuses the workspace's own operand and
    /// score spans instead of allocating any.
    pub(crate) fn full_score_witness(
        &mut self,
        layer: usize,
        iq: &[f32],
        pooled: &[f32],
    ) -> Result<Vec<f32>, String> {
        let slot = self.slot(layer).ok_or("test QSA layer")?;
        let full = self.full.as_ref().ok_or("no full QSA workspace")?;
        let (s, bank) = (full.scratch, full.banks[slot]);
        let blocks = pooled.len() / INDEX_WIDTH;
        if iq.len() != INDEX_QUERY
            || !pooled.len().is_multiple_of(INDEX_WIDTH)
            || blocks == 0
            || blocks > (self.arena.capacity / POOL).max(1)
        {
            return Err(format!(
                "{blocks} score blocks for a {}-value index query",
                iq.len()
            ));
        }
        let driver = self.driver;
        // SAFETY: both operands are f32 spans of the widths the entry declares,
        // the scores land in this workspace's own span, and no append is live.
        unsafe {
            scoped(&driver, self.context, || {
                upload(&driver, s.iq, iq)?;
                upload(&driver, bank.pooled, pooled)?;
                // A launch that refuses its spans leaves this quiet NaN in place,
                // so the caller cannot read a stale score as its own result.
                upload(&driver, s.index_scores, &vec![f32::NAN; blocks])?;
                self.full_launch(
                    Entry::Score,
                    blocks.div_ceil(128),
                    128,
                    [s.iq, bank.pooled, s.index_scores, blocks as u64],
                )?;
                check((driver.ctx_synchronize)(), "score witness sync")?;
                let mut scores = vec![0.0f32; blocks];
                download(&driver, s.index_scores, &mut scores)?;
                Ok(scores)
            })
        }
    }
}

fn selected_count(pos: usize) -> usize {
    let cells = pos + 1;
    (cells / POOL).min(MAX_POOLS) * POOL + cells % POOL
}

/// SAFETY: live current-context destination, at least the byte length of input.
unsafe fn upload<T>(d: &Driver, dst: CUdeviceptr, x: &[T]) -> Result<(), String> {
    check(
        unsafe { (d.memcpy_h_to_d)(dst, x.as_ptr().cast(), size_of_val(x)) },
        "upload full QSA span",
    )
}

#[cfg(test)]
impl QsaDevice {
    /// The K and V cells a prompt chunk appended for `rows` positions of one
    /// layer, so a chunk schedule can be compared with another one cell by cell.
    ///
    /// A chunk publishes its own run, so unlike `full_witness` this needs no
    /// staged successor: it reads only cells the private cursors already
    /// published.
    pub(crate) fn prefill_cells_witness(
        &self,
        layer: usize,
        first: usize,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let slot = self.slot(layer).ok_or("test QSA layer")?;
        if rows == 0 || first + rows > self.arena.capacity {
            return Err(format!(
                "{rows} cells at {first} are outside the {} token arena",
                self.arena.capacity
            ));
        }
        let driver = self.driver;
        // SAFETY: every cell read is inside this layer's own arena and the
        // positions were published by a settled chunk.
        unsafe {
            scoped(&driver, self.context, || {
                let mut key = vec![0.0f32; rows * KV_CELL_WORDS];
                let mut value = vec![0.0f32; rows * KV_CELL_WORDS];
                for offset in 0..rows {
                    let byte = self.cell_offset(self.arena.slot(first + offset)?)? as u64;
                    let span = offset * KV_CELL_WORDS..(offset + 1) * KV_CELL_WORDS;
                    download(
                        &driver,
                        self.layers[slot].key + byte,
                        &mut key[span.clone()],
                    )?;
                    download(&driver, self.layers[slot].value + byte, &mut value[span])?;
                }
                Ok((key, value))
            })
        }
    }

    /// The raw index rows a prompt chunk appended, one row per position.
    pub(crate) fn prefill_index_witness(
        &self,
        layer: usize,
        first: usize,
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        let slot = self.slot(layer).ok_or("test QSA layer")?;
        let bank = self.full.as_ref().ok_or("no full QSA workspace")?.banks[slot];
        if rows == 0 || first + rows > self.arena.capacity {
            return Err(format!(
                "{rows} index rows at {first} are outside the {} token arena",
                self.arena.capacity
            ));
        }
        let driver = self.driver;
        // SAFETY: the bank holds one raw index row per arena position and the
        // rows read were published by a settled chunk.
        unsafe {
            scoped(&driver, self.context, || {
                let mut rows_out = vec![0.0f32; rows * INDEX_WIDTH];
                for offset in 0..rows {
                    let span = offset * INDEX_WIDTH..(offset + 1) * INDEX_WIDTH;
                    download(
                        &driver,
                        bank.raw + ((first + offset) * INDEX_WIDTH * size_of::<f32>()) as u64,
                        &mut rows_out[span],
                    )?;
                }
                Ok(rows_out)
            })
        }
    }
}

/// SAFETY: live, synchronized source, initialized for the length of the output.
unsafe fn download<T>(d: &Driver, src: CUdeviceptr, x: &mut [T]) -> Result<(), String> {
    check(
        unsafe { (d.memcpy_d_to_h)(x.as_mut_ptr().cast(), src, size_of_val(x)) },
        "download full QSA span",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_encoder_geometry_is_one_group_of_one_row_per_cta() {
        // A 2,560-wide input row is ten groups; a 6,144-wide gated row is 24.
        use ChunkEntry::{EncodeBf16, EncodeQ8k};
        assert_eq!(encode_geometry(EncodeQ8k, 2560, 128), Ok(((10, 128), 32)));
        assert_eq!(encode_geometry(EncodeQ8k, ROW_WORDS, 1), Ok(((24, 1), 32)));
        assert_eq!(encode_geometry(EncodeBf16, 2560, 128), Ok(((10, 128), 256)));
        assert_eq!(encode_geometry(EncodeBf16, 255, 1), Ok(((1, 1), 256)));
        // A width that is not a whole number of blocks would leave values
        // encoded by no CTA at all.
        assert!(encode_geometry(ChunkEntry::EncodeQ8k, 2560 - 32, 4).is_err());
        assert!(encode_geometry(ChunkEntry::EncodeQ8k, 0, 4).is_err());
        assert!(encode_geometry(ChunkEntry::EncodeQ8k, 2560, 0).is_err());
        assert!(encode_geometry(ChunkEntry::ProjectQ6k, 2560, 4).is_err());
    }

    #[test]
    fn chunk_projection_geometry_tiles_rows_and_eight_tokens() {
        // Q6_K: 32 rows per CTA, BF16: 8; tokens are tiled eight at a time.
        assert_eq!(
            project_geometry(ChunkEntry::ProjectQ6k, 2 * ROW_WORDS, 128),
            Ok(((2 * ROW_WORDS / 32, 16), 256))
        );
        assert_eq!(
            project_geometry(ChunkEntry::ProjectBf16, INDEX_WIDTH, 3),
            Ok(((INDEX_WIDTH / 8, 1), 256))
        );
        // A tail row and a tail token each still get their CTA.
        assert_eq!(
            project_geometry(ChunkEntry::ProjectQ6k, 33, 9),
            Ok(((2, 2), 256))
        );
        assert!(project_geometry(ChunkEntry::ProjectQ6k, 0, 1).is_err());
        assert!(project_geometry(ChunkEntry::ProjectQ6k, 1, 0).is_err());
        // An encoder has no projection geometry.
        assert!(project_geometry(ChunkEntry::EncodeQ8k, 8, 8).is_err());
    }

    #[test]
    fn chunk_entries_are_the_published_symbols() {
        assert_eq!(
            ChunkEntry::EncodeQ8k.symbol().to_bytes(),
            b"daflash_prefill_encode_q8k_v1"
        );
        assert_eq!(
            ChunkEntry::ProjectQ6k.symbol().to_bytes(),
            b"daflash_prefill_proj_q6k_v1"
        );
        assert_eq!(
            ChunkEntry::EncodeBf16.symbol().to_bytes(),
            b"daflash_prefill_encode_bf16_v1"
        );
        assert_eq!(
            ChunkEntry::ProjectBf16.symbol().to_bytes(),
            b"daflash_prefill_proj_bf16_v1"
        );
        // Every entry is resolved, so the workspace's array covers them all.
        for (index, entry) in CHUNK_ENTRIES.into_iter().enumerate() {
            assert_eq!(entry as usize, index, "the array indexes by the entry");
        }
    }

    #[test]
    fn the_selection_rule_counts_the_visible_prefix() {
        // A chunk position's cell count is the scalar rule at its own absolute
        // position, so a chunk that starts mid-pool still completes its pool.
        for pos in [0usize, 3, 4, 7, 16, 127] {
            let visible = pos + 1;
            assert_eq!(
                selected_count(pos),
                (visible / POOL).min(MAX_POOLS) * POOL + visible % POOL
            );
        }
        assert_eq!(selected_count(2), 3);
        assert_eq!(selected_count(3), 4);
        assert_eq!(selected_count(4), 5);
    }
}

#[cfg(test)]
mod tiled_prefill_span {
    use super::*;
    // `QsaKernel` and `PAGE` live in the device module this one is nested in, not
    // in this file, so both are named through it rather than through the glob.
    use super::super::{PAGE, QsaKernel};

    /// The chunk's status span is `[batch * CHECK][batch * grid][encode word]` and
    /// the tiled entry writes inside the first `TILED_CTAS_PER_PAGE` words of each
    /// position's `grid`-wide slot. This is the arithmetic `execute_chunk` and
    /// `chunk_attend_tiled` own, checked without a device: every slot the entry may
    /// write lies inside the chunk's attention region, no slot reaches into the
    /// neighbouring position's slot, and no write can reach the check region or the
    /// trailing encode word. Which word *within* a slot a (row group, KV head) owns
    /// is the entry's own decomposition and is covered by the cut's CPU model.
    #[test]
    fn tiled_status_slots_stay_inside_the_attention_region() {
        for (batch, capacity, grid) in [(1, 16, 24), (3, 3, 24), (16, 512, 24), (512, 512, 24)] {
            let words = capacity * CHECK + capacity * grid + 1;
            let region = batch * CHECK;
            let encode = words - 1;
            // The encode word follows the whole reservation, not just this chunk's
            // used part, so a short chunk still finds it last.
            assert_eq!(encode, capacity * CHECK + capacity * grid);
            assert!(encode >= region + batch * grid);
            assert!(TILED_CTAS_PER_PAGE <= grid);
            for offset in 0..batch {
                let base = region + offset * grid;
                assert!(base >= region);
                assert!(base + TILED_CTAS_PER_PAGE <= encode, "row {offset}");
                if offset + 1 < batch {
                    assert!(base + TILED_CTAS_PER_PAGE <= base + grid);
                }
            }
        }
    }

    /// The reader `execute_chunk` uses. The entry publishes one success word per
    /// (KV head, row group) -- two per position, at the group that owns it in the
    /// clipped page -- and leaves the rest of the slot at the owner's zero. A
    /// missing word, a failed word and a stray write are each refused, so a launch
    /// that did not run cannot pass for one that did.
    #[test]
    fn tiled_status_reader_accepts_exactly_the_two_published_words() {
        for (first, batch, grid) in [
            (0, 16, 24),
            (5, 3, 24),
            (15, 2, 24),
            (16, 16, 24),
            (2032, 19, 24),
        ] {
            assert!(first + batch <= TILED_VISIBLE);
            for offset in 0..batch {
                let pos = first + offset;
                let offsets = tiled_slot_offsets(first, pos);
                assert!(offsets[0] < TILED_CTAS_PER_PAGE && offsets[1] < TILED_CTAS_PER_PAGE);
                assert_eq!(offsets[1] - offsets[0], TILED_CTAS_PER_PAGE / 2);
                // The row group is the position's own row of its clipped page.
                assert_eq!(offsets[0], (pos - ((pos / PAGE) * PAGE).max(first)) / 2);

                let mut slot = vec![0u32; grid];
                slot[offsets[0]] = STATUS_OK;
                slot[offsets[1]] = STATUS_OK;
                assert_eq!(tiled_slot_failure(&slot, offsets), None, "p{pos}");

                let mut missing = slot.clone();
                missing[offsets[1]] = 0;
                assert_eq!(tiled_slot_failure(&missing, offsets), Some((offsets[1], 0)));

                let mut failed = slot.clone();
                failed[offsets[0]] = 4;
                assert_eq!(tiled_slot_failure(&failed, offsets), Some((offsets[0], 4)));

                let stray = (0..TILED_CTAS_PER_PAGE)
                    .find(|at| !offsets.contains(at))
                    .expect("a slot holds more than the pair");
                let mut written = slot;
                written[stray] = STATUS_OK;
                assert_eq!(
                    tiled_slot_failure(&written, offsets),
                    Some((stray, STATUS_OK))
                );
            }
        }
    }

    /// Arming needs a per-position status slot at least as wide as the entry's
    /// sixteen words: the ordinary variant's 24 holds them, the online variant's 6
    /// does not.
    #[test]
    fn arming_needs_a_status_stride_that_holds_the_tiled_slot() {
        assert_eq!(QsaKernel::Ordinary.grid(1), 24);
        assert_eq!(QsaKernel::Online.grid(1), 6);
        assert!(QsaKernel::Ordinary.grid(1) >= TILED_CTAS_PER_PAGE);
        assert!(QsaKernel::Online.grid(1) < TILED_CTAS_PER_PAGE);
    }

    /// The span decision: the tiled entry serves a chunk only while the selector
    /// keeps every complete pool, which is `visible <= kPool * (kMaxPools + 1) - 1`.
    #[test]
    fn the_tiled_path_covers_only_the_selector_prefix_span() {
        assert_eq!(TILED_VISIBLE, 2051);
        assert!(tiled_covers(0, PREFILL_MAX_ROWS));
        assert!(tiled_covers(1536, PREFILL_MAX_ROWS)); // ends at visible 2048, the last full pool
        assert!(tiled_covers(2048, 3)); // 2049..2051, an incomplete pool no pool speaks for
        assert!(!tiled_covers(2048, 4)); // 2052 opens a dropped pool
        assert!(!tiled_covers(1600, PREFILL_MAX_ROWS)); // a full chunk that straddles
        assert!(!tiled_covers(0, 0)); // a chunk has at least one row
    }

    /// The launch covers exactly the pages of the chunk's positions.
    #[test]
    fn the_tiled_launch_covers_exactly_the_chunks_pages() {
        for (first, batch) in [
            (0, 1),
            (0, 16),
            (1, 15),
            (15, 2),
            (16, 16),
            (2032, 19),
            (0, 512),
        ] {
            let page_first = first / PAGE;
            let page_count = (first + batch - 1) / PAGE + 1 - page_first;
            assert_eq!(page_first, first / PAGE);
            assert!(page_first * PAGE <= first);
            assert!((page_first + page_count - 1) * PAGE < first + batch);
            assert!((page_first + page_count) * PAGE >= first + batch);
            assert!(page_count * TILED_CTAS_PER_PAGE <= PREFILL_MAX_ROWS * TILED_CTAS_PER_PAGE);
        }
    }
}
