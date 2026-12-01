//! ISA-dispatched kernels for the pinned vision tower: packed F16 projections
//! and tiled attention.
//!
//! **Projections.** A matrix is packed once at load into 16-channel panels:
//! `data[(panel * cols + k) * PANEL + lane]` holds the F16 operand of output
//! channel `panel * PANEL + lane` at input index `k`. One panel step decodes two
//! 8-lane `f32` weight rows from 32 contiguous bytes and multiplies both by the
//! same input scalar, so `TILE` image tokens share one decoded panel and the
//! weight stream is read once per token tile instead of once per token.
//!
//! **Attention.** The unscaled scores of a block of queries against every key
//! are recorded first ([`scores`]), then folded per query tile into a running
//! maximum, normalizer and weighted value sum ([`attend`]). A fold rescales only
//! when a block of keys raises the running maximum, so a late maximum costs one
//! rescale rather than a second pass over the keys. The recorded block is the
//! caller's buffer: peak score memory is one job, never `n_heads * patches^2`.
//!
//! **Dispatch.** Each hot leaf exists twice: portable `f32` code that any target
//! can run, and an AVX2/FMA/F16C leaf selected by [`Isa::detect`]. Both decode
//! F16 operands exactly and accumulate in `f32`, so the numerical contract of
//! the module holds either way; only the summation order differs, and every
//! partial order stays far inside the pinned per-checkpoint gate.
//!
//! **Jobs.** The graph partitions contiguous token rows for projections and
//! whole heads for attention. Each job accumulates complete output rows, so
//! scheduling does not change their arithmetic.

use super::{
    VisionError,
    gguf::{D_HEAD, N_EMBD},
    half,
};

/// Output channels of one packed panel: two 8-lane `f32` vector rows.
pub(crate) const PANEL: usize = 16;
/// Image-token rows of one projection micro-tile.
pub(crate) const TILE: usize = 4;
/// Queries of one attention tile.
pub(crate) const QUERY_TILE: usize = 4;
/// Queries per recorded score block: one job unit of attention.
pub(crate) const QUERY_BLOCK: usize = 64;
/// Keys folded in one online-softmax block.
const KEY_BLOCK: usize = 16;

/// The fastest instruction set this build may use on this CPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Isa {
    /// Portable `f32` code; correct on any target.
    Portable,
    /// AVX2 with FMA and F16C, the pinned Broadwell target.
    Avx2,
}

impl Isa {
    /// Detect the usable instruction set. `std` caches the feature bits, so this
    /// is a load rather than a `cpuid` after the first call.
    pub(crate) fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return Self::Avx2;
        }
        Self::Portable
    }
}

/// Where a projection writes: `TokenMajor` is `out[token * rows + row]`, the
/// `[rows, tokens]` GGML layout; `RowMajor` is `out[row * tokens + token]`, the
/// patch convolutions' `[width, height, channels]` output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Layout {
    TokenMajor,
    RowMajor,
}

impl Layout {
    /// The part of `out` one token job writes, and the stride of one output row
    /// inside that part.
    ///
    /// Token-major slices are disjoint. Row-major slices overlap even though
    /// the strided stores do not; this helper is for sequential tests only.
    #[cfg(test)]
    fn job(
        self,
        out: &mut [f32],
        rows: usize,
        tokens: usize,
        job: TokenJob,
    ) -> (&mut [f32], usize) {
        match self {
            Self::TokenMajor => (&mut out[job.token * rows..][..job.tokens * rows], rows),
            Self::RowMajor => (&mut out[job.token..], tokens),
        }
    }
}

/// A contiguous run of image tokens: one job unit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct TokenJob {
    pub token: usize,
    pub tokens: usize,
}

/// Disjoint token jobs of `block` tokens each, the last one shorter.
pub(crate) fn token_jobs(tokens: usize, block: usize) -> impl Iterator<Item = TokenJob> {
    let block = block.max(1);
    (0..tokens).step_by(block).map(move |token| TokenJob {
        token,
        tokens: (tokens - token).min(block),
    })
}

/// Disjoint attention jobs: one head each, over the whole token range.
///
/// A head is the unit because its transposed key panel is what the score leaf
/// reads: building that panel once per head and folding its queries in
/// [`QUERY_BLOCK`]-sized tiles keeps the transposition off the inner loop.
/// Every head writes its own channel range, so the jobs write disjoint output.
pub(crate) fn head_jobs() -> std::ops::Range<usize> {
    0..N_EMBD / D_HEAD
}

/// One head's keys, transposed so a `KEY_BLOCK` of keys is one vector load.
pub(crate) struct KeyPanel {
    /// `data[d * stride + j]` is the `d` operand of key `j`.
    data: Vec<f32>,
    stride: usize,
    patches: usize,
}

impl KeyPanel {
    /// Transpose one head of `key`; the tail is zero so every block load of
    /// `KEY_BLOCK` keys stays inside the buffer.
    pub(crate) fn build(key: &[f32], patches: usize, head: usize) -> Self {
        let stride = patches.next_multiple_of(KEY_BLOCK);
        let mut data = vec![0f32; D_HEAD * stride];
        for j in 0..patches {
            let source = &key[j * N_EMBD + head * D_HEAD..][..D_HEAD];
            for (d, value) in source.iter().enumerate() {
                data[d * stride + j] = *value;
            }
        }
        Self {
            data,
            stride,
            patches,
        }
    }
}

/// A row-major matrix of `rows` output rows of `cols` F16 operands, packed into
/// immutable 16-channel panels.
///
/// GGML stores dimension zero contiguously, so a `[cols, rows]` tensor is
/// already one `cols`-wide row per output. Packing is the only transposition;
/// the verified snapshot those rows were read from can be released afterwards.
pub(crate) struct PackedMatrix {
    data: Vec<u16>,
    rows: usize,
    cols: usize,
}

impl PackedMatrix {
    /// Pack `rows` output rows of `cols` little-endian F16 operands. Lanes past
    /// `rows` in the last panel are zero padding and are never stored.
    pub(crate) fn pack_f16_le(cols: usize, rows: usize, bytes: &[u8]) -> Result<Self, VisionError> {
        let elements = cols
            .checked_mul(rows)
            .filter(|&count| count > 0)
            .ok_or_else(|| VisionError::Asset(format!("empty {rows}x{cols} projection")))?;
        if bytes.len() != elements * 2 {
            return Err(VisionError::Asset(format!(
                "{rows}x{cols} projection is {} bytes, expected {}",
                bytes.len(),
                elements * 2
            )));
        }
        let mut data = vec![0u16; rows.div_ceil(PANEL) * cols * PANEL];
        for panel in 0..rows.div_ceil(PANEL) {
            let first = panel * PANEL;
            let lanes = rows.saturating_sub(first).min(PANEL);
            for lane in 0..lanes {
                for k in 0..cols {
                    let at = ((first + lane) * cols + k) * 2;
                    data[(panel * cols + k) * PANEL + lane] =
                        u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                }
            }
        }
        Ok(Self { data, rows, cols })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    fn panels(&self) -> usize {
        self.rows.div_ceil(PANEL)
    }

    fn panel(&self, panel: usize) -> &[u16] {
        &self.data[panel * self.cols * PANEL..][..self.cols * PANEL]
    }

    /// `out[row * out_stride + token] = W[row] . x[token]` for every output row
    /// and the `tokens` input rows of `x`.
    ///
    /// `x` holds `tokens * cols` values in token-major order. `out` is one
    /// [`Layout::job`] slice and must reach its last written element.
    pub(crate) fn gemm(
        &self,
        isa: Isa,
        x: &[f32],
        tokens: usize,
        out: &mut [f32],
        out_stride: usize,
        layout: Layout,
    ) -> Result<(), VisionError> {
        if tokens == 0 || x.len() != tokens * self.cols {
            return Err(VisionError::Tensor(format!(
                "projection operand is {} values for {tokens} rows of {}",
                x.len(),
                self.cols
            )));
        }
        let (needed, minimum) = match layout {
            Layout::TokenMajor => ((tokens - 1) * out_stride + self.rows, self.rows),
            Layout::RowMajor => ((self.rows - 1) * out_stride + tokens, tokens),
        };
        if out.len() < needed || out_stride < minimum {
            return Err(VisionError::Tensor(format!(
                "projection output is {} values at stride {out_stride}, {needed} needed",
                out.len()
            )));
        }
        for index in 0..self.panels() {
            let first = index * PANEL;
            let panel = Panel {
                operand: self.panel(index),
                cols: self.cols,
                stride: out_stride,
                layout,
                first,
                lanes: (self.rows - first).min(PANEL),
            };
            for job in token_jobs(tokens, TILE) {
                let input = &x[job.token * self.cols..][..job.tokens * self.cols];
                match isa {
                    Isa::Portable => tile_portable(&panel, input, job, out),
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    // Safety: `Isa::Avx2` is only produced by `detect`, which
                    // requires AVX2, FMA and F16C on this CPU; the panel, the
                    // input rows and the output extent were checked above.
                    Isa::Avx2 => unsafe {
                        // Select a fixed trip count outside the inner K loop.
                        match job.tokens {
                            1 => tile_avx2::<1>(&panel, input, job.token, out),
                            2 => tile_avx2::<2>(&panel, input, job.token, out),
                            3 => tile_avx2::<3>(&panel, input, job.token, out),
                            TILE => tile_avx2::<TILE>(&panel, input, job.token, out),
                            _ => unreachable!("projection tile extent"),
                        }
                    },
                    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                    Isa::Avx2 => unreachable!("the portable leaf serves this target"),
                }
            }
        }
        Ok(())
    }
}

/// Immutable geometry of one panel step: the panel's operands and where its
/// output channels go inside the job slice.
struct Panel<'a> {
    operand: &'a [u16],
    /// Input width of one output row, which is the panel's column count.
    cols: usize,
    /// Stride of one output row in the job slice.
    stride: usize,
    layout: Layout,
    /// First output channel of the panel and how many channels it holds.
    first: usize,
    lanes: usize,
}

fn at(layout: Layout, stride: usize, row: usize, token: usize) -> usize {
    match layout {
        Layout::TokenMajor => token * stride + row,
        Layout::RowMajor => row * stride + token,
    }
}

/// Portable panel step: F16 operands decoded exactly, `f32` accumulation, one
/// accumulator per output channel and token.
fn tile_portable(panel: &Panel<'_>, x: &[f32], job: TokenJob, out: &mut [f32]) {
    let &Panel {
        operand,
        cols,
        stride,
        layout,
        first,
        lanes,
    } = panel;
    let mut acc = [[0f32; PANEL]; TILE];
    for k in 0..cols {
        let column = &operand[k * PANEL..][..lanes];
        for (token, row) in acc.iter_mut().enumerate().take(job.tokens) {
            let scalar = x[token * cols + k];
            for (lane, weight) in column.iter().enumerate() {
                row[lane] += half::to_f32(*weight) * scalar;
            }
        }
    }
    for token in 0..job.tokens {
        for lane in 0..lanes {
            out[at(layout, stride, first + lane, job.token + token)] = acc[token][lane];
        }
    }
}

/// AVX2/FMA/F16C panel step: two 8-lane weight rows per decoded panel, one
/// accumulator per 8-lane group and token.
///
/// # Safety
///
/// The caller must have detected AVX2, FMA and F16C on this CPU and pass the
/// checked operand geometry: `operand` is `cols * PANEL` values, `x` is
/// `tokens * cols` values, and `out` holds every element of [`at`] for the
/// given rows, tokens, stride and layout. Unaligned accesses carry no further
/// requirement.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_avx2<const TOKENS: usize>(
    panel: &Panel<'_>,
    x: &[f32],
    first_token: usize,
    out: &mut [f32],
) {
    let &Panel {
        operand,
        cols,
        stride,
        layout,
        first,
        lanes,
    } = panel;
    use std::arch::x86_64::*;
    let mut scratch = [0f32; 8];
    // Safety: `operand` holds `cols * PANEL` values, so every 8-lane load at
    // `k * PANEL` with `k < cols` stays inside it.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); 2]; TOKENS];
        for k in 0..cols {
            let base = operand.as_ptr().add(k * PANEL);
            let low = _mm256_cvtph_ps(_mm_loadu_si128(base.cast()));
            let high = _mm256_cvtph_ps(_mm_loadu_si128(base.add(8).cast()));
            for (token, groups) in acc.iter_mut().enumerate() {
                let scalar = _mm256_broadcast_ss(&*x.as_ptr().add(token * cols + k));
                groups[0] = _mm256_fmadd_ps(low, scalar, groups[0]);
                groups[1] = _mm256_fmadd_ps(high, scalar, groups[1]);
            }
        }
        for (token, groups) in acc.iter().enumerate() {
            for (group, value) in groups.iter().enumerate() {
                let row = first + group * 8;
                let count = (first + lanes).saturating_sub(row).min(8);
                if count == 0 {
                    break;
                }
                if count == 8 && layout == Layout::TokenMajor {
                    let target = out
                        .as_mut_ptr()
                        .add(at(layout, stride, row, first_token + token));
                    _mm256_storeu_ps(target, *value);
                    continue;
                }
                _mm256_storeu_ps(scratch.as_mut_ptr(), *value);
                for (lane, value) in scratch.iter().take(count).enumerate() {
                    out[at(layout, stride, row + lane, first_token + token)] = *value;
                }
            }
        }
    }
}

/// Record the unscaled query-key scores of one query block:
/// `sink[q * patches + k] = Q[block.token + q] . K[k]` for one head, without the
/// `1 / sqrt(d_head)` factor the reference applies inside the softmax.
///
/// This is the score half of attention; [`attend`] folds the recorded block.
/// `patches` and `block.tokens` must be multiples of [`QUERY_TILE`], which the
/// pinned preprocessing guarantees: `patches_x` and `patches_y` are even.
pub(crate) fn scores(
    isa: Isa,
    query: &[f32],
    keys: &KeyPanel,
    head: usize,
    block: TokenJob,
    sink: &mut [f32],
) -> Result<(), VisionError> {
    let patches = keys.patches;
    check_tiles(patches, head, block)?;
    if query.len() != patches * N_EMBD {
        return Err(VisionError::Tensor(format!(
            "attention query is {} values for {patches} patches",
            query.len()
        )));
    }
    if sink.len() != block.tokens * patches {
        return Err(VisionError::Tensor(format!(
            "attention score sink is {} values for {} queries of {patches}",
            sink.len(),
            block.tokens
        )));
    }
    for tile in token_jobs(block.tokens, QUERY_TILE) {
        let first = block.token + tile.token;
        let target = &mut sink[tile.token * patches..][..tile.tokens * patches];
        match isa {
            Isa::Portable => scores_portable(query, keys, head, first, patches, target),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // Safety: `Isa::Avx2` is only produced by `detect`, which requires
            // AVX2, FMA and F16C on this CPU; `check_tiles` bounds every query
            // row, key block and sink row read below.
            Isa::Avx2 => unsafe { scores_avx2(query, keys, head, first, patches, target) },
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            Isa::Avx2 => unreachable!("the portable leaf serves this target"),
        }
    }
    Ok(())
}

/// Portable score tile: four independent `f32` chains per query row.
fn scores_portable(
    query: &[f32],
    keys: &KeyPanel,
    head: usize,
    first: usize,
    patches: usize,
    out: &mut [f32],
) {
    for q in 0..QUERY_TILE {
        let source = &query[(first + q) * N_EMBD + head * D_HEAD..][..D_HEAD];
        let target = &mut out[q * patches..][..patches];
        for (key, score) in target.iter_mut().enumerate() {
            let mut lanes = [0f32; 4];
            for (lane, chain) in lanes.iter_mut().enumerate() {
                for d in (lane..D_HEAD).step_by(4) {
                    *chain += source[d] * keys.data[d * keys.stride + key];
                }
            }
            *score = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        }
    }
}

/// AVX2 score tile: the key block is the vector lane, so the reduction over
/// `d_head` needs no horizontal sum.
///
/// # Safety
///
/// The caller must have detected AVX2, FMA and F16C on this CPU and pass the
/// checked geometry of [`scores`]: `query` holds `patches * N_EMBD` values,
/// `first + QUERY_TILE <= patches`, the key panel stride is a multiple of
/// [`KEY_BLOCK`], and `out` holds `QUERY_TILE * patches` values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scores_avx2(
    query: &[f32],
    keys: &KeyPanel,
    head: usize,
    first: usize,
    patches: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut scratch = [0f32; 8];
    // Safety: the key panel and `out` extents are the ones the caller checked;
    // every 8-lane load sits at `d * stride + k0` with `k0 + KEY_BLOCK <=
    // stride`, and every store is a sub-slice of one `patches`-wide row.
    unsafe {
        for k0 in (0..patches).step_by(KEY_BLOCK) {
            let keys_here = (patches - k0).min(KEY_BLOCK);
            let mut acc = [[_mm256_setzero_ps(); 2]; QUERY_TILE];
            for d in 0..D_HEAD {
                let panel = keys.data.as_ptr().add(d * keys.stride + k0);
                let low = _mm256_loadu_ps(panel);
                let high = _mm256_loadu_ps(panel.add(8));
                for (q, groups) in acc.iter_mut().enumerate() {
                    let value = query.as_ptr().add((first + q) * N_EMBD + head * D_HEAD + d);
                    let scalar = _mm256_broadcast_ss(&*value);
                    groups[0] = _mm256_fmadd_ps(low, scalar, groups[0]);
                    groups[1] = _mm256_fmadd_ps(high, scalar, groups[1]);
                }
            }
            for (q, groups) in acc.iter().enumerate() {
                let target = out.as_mut_ptr().add(q * patches + k0);
                for (group, value) in groups.iter().enumerate() {
                    let start = group * 8;
                    let count = keys_here.saturating_sub(start).min(8);
                    if count == 0 {
                        break;
                    }
                    _mm256_storeu_ps(scratch.as_mut_ptr(), *value);
                    std::ptr::copy_nonoverlapping(scratch.as_ptr(), target.add(start), count);
                }
            }
        }
    }
}

/// Fold one recorded or reference-substituted score block into a running online
/// softmax and add its weighted values:
/// `out[q * D_HEAD + d] = sum over keys of softmax(Q[block.token + q] . K /
/// sqrt(d_head)) * V[k][d]` for one head, normalized.
pub(crate) fn attend(
    isa: Isa,
    recorded: &[f32],
    value: &[f32],
    patches: usize,
    head: usize,
    block: TokenJob,
    out: &mut [f32],
) -> Result<(), VisionError> {
    check_attention(recorded, value, patches, head, block, out.len())?;
    let mut online = Online::new();
    for tile in token_jobs(block.tokens, QUERY_TILE) {
        online.clear();
        for k0 in (0..patches).step_by(KEY_BLOCK) {
            let kn = (patches - k0).min(KEY_BLOCK);
            online.fold(
                isa,
                &Weights {
                    rows: &recorded[tile.token * patches..],
                    stride: patches,
                    k0,
                    kn,
                },
                value,
                head,
            );
        }
        let target = &mut out[tile.token * D_HEAD..][..tile.tokens * D_HEAD];
        online.finish(target);
    }
    Ok(())
}

/// The same weighted values from already normalized weights, for a replay that
/// substituted the softmax tensor itself.
pub(crate) fn attend_normalized(
    isa: Isa,
    weights: &[f32],
    value: &[f32],
    patches: usize,
    head: usize,
    block: TokenJob,
    out: &mut [f32],
) -> Result<(), VisionError> {
    check_attention(weights, value, patches, head, block, out.len())?;
    for tile in token_jobs(block.tokens, QUERY_TILE) {
        let target = &mut out[tile.token * D_HEAD..][..tile.tokens * D_HEAD];
        target.fill(0.0);
        for k0 in (0..patches).step_by(KEY_BLOCK) {
            let kn = (patches - k0).min(KEY_BLOCK);
            mix(
                isa,
                &Weights {
                    rows: &weights[tile.token * patches..],
                    stride: patches,
                    k0,
                    kn,
                },
                value,
                head,
                target,
            );
        }
    }
    Ok(())
}

/// Whole query tiles of a valid head: the geometry every attention leaf needs.
fn check_tiles(patches: usize, head: usize, block: TokenJob) -> Result<(), VisionError> {
    if head * D_HEAD + D_HEAD > N_EMBD {
        return Err(VisionError::Tensor(format!(
            "attention head {head} is out of range"
        )));
    }
    if patches == 0 || !patches.is_multiple_of(QUERY_TILE) {
        return Err(VisionError::Tensor(format!(
            "{patches} patches do not form whole query tiles"
        )));
    }
    if block.tokens == 0
        || !block.tokens.is_multiple_of(QUERY_TILE)
        || block.token + block.tokens > patches
    {
        return Err(VisionError::Tensor(format!(
            "attention block {}..{} is not whole query tiles of {patches}",
            block.token,
            block.token + block.tokens
        )));
    }
    Ok(())
}

fn check_attention(
    recorded: &[f32],
    value: &[f32],
    patches: usize,
    head: usize,
    block: TokenJob,
    out: usize,
) -> Result<(), VisionError> {
    check_tiles(patches, head, block)?;
    if recorded.len() != block.tokens * patches {
        return Err(VisionError::Tensor(format!(
            "attention scores are {} values for {} queries of {patches}",
            recorded.len(),
            block.tokens
        )));
    }
    if value.len() != patches * N_EMBD {
        return Err(VisionError::Tensor(format!(
            "attention value is {} values for {patches} patches",
            value.len()
        )));
    }
    if out != block.tokens * D_HEAD {
        return Err(VisionError::Tensor(format!(
            "attention output is {out} values for {} queries",
            block.tokens
        )));
    }
    Ok(())
}

/// Running state of one query tile: the maximum, the normalizer, the weighted
/// value sum, and the folded weights of the current key block.
struct Online {
    max: [f32; QUERY_TILE],
    sum: [f32; QUERY_TILE],
    out: [f32; QUERY_TILE * D_HEAD],
    weights: [f32; QUERY_TILE * KEY_BLOCK],
}

impl Online {
    fn new() -> Self {
        Self {
            max: [f32::NEG_INFINITY; QUERY_TILE],
            sum: [0.0; QUERY_TILE],
            out: [0.0; QUERY_TILE * D_HEAD],
            weights: [0.0; QUERY_TILE * KEY_BLOCK],
        }
    }

    fn clear(&mut self) {
        self.max = [f32::NEG_INFINITY; QUERY_TILE];
        self.sum = [0.0; QUERY_TILE];
        self.out = [0.0; QUERY_TILE * D_HEAD];
    }

    /// Fold one block of keys for every query in the tile.
    fn fold(&mut self, isa: Isa, block: &Weights<'_>, value: &[f32], head: usize) {
        let &Weights {
            rows,
            stride,
            k0,
            kn,
        } = block;
        let scale = 1.0 / (D_HEAD as f32).sqrt();
        for q in 0..QUERY_TILE {
            let row = &rows[q * stride + k0..][..kn];
            let block_max = row
                .iter()
                .fold(f32::NEG_INFINITY, |max, score| max.max(score * scale));
            if block_max > self.max[q] {
                // A later block raised the maximum, so the sums so far are
                // rescaled. The first block meets `-inf`, whose factor is zero,
                // and there is nothing accumulated to rescale.
                let factor = (self.max[q] - block_max).exp();
                if factor != 1.0 {
                    for d in 0..D_HEAD {
                        self.out[q * D_HEAD + d] *= factor;
                    }
                    self.sum[q] *= factor;
                }
                self.max[q] = block_max;
            }
            let max = self.max[q];
            for (j, score) in row.iter().enumerate() {
                let weight = (score * scale - max).exp();
                self.sum[q] += weight;
                self.weights[q * kn + j] = weight;
            }
        }
        mix(
            isa,
            &Weights {
                rows: &self.weights,
                stride: kn,
                k0: 0,
                kn,
            },
            &value[k0 * N_EMBD..],
            head,
            &mut self.out,
        );
    }

    /// Divide by the normalizer and publish one query tile.
    fn finish(&self, out: &mut [f32]) {
        for (q, target) in out.chunks_exact_mut(D_HEAD).enumerate() {
            let inverse = 1.0 / self.sum[q];
            for (slot, value) in target.iter_mut().zip(&self.out[q * D_HEAD..][..D_HEAD]) {
                *slot = *value * inverse;
            }
        }
    }
}

/// One block of attention weights: `rows[q * stride + k0 + j]` is the weight of
/// key `k0 + j` for query `q` of the tile.
struct Weights<'a> {
    rows: &'a [f32],
    stride: usize,
    k0: usize,
    kn: usize,
}

/// `out[q][d] += sum over the block of weights[q][j] * V[k0 + j][d]` for one
/// query tile.
fn mix(isa: Isa, block: &Weights<'_>, value: &[f32], head: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), QUERY_TILE * D_HEAD);
    match isa {
        Isa::Portable => mix_portable(block, value, head, out),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // Safety: `Isa::Avx2` is only produced by `detect`, which requires AVX2,
        // FMA and F16C on this CPU; `out` is one checked query tile and every
        // weight and value read is inside the block its caller validated.
        Isa::Avx2 => unsafe { mix_avx2(block, value, head, out) },
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        Isa::Avx2 => unreachable!("the portable leaf serves this target"),
    }
}

fn mix_portable(block: &Weights<'_>, value: &[f32], head: usize, out: &mut [f32]) {
    let &Weights {
        rows: weights,
        stride,
        k0,
        kn,
    } = block;
    for q in 0..QUERY_TILE {
        let row = &mut out[q * D_HEAD..][..D_HEAD];
        for j in 0..kn {
            let weight = weights[q * stride + k0 + j];
            let source = &value[(k0 + j) * N_EMBD + head * D_HEAD..][..D_HEAD];
            for (slot, value) in row.iter_mut().zip(source) {
                *slot += weight * value;
            }
        }
    }
}

/// AVX2 value mix: eight `d_head` lanes per vector, one broadcast weight.
///
/// # Safety
///
/// The caller must have detected AVX2, FMA and F16C on this CPU and pass one
/// checked query tile: `out` is `QUERY_TILE * D_HEAD` values, `weights` holds
/// `QUERY_TILE` rows of `stride` with `k0 + kn <= stride`, and every value read
/// is inside the `patches * N_EMBD` operand the caller validated.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mix_avx2(block: &Weights<'_>, value: &[f32], head: usize, out: &mut [f32]) {
    let &Weights {
        rows: weights,
        stride,
        k0,
        kn,
    } = block;
    use std::arch::x86_64::*;
    for group in 0..D_HEAD / 8 {
        let mut acc = [_mm256_setzero_ps(); QUERY_TILE];
        // Safety: one 8-lane group per query inside the checked tile.
        unsafe {
            for (q, lane) in acc.iter_mut().enumerate() {
                *lane = _mm256_loadu_ps(out.as_ptr().add(q * D_HEAD + group * 8));
            }
            for j in 0..kn {
                let source = _mm256_loadu_ps(
                    value
                        .as_ptr()
                        .add((k0 + j) * N_EMBD + head * D_HEAD + group * 8),
                );
                for (q, lane) in acc.iter_mut().enumerate() {
                    let weight = _mm256_broadcast_ss(&*weights.as_ptr().add(q * stride + k0 + j));
                    *lane = _mm256_fmadd_ps(weight, source, *lane);
                }
            }
            for (q, lane) in acc.iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add(q * D_HEAD + group * 8), *lane);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Operands small enough that every product and every partial sum is exact
    /// in `f32`, so both paths and a `f64` reference agree bit for bit.
    fn operand_weight(row: usize, k: usize) -> f32 {
        ((row as i32 * 5 + k as i32 * 3) % 11 - 5) as f32 * 0.5
    }

    fn operand_input(token: usize, k: usize) -> f32 {
        ((token as i32 * 7 + k as i32 * 2) % 9 - 4) as f32 * 0.25
    }

    fn packed(rows: usize, cols: usize) -> (PackedMatrix, Vec<f32>, Vec<u8>) {
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        let mut decoded = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for k in 0..cols {
                let bits = half::to_bits(operand_weight(row, k));
                decoded.push(half::to_f32(bits));
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let matrix = PackedMatrix::pack_f16_le(cols, rows, &bytes).unwrap();
        (matrix, decoded, bytes)
    }

    fn operands(rows: usize, cols: usize, tokens: usize) -> (PackedMatrix, Vec<f32>, Vec<f32>) {
        let (matrix, weights, _) = packed(rows, cols);
        let mut input = vec![0f32; tokens * cols];
        for token in 0..tokens {
            for k in 0..cols {
                input[token * cols + k] = half::to_f32(half::to_bits(operand_input(token, k)));
            }
        }
        (matrix, weights, input)
    }

    #[test]
    fn packing_keeps_every_f16_operand_in_panel_order() {
        let (rows, cols) = (40, 19);
        let (matrix, _, bytes) = packed(rows, cols);
        assert_eq!((matrix.rows(), matrix.cols()), (rows, cols));
        assert_eq!(matrix.panels(), rows.div_ceil(PANEL));
        for panel in 0..matrix.panels() {
            let data = matrix.panel(panel);
            assert_eq!(data.len(), cols * PANEL);
            for lane in 0..PANEL {
                let row = panel * PANEL + lane;
                for k in 0..cols {
                    let expected = match row < rows {
                        true => bytes[(row * cols + k) * 2..][..2]
                            .try_into()
                            .map(u16::from_le_bytes)
                            .unwrap(),
                        // Lanes past the last output row are padding.
                        false => 0,
                    };
                    assert_eq!(data[k * PANEL + lane], expected, "{row}x{k}");
                }
            }
        }
    }

    #[test]
    fn packing_rejects_a_wrong_source_length() {
        assert!(PackedMatrix::pack_f16_le(8, 4, &[0; 63]).is_err());
        assert!(PackedMatrix::pack_f16_le(8, 4, &[0; 65]).is_err());
        assert!(PackedMatrix::pack_f16_le(0, 4, &[]).is_err());
        assert!(PackedMatrix::pack_f16_le(8, 0, &[]).is_err());
        assert!(PackedMatrix::pack_f16_le(8, 4, &[0; 64]).is_ok());
    }

    #[test]
    fn token_jobs_partition_every_token_once() {
        for (tokens, block) in [(0, 4), (1, 4), (4, 4), (5, 4), (9, 2), (17, 5), (8, 64)] {
            let jobs: Vec<TokenJob> = token_jobs(tokens, block).collect();
            assert_eq!(jobs.iter().map(|job| job.tokens).sum::<usize>(), tokens);
            let mut next = 0;
            for job in jobs {
                assert_eq!(job.token, next);
                assert!(job.tokens > 0 && job.tokens <= block.max(1));
                next += job.tokens;
            }
        }
    }

    /// Both layouts, both paths and every tail shape: `f64` values from the same
    /// decoded F16 operands.
    #[test]
    fn gemm_matches_an_f64_reference_in_both_layouts() {
        for (rows, cols) in [(1, 1), (3, 5), (PANEL, 8), (40, 19), (37, 24)] {
            for tokens in [1, 2, 3, 4, 5, 9] {
                let (matrix, weights, input) = operands(rows, cols, tokens);
                for layout in [Layout::TokenMajor, Layout::RowMajor] {
                    let stride = match layout {
                        Layout::TokenMajor => rows,
                        Layout::RowMajor => tokens,
                    };
                    let mut portable = vec![f32::NAN; rows * tokens];
                    matrix
                        .gemm(Isa::Portable, &input, tokens, &mut portable, stride, layout)
                        .unwrap();
                    let mut fast = vec![f32::NAN; rows * tokens];
                    matrix
                        .gemm(Isa::detect(), &input, tokens, &mut fast, stride, layout)
                        .unwrap();
                    assert_eq!(portable, fast, "{rows}x{cols} {tokens} {layout:?}");
                    for row in 0..rows {
                        for token in 0..tokens {
                            let mut expected = 0f64;
                            for k in 0..cols {
                                expected += f64::from(weights[row * cols + k])
                                    * f64::from(input[token * cols + k]);
                            }
                            assert_eq!(
                                portable[at(layout, stride, row, token)],
                                expected as f32,
                                "{rows}x{cols} token {token} row {row} {layout:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A pool runs the token jobs separately; the result is the serial run, in
    /// either layout.
    #[test]
    fn split_token_jobs_reproduce_the_serial_run() {
        let (rows, cols, tokens) = (40, 19, 13);
        let (matrix, _, input) = operands(rows, cols, tokens);
        for layout in [Layout::TokenMajor, Layout::RowMajor] {
            let stride = match layout {
                Layout::TokenMajor => rows,
                Layout::RowMajor => tokens,
            };
            for isa in [Isa::Portable, Isa::detect()] {
                let mut serial = vec![f32::NAN; rows * tokens];
                matrix
                    .gemm(isa, &input, tokens, &mut serial, stride, layout)
                    .unwrap();
                let mut split = vec![f32::NAN; rows * tokens];
                for job in token_jobs(tokens, TILE) {
                    let operand = &input[job.token * cols..][..job.tokens * cols];
                    let (out, stride) = layout.job(&mut split, rows, tokens, job);
                    matrix
                        .gemm(isa, operand, job.tokens, out, stride, layout)
                        .unwrap();
                }
                assert_eq!(serial, split, "{layout:?} {isa:?}");
            }
        }
    }

    #[test]
    fn gemm_rejects_a_mismatched_operand_or_output() {
        let (matrix, _, input) = operands(8, 8, 2);
        let mut out = vec![0f32; 16];
        let ok = |out: &mut [f32], tokens, x: &[f32]| {
            matrix.gemm(Isa::Portable, x, tokens, out, 8, Layout::TokenMajor)
        };
        assert!(ok(&mut out, 3, &input).is_err());
        assert!(ok(&mut out, 2, &input[..8]).is_err());
        assert!(ok(&mut out[..8], 2, &input).is_err());
        assert!(ok(&mut out, 0, &input).is_err());
        assert!(ok(&mut out, 2, &input).is_ok());
    }

    /// One head of a synthetic tower with operands small enough that only the
    /// softmax introduces rounding.
    struct Head {
        patches: usize,
        query: Vec<f32>,
        key: Vec<f32>,
        value: Vec<f32>,
        head: usize,
    }

    impl Head {
        fn new(patches: usize, head: usize, peak_at: usize) -> Self {
            let mut query = vec![0f32; patches * N_EMBD];
            let mut key = vec![0f32; patches * N_EMBD];
            let mut value = vec![0f32; patches * N_EMBD];
            for token in 0..patches {
                for d in 0..D_HEAD {
                    let at = token * N_EMBD + head * D_HEAD + d;
                    query[at] = half::to_f32(half::to_bits(((token + d) % 5) as f32 * 0.25));
                    key[at] = half::to_f32(half::to_bits(((2 * token + d) % 7) as f32 * 0.25));
                    // The period must not divide KEY_BLOCK: a mix that reads
                    // all tiles from V[0..KEY_BLOCK] must fail this fixture.
                    value[at] = ((token * 3 + d) % 11) as f32 * 0.125;
                }
            }
            // Give one key a dominant score so the running maximum moves late.
            if peak_at < patches {
                for d in 0..D_HEAD {
                    key[peak_at * N_EMBD + head * D_HEAD + d] = 8.0;
                }
            }
            Self {
                patches,
                query,
                key,
                value,
                head,
            }
        }

        fn records(&self, isa: Isa, block: TokenJob) -> Vec<f32> {
            let keys = KeyPanel::build(&self.key, self.patches, self.head);
            let mut sink = vec![0f32; block.tokens * self.patches];
            scores(isa, &self.query, &keys, self.head, block, &mut sink).unwrap();
            sink
        }

        fn attend(&self, isa: Isa, recorded: &[f32], block: TokenJob) -> Vec<f32> {
            let mut out = vec![0f32; block.tokens * D_HEAD];
            self::attend(
                isa,
                recorded,
                &self.value,
                self.patches,
                self.head,
                block,
                &mut out,
            )
            .unwrap();
            out
        }

        /// Independent `f64` reference: full-row softmax then weighted values.
        fn reference(&self, block: TokenJob) -> Vec<f32> {
            let scale = 1.0 / f64::from(D_HEAD as f32).sqrt();
            let mut out = vec![0f32; block.tokens * D_HEAD];
            for query in 0..block.tokens {
                let token = block.token + query;
                let mut scores = vec![0f64; self.patches];
                for (key, score) in scores.iter_mut().enumerate() {
                    let mut sum = 0f64;
                    for d in 0..D_HEAD {
                        sum += f64::from(self.query[token * N_EMBD + self.head * D_HEAD + d])
                            * f64::from(self.key[key * N_EMBD + self.head * D_HEAD + d]);
                    }
                    *score = sum * scale;
                }
                let max = scores.iter().fold(f64::NEG_INFINITY, |max, s| max.max(*s));
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..D_HEAD {
                    let mut sum = 0f64;
                    for (key, weight) in weights.iter().enumerate() {
                        sum +=
                            weight * f64::from(self.value[key * N_EMBD + self.head * D_HEAD + d]);
                    }
                    out[query * D_HEAD + d] = (sum / total) as f32;
                }
            }
            out
        }
    }

    fn relative(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        let (mut error, mut magnitude) = (0f64, 0f64);
        for (a, b) in left.iter().zip(right) {
            error += (f64::from(*a) - f64::from(*b)).powi(2);
            magnitude += f64::from(*b).powi(2);
        }
        (error / magnitude.max(f64::MIN_POSITIVE)).sqrt() as f32
    }

    /// Key tails, a late maximum, both paths, against the `f64` reference.
    #[test]
    fn online_attention_matches_a_full_row_softmax() {
        for patches in [4, 8, 12, 20, 68] {
            for peak_at in [0, 3, patches - 1, patches] {
                let tower = Head::new(patches, 3, peak_at);
                for block in token_jobs(patches, QUERY_BLOCK) {
                    let expected = tower.reference(block);
                    for isa in [Isa::Portable, Isa::detect()] {
                        let recorded = tower.records(isa, block);
                        let produced = tower.attend(isa, &recorded, block);
                        let error = relative(&produced, &expected);
                        assert!(
                            error < 2e-6,
                            "{patches} patches, peak {peak_at}, {isa:?}: {error:.3e}"
                        );
                    }
                }
            }
        }
    }

    /// The portable fallback and the AVX2 leaf agree on every shape, including a
    /// key tail and a maximum that appears in the last block.
    #[test]
    fn fast_and_portable_attention_paths_agree() {
        let isa = Isa::detect();
        for patches in [4, 8, 12, 20, 68] {
            let tower = Head::new(patches, 5, patches - 1);
            for block in token_jobs(patches, QUERY_BLOCK) {
                let portable =
                    tower.attend(Isa::Portable, &tower.records(Isa::Portable, block), block);
                let fast = tower.attend(isa, &tower.records(isa, block), block);
                let error = relative(&fast, &portable);
                assert!(error < 2e-6, "{patches} patches: {error:.3e}");
            }
        }
    }

    /// Score tiles are the raw dot products the reference names `kq`; the
    /// softmax scale is applied when the block is folded.
    #[test]
    fn recorded_scores_are_unscaled_dot_products() {
        let (patches, head) = (8, 1);
        let tower = Head::new(patches, head, patches);
        let block = TokenJob {
            token: 0,
            tokens: patches,
        };
        for isa in [Isa::Portable, Isa::detect()] {
            let recorded = tower.records(isa, block);
            for query in [0, 3, 7] {
                for key in [0, 2, 5] {
                    let mut expected = 0f64;
                    for d in 0..D_HEAD {
                        expected += f64::from(tower.query[query * N_EMBD + head * D_HEAD + d])
                            * f64::from(tower.key[key * N_EMBD + head * D_HEAD + d]);
                    }
                    let produced = f64::from(recorded[query * patches + key]);
                    assert!(
                        (produced - expected).abs() < 1e-4,
                        "query {query} key {key}: {produced} vs {expected}"
                    );
                }
            }
        }
    }

    /// A replay that substituted the softmax tensor mixes the normalized weights
    /// directly and lands on the same values as the online fold.
    #[test]
    fn normalized_weights_reproduce_the_online_result() {
        let patches = 12;
        let tower = Head::new(patches, 7, 5);
        let block = TokenJob {
            token: 0,
            tokens: patches,
        };
        for isa in [Isa::Portable, Isa::detect()] {
            let recorded = tower.records(isa, block);
            let online = tower.attend(isa, &recorded, block);
            let scale = 1.0 / (D_HEAD as f32).sqrt();
            let mut weights = recorded.clone();
            for row in weights.chunks_exact_mut(patches) {
                let max = row
                    .iter()
                    .fold(f32::NEG_INFINITY, |max, s| max.max(s * scale));
                let mut sum = 0f32;
                for value in row.iter_mut() {
                    *value = (*value * scale - max).exp();
                    sum += *value;
                }
                for value in row.iter_mut() {
                    *value /= sum;
                }
            }
            let mut out = vec![0f32; patches * D_HEAD];
            attend_normalized(
                isa,
                &weights,
                &tower.value,
                patches,
                tower.head,
                block,
                &mut out,
            )
            .unwrap();
            let error = relative(&out, &online);
            assert!(error < 2e-6, "{isa:?}: {error:.3e}");
        }
    }

    #[test]
    fn attention_rejects_a_partial_tile_or_wrong_operand() {
        let tower = Head::new(8, 0, 8);
        let keys = KeyPanel::build(&tower.key, 8, 0);
        assert_eq!(keys.stride, 16);
        let mut sink = vec![0f32; 32];
        let job = |token, tokens| TokenJob { token, tokens };
        assert!(scores(Isa::Portable, &tower.query, &keys, 0, job(0, 4), &mut sink).is_ok());
        // A later block of whole tiles is fine; a block that is not, is not.
        assert!(scores(Isa::Portable, &tower.query, &keys, 0, job(4, 4), &mut sink).is_ok());
        assert!(scores(Isa::Portable, &tower.query, &keys, 0, job(0, 6), &mut sink).is_err());
        assert!(scores(Isa::Portable, &tower.query, &keys, 0, job(4, 8), &mut sink).is_err());
        // A sink of the wrong size, and an operand of the wrong size.
        assert!(
            scores(
                Isa::Portable,
                &tower.query,
                &keys,
                0,
                job(0, 4),
                &mut sink[..16]
            )
            .is_err()
        );
        assert!(
            scores(
                Isa::Portable,
                &tower.query[..N_EMBD],
                &keys,
                0,
                job(0, 4),
                &mut sink
            )
            .is_err()
        );
        // A head past the end of the channel range.
        assert!(
            scores(
                Isa::Portable,
                &tower.query,
                &keys,
                N_EMBD / D_HEAD,
                job(0, 4),
                &mut sink
            )
            .is_err()
        );
        assert_eq!(head_jobs().count(), N_EMBD / D_HEAD);
        assert_eq!(head_jobs().next(), Some(0));
    }

    #[test]
    fn detection_names_a_supported_set() {
        assert!(matches!(Isa::detect(), Isa::Portable | Isa::Avx2));
        // The fast path must be the one the differential tests compare against.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            assert_eq!(Isa::detect(), Isa::Avx2);
        }
    }
}
