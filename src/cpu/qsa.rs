//! QSA sparse attention for the full-attention layers: one causal step of block selection, the
//! grouped-query attention over the cells it keeps, and the sigmoid gate (DEV-02).
//!
//! This file starts after the layer's projections and ends before the output projection: it takes
//! the fused query|gate row, the K and V rows, the indexer's query and raw key rows and the four
//! norm weights, and returns the gated context `query_heads * head_width` wide. Packing and the
//! projection glue belong to the packed side; the V/K Hadamard rotations of the quantized-cache
//! path do not apply here, because the KV and pooled keys are f32.
//!
//! Semantics follow the qwen4exp reference:
//! - `build_qsa_sel` and `build_attn_qsa` in `qwen4exp.cpp`, with the k-pool layout in
//!   `llama-memory-hybrid-idx.cpp`: a block of `pool` cells is scored by one pooled key, the mean of
//!   its raw indexer keys, RMS-normed and rotated at the block's **first** member
//!   (`set_input_kpool` writes `npos = cells[j].first`, `kpool_build_state` marks the block by its
//!   representative). The ranking keeps the best `top_k / pool` complete blocks and always keeps the
//!   incomplete tail.
//! - `ggml_lightning_indexer` in `ops.cpp`: score = sum over indexer heads of `relu(q . k)`, scaled
//!   by `1/sqrt(index_width)`.
//! - `rotate_pairs` and `ggml_mrope_cache_init` in `ops.cpp`: split-half pairs `(i, i + rotate/2)`
//!   with `n_offset = n_dims/2`. Text-only interleaved M-RoPE (sections 11/11/10/0) carries one
//!   position in all three sections, and the fourth section has zero width, so every pair of the
//!   `rotate` slice takes the same angle: plain RoPE at `frequency_base`, base scale, no YaRN, with
//!   the reference's f32 angle recurrence.
//! - `build_layer_attn`: dense GQA at `1/sqrt(head_width)` over the kept cells, query head `h` on KV
//!   head `h / (query_heads / kv_heads)`, then `sigmoid` of the gate half of the fused projection.
//!
//! Deliberate differences from the references, all agreed with the packed side:
//! - KV rows, raw indexer keys and pooled keys stay f32. The GPU references round raw keys through
//!   F16 before pooling; that is activation quantization, which the CPU path does not do.
//! - `kept_cells` keeps whole blocks only. The Basalt reference fills a cell budget exactly, so when a
//!   step completes a block (`cells % pool == 0`) at long context it also takes the first cells of one
//!   further block; `build_qsa_sel` selects `top_k / pool` whole blocks plus the tail, which is the
//!   upstream form and the one implemented here.
//! - The incomplete tail is kept unconditionally instead of being biased by `+1e9` into the block
//!   ranking: with whole-block selection the tail is always one of the kept sets either way, so the
//!   spare key (`dead`) that the references rank in its place is not needed.

#[cfg(test)]
#[path = "qsa_checkpoint.rs"]
mod checkpoint;

/// One QSA layer's geometry and numerical constants.
///
/// Head widths are per head. `rotate` is the RoPE slice width, `frequency_base` is the base scale
/// and `epsilon` the RMS-norm epsilon, all pinned by the artifact's metadata.
pub(super) struct QsaParams {
    pub head_width: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub index_width: usize,
    pub index_heads: usize,
    pub top_k: usize,
    pub pool: usize,
    pub rotate: usize,
    pub frequency_base: f32,
    pub epsilon: f32,
}

/// The layer's projected rows for the cell at the committed length, plus the norm weights.
///
/// `q_gate` is the fused query projection, `head_width` of query followed by `head_width` of gate per
/// query head, so it is `query_heads * 2 * head_width` wide. `key` and `value` are `kv_heads` rows of
/// `head_width`. `index_key` is the raw indexer key, which is pooled as projected: it gets no norm
/// and no rotation until its block is complete. The four norm rows are one head wide each and apply
/// to every head, which is the shape the reference broadcasts.
pub(super) struct QsaInput<'a> {
    pub q_gate: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub index_query: Vec<f32>,
    pub index_key: Vec<f32>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub index_q_norm: &'a [f32],
    pub index_k_norm: &'a [f32],
}

/// The state rows one step produces, published only by [`QsaState::commit`].
pub(super) struct QsaUpdate {
    key: Vec<f32>,
    value: Vec<f32>,
    index_key: Vec<f32>,
    /// The pooled key of the block this cell completed, when it completed one.
    pooled: Option<Vec<f32>>,
    tail_first: Option<[u32; 3]>,
}

impl QsaUpdate {
    pub(super) fn slice_parts(&self) -> [&[f32]; 4] {
        [
            &self.key,
            &self.value,
            &self.index_key,
            self.pooled.as_deref().unwrap_or(&[]),
        ]
    }

    /// Restore a text-only slice after checking lengths against the bound QSA layer.
    pub(super) fn from_slice([key, value, index_key, pooled]: [Vec<f32>; 4]) -> Self {
        Self {
            key,
            value,
            index_key,
            pooled: (!pooled.is_empty()).then_some(pooled),
            tail_first: None,
        }
    }
}

#[cfg(test)]
impl QsaUpdate {
    /// K, V, pooled keys, raw keys, in f32 elements.
    pub(super) fn logical_f32_lengths(&self) -> [usize; 4] {
        [
            self.key.len(),
            self.value.len(),
            self.pooled.as_ref().map_or(0, Vec::len),
            self.index_key.len(),
        ]
    }
}

/// Common projected operands after CPU RoPE and block selection. The current
/// K/V row is still private, regardless of the consumer's residency.
struct PreparedQsa {
    query: Vec<f32>,
    gate: Vec<f32>,
    kept: Vec<usize>,
    update: QsaUpdate,
}

/// One layer's committed QSA state: the CPU-owned KV cells (empty for a
/// device-owned layer), complete pooled keys and raw keys of the incomplete block.
#[derive(Default)]
pub(super) struct QsaState {
    /// Committed cells, which is also the position of the next step.
    len: usize,
    /// `[len][kv_heads * head_width]`
    keys: Vec<f32>,
    /// `[len][kv_heads * head_width]`
    values: Vec<f32>,
    /// `[len / pool][index_width]`
    pooled: Vec<f32>,
    /// `[len % pool][index_width]`, the members of the incomplete block in order.
    tail: Vec<f32>,
    /// Actual coordinates when the current pool begins in media-mode prefill.
    tail_first: Option<[u32; 3]>,
}

/// A step's view of the KV rows: the committed cells plus the current one, which is not published
/// yet and is always the last selected cell.
struct Step<'a> {
    p: &'a QsaParams,
    keys: &'a [f32],
    values: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    pos: usize,
    query: &'a [f32],
    cells: &'a [usize],
}

impl QsaState {
    /// K, V, pooled keys, raw keys, in f32 elements.
    pub(super) fn logical_f32_lengths(&self) -> [usize; 4] {
        [
            self.keys.len(),
            self.values.len(),
            self.pooled.len(),
            self.tail.len(),
        ]
    }

    /// Runs one causal step at the committed length and returns the gated context together with the
    /// state rows to commit.
    ///
    /// Nothing is published: the returned delta is the only effect a caller can act on, and capacity
    /// is reserved before the delta exists, so `commit` cannot fail.
    pub(super) fn prepare(
        &mut self,
        p: &QsaParams,
        step: QsaInput<'_>,
    ) -> Result<(Vec<f32>, QsaUpdate), &'static str> {
        self.prepare_at(p, step, None)
    }

    pub(super) fn prepare_at(
        &mut self,
        p: &QsaParams,
        step: QsaInput<'_>,
        rotary: Option<([u32; 3], [u64; 3])>,
    ) -> Result<(Vec<f32>, QsaUpdate), &'static str> {
        let PreparedQsa {
            query,
            gate,
            kept,
            update,
        } = self.prepare_inputs(p, step, false, rotary)?;
        let step = Step {
            p,
            keys: &self.keys,
            values: &self.values,
            key: &update.key,
            value: &update.value,
            pos: self.len,
            query: &query,
            cells: &kept,
        };
        let mut out = vec![0.0f32; p.query_heads * p.head_width];
        step.context(&mut out);
        apply_gate(&mut out, &gate);
        Ok((out, update))
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn prepare_device(
        &mut self,
        p: &QsaParams,
        step: QsaInput<'_>,
        layer: usize,
        device: &mut crate::gpu_experts::QsaDevice,
    ) -> Result<(Vec<f32>, QsaUpdate), super::CpuError> {
        let PreparedQsa {
            query,
            gate,
            kept,
            mut update,
        } = self
            .prepare_inputs(p, step, true, None)
            .map_err(super::CpuError::Qsa)?;
        let mut out = device
            .prepare_layer(layer, self.len, &query, &update.key, &update.value, &kept)
            .map_err(super::CpuError::GpuQsa)?;
        super::finite(&out, "CUDA QSA context")?;
        apply_gate(&mut out, &gate);
        // The pending device row stays private until the complete CPU step
        // succeeds. This layer's host update owns only the indexer frontier.
        update.key = Vec::new();
        update.value = Vec::new();
        Ok((out, update))
    }

    fn prepare_inputs(
        &mut self,
        p: &QsaParams,
        step: QsaInput<'_>,
        device_resident: bool,
        rotary: Option<([u32; 3], [u64; 3])>,
    ) -> Result<PreparedQsa, &'static str> {
        validate(p, &step, self, device_resident)?;
        let pos = self.len;
        let cells = pos + 1;
        let completes = cells.is_multiple_of(p.pool);
        if !device_resident {
            let row = p.kv_heads * p.head_width;
            self.keys
                .try_reserve(row)
                .map_err(|_| "QSA: state capacity")?;
            self.values
                .try_reserve(row)
                .map_err(|_| "QSA: state capacity")?;
        }
        self.tail
            .try_reserve(p.index_width)
            .map_err(|_| "QSA: state capacity")?;
        if completes {
            self.pooled
                .try_reserve(p.index_width)
                .map_err(|_| "QSA: state capacity")?;
        }

        let QsaInput {
            q_gate,
            key,
            value,
            index_query,
            index_key,
            q_norm,
            k_norm,
            index_q_norm,
            index_k_norm,
        } = step;

        // The fused row splits per head into a query that is normed and rotated and a gate that is
        // not touched until it multiplies the context.
        let width = p.head_width;
        let mut query = Vec::with_capacity(p.query_heads * width);
        let mut gate = Vec::with_capacity(p.query_heads * width);
        for fused in q_gate.chunks_exact(2 * width) {
            let (q, g) = fused.split_at(width);
            query.extend_from_slice(q);
            gate.extend_from_slice(g);
        }
        // Every head takes the same norm row, as the reference broadcasts one [head_width] weight
        // over the heads; the rotation then turns every head's own row.
        let rotate = |row: &mut [f32]| match rotary {
            Some((axes, sections)) => imrope(row, p.rotate, p.frequency_base, axes, sections),
            None => rope(row, p.rotate, p.frequency_base, pos),
        };
        for head in query.chunks_exact_mut(width) {
            rms_norm(head, q_norm, p.epsilon);
            rotate(head);
        }

        let mut key = key;
        for head in key.chunks_exact_mut(width) {
            rms_norm(head, k_norm, p.epsilon);
            rotate(head);
        }

        let mut index_query = index_query;
        for head in index_query.chunks_exact_mut(p.index_width) {
            rms_norm(head, index_q_norm, p.epsilon);
            rotate(head);
        }

        // The block this cell completes is pooled from its raw members, normed and rotated at its
        // first member. The tail still holds this block's earlier members.
        let blocks = cells / p.pool;
        let first = if pos.is_multiple_of(p.pool) {
            rotary.map(|(axes, _)| axes)
        } else {
            self.tail_first
        };
        let pooled = if completes {
            let mut row = vec![0.0f32; p.index_width];
            for member in self
                .tail
                .chunks_exact(p.index_width)
                .chain(std::iter::once(index_key.as_slice()))
            {
                for (sum, &v) in row.iter_mut().zip(member) {
                    *sum += v;
                }
            }
            let inv = 1.0 / p.pool as f32;
            row.iter_mut().for_each(|v| *v *= inv);
            rms_norm(&mut row, index_k_norm, p.epsilon);
            if let (Some(axes), Some((_, sections))) = (first, rotary) {
                imrope(&mut row, p.rotate, p.frequency_base, axes, sections);
            } else {
                rope(&mut row, p.rotate, p.frequency_base, (blocks - 1) * p.pool);
            }
            Some(row)
        } else {
            None
        };

        let mut scores = Vec::with_capacity(blocks);
        let inv_dim = 1.0 / (p.index_width as f32).sqrt();
        for block in 0..blocks {
            let pooled_row = match &pooled {
                Some(fresh) if block + 1 == blocks => fresh.as_slice(),
                _ => &self.pooled[block * p.index_width..(block + 1) * p.index_width],
            };
            let mut score = 0.0f32;
            for head in index_query.chunks_exact(p.index_width) {
                let dot: f32 = head.iter().zip(pooled_row).map(|(&q, &k)| q * k).sum();
                score += dot.max(0.0);
            }
            scores.push(score * inv_dim);
        }

        let keep = (p.top_k / p.pool).min(blocks);
        let kept = kept_cells(&scores, keep, p.pool, cells);

        Ok(PreparedQsa {
            query,
            gate,
            kept,
            update: QsaUpdate {
                key,
                value,
                index_key,
                pooled,
                tail_first: if completes { None } else { first },
            },
        })
    }

    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn operator_witness(
        &mut self,
        p: &QsaParams,
        step: QsaInput<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<usize>, Vec<f32>), &'static str> {
        let mut iq = step.index_query.clone();
        for head in iq.chunks_exact_mut(p.index_width) {
            rms_norm(head, step.index_q_norm, p.epsilon);
            rope(head, p.rotate, p.frequency_base, self.len);
        }
        let staged = self.prepare_inputs(p, step, false, None)?;
        Ok((staged.query, staged.update.key, staged.kept, iq))
    }

    /// Publishes a prepared step. Infallible: [`QsaState::prepare`] reserved the capacity.
    pub(super) fn commit(&mut self, delta: QsaUpdate) {
        self.keys.extend_from_slice(&delta.key);
        self.values.extend_from_slice(&delta.value);
        match delta.pooled {
            Some(pooled) => {
                self.pooled.extend_from_slice(&pooled);
                // The block is complete, so its members are consumed: the next block starts empty.
                self.tail.clear();
            }
            None => self.tail.extend_from_slice(&delta.index_key),
        }
        self.tail_first = delta.tail_first;
        self.len += 1;
    }
}

#[cfg(test)]
impl QsaState {
    /// The committed pooled keys, `[complete blocks][index_width]`.
    pub(super) fn pooled_rows(&self) -> &[f32] {
        &self.pooled
    }
}

impl<'a> Step<'a> {
    fn k(&self, cell: usize, head: usize) -> &'a [f32] {
        self.row(self.keys, self.key, cell, head)
    }

    fn v(&self, cell: usize, head: usize) -> &'a [f32] {
        self.row(self.values, self.value, cell, head)
    }

    /// The committed row of a cell, or this step's own row for the current cell.
    fn row(&self, committed: &'a [f32], current: &'a [f32], cell: usize, head: usize) -> &'a [f32] {
        let width = self.p.head_width;
        if cell < self.pos {
            let base = (cell * self.p.kv_heads + head) * width;
            &committed[base..base + width]
        } else {
            let base = head * width;
            &current[base..base + width]
        }
    }

    /// Softmax-weighted V over the kept cells for every query head.
    fn context(&self, out: &mut [f32]) {
        let p = self.p;
        let width = p.head_width;
        let group = p.query_heads / p.kv_heads;
        let scale = 1.0 / (width as f32).sqrt();
        let mut weights = vec![0.0f32; self.cells.len()];
        for (h, slot) in out.chunks_exact_mut(width).enumerate() {
            let kv = h / group;
            let q = &self.query[h * width..(h + 1) * width];
            let mut top = f32::NEG_INFINITY;
            for (weight, &cell) in weights.iter_mut().zip(self.cells) {
                let dot: f32 = q.iter().zip(self.k(cell, kv)).map(|(&a, &b)| a * b).sum();
                *weight = dot * scale;
                top = top.max(*weight);
            }
            let mut total = 0.0f32;
            for weight in weights.iter_mut() {
                *weight = (*weight - top).exp();
                total += *weight;
            }
            for value in slot.iter_mut() {
                *value = 0.0;
            }
            for (weight, &cell) in weights.iter().zip(self.cells) {
                let weight = weight / total;
                for (value, &v) in slot.iter_mut().zip(self.v(cell, kv)) {
                    *value += weight * v;
                }
            }
        }
    }
}

fn apply_gate(out: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(out.len(), gate.len());
    for (value, &g) in out.iter_mut().zip(gate) {
        *value *= 1.0 / (1.0 + (-g).exp());
    }
}

/// The cells this step attends, ascending: the `keep` best scored complete blocks and then the
/// incomplete tail, which is always kept because no complete block speaks for the current token.
///
/// Blocks rank by score with the lower block breaking a tie, so the selection depends on the scores
/// only and never on the order blocks were pooled in.
fn kept_cells(scores: &[f32], keep: usize, pool: usize, cells: usize) -> Vec<usize> {
    let blocks = scores.len();
    let complete = blocks * pool;
    let keep = keep.min(blocks);
    if keep == blocks {
        return (0..cells).collect();
    }
    let mut ranked: Vec<usize> = (0..blocks).collect();
    ranked.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    ranked.truncate(keep);
    ranked.sort_unstable();
    let mut kept = Vec::with_capacity(keep * pool + cells - complete);
    kept.extend(
        ranked
            .iter()
            .flat_map(|&block| block * pool..block * pool + pool),
    );
    kept.extend(complete..cells);
    kept
}

/// RMS norm of one head row in place: `x / sqrt(mean(x^2) + epsilon) * weight`.
fn rms_norm(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let sum = x.iter().map(|&v| f64::from(v * v)).sum::<f64>();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = *v * scale * w;
    }
}

/// Rotates the first `rotate` coordinates of a row in place: split-half pairs `(i, i + rotate/2)`,
/// pair `i` turning by `position * frequency_base^(-2i/rotate)`.
///
/// The angle follows the reference's f32 recurrence: `theta_scale = base^(-2/rotate)` once, then
/// the angle of a pair is the previous one times `theta_scale`, so a step's rotation matches the
/// kernels that produce the artifact's reference logits.
fn imrope(x: &mut [f32], rotate: usize, base: f32, axes: [u32; 3], sections: [u64; 3]) {
    // The pinned layout [11,11,10,0] exhausts the three axes without
    // entering the optional fourth section. The text-equivalent path keeps
    // precisely the original scalar recurrence.
    if axes[0] == axes[1] && axes[0] == axes[2] {
        return rope(x, rotate, base, axes[0] as usize);
    }
    let half = rotate / 2;
    let scale = base.powf(-2.0 / rotate as f32);
    let mut theta = axes.map(|pos| pos as f32);
    for i in 0..half {
        let axis = i % 3;
        // QFN only admits geometries whose IMRoPE sections cover all pairs.
        debug_assert!((i as u64) < 3 * sections[axis]);
        let (sin, cos) = theta[axis].sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
        for theta in &mut theta {
            *theta *= scale;
        }
    }
}

fn rope(x: &mut [f32], rotate: usize, frequency_base: f32, position: usize) {
    let half = rotate / 2;
    let theta_scale = frequency_base.powf(-2.0 / rotate as f32);
    let mut theta = position as f32;
    for i in 0..half {
        let (sin, cos) = theta.sin_cos();
        let a = x[i];
        let b = x[i + half];
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
        theta *= theta_scale;
    }
}

fn validate(
    p: &QsaParams,
    step: &QsaInput<'_>,
    state: &QsaState,
    device_resident: bool,
) -> Result<(), &'static str> {
    if p.head_width == 0
        || p.query_heads == 0
        || p.kv_heads == 0
        || p.index_width == 0
        || p.index_heads == 0
    {
        return Err("QSA: zero head geometry");
    }
    if !p.query_heads.is_multiple_of(p.kv_heads) {
        return Err("QSA: query heads are not a multiple of the kv heads");
    }
    // The reference groups cells into blocks above one cell and requires the block to divide the
    // selection budget, so the budget is whole blocks.
    if p.pool < 2 || p.top_k < p.pool || !p.top_k.is_multiple_of(p.pool) {
        return Err("QSA: pool must be above one and divide the selection budget");
    }
    if p.rotate == 0
        || !p.rotate.is_multiple_of(2)
        || p.rotate > p.head_width
        || p.rotate > p.index_width
    {
        return Err("QSA: rotation width");
    }
    if !(p.epsilon.is_finite() && p.epsilon > 0.0) {
        return Err("QSA: epsilon");
    }
    if !(p.frequency_base.is_finite() && p.frequency_base > 0.0) {
        return Err("QSA: frequency base");
    }
    let width = p.head_width;
    if step.q_gate.len() != p.query_heads * 2 * width
        || step.key.len() != p.kv_heads * width
        || step.value.len() != p.kv_heads * width
        || step.index_query.len() != p.index_heads * p.index_width
        || step.index_key.len() != p.index_width
        || step.q_norm.len() != width
        || step.k_norm.len() != width
        || step.index_q_norm.len() != p.index_width
        || step.index_k_norm.len() != p.index_width
    {
        return Err("QSA: input row width");
    }
    let host_kv = if device_resident {
        0
    } else {
        state.len * p.kv_heads * width
    };
    if state.keys.len() != host_kv
        || state.values.len() != host_kv
        || state.pooled.len() != (state.len / p.pool) * p.index_width
        || state.tail.len() != (state.len % p.pool) * p.index_width
    {
        return Err("QSA: state does not match the geometry");
    }
    let rows = [
        step.q_gate.as_slice(),
        step.key.as_slice(),
        step.value.as_slice(),
        step.index_query.as_slice(),
        step.index_key.as_slice(),
        step.q_norm,
        step.k_norm,
        step.index_q_norm,
        step.index_k_norm,
    ];
    if !rows.iter().all(|row| row.iter().all(|v| v.is_finite())) {
        return Err("QSA: non-finite input");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same reference math again, in f64 and over a full raw-key cache instead of an incremental
    /// tail. It normalizes and rotates every head row with the same weights, which is what catches a
    /// per-head loop that stops early. Agreement is evidence, not a copy of the code above.
    struct Oracle<'a> {
        p: &'a QsaParams,
        keys: Vec<f64>,
        values: Vec<f64>,
        raw: Vec<f64>,
        pooled: Vec<f64>,
        len: usize,
        /// Rotate a pooled key at its block's last member instead of its first, so a fixture can show
        /// that the two disagree.
        rotate_last: bool,
    }

    impl<'a> Oracle<'a> {
        fn new(p: &'a QsaParams, rotate_last: bool) -> Self {
            Self {
                p,
                keys: Vec::new(),
                values: Vec::new(),
                raw: Vec::new(),
                pooled: Vec::new(),
                len: 0,
                rotate_last,
            }
        }

        fn step(&mut self, step: &QsaInput<'_>) -> Vec<f32> {
            let p = self.p;
            let width = p.head_width;
            let iw = p.index_width;
            let pos = self.len;

            let mut key: Vec<f64> = step.key.iter().map(|&v| f64::from(v)).collect();
            for head in key.chunks_exact_mut(width) {
                rms(head, step.k_norm, p.epsilon);
                rope_at(head, p.rotate, f64::from(p.frequency_base), pos);
            }
            let value: Vec<f64> = step.value.iter().map(|&v| f64::from(v)).collect();

            let mut query = Vec::with_capacity(p.query_heads * width);
            let mut gate = Vec::with_capacity(p.query_heads * width);
            for head in 0..p.query_heads {
                let base = head * 2 * width;
                let mut q: Vec<f64> = step.q_gate[base..base + width]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                rms(&mut q, step.q_norm, p.epsilon);
                rope_at(&mut q, p.rotate, f64::from(p.frequency_base), pos);
                query.extend_from_slice(&q);
                gate.extend(
                    step.q_gate[base + width..base + 2 * width]
                        .iter()
                        .map(|&v| f64::from(v)),
                );
            }

            let mut index_query = Vec::with_capacity(p.index_heads * iw);
            for head in step.index_query.chunks_exact(iw) {
                let mut q: Vec<f64> = head.iter().map(|&v| f64::from(v)).collect();
                rms(&mut q, step.index_q_norm, p.epsilon);
                rope_at(&mut q, p.rotate, f64::from(p.frequency_base), pos);
                index_query.extend_from_slice(&q);
            }

            let cells = pos + 1;
            self.raw
                .extend(step.index_key.iter().map(|&v| f64::from(v)));
            if cells.is_multiple_of(p.pool) {
                let first = cells - p.pool;
                let mut pooled = vec![0.0f64; iw];
                for cell in first..cells {
                    for (sum, &v) in pooled.iter_mut().zip(&self.raw[cell * iw..(cell + 1) * iw]) {
                        *sum += v;
                    }
                }
                for v in pooled.iter_mut() {
                    *v /= p.pool as f64;
                }
                rms(&mut pooled, step.index_k_norm, p.epsilon);
                let at = if self.rotate_last { cells - 1 } else { first };
                rope_at(&mut pooled, p.rotate, f64::from(p.frequency_base), at);
                self.pooled.extend_from_slice(&pooled);
            }
            self.keys.extend_from_slice(&key);
            self.values.extend_from_slice(&value);
            self.len = cells;

            let blocks = cells / p.pool;
            let mut scores = Vec::with_capacity(blocks);
            for block in 0..blocks {
                let mut score = 0.0f64;
                for head in index_query.chunks_exact(iw) {
                    let dot: f64 = head
                        .iter()
                        .zip(&self.pooled[block * iw..(block + 1) * iw])
                        .map(|(&q, &k)| q * k)
                        .sum();
                    score += dot.max(0.0);
                }
                scores.push(score / (iw as f64).sqrt());
            }
            let keep = (p.top_k / p.pool).min(blocks);
            let mut ranked: Vec<usize> = (0..blocks).collect();
            ranked.sort_by(|&a, &b| f64::total_cmp(&scores[b], &scores[a]).then(a.cmp(&b)));
            let kept: Vec<usize> = if keep == blocks {
                (0..cells).collect()
            } else {
                ranked.truncate(keep);
                ranked.sort_unstable();
                let mut kept: Vec<usize> = ranked
                    .iter()
                    .flat_map(|&b| b * p.pool..b * p.pool + p.pool)
                    .collect();
                kept.extend(blocks * p.pool..cells);
                kept.sort_unstable();
                kept
            };

            let group = p.query_heads / p.kv_heads;
            let scale = 1.0 / (width as f64).sqrt();
            let mut out = vec![0.0f32; p.query_heads * width];
            for head in 0..p.query_heads {
                let kv = head / group;
                let q = &query[head * width..(head + 1) * width];
                let dots: Vec<f64> = kept
                    .iter()
                    .map(|&cell| {
                        let row = &self.keys[(cell * p.kv_heads + kv) * width..][..width];
                        q.iter().zip(row).map(|(&a, &b)| a * b).sum::<f64>() * scale
                    })
                    .collect();
                let top = dots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = dots.iter().map(|&d| (d - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                let mut acc = vec![0.0f64; width];
                for (&w, &cell) in weights.iter().zip(&kept) {
                    let row = &self.values[(cell * p.kv_heads + kv) * width..][..width];
                    for (a, &v) in acc.iter_mut().zip(row) {
                        *a += w / total * v;
                    }
                }
                for (d, &a) in acc.iter().enumerate() {
                    let g = gate[head * width + d];
                    out[head * width + d] = (a / (1.0 + (-g).exp())) as f32;
                }
            }
            out
        }
    }

    fn rms(x: &mut [f64], weight: &[f32], epsilon: f32) {
        let mean = x.iter().map(|&v| v * v).sum::<f64>() / x.len() as f64;
        let scale = 1.0 / (mean + f64::from(epsilon)).sqrt();
        for (v, &w) in x.iter_mut().zip(weight) {
            *v = *v * scale * f64::from(w);
        }
    }

    fn rope_at(x: &mut [f64], rotate: usize, base: f64, position: usize) {
        let half = rotate / 2;
        for i in 0..half {
            let angle = position as f64 * base.powf(-2.0 * i as f64 / rotate as f64);
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * cos - b * sin;
            x[i + half] = a * sin + b * cos;
        }
    }

    /// Two query heads over one KV head, two index heads of four, blocks of four, a budget of two
    /// blocks, half of every row rotated.
    fn small() -> QsaParams {
        QsaParams {
            head_width: 4,
            query_heads: 2,
            kv_heads: 1,
            index_width: 4,
            index_heads: 2,
            top_k: 8,
            pool: 4,
            rotate: 4,
            frequency_base: 10_000.0,
            epsilon: 1e-6,
        }
    }

    /// A frequency base of one makes every angle exactly the position, so a rotation is walkable.
    fn unit_angles() -> QsaParams {
        QsaParams {
            head_width: 2,
            query_heads: 1,
            kv_heads: 1,
            index_width: 2,
            index_heads: 1,
            top_k: 4,
            pool: 4,
            rotate: 2,
            frequency_base: 1.0,
            epsilon: 1e-6,
        }
    }

    /// The artifact's geometry, with a one-block budget so a short fixture ranks blocks.
    fn pinned() -> QsaParams {
        QsaParams {
            head_width: 256,
            query_heads: 24,
            kv_heads: 2,
            index_width: 128,
            index_heads: 4,
            top_k: 4,
            pool: 4,
            rotate: 64,
            frequency_base: 1e7,
            epsilon: 1e-6,
        }
    }

    /// Deterministic rows, so a fixture is reproducible without a table of literals.
    fn lcg(seed: u32, len: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    fn ones(len: usize) -> Vec<f32> {
        vec![1.0; len]
    }

    /// One fixture's norm rows, which every head of the layer shares.
    struct Norms {
        q: Vec<f32>,
        k: Vec<f32>,
        index_q: Vec<f32>,
        index_k: Vec<f32>,
    }

    impl Norms {
        fn ones(p: &QsaParams) -> Self {
            Self {
                q: ones(p.head_width),
                k: ones(p.head_width),
                index_q: ones(p.index_width),
                index_k: ones(p.index_width),
            }
        }
    }

    fn sample_step<'a>(p: &QsaParams, norms: &'a Norms, cell: u32) -> QsaInput<'a> {
        QsaInput {
            q_gate: lcg(
                cell.wrapping_mul(7).wrapping_add(1),
                p.query_heads * 2 * p.head_width,
            ),
            key: lcg(
                cell.wrapping_mul(13).wrapping_add(2),
                p.kv_heads * p.head_width,
            ),
            value: lcg(
                cell.wrapping_mul(17).wrapping_add(3),
                p.kv_heads * p.head_width,
            ),
            index_query: lcg(
                cell.wrapping_mul(19).wrapping_add(4),
                p.index_heads * p.index_width,
            ),
            index_key: lcg(cell.wrapping_mul(23).wrapping_add(5), p.index_width),
            q_norm: &norms.q,
            k_norm: &norms.k,
            index_q_norm: &norms.index_q,
            index_k_norm: &norms.index_k,
        }
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: width");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let tolerance = 2e-5 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tolerance,
                "{what} row {i}: got {g}, want {w} (tolerance {tolerance})"
            );
        }
    }

    /// Drives a state and the oracle with one sample stream and returns every step of both.
    fn cross_check(p: &QsaParams, steps: u32) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let norms = Norms::ones(p);
        let mut state = QsaState::default();
        let mut oracle = Oracle::new(p, false);
        let mut got = Vec::new();
        let mut want = Vec::new();
        for cell in 0..steps {
            let step = sample_step(p, &norms, cell);
            want.push(oracle.step(&step));
            let (out, delta) = state.prepare(p, step).expect("step");
            state.commit(delta);
            got.push(out);
        }
        (got, want)
    }

    #[test]
    fn cpu_qsa_keeps_whole_blocks_breaks_ties_by_block_and_always_the_tail() {
        // Ties go to the lower block, the incomplete tail is always kept, an identity selection keeps
        // every cell and a step with no complete block keeps only the tail.
        assert_eq!(kept_cells(&[0.9, 0.5], 1, 4, 9), vec![0, 1, 2, 3, 8]);
        assert_eq!(
            kept_cells(&[0.5, 0.9, 0.9, 0.1], 1, 2, 10),
            vec![2, 3, 8, 9]
        );
        assert_eq!(
            kept_cells(&[0.5, 0.9, 0.9, 0.1], 3, 2, 10),
            vec![0, 1, 2, 3, 4, 5, 8, 9]
        );
        assert_eq!(kept_cells(&[0.5, 0.9], 2, 4, 8), (0..8).collect::<Vec<_>>());
        assert_eq!(kept_cells(&[], 8, 4, 3), vec![0, 1, 2]);
    }

    #[test]
    fn media_imrope_interleaves_temporal_height_and_width() {
        let mut row = [0.0; 64];
        row[..32].fill(1.0);
        imrope(&mut row, 64, 1.0, [0, 1, 2], [11, 11, 10]);
        let expected = [
            (1.0, 0.0),
            (0.540_302_3, 0.841_470_96),
            (-0.416_146_84, 0.909_297_4),
        ];
        for (i, (cos, sin)) in row[..32].iter().zip(&row[32..]).enumerate() {
            let (c, s) = expected[i % 3];
            assert!((cos - c).abs() < 1e-7);
            assert!((sin - s).abs() < 1e-7);
        }
    }

    #[test]
    fn cpu_qsa_norms_and_rotates_every_head() {
        // Heads with identical rows must stay identical, and the result must not be the raw row:
        // a per-head loop that stops after the first head fails both.
        let p = small();
        let norms = Norms::ones(&p);
        let width = p.head_width;
        let mut state = QsaState::default();
        let mut step = sample_step(&p, &norms, 0);
        let first_head = step.q_gate[..width].to_vec();
        step.q_gate[width..2 * width].copy_from_slice(&first_head);
        step.q_gate[2 * width..3 * width].copy_from_slice(&first_head);
        step.q_gate[3 * width..].copy_from_slice(&first_head);
        let query = step.q_gate[..width].to_vec();
        let (out, delta) = state.prepare(&p, step).expect("step");
        state.commit(delta);
        let (head0, head1) = out.split_at(width);
        assert_eq!(head0, head1, "identical heads must give identical rows");
        assert_ne!(&query[..], head0, "the query must be normed and rotated");

        // Index heads share one norm row as well: index heads with identical rows must score as one
        // head repeated, which fails if a later head is left unnormalized or unrotated.
        let mut twin_state = QsaState::default();
        let mut oracle = Oracle::new(&p, false);
        for cell in 0..5u32 {
            let mut step = sample_step(&p, &norms, cell);
            let first = step.index_query[..p.index_width].to_vec();
            for head in step.index_query.chunks_exact_mut(p.index_width) {
                head.copy_from_slice(&first);
            }
            let want = oracle.step(&step);
            let (got, delta) = twin_state.prepare(&p, step).expect("step");
            twin_state.commit(delta);
            assert_close(&got, &want, &format!("twin index heads cell {cell}"));
        }
    }

    #[test]
    fn cpu_qsa_step_matches_f64_oracle_across_the_first_block() {
        // Seven steps at two query heads, two index heads and one KV head: positions 0..3 close the
        // first block (rotated at its first member, position 0) and 4..6 refill the tail, so both the
        // completing step and a partial block are compared.
        let p = small();
        let (got, want) = cross_check(&p, 7);
        for (cell, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_close(g, w, &format!("cell {cell}"));
            let (head0, head1) = g.split_at(p.head_width);
            assert!(
                head0.iter().zip(head1).any(|(a, b)| (a - b).abs() > 1e-3),
                "cell {cell}: heads collapsed"
            );
        }
        assert_ne!(got[0], got[3], "positions must not collapse");
        assert_ne!(
            got[3], got[4],
            "a completing and a partial step must differ"
        );
    }

    #[test]
    fn cpu_qsa_pools_rotate_at_the_first_member_only() {
        // Every raw index key is [1, 0], so a block's pooled key is a unit vector turned by the
        // rotation position: block 0 at 0, block 1 at 4 with a first-member rotation, at 3 and 7 with a
        // last-member one. The index query turns at 7, so the blocks score 2*cos(7-0) and 2*cos(7-4)
        // with first-member rotation, and 2*cos(7-3) and 2*cos(7-7) with last-member: 1.51 and 0 pick
        // block 0, 0 and 2 pick block 1. The budget keeps one block, and a block's value rows are 4.0
        // or 0.4, so the context says which block was read.
        let p = unit_angles();
        let norms = Norms::ones(&p);
        let mut state = QsaState::default();
        let mut first = Oracle::new(&p, false);
        let mut last = Oracle::new(&p, true);
        let mut last_step = None;
        for cell in 0..8u32 {
            let step = QsaInput {
                q_gate: vec![1.0, 0.0, 0.0, 0.0],
                key: vec![1.0, -0.5 * cell as f32],
                value: vec![if cell < 4 { 4.0 } else { 0.4 }, 0.0],
                index_query: vec![1.0, 0.0],
                index_key: vec![1.0, 0.0],
                q_norm: &norms.q,
                k_norm: &norms.k,
                index_q_norm: &norms.index_q,
                index_k_norm: &norms.index_k,
            };
            let want_first = first.step(&step);
            let want_last = last.step(&step);
            let (out, delta) = state.prepare(&p, step).expect("step");
            state.commit(delta);
            last_step = Some((out, want_first, want_last));
        }
        let (out, want_first, want_last) = last_step.expect("eight steps");
        assert_close(&out, &want_first, "first-member rotation");
        assert!(
            (want_last[0] - 0.2).abs() < 1e-3,
            "last-member rotation must pick block 1, got {want_last:?}"
        );
        assert!(
            (out[0] - 2.0).abs() < 1e-3,
            "the context must be block 0's value rows, got {out:?}"
        );
        assert!(out[1].abs() < 1e-6);
    }

    #[test]
    fn cpu_qsa_top_k_excludes_ranked_out_blocks() {
        // A budget of one block with three complete blocks: the two losers' values must not reach the
        // context, which the oracle (same rule) agrees with and a budget that keeps everything does
        // not.
        let mut p = small();
        p.top_k = 4;
        let (got, want) = cross_check(&p, 12);
        for (cell, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_close(g, w, &format!("cell {cell}"));
        }
        let all = QsaParams { top_k: 12, ..p };
        let (control, _) = cross_check(&all, 12);
        let changed = got[11]
            .iter()
            .zip(&control[11])
            .any(|(a, b)| (a - b).abs() > 1e-3);
        assert!(changed, "keeping every block must change the context");
    }

    #[test]
    fn cpu_qsa_pinned_geometry_ranks_and_attends() {
        // The artifact's widths: 256-wide KV heads, 24 query heads on 2 KV heads, 4 index heads of
        // 128, 64 of every 256 and 128 dimensions rotated.
        let p = pinned();
        let (got, want) = cross_check(&p, 10);
        for (cell, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_close(g, w, &format!("cell {cell}"));
        }
        let all = QsaParams { top_k: 12, ..p };
        let (control, _) = cross_check(&all, 10);
        assert!(
            got[9]
                .iter()
                .zip(&control[9])
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "a one-block budget must differ from keeping every block"
        );
    }

    #[test]
    fn cpu_qsa_prepare_publishes_only_through_commit() {
        let p = small();
        let norms = Norms::ones(&p);
        let mut state = QsaState::default();
        let (first, delta) = state
            .prepare(&p, sample_step(&p, &norms, 0))
            .expect("prepare");
        assert_eq!(state.len, 0, "prepare must not publish the cell");
        // The same step on the same committed state gives the same rows.
        let (again, _) = state
            .prepare(&p, sample_step(&p, &norms, 0))
            .expect("prepare");
        assert_eq!(first, again);
        assert_eq!(state.len, 0);
        state.commit(delta);
        assert_eq!(state.len, 1);
        assert_eq!(state.keys.len(), p.kv_heads * p.head_width);
        assert_eq!(state.tail.len(), p.index_width);
        let (next, delta) = state
            .prepare(&p, sample_step(&p, &norms, 1))
            .expect("prepare");
        assert_ne!(next, first, "the position moved");
        state.commit(delta);
        assert_eq!(state.len, 2);
        assert_eq!(state.tail.len(), 2 * p.index_width);
    }

    #[test]
    fn cpu_qsa_completing_a_step_releases_the_tail() {
        let p = small();
        let norms = Norms::ones(&p);
        let mut state = QsaState::default();
        for cell in 0..4u32 {
            let (_, delta) = state
                .prepare(&p, sample_step(&p, &norms, cell))
                .expect("step");
            state.commit(delta);
        }
        assert_eq!(state.len, p.pool);
        assert_eq!(state.pooled.len(), p.index_width);
        assert!(state.tail.is_empty(), "a complete block leaves no tail");
    }

    #[test]
    fn cpu_qsa_rejects_inconsistent_geometry_and_non_finite_rows() {
        let p = small();
        let norms = Norms::ones(&p);
        let mut state = QsaState::default();

        let mut bad = sample_step(&p, &norms, 0);
        bad.key[1] = f32::NAN;
        assert_eq!(
            state.prepare(&p, bad).map(|_| ()).unwrap_err(),
            "QSA: non-finite input"
        );

        let mut width = small();
        width.index_width = 8;
        assert_eq!(
            state
                .prepare(&width, sample_step(&p, &norms, 0))
                .map(|_| ())
                .unwrap_err(),
            "QSA: input row width"
        );

        let mut pool = small();
        pool.pool = 3;
        assert_eq!(
            state
                .prepare(&pool, sample_step(&p, &norms, 0))
                .map(|_| ())
                .unwrap_err(),
            "QSA: pool must be above one and divide the selection budget"
        );

        let mut rotate = small();
        rotate.rotate = 6;
        assert_eq!(
            state
                .prepare(&rotate, sample_step(&p, &norms, 0))
                .map(|_| ())
                .unwrap_err(),
            "QSA: rotation width"
        );

        let mut heads = small();
        heads.kv_heads = 4;
        assert_eq!(
            state
                .prepare(&heads, sample_step(&p, &norms, 0))
                .map(|_| ())
                .unwrap_err(),
            "QSA: query heads are not a multiple of the kv heads"
        );

        let mut zero = small();
        zero.head_width = 0;
        assert_eq!(
            state
                .prepare(&zero, sample_step(&p, &norms, 0))
                .map(|_| ())
                .unwrap_err(),
            "QSA: zero head geometry"
        );
    }
}
