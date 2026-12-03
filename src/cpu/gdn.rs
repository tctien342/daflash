//! Gated delta-net recurrence for one token: the CPU scalar reference.
//!
//! **Scope.** This file owns the part of a GDN layer that sits BETWEEN the projections: the
//! depthwise causal convolution and the history it carries, the L2 normalisation of q and k, the
//! beta gate, the alpha/dt/ssm_a decay, the delta-rule state update and the closing RMS norm with
//! the sigmoid output gate. It does not own the projections (`attn_qkv`, `attn_gate`,
//! `ssm_alpha`, `ssm_beta`, `ssm_out`) and it does not touch the residual stream: the caller
//! passes projection outputs in and projects the returned vector.
//!
//! **Traceability.** The recurrent operator is the one MOD-02 declares in the graph and KER-03
//! requires to run "in order with explicit snapshot boundaries"; DEV-02 requires a scalar fallback
//! for it on CPU. `prepare` is that snapshot boundary: it takes `&self` and returns the successor
//! state, so a slot can hold the pre-token state, run verification, and discard the candidate.
//!
//! # Order of operations
//!
//! One token through a GDN layer, in the pinned graph's order:
//!
//! ```text
//! qkv    = wqkv @ x                       (packed q | k | v, 10240 = 2*128*16 + 128*48)
//! conv   = silu(ssm_conv1d * [history | qkv])   depthwise, oldest history tap first
//! q, k   = l2_normalise(row over one head)      v is NOT normalised
//! beta   = sigmoid(beta)                  per value head
//! gate   = softplus(alpha + dt) * ssm_a   per value head, ssm_a is already negative
//! state  = delta_rule(state, q, k, v, exp(gate), beta)
//! y      = rms_norm(readout, eps) * ssm_norm * sigmoid(z)
//! ```
//!
//! Four readings of that text are wrong and each still produces a well-shaped number, so the
//! fixture suite pins them observably (a deliberately-wrong reading must move the output):
//!
//! * the value head `h` reads key/query head `h % key_heads`, not `h / (value_heads/key_heads)`;
//! * the decay multiplies the state BEFORE the rank-1 update, not after;
//! * conv tap 0 reads the OLDEST history column and the new input lands in the LAST tap;
//! * the closing gate is `sigmoid`, not the `silu` of the Qwen3.5-era layer.
//!
//! # Numeric contract
//!
//! The reference is the pinned llama.cpp fork, `build_layer_attn_linear` in `qwen4exp.cpp` with
//! its operators (`ops.cpp`: `gated_delta_net`, `ssm_conv`, `rms_norm`, `unary SILU/SIGMOID/
//! SOFTPLUS`), and `build_gdn_l2_norm` in `models.h`. The Basalt kernels
//! (`decode/layer.cpp` and `kernels/gdn.cu`, plus `native_gdn.cu` from the pinned
//! `gated_delta_net.cu` at llama.cpp `3cf0325`) are the parity-tested CUDA transcription; they
//! agree with the graph except for the layout choices noted below.
//!
//! * Arithmetic is `f32` and follows the graph's op order, because op order is rounding order.
//!   Reductions that the reference accumulates in `ggml_float` (double) are accumulated in `f64`
//!   here and rounded to `f32` at the same places: the RMS norms, and therefore the L2 norm.
//! * `l2_normalise` is `build_gdn_l2_norm`: `ggml_rms_norm(x, eps/n)` then `* 1/sqrt(n)`, i.e.
//!   `x / sqrt(sum(x^2) + eps)` with `eps` absolute on the SQUARED norm, never on the mean.
//!   Keeping the two steps separate keeps the reference's two roundings. `GGML_OP_L2_NORM`
//!   (`1/max(sqrt(sum), eps)`) is a rival reading, not what this graph builds.
//! * `softplus` keeps the graph's guard: `x > 20 ? x : log1p(exp(x))`, so a large `alpha + dt`
//!   cannot overflow into `inf`.
//! * The decay is `exp(softplus(alpha + dt) * ssm_a)` with `ssm_a < 0` in the artifact
//!   (`-exp(A_log)`), so `0 < decay < 1`. This module does not assert the sign: it is a property
//!   of the pinned pack, not of the recurrence.
//! * The `1/sqrt(head width)` on q is applied to the COMPLETED readout, as the pinned fused
//!   operator does; scaling q up front is equivalent but rounds differently. The closing RMS norm
//!   divides by the row's own RMS, so this factor cancels in the layer output except through the
//!   norm's `eps`. It is kept because it defines the readout, and a consumer of the raw readout
//!   (a probe, or a kernel fused further) sees it.
//!
//! # Layout choices
//!
//! The recurrent state is this module's to lay out. It is `(i, head, j)` — `i` the contracted axis
//! shared with q/k, `j` the output axis shared with v — i.e. `state[(i*value_heads + h)*width + j
//! = S[i][j]`, which is the layout the CUDA kernels use so a port needs no transposition. The
//! convolution history is channel-major with the newest tap last, `history[c*(kernel-1) + t]`,
//! matching both the GGML conv state row (`ne = {kernel-1, channels}`, `ne0` fast) and the conv
//! weight's `ne0 = kernel` fast axis.
//!
//! A layer's committed matrix and convolution history subscribe to the CPU frontier's
//! transaction. The internal checkpoint target can copy it only through the charged frontier.

#[cfg(test)]
#[path = "gdn_checkpoint.rs"]
mod checkpoint;
mod parallel;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod simd;

use super::numa::CpuExecution;

/// The graph's softplus threshold: above it `log1p(exp(x))` adds nothing but can overflow.
const SOFTPLUS_THRESHOLD: f32 = 20.0;

/// Geometry of one GDN layer.
///
/// `width` is the PER-HEAD width (`ssm.state_size`, 128 in the pinned pack), not `n_embd`.
pub(super) struct GdnParams {
    /// Per-head width: the state's contracted axis, the head width of q/k/v and of `ssm_norm`.
    pub width: usize,
    /// Query/key heads (`ssm.group_count`, 16). Value head `h` reads head `h % key_heads`.
    pub key_heads: usize,
    /// Value heads (`ssm.time_step_rank`, 48). One decay, one beta and one state matrix each.
    pub value_heads: usize,
    /// Convolution kernel (`ssm.conv_kernel`, 4); the history keeps `kernel - 1` columns.
    pub kernel: usize,
    /// `attention.layer_norm_rms_epsilon` of the pack, used by both norms.
    pub epsilon: f32,
}

/// One token's inputs. Every slice is read-only and borrowed for the call.
///
/// `qkv`, `z`, `alpha` and `beta` are projection outputs; `dt`, `a`, `conv` and `norm` are the
/// layer's constants (`ssm_dt.bias`, `ssm_a`, `ssm_conv1d.weight`, `ssm_norm.weight`) in `f32`.
pub(super) struct GdnInput<'a> {
    /// Packed `attn_qkv` output: `[q | k | v]`, `2*key_heads*width + value_heads*width` values.
    pub qkv: &'a [f32],
    /// `attn_gate` output, one width per value head; the pre-sigmoid gate of the closing norm.
    pub z: &'a [f32],
    /// `ssm_alpha` output, one per value head; the pre-softplus decay input.
    pub alpha: &'a [f32],
    /// `ssm_beta` output, one per value head; the pre-sigmoid delta-rule gain.
    pub beta: &'a [f32],
    /// `ssm_dt.bias`, one per value head; added to `alpha` before the softplus.
    pub dt: &'a [f32],
    /// `ssm_a`, one per value head, already negative (`-exp(A_log)`) in the pinned pack.
    pub a: &'a [f32],
    /// `ssm_conv1d.weight` in GGML order: `conv[c*kernel + tap]`, tap 0 the oldest.
    pub conv: &'a [f32],
    /// `ssm_norm.weight`, one width per head.
    pub norm: &'a [f32],
}

/// Recurrent state of one GDN layer: the delta-rule matrix per value head and the convolution
/// history. Zero-initialised at the start of a sequence.
#[derive(Debug, PartialEq)]
pub(super) struct GdnState {
    geometry: Geometry,
    /// `(i, head, j)`: `state[(i*value_heads + h)*width + j]`.
    state: Vec<f32>,
    /// Channel-major history, newest tap last: `conv[c*(kernel - 1) + t]`, `t = 0` the oldest.
    conv: Vec<f32>,
}

impl GdnState {
    pub(super) fn slice_parts(&self) -> [&[f32]; 2] {
        [&self.state, &self.conv]
    }

    pub(super) fn set_slice_parts(
        &mut self,
        [state, conv]: [Vec<f32>; 2],
    ) -> Result<(), &'static str> {
        if state.len() != self.geometry.state_len() || conv.len() != self.geometry.conv_len() {
            return Err("invalid GDN slice state geometry");
        }
        self.state = state;
        self.conv = conv;
        Ok(())
    }

    pub(super) fn logical_f32_len(&self) -> usize {
        self.state.len() + self.conv.len()
    }

    /// Drop the unused startup buffers after the private eval has bound this
    /// layer to its device owner. An empty matrix cannot prepare on CPU.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn release_for_device(&mut self) {
        self.state = Vec::new();
        self.conv = Vec::new();
    }

    /// Zeroed state for `p`. Validates the geometry so a later `prepare` cannot divide by zero or
    /// index past a head, and allocates fallibly: a state is model-sized, so a refused allocation
    /// is a reported error here rather than an abort.
    pub(super) fn new(p: &GdnParams) -> Result<Self, &'static str> {
        let geometry = p.geometry()?;

        Ok(Self {
            geometry,
            state: zeroed(geometry.state_len())?,
            conv: zeroed(geometry.conv_len())?,
        })
    }

    /// One token: returns the layer output (after `ssm_norm` and the sigmoid gate, before
    /// `ssm_out`) and the successor state. Pure — `self` is untouched — so the caller owns the
    /// commit decision.
    ///
    /// The successor is only returned when it is finite. A non-finite recurrent matrix or
    /// convolution history would otherwise be stored and carried into every later token, where it
    /// shows up as a degenerate sampler rather than as the arithmetic that produced it.
    #[cfg(test)]
    pub(super) fn prepare(
        &self,
        p: &GdnParams,
        step: GdnInput<'_>,
    ) -> Result<(Vec<f32>, GdnState), &'static str> {
        self.prepare_on(p, step, None)
    }

    pub(super) fn prepare_on(
        &self,
        p: &GdnParams,
        step: GdnInput<'_>,
        execution: Option<&CpuExecution>,
    ) -> Result<(Vec<f32>, GdnState), &'static str> {
        let geometry = p.geometry()?;
        if geometry != self.geometry {
            return Err("GdnState geometry does not match GdnParams");
        }
        if self.state.is_empty() {
            return Err("CPU GDN state belongs to a device-only eval layer");
        }
        geometry.check_inputs(&step)?;

        // Convolution over the packed channels, then SiLU: the reference applies the activation to
        // the whole output before the q|k|v split, which makes the split a view and not a copy.
        let (activated, conv) =
            parallel::conv(&self.conv, step.qkv, step.conv, &geometry, execution)?;

        let key_dim = geometry.key_dim();
        let mut q = copied(&activated[..key_dim])?;
        let mut k = copied(&activated[key_dim..2 * key_dim])?;
        let v = &activated[2 * key_dim..];
        l2_normalise(&mut q, geometry.width, p.epsilon);
        l2_normalise(&mut k, geometry.width, p.epsilon);

        let mut decay = zeroed(geometry.value_heads)?;
        for (head, value) in decay.iter_mut().enumerate() {
            *value = (softplus(step.alpha[head] + step.dt[head]) * step.a[head]).exp();
        }
        let mut beta = zeroed(geometry.value_heads)?;
        for (head, value) in beta.iter_mut().enumerate() {
            *value = sigmoid(step.beta[head]);
        }

        let (state, readout) = parallel::delta(
            &self.state,
            &DeltaInputs {
                q: &q,
                k: &k,
                v,
                decay: &decay,
                beta: &beta,
            },
            &geometry,
            execution,
        )?;

        let out = norm_gated(&readout, step.z, step.norm, &geometry, p.epsilon)?;
        if !all_finite(&state) || !all_finite(&conv) || !all_finite(&out) {
            return Err("GdnState: non-finite state, convolution history or output for this token");
        }

        Ok((
            out,
            GdnState {
                geometry,
                state,
                conv,
            },
        ))
    }

    /// The delta-rule matrix in `(i, head, j)` order, `state[(i*value_heads + h)*width + j]`.
    ///
    /// Only the fixtures read the state directly; a caller reaches state through `Clone`, which is
    /// what makes the returned state the single description of a boundary.
    #[cfg(test)]
    fn recurrent(&self) -> &[f32] {
        &self.state
    }

    /// The convolution history, channel-major with the newest tap last.
    #[cfg(test)]
    fn conv_history(&self) -> &[f32] {
        &self.conv
    }
}

/// A checked zeroed buffer: `vec![0.0; n]` aborts on a refused allocation, and these buffers are
/// sized by the model geometry.
fn zeroed(len: usize) -> Result<Vec<f32>, &'static str> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| "gdn: cannot allocate the recurrent buffers")?;
    values.resize(len, 0.0);

    Ok(values)
}

/// A checked copy of `values`, for the same reason as [`zeroed`].
fn copied(values: &[f32]) -> Result<Vec<f32>, &'static str> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len())
        .map_err(|_| "gdn: cannot allocate the recurrent buffers")?;
    copy.extend_from_slice(values);

    Ok(copy)
}

fn all_finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Validated shapes of one layer, derived once from [`GdnParams`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    width: usize,
    key_heads: usize,
    value_heads: usize,
    kernel: usize,
}

impl GdnParams {
    fn geometry(&self) -> Result<Geometry, &'static str> {
        if self.width == 0 {
            return Err("GdnParams: width must be the per-head width (ssm.state_size), not zero");
        }
        if self.key_heads == 0 {
            return Err("GdnParams: key_heads must be non-zero");
        }
        if self.value_heads == 0 {
            return Err("GdnParams: value_heads must be non-zero");
        }
        if self.kernel == 0 {
            return Err("GdnParams: kernel must be at least 1");
        }
        if !self.value_heads.is_multiple_of(self.key_heads) {
            return Err("GdnParams: value_heads must be a multiple of key_heads");
        }
        if !self.epsilon.is_finite() || self.epsilon < 0.0 {
            return Err("GdnParams: epsilon must be finite and non-negative");
        }

        let geometry = Geometry {
            width: self.width,
            key_heads: self.key_heads,
            value_heads: self.value_heads,
            kernel: self.kernel,
        };
        // the buffer lengths are derived by unchecked multiplication everywhere else, so the
        // no-overflow invariant is established here, once
        if geometry.buffer_lens().is_none() {
            return Err("GdnParams: geometry does not fit the address space");
        }

        Ok(geometry)
    }
}

impl Geometry {
    /// `key_heads * width`: the length of the q block and of the k block.
    fn key_dim(&self) -> usize {
        self.key_heads * self.width
    }

    /// `value_heads * width`: the length of v, of z and of the layer output.
    fn value_dim(&self) -> usize {
        self.value_heads * self.width
    }

    /// Convolution channels: `2*key_dim + value_dim`, i.e. q|k|v packed.
    fn channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    fn state_len(&self) -> usize {
        self.value_heads * self.width * self.width
    }

    /// `channels * (kernel - 1)`; empty for a kernel of 1.
    fn conv_len(&self) -> usize {
        self.channels() * (self.kernel - 1)
    }

    /// The two buffer lengths a state needs, or `None` when the geometry cannot be addressed.
    /// `Geometry` values reach `prepare` only through [`GdnParams::geometry`], which rejects the
    /// overflowing case, so the unchecked products below are in range wherever they are used.
    fn buffer_lens(&self) -> Option<(usize, usize)> {
        let key_dim = self.key_heads.checked_mul(self.width)?;
        let value_dim = self.value_heads.checked_mul(self.width)?;
        let channels = key_dim.checked_mul(2)?.checked_add(value_dim)?;
        let state_len = value_dim.checked_mul(self.width)?;
        let conv_len = channels.checked_mul(self.kernel - 1)?;

        Some((state_len, conv_len))
    }

    fn check_inputs(&self, step: &GdnInput<'_>) -> Result<(), &'static str> {
        if step.qkv.len() != self.channels() {
            return Err("GdnInput: qkv length must be 2*key_heads*width + value_heads*width");
        }
        if self.kernel.checked_mul(self.channels()) != Some(step.conv.len()) {
            return Err("GdnInput: conv length must be kernel*channels");
        }
        if step.z.len() != self.value_dim() {
            return Err("GdnInput: z length must be value_heads*width");
        }
        if step.norm.len() != self.width {
            return Err("GdnInput: norm length must be width");
        }
        for field in [
            step.alpha.len(),
            step.beta.len(),
            step.dt.len(),
            step.a.len(),
        ] {
            if field != self.value_heads {
                return Err("GdnInput: alpha, beta, dt and a must each hold one value per head");
            }
        }

        Ok(())
    }
}

/// The graph's softplus: `x > 20 ? x : log1p(exp(x))`.
fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Depthwise causal convolution plus SiLU over the packed channels.
///
/// Returns the activated channels and the successor history. Tap 0 of `weights` reads the OLDEST
/// history column and the new input is tap `kernel - 1`, as `ggml_ssm_conv` does. Sums are `f32`
/// in ascending tap order; the pinned op notes it does not use the double-precision dot here.
fn conv_step(
    history: &[f32],
    input: &[f32],
    weights: &[f32],
    kernel: usize,
    channels: usize,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let mut activated = zeroed(channels)?;
    let mut next = zeroed(channels * (kernel - 1))?;
    conv_into(history, input, weights, kernel, &mut activated, &mut next);
    Ok((activated, next))
}

/// Evaluate a disjoint channel range into its own output/history buffers.
fn conv_into(
    history: &[f32],
    input: &[f32],
    weights: &[f32],
    kernel: usize,
    activated: &mut [f32],
    next: &mut [f32],
) {
    let taps = kernel - 1;
    debug_assert_eq!(activated.len(), input.len());
    debug_assert_eq!(weights.len(), input.len() * kernel);
    debug_assert_eq!(history.len(), input.len() * taps);
    debug_assert_eq!(next.len(), history.len());
    for (channel, &value) in input.iter().enumerate() {
        let weight = &weights[channel * kernel..(channel + 1) * kernel];
        let kept = &history[channel * taps..(channel + 1) * taps];

        let mut sum = 0.0f32;
        for tap in 0..taps {
            sum += kept[tap] * weight[tap];
        }
        sum += value * weight[taps];

        activated[channel] = silu(sum);
        if taps > 0 {
            next[channel * taps..channel * taps + taps - 1].copy_from_slice(&kept[1..taps]);
            next[channel * taps + taps - 1] = value;
        }
    }
}

/// `build_gdn_l2_norm` per row: `rms_norm(x, eps/n) * 1/sqrt(n)`.
///
/// The two steps are kept apart on purpose — that is the reference's rounding — and the sum is
/// formed in `f64` because `ggml_rms_norm` accumulates in `ggml_float`. The effective divisor is
/// `sqrt(sum(x^2) + eps)`: `eps` is absolute on the squared norm, never on the mean.
fn l2_normalise(rows: &mut [f32], width: usize, epsilon: f32) {
    let n = width as f32;
    let eps_over_n = epsilon / n;
    let after_scale = 1.0 / n.sqrt();

    for row in rows.chunks_exact_mut(width) {
        let mut sum = 0.0f64;
        for &value in row.iter() {
            sum += (value * value) as f64;
        }
        let mean = (sum / width as f64) as f32;
        let scale = 1.0 / (mean + eps_over_n).sqrt();
        for value in row.iter_mut() {
            *value = (*value * scale) * after_scale;
        }
    }
}

/// The per-token operands of [`delta_step`]: q and k normalised, v raw, and the two per-head
/// scalars already activated.
struct DeltaInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    decay: &'a [f32],
    beta: &'a [f32],
}

/// The delta rule: decay, write `k ⊗ (v - Sᵀk)·beta` into the state, read out through q.
///
/// `state` is `(i, head, j)` and is updated in place; `readout` receives `Sᵀq * 1/sqrt(width)`
/// per head. Order per token: scale the whole head matrix by the decay, then the rank-1 update,
/// then the readout — the state the readout sees already includes this token.
fn delta_step(
    state: &mut [f32],
    inputs: &DeltaInputs<'_>,
    geometry: &Geometry,
    readout: &mut [f32],
) {
    let DeltaInputs {
        q,
        k,
        v,
        decay,
        beta,
    } = *inputs;
    let width = geometry.width;
    let stride = width * geometry.value_heads;
    let scale = 1.0 / (width as f32).sqrt();

    for head in 0..geometry.value_heads {
        let source = head % geometry.key_heads;
        let k_row = &k[source * width..(source + 1) * width];
        let q_row = &q[source * width..(source + 1) * width];
        let v_row = &v[head * width..(head + 1) * width];
        let base = head * width;

        for i in 0..width {
            let row = &mut state[base + i * stride..base + i * stride + width];
            for value in row.iter_mut() {
                *value *= decay[head];
            }
        }

        for j in 0..width {
            let mut contraction = 0.0f32;
            for i in 0..width {
                contraction += state[base + i * stride + j] * k_row[i];
            }
            let delta = (v_row[j] - contraction) * beta[head];
            for i in 0..width {
                state[base + i * stride + j] += k_row[i] * delta;
            }

            let mut dot = 0.0f32;
            for i in 0..width {
                dot += state[base + i * stride + j] * q_row[i];
            }
            readout[head * width + j] = dot * scale;
        }
    }
}

/// The closing norm: `rms_norm(readout, eps) * ssm_norm * sigmoid(z)`, one row per value head.
///
/// The mean is rounded to `f32` before `eps` is added, as `ggml_compute_forward_rms_norm_f32`
/// does, and the three multiplies stay separate for the same reason.
fn norm_gated(
    readout: &[f32],
    z: &[f32],
    gamma: &[f32],
    geometry: &Geometry,
    epsilon: f32,
) -> Result<Vec<f32>, &'static str> {
    let width = geometry.width;
    let mut out = zeroed(geometry.value_dim())?;

    for head in 0..geometry.value_heads {
        let row = &readout[head * width..(head + 1) * width];
        let gate = &z[head * width..(head + 1) * width];

        let mut sum = 0.0f64;
        for &value in row.iter() {
            sum += (value * value) as f64;
        }
        let mean = (sum / width as f64) as f32;
        let scale = 1.0 / (mean + epsilon).sqrt();

        for j in 0..width {
            out[head * width + j] = ((row[j] * scale) * gamma[j]) * sigmoid(gate[j]);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    //! Fixtures for the recurrence, its gates and its layouts.
    //!
    //! Two references are used and neither is the production code: `reference` below is an `f64`
    //! transcription of the pinned graph written in the REFERENCE layout `(i, j, head)` — so a
    //! layout error shifts numbers instead of hiding — and the anchor constants were generated by
    //! an independent Python transcription of `qwen4exp.cpp`/`models.h`/`ops.cpp`. Each rival
    //! reading named in the module docs is asserted observable, so the fixtures cannot pass while
    //! accepting a well-shaped mistake.

    use super::*;

    // ---- anchors, from an independent f64 transcription (see the module docs) ----------------
    // Tiny fixture: width 2, 2 key heads, 4 value heads, kernel 3, three tokens.
    const ANCHOR_OUT_TOKEN0: [f64; 8] = [
        -6.671777415e-02f64,
        -6.371667857e-03f64,
        -3.262460319e-02f64,
        3.686091519e-01f64,
        1.276428465e-02f64,
        1.021937992e+00f64,
        1.390531635e-02f64,
        5.937074225e-01f64,
    ];
    const ANCHOR_OUT_TOKEN1: [f64; 8] = [
        -1.866673235e-02f64,
        1.476661403e-01f64,
        3.482571531e-03f64,
        3.207481741e-01f64,
        2.467888948e-02f64,
        4.171142674e-01f64,
        -2.640125057e-02f64,
        -6.535778476e-01f64,
    ];
    const ANCHOR_OUT_TOKEN2: [f64; 8] = [
        -1.968136157e-02f64,
        1.242525147e-03f64,
        6.959936248e-02f64,
        9.481025776e-02f64,
        -5.410134297e-02f64,
        -3.241476400e-01f64,
        6.452599723e-02f64,
        -1.476953432e-01f64,
    ];
    const ANCHOR_STATE_TOKEN2: [f64; 16] = [
        -2.058205852e-02f64,
        -1.194904870e-01f64,
        -1.964522144e-03f64,
        7.923052212e-02f64,
        -5.199017123e-01f64,
        -5.443610580e-01f64,
        -8.485854267e-02f64,
        -1.484102535e-03f64,
        -1.241187290e-01f64,
        -4.890388077e-03f64,
        2.594890951e-01f64,
        7.551934454e-02f64,
        -5.251430507e-02f64,
        -5.260783183e-02f64,
        4.056985084e-01f64,
        -1.165557220e-01f64,
    ];
    // channel-major, oldest tap first: conv[c*(kernel-1) + t]
    const ANCHOR_CONV_TOKEN2: [f64; 32] = [
        7.500000000e-01f64,
        7.500000000e-01f64,
        9.375000000e-01f64,
        5.000000000e-01f64,
        -9.375000000e-01f64,
        8.125000000e-01f64,
        -9.375000000e-01f64,
        6.250000000e-01f64,
        6.250000000e-01f64,
        -6.875000000e-01f64,
        6.250000000e-02f64,
        -6.250000000e-02f64,
        1.250000000e-01f64,
        -3.125000000e-01f64,
        -9.375000000e-01f64,
        1.875000000e-01f64,
        -8.750000000e-01f64,
        9.375000000e-01f64,
        -5.625000000e-01f64,
        5.625000000e-01f64,
        6.250000000e-01f64,
        -1.250000000e-01f64,
        -8.750000000e-01f64,
        6.875000000e-01f64,
        -6.875000000e-01f64,
        5.625000000e-01f64,
        -8.125000000e-01f64,
        6.875000000e-01f64,
        1.875000000e-01f64,
        -3.125000000e-01f64,
        -7.500000000e-01f64,
        2.500000000e-01f64,
    ];

    /// The fixture's input stream: one 64-bit LCG, values in ±[1, 15]/16.
    ///
    /// Every value is `m * 2^-4` with `m` an integer ≤ 15, so the bits are exact in `f32` and in
    /// `f64` and the Python anchors were generated from the same stream.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn value(&mut self) -> f32 {
            let token = self.next();
            let magnitude = (token % 15 + 1) as f32 * 0.0625;
            if (token / 15).is_multiple_of(2) {
                -magnitude
            } else {
                magnitude
            }
        }

        fn values(&mut self, len: usize) -> Vec<f32> {
            (0..len).map(|_| self.value()).collect()
        }
    }

    /// A layer's constants plus the projections of the tokens that will be pushed through it.
    struct Layer {
        params: GdnParams,
        dt: Vec<f32>,
        a: Vec<f32>,
        conv: Vec<f32>,
        norm: Vec<f32>,
    }

    /// One token's projection outputs.
    struct Token {
        qkv: Vec<f32>,
        z: Vec<f32>,
        alpha: Vec<f32>,
        beta: Vec<f32>,
    }

    impl Layer {
        fn new(
            width: usize,
            key_heads: usize,
            value_heads: usize,
            kernel: usize,
            seed: u64,
        ) -> Self {
            let params = GdnParams {
                width,
                key_heads,
                value_heads,
                kernel,
                epsilon: 1e-6,
            };
            let geometry = params.geometry().expect("fixture geometry");
            let mut stream = Stream(seed);

            let dt = stream.values(value_heads);
            // ssm_a is `-exp(A_log)`: negative in the artifact, so the decay lands in (0, 1)
            let a: Vec<f32> = (0..value_heads)
                .map(|_| -stream.value().abs() - 0.25)
                .collect();
            let conv = stream.values(kernel * geometry.channels());
            let norm = (0..width).map(|_| 1.0 + stream.value()).collect();

            Self {
                params,
                dt,
                a,
                conv,
                norm,
            }
        }

        /// The pinned pack: width 128, 16 key heads, 48 value heads, kernel 4.
        fn pinned() -> Self {
            Self::new(128, 16, 48, 4, 0x9a5a_1000)
        }

        fn tiny() -> Self {
            Self::new(2, 2, 4, 3, 0x0deed)
        }

        fn token(&self, stream: &mut Stream) -> Token {
            let geometry = self.params.geometry().expect("fixture geometry");
            Token {
                qkv: stream.values(geometry.channels()),
                // z is a projection output and can be any real; the gate is a sigmoid of it
                z: stream
                    .values(geometry.value_dim())
                    .iter()
                    .map(|v| v * 2.0)
                    .collect(),
                alpha: stream
                    .values(self.params.value_heads)
                    .iter()
                    .map(|v| v * 2.0)
                    .collect(),
                beta: stream.values(self.params.value_heads),
            }
        }

        fn input<'a>(&'a self, token: &'a Token) -> GdnInput<'a> {
            GdnInput {
                qkv: &token.qkv,
                z: &token.z,
                alpha: &token.alpha,
                beta: &token.beta,
                dt: &self.dt,
                a: &self.a,
                conv: &self.conv,
                norm: &self.norm,
            }
        }
    }

    /// Rival readings, each of which must be observable in the output.
    #[derive(Clone, Copy)]
    struct Rival {
        /// `h / (value_heads / key_heads)` instead of `h % key_heads`.
        interleave_heads: bool,
        /// Decay applied after the rank-1 update instead of before.
        decay_after: bool,
        /// Conv history read newest first.
        conv_newest_first: bool,
        /// Readout left unscaled instead of `* 1/sqrt(width)`.
        no_readout_scale: bool,
        /// `silu` instead of `sigmoid` on the closing gate.
        silu_gate: bool,
        /// L2 `eps` on the mean instead of on the squared norm.
        l2_on_mean: bool,
    }

    impl Rival {
        const NONE: Rival = Rival {
            interleave_heads: false,
            decay_after: false,
            conv_newest_first: false,
            no_readout_scale: false,
            silu_gate: false,
            l2_on_mean: false,
        };
    }

    /// The reference layer in `f64`, state in the REFERENCE layout `(i, j, head)` with the head
    /// fastest: `state[(i*width + j)*value_heads + h]`.
    struct Reference {
        out: Vec<f64>,
        state: Vec<f64>,
        conv: Vec<f64>,
    }

    fn reference(
        layer: &Layer,
        token: &Token,
        state: &[f64],
        conv: &[f64],
        rival: Rival,
    ) -> Reference {
        let width = layer.params.width;
        let key_heads = layer.params.key_heads;
        let value_heads = layer.params.value_heads;
        let kernel = layer.params.kernel;
        let eps = layer.params.epsilon as f64;
        let channels = 2 * key_heads * width + value_heads * width;
        let taps = kernel - 1;
        let f64_of = |values: &[f32]| values.iter().map(|&v| v as f64).collect::<Vec<f64>>();

        let qkv = f64_of(&token.qkv);
        let z = f64_of(&token.z);
        let alpha = f64_of(&token.alpha);
        let beta = f64_of(&token.beta);
        let dt = f64_of(&layer.dt);
        let a = f64_of(&layer.a);
        let weights = f64_of(&layer.conv);
        let gamma = f64_of(&layer.norm);

        let softplus_ref = |x: f64| if x > 20.0 { x } else { x.exp().ln_1p() };
        let sigmoid_ref = |x: f64| 1.0 / (1.0 + (-x).exp());

        // depthwise causal conv, oldest history column first, SiLU on the whole packed output
        let mut activated = vec![0.0f64; channels];
        for channel in 0..channels {
            let mut sum = 0.0f64;
            for tap in 0..taps {
                let column = if rival.conv_newest_first {
                    taps - 1 - tap
                } else {
                    tap
                };
                sum += conv[channel * taps + column] * weights[channel * kernel + tap];
            }
            sum += qkv[channel] * weights[channel * kernel + taps];
            activated[channel] = sum / (1.0 + (-sum).exp());
        }
        let mut next_conv = vec![0.0f64; channels * taps];
        for channel in 0..channels {
            for tap in 0..taps.saturating_sub(1) {
                next_conv[channel * taps + tap] = conv[channel * taps + tap + 1];
            }
            if taps > 0 {
                next_conv[channel * taps + taps - 1] = qkv[channel];
            }
        }

        let l2 = |row: &[f64]| -> Vec<f64> {
            let sum: f64 = row.iter().map(|v| v * v).sum();
            let divisor = if rival.l2_on_mean {
                sum / width as f64 + eps
            } else {
                sum + eps
            };
            let inverse = 1.0 / divisor.sqrt();
            row.iter().map(|v| v * inverse).collect()
        };
        let q: Vec<Vec<f64>> = (0..key_heads)
            .map(|h| l2(&activated[h * width..(h + 1) * width]))
            .collect();
        let k: Vec<Vec<f64>> = (0..key_heads)
            .map(|h| l2(&activated[(key_heads + h) * width..(key_heads + h + 1) * width]))
            .collect();
        let v: Vec<&[f64]> = (0..value_heads)
            .map(|h| {
                let start = (2 * key_heads + h) * width;
                &activated[start..start + width]
            })
            .collect();

        let scale = 1.0 / (width as f64).sqrt();
        let mut next_state = state.to_vec();
        let mut readout = vec![0.0f64; value_heads * width];
        for head in 0..value_heads {
            let source = if rival.interleave_heads {
                head / (value_heads / key_heads)
            } else {
                head % key_heads
            };
            let decay = (softplus_ref(alpha[head] + dt[head]) * a[head]).exp();
            let gain = sigmoid_ref(beta[head]);
            let at = |i: usize, j: usize| (i * width + j) * value_heads + head;

            let mut row = vec![0.0f64; width];
            for j in 0..width {
                if !rival.decay_after {
                    for i in 0..width {
                        next_state[at(i, j)] *= decay;
                    }
                }
                let contraction: f64 = (0..width)
                    .map(|i| next_state[at(i, j)] * k[source][i])
                    .sum();
                let delta = (v[head][j] - contraction) * gain;
                for i in 0..width {
                    next_state[at(i, j)] += k[source][i] * delta;
                }
                if rival.decay_after {
                    for i in 0..width {
                        next_state[at(i, j)] *= decay;
                    }
                }
                let dot: f64 = (0..width)
                    .map(|i| next_state[at(i, j)] * q[source][i])
                    .sum();
                row[j] = if rival.no_readout_scale {
                    dot
                } else {
                    dot * scale
                };
            }
            readout[head * width..(head + 1) * width].copy_from_slice(&row);
        }

        let mut out = vec![0.0f64; value_heads * width];
        for head in 0..value_heads {
            let row = &readout[head * width..(head + 1) * width];
            let mean: f64 = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
            let inverse = 1.0 / (mean + eps).sqrt();
            for j in 0..width {
                let gate = if rival.silu_gate {
                    let g = z[head * width + j];
                    g / (1.0 + (-g).exp())
                } else {
                    sigmoid_ref(z[head * width + j])
                };
                out[head * width + j] = row[j] * inverse * gamma[j] * gate;
            }
        }

        Reference {
            out,
            state: next_state,
            conv: next_conv,
        }
    }

    /// Maps the reference's `(i, j, head)` state into this module's `(i, head, j)` order.
    fn production_layout(reference_state: &[f64], width: usize, value_heads: usize) -> Vec<f64> {
        let mut mapped = vec![0.0; reference_state.len()];
        for i in 0..width {
            for head in 0..value_heads {
                for j in 0..width {
                    mapped[(i * value_heads + head) * width + j] =
                        reference_state[(i * width + j) * value_heads + head];
                }
            }
        }
        mapped
    }

    fn relative_l1(got: &[f32], want: &[f64]) -> f64 {
        let mut difference = 0.0;
        let mut magnitude = 0.0;
        for (g, w) in got.iter().zip(want.iter()) {
            difference += (*g as f64 - w).abs();
            magnitude += w.abs();
        }
        difference / if magnitude > 1e-30 { magnitude } else { 1e-30 }
    }

    /// Runs `tokens` through a fresh `GdnState`, returning every output and the final state; the
    /// f64 reference rides along and is checked at each step.
    fn run_and_check(layer: &Layer, tokens: &[Token], tolerance: f64) -> (Vec<Vec<f32>>, GdnState) {
        let width = layer.params.width;
        let value_heads = layer.params.value_heads;
        let mut state = GdnState::new(&layer.params).expect("state");
        let mut reference_state = vec![0.0f64; state.recurrent().len()];
        let mut reference_conv = vec![0.0f64; state.conv_history().len()];
        let mut outputs = Vec::new();

        for (index, token) in tokens.iter().enumerate() {
            let (out, next) = state
                .prepare(&layer.params, layer.input(token))
                .expect("prepare");
            let want = reference(layer, token, &reference_state, &reference_conv, Rival::NONE);

            let out_error = relative_l1(&out, &want.out);
            let state_error = relative_l1(
                next.recurrent(),
                &production_layout(&want.state, width, value_heads),
            );
            let conv_error = relative_l1(next.conv_history(), &want.conv);
            assert!(
                out_error <= tolerance,
                "token {index}: out rel {out_error:e}"
            );
            assert!(
                state_error <= tolerance,
                "token {index}: state rel {state_error:e}"
            );
            assert!(
                conv_error <= tolerance,
                "token {index}: conv rel {conv_error:e}"
            );

            outputs.push(out);
            reference_state = want.state;
            reference_conv = want.conv;
            state = next;
        }

        (outputs, state)
    }

    /// Runs the f64 reference from a fresh state with one rival reading, returning its per-token
    /// outputs. The rivals exist so each wrong reading is shown to move the number.
    fn rival_outputs(layer: &Layer, tokens: &[Token], rival: Rival) -> Vec<Vec<f64>> {
        let width = layer.params.width;
        let value_heads = layer.params.value_heads;
        let channels = 2 * layer.params.key_heads * width + value_heads * width;
        let mut state = vec![0.0f64; value_heads * width * width];
        let mut conv = vec![0.0f64; channels * (layer.params.kernel - 1)];
        let mut outputs = Vec::new();
        for token in tokens {
            let want = reference(layer, token, &state, &conv, rival);
            state = want.state;
            conv = want.conv;
            outputs.push(want.out);
        }

        outputs
    }

    #[test]
    fn tiny_fixture_matches_independent_anchor_constants() {
        let layer = Layer::tiny();
        let mut stream = Stream(0x5eed);
        let tokens: Vec<Token> = (0..3).map(|_| layer.token(&mut stream)).collect();
        let anchors = [
            &ANCHOR_OUT_TOKEN0[..],
            &ANCHOR_OUT_TOKEN1[..],
            &ANCHOR_OUT_TOKEN2[..],
        ];

        let mut state = GdnState::new(&layer.params).expect("state");
        for (index, token) in tokens.iter().enumerate() {
            let (out, next) = state
                .prepare(&layer.params, layer.input(token))
                .expect("prepare");
            let error = relative_l1(&out, anchors[index]);
            assert!(error <= 1e-6, "token {index}: out rel {error:e}");
            state = next;
        }

        let error = relative_l1(state.recurrent(), &ANCHOR_STATE_TOKEN2);
        assert!(error <= 1e-6, "state rel {error:e}");
        let error = relative_l1(state.conv_history(), &ANCHOR_CONV_TOKEN2);
        assert!(error <= 1e-6, "conv rel {error:e}");
    }

    #[test]
    fn pinned_geometry_matches_the_f64_reference_over_a_sequence() {
        let layer = Layer::pinned();
        let mut stream = Stream(0xa11c_e000);
        let tokens: Vec<Token> = (0..3).map(|_| layer.token(&mut stream)).collect();
        run_and_check(&layer, &tokens, 1e-6);
    }

    #[test]
    fn the_state_carries_a_nontrivial_history() {
        let layer = Layer::tiny();
        let mut stream = Stream(0xca44);
        let token = layer.token(&mut stream);

        let empty = GdnState::new(&layer.params).expect("state");
        let (first, after_first) = empty
            .prepare(&layer.params, layer.input(&token))
            .expect("prepare");
        let (second, after_second) = after_first
            .prepare(&layer.params, layer.input(&token))
            .expect("prepare");

        // identical inputs, different output: the recurrence is doing work
        let delta: f64 = first
            .iter()
            .zip(second.iter())
            .map(|(a, b)| (a - b).abs() as f64)
            .sum();
        assert!(
            delta > 1e-3,
            "the second token must differ, moved {delta:e}"
        );
        assert_ne!(after_first.recurrent(), after_second.recurrent());
        // and the conv history advanced by one column
        assert_ne!(after_first.conv_history(), after_second.conv_history());
    }

    #[test]
    fn value_heads_read_key_heads_modulo() {
        // 4 value heads on 2 key heads: [0,1,0,1] under modulo, [0,0,1,1] under interleave
        let layer = Layer::tiny();
        let mut stream = Stream(0x51de);
        let tokens: Vec<Token> = (0..2).map(|_| layer.token(&mut stream)).collect();
        let (outputs, _) = run_and_check(&layer, &tokens, 1e-6);

        let rival = rival_outputs(
            &layer,
            &tokens,
            Rival {
                interleave_heads: true,
                ..Rival::NONE
            },
        );
        let difference = relative_l1(&outputs[1], &rival[1]);
        assert!(
            difference > 0.05,
            "modulo vs interleave moved only {difference:e}"
        );
    }

    #[test]
    fn the_decay_applies_before_the_rank_one_update() {
        let layer = Layer::pinned();
        let mut stream = Stream(0xdec4);
        let tokens: Vec<Token> = (0..2).map(|_| layer.token(&mut stream)).collect();
        let (outputs, _) = run_and_check(&layer, &tokens, 1e-6);

        let rival = rival_outputs(
            &layer,
            &tokens,
            Rival {
                decay_after: true,
                ..Rival::NONE
            },
        );
        let difference = relative_l1(&outputs[1], &rival[1]);
        assert!(
            difference > 0.05,
            "decay after the update moved only {difference:e}"
        );
    }

    #[test]
    fn the_convolution_reads_the_oldest_history_column_first() {
        let layer = Layer::tiny(); // kernel 3 keeps two history columns
        let mut stream = Stream(0xc0ff);
        let tokens: Vec<Token> = (0..2).map(|_| layer.token(&mut stream)).collect();
        let (outputs, _) = run_and_check(&layer, &tokens, 1e-6);

        let rival = rival_outputs(
            &layer,
            &tokens,
            Rival {
                conv_newest_first: true,
                ..Rival::NONE
            },
        );
        let difference = relative_l1(&outputs[1], &rival[1]);
        assert!(
            difference > 0.05,
            "reversed history order moved only {difference:e}"
        );
    }

    #[test]
    fn convolution_channel_ranges_preserve_bits_and_history_order() {
        const CHANNELS: usize = 11;
        let mut stream = Stream(0x6abd);
        let input = stream.values(CHANNELS);
        for kernel in [1, 2, 4] {
            let taps = kernel - 1;
            let history = stream.values(CHANNELS * taps);
            let weights = stream.values(CHANNELS * kernel);
            let (expected, expected_history) =
                conv_step(&history, &input, &weights, kernel, CHANNELS).unwrap();
            let mut actual = vec![f32::NAN; CHANNELS];
            let mut actual_history = vec![f32::NAN; CHANNELS * taps];
            for range in [0..3, 3..10, 10..11] {
                let slice = |stride| range.start * stride..range.end * stride;
                conv_into(
                    &history[slice(taps)],
                    &input[range.clone()],
                    &weights[slice(kernel)],
                    kernel,
                    &mut actual[range.clone()],
                    &mut actual_history[slice(taps)],
                );
            }
            let bits_equal = |a: &[f32], b: &[f32]| {
                a.iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits()))
            };
            assert!(bits_equal(&actual, &expected));
            assert!(bits_equal(&actual_history, &expected_history));
        }
    }

    #[test]
    fn the_readout_is_scaled_by_the_inverse_head_root() {
        // Checked on the raw readout, where the scale is visible: the closing RMS norm divides by
        // the row's own RMS, so it removes any positive factor the readout carries.
        let geometry = Geometry {
            width: 8,
            key_heads: 2,
            value_heads: 3,
            kernel: 1,
        };
        let mut stream = Stream(0x5ca1);
        let q = stream.values(geometry.key_dim());
        let k = stream.values(geometry.key_dim());
        let v = stream.values(geometry.value_dim());
        let decay = vec![0.5f32; geometry.value_heads];
        let beta = vec![0.75f32; geometry.value_heads];

        let mut state = vec![0.0f32; geometry.state_len()];
        let mut readout = vec![0.0f32; geometry.value_dim()];
        delta_step(
            &mut state,
            &DeltaInputs {
                q: &q,
                k: &k,
                v: &v,
                decay: &decay,
                beta: &beta,
            },
            &geometry,
            &mut readout,
        );

        let scale = 1.0 / (geometry.width as f32).sqrt();
        let mut worst: f64 = 0.0;
        for head in 0..geometry.value_heads {
            let source = head % geometry.key_heads;
            for j in 0..geometry.width {
                let mut dot = 0.0f64;
                for i in 0..geometry.width {
                    let value =
                        state[(i * geometry.value_heads + head) * geometry.width + j] as f64;
                    dot += value * q[source * geometry.width + i] as f64;
                }
                let want = dot * scale as f64;
                let got = readout[head * geometry.width + j] as f64;
                worst = worst.max((got - want).abs() / want.abs().max(1e-30));
            }
        }
        assert!(
            worst <= 1e-6,
            "readout is not S^T q / sqrt(width): rel {worst:e}"
        );
    }

    #[test]
    fn the_closing_norm_hides_the_readout_scale() {
        // rms_norm(c * o) = rms_norm(o) for any c > 0, so the only leak is the norm's eps. That is
        // why the readout scale cannot be observed through `prepare`.
        let layer = Layer::tiny();
        let mut stream = Stream(0x5ca2);
        let tokens: Vec<Token> = (0..2).map(|_| layer.token(&mut stream)).collect();
        let (outputs, _) = run_and_check(&layer, &tokens, 1e-6);

        let rival = rival_outputs(
            &layer,
            &tokens,
            Rival {
                no_readout_scale: true,
                ..Rival::NONE
            },
        );
        let difference = relative_l1(&outputs[1], &rival[1]);
        assert!(
            difference < 1e-3,
            "the closing norm should hide the scale, moved {difference:e}"
        );
    }

    #[test]
    fn the_closing_gate_is_sigmoid_not_silu() {
        let layer = Layer::pinned();
        let mut stream = Stream(0x5191);
        let tokens: Vec<Token> = (0..2).map(|_| layer.token(&mut stream)).collect();
        let (outputs, _) = run_and_check(&layer, &tokens, 1e-6);

        let rival = rival_outputs(
            &layer,
            &tokens,
            Rival {
                silu_gate: true,
                ..Rival::NONE
            },
        );
        let difference = relative_l1(&outputs[1], &rival[1]);
        assert!(
            difference > 0.05,
            "sigmoid vs silu on the gate moved only {difference:e}"
        );
    }

    #[test]
    fn l2_epsilon_is_absolute_on_the_squared_norm() {
        // a realistic row: |x| ~ 33 for width 128, so sum(x^2) ~ 1152
        let width = 128;
        let mut stream = Stream(0x1270);
        let mut values = stream.values(width);
        let original: Vec<f32> = values.clone();
        l2_normalise(&mut values, width, 1e-6);

        let sum: f64 = original.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inverse = 1.0 / (sum + 1e-6).sqrt();
        let want: Vec<f64> = original.iter().map(|&v| v as f64 * inverse).collect();
        let error = relative_l1(&values, &want);
        assert!(error <= 1e-6, "l2 vs x/sqrt(sum+eps): rel {error:e}");

        // the rival reading puts the same eps on the MEAN, a factor of sqrt(width) away
        let mean_inverse = 1.0 / (sum / width as f64 + 1e-6).sqrt();
        let rival: Vec<f64> = original.iter().map(|&v| v as f64 * mean_inverse).collect();
        let difference = relative_l1(&values, &rival);
        assert!(
            difference > 0.05,
            "eps on the sum and on the mean must be distinguishable, moved {difference:e}"
        );

        // a row of zeros stays zero and finite: the eps is what keeps the divisor off zero
        let mut zeros = vec![0.0f32; width];
        l2_normalise(&mut zeros, width, 1e-6);
        assert!(zeros.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn primitives_keep_the_graph_guards() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(silu(0.0), 0.0);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
        // above the threshold the guard returns x itself; without it, exp(100) is inf
        assert_eq!(softplus(100.0), 100.0);
        assert!((softplus(19.0) - 19.0).abs() < 1e-5);
        // a negative a keeps the decay inside (0, 1)
        let decay = (softplus(1.0) * -0.5).exp();
        assert!(decay > 0.0 && decay < 1.0);
    }

    #[test]
    fn prepare_is_pure_and_deterministic() {
        let layer = Layer::tiny();
        let mut stream = Stream(0xb0b0);
        let token = layer.token(&mut stream);

        let start = GdnState::new(&layer.params).expect("state");
        let snapshot = GdnState::new(&layer.params).expect("state");
        let (first_out, first_state) = start
            .prepare(&layer.params, layer.input(&token))
            .expect("prepare");
        assert_eq!(
            start, snapshot,
            "prepare must not mutate the state it borrows"
        );

        let (again_out, again_state) = start
            .prepare(&layer.params, layer.input(&token))
            .expect("prepare");
        assert_eq!(first_out, again_out);
        assert_eq!(first_state, again_state);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pooled_gdn_keeps_readout_and_both_histories_exact() {
        let cpus = crate::cpu::numa::allowed_cpus().unwrap();
        if cpus.len() < 2 {
            return;
        }
        let pooled = CpuExecution::single_node(&cpus[..2]).unwrap();
        let one_worker = CpuExecution::single_node(&cpus[..1]).unwrap();
        let bits_equal = |a: &[f32], b: &[f32]| {
            a.iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits()))
        };
        for layer in [Layer::pinned(), Layer::new(129, 16, 48, 4, 0x1234)] {
            let geometry = layer.params.geometry().unwrap();
            assert!(
                !pooled
                    .row_tasks(geometry.channels(), 12 * size_of::<f32>())
                    .is_empty()
            );
            assert!(
                !pooled
                    .row_tasks(17, (129 * 129 + 4 * 129) * size_of::<f32>())
                    .is_empty()
            );
            let mut stream = Stream(0x65a4);
            let mut oracle = GdnState::new(&layer.params).unwrap();
            let mut actual = GdnState::new(&layer.params).unwrap();
            for _ in 0..3 {
                let token = layer.token(&mut stream);
                let (want, successor) = oracle.prepare(&layer.params, layer.input(&token)).unwrap();
                for execution in [&one_worker, &pooled] {
                    let (got, next) = actual
                        .prepare_on(&layer.params, layer.input(&token), Some(execution))
                        .unwrap();
                    assert!(bits_equal(&got, &want));
                    assert!(bits_equal(&next.state, &successor.state));
                    assert!(bits_equal(&next.conv, &successor.conv));
                    if std::ptr::eq(execution, &pooled) {
                        actual = next;
                    }
                }
                oracle = successor;
            }
            let mut bad = layer.token(&mut stream);
            bad.qkv[0] = f32::NAN;
            assert!(
                actual
                    .prepare_on(&layer.params, layer.input(&bad), Some(&pooled))
                    .is_err()
            );
            assert!(bits_equal(&actual.state, &oracle.state));
            assert!(bits_equal(&actual.conv, &oracle.conv));
        }
    }

    #[test]
    fn a_non_finite_token_is_refused_rather_than_stored() {
        let layer = Layer::tiny();
        let mut stream = Stream(0xf1a7);
        let mut token = layer.token(&mut stream);
        let start = GdnState::new(&layer.params).expect("state");
        let snapshot = GdnState::new(&layer.params).expect("state");

        token.qkv[0] = f32::NAN;
        let refused = start.prepare(&layer.params, layer.input(&token));
        assert!(refused.is_err(), "a NaN channel must not produce a state");
        assert_eq!(
            start, snapshot,
            "a refused token must not disturb the state"
        );

        // and a NaN decay reaches the same guard through alpha
        token.qkv[0] = 0.5;
        token.alpha[0] = f32::NAN;
        assert!(start.prepare(&layer.params, layer.input(&token)).is_err());

        // an INFINITE alpha is not an error: softplus keeps it, the negative ssm_a makes the
        // exponent -inf, and the decay underflows to exactly zero
        token.alpha[0] = f32::INFINITY;
        token.alpha[1] = 0.0;
        let (out, next) = start
            .prepare(&layer.params, layer.input(&token))
            .expect("an infinite decay argument is finite arithmetic");
        assert!(next.recurrent().iter().all(|v| v.is_finite()));
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_cloned_state_restores_a_boundary() {
        let layer = Layer::tiny();
        let mut stream = Stream(0x2e57);
        let tokens: Vec<Token> = (0..3).map(|_| layer.token(&mut stream)).collect();

        let empty = GdnState::new(&layer.params).expect("state");
        let (_, after_first) = empty
            .prepare(&layer.params, layer.input(&tokens[0]))
            .expect("prepare");
        // Component-only witness; the executor's charged path is tested separately.
        let checkpoint = GdnState {
            geometry: after_first.geometry,
            state: after_first.state.clone(),
            conv: after_first.conv.clone(),
        };

        let (committed_out, committed) = after_first
            .prepare(&layer.params, layer.input(&tokens[1]))
            .expect("prepare");
        let (replayed_out, replayed) = checkpoint
            .prepare(&layer.params, layer.input(&tokens[1]))
            .expect("prepare");

        assert_eq!(committed_out, replayed_out);
        assert_eq!(committed, replayed);
    }

    #[test]
    fn geometry_and_input_errors_are_reported() {
        let good = Layer::tiny();
        let mut stream = Stream(0xdead);
        let token = good.token(&mut stream);

        let zero_width = GdnParams {
            width: 0,
            key_heads: 2,
            value_heads: 4,
            kernel: 3,
            epsilon: 1e-6,
        };
        assert!(GdnState::new(&zero_width).is_err());

        let not_multiple = GdnParams {
            width: 2,
            key_heads: 3,
            value_heads: 4,
            kernel: 3,
            epsilon: 1e-6,
        };
        assert!(GdnState::new(&not_multiple).is_err());

        let zero_kernel = GdnParams {
            width: 2,
            key_heads: 2,
            value_heads: 4,
            kernel: 0,
            epsilon: 1e-6,
        };
        assert!(GdnState::new(&zero_kernel).is_err());

        let bad_epsilon = GdnParams {
            width: 2,
            key_heads: 2,
            value_heads: 4,
            kernel: 3,
            epsilon: -1.0,
        };
        assert!(GdnState::new(&bad_epsilon).is_err());

        // a geometry whose buffers cannot be addressed is refused before any allocation
        let overflow = GdnParams {
            width: 1 << 40,
            key_heads: 1,
            value_heads: 1,
            kernel: 1,
            epsilon: 1e-6,
        };
        assert!(GdnState::new(&overflow).is_err());

        // a state built for one geometry cannot accept another layer's params
        let state = GdnState::new(&good.params).expect("state");
        let other = GdnParams {
            width: 2,
            key_heads: 2,
            value_heads: 4,
            kernel: 2,
            epsilon: 1e-6,
        };
        assert!(state.prepare(&other, good.input(&token)).is_err());

        // width is the PER-HEAD width. Passing n_embd in its place (2560 here) must be caught by
        // the channel count rather than produce a plausible number; the small analogue below
        // keeps the allocation sane and exercises the same check.
        let n_embd_shaped = GdnParams {
            width: 16,
            key_heads: 2,
            value_heads: 4,
            kernel: 3,
            epsilon: 1e-6,
        };
        let wide = GdnState::new(&n_embd_shaped).expect("state");
        assert!(wide.prepare(&n_embd_shaped, good.input(&token)).is_err());

        // every input length is checked
        let short = GdnInput {
            qkv: &token.qkv[1..],
            ..good.input(&token)
        };
        assert!(state.prepare(&good.params, short).is_err());
        let short = GdnInput {
            z: &token.z[1..],
            ..good.input(&token)
        };
        assert!(state.prepare(&good.params, short).is_err());
        let short = GdnInput {
            alpha: &token.alpha[1..],
            ..good.input(&token)
        };
        assert!(state.prepare(&good.params, short).is_err());
        let short = GdnInput {
            conv: &good.conv[1..],
            ..good.input(&token)
        };
        assert!(state.prepare(&good.params, short).is_err());
        let short = GdnInput {
            norm: &good.norm[1..],
            ..good.input(&token)
        };
        assert!(state.prepare(&good.params, short).is_err());
    }
}
