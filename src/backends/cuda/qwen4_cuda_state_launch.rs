//! MOD-05 M2: one Qwen4 target layer's mixer launches, in the order `qwen4_state.cu`
//! declares them.
//!
//! [`attention`] is the session's per-layer device step for both mixer kinds: a GDN layer
//! projects `attn_qkv_gate` and `ssm_beta_alpha`, runs the three GDN entries, and projects
//! `ssm_out` back to the residual width; a QSA layer projects `attn_q`/`attn_k`/`attn_v`,
//! runs the cell path's five entries (norm and rotate once for the query rows and once for
//! the key rows), and projects `attn_output`. Both kinds therefore take one layer input and
//! leave one layer output, and neither allocates: every span is the card's scratch, the
//! caller's layer bank, or a resident weight.
//!
//! The state ABI is `qwen4_state.cu`'s: spans are caller-owned device memory alive
//! until the launch stream completes, no two overlap except where an entry declares that its
//! output may alias its input, and `bad` is one sticky word the caller clears once
//! per card and reads at the synchronous handoff. This module launches on the card's current
//! context and stream, passes `card.bad` to every entry, and never reads it back.
//!
//! Geometry is pinned to Qwen4-35B-A3B (`docs/qwen4.md`). The caller hands in the layer's
//! planned bank size and this module refuses to carve a different one, so a pack whose
//! dimensions moved fails here instead of writing past a span; the entries themselves check
//! their grid and block for the same reason.
//!
//! Ported arithmetic belongs to `qwen4_state.cu` and `qwen4_projection.cu`; this file only
//! owns operand order, the parity that swaps the recurrent banks, and the cell-prefix
//! selection.

use super::super::qwen4_upload::Qwen4Upload;
use super::{CUdeviceptr, Card, Spans, State};

/// The short path's token bound: the bank carve below is the same law the plan checks.
const MAX_TOKENS: usize = 128;

/// Residual width, and the input width of every layer projection.
const HIDDEN: usize = 2048;

/// GDN geometry: 32 value heads of 128, a 128-wide state, and 8,192 packed conv channels
/// carrying `[q | k | v]` for 16 key and 32 value heads.
const GDN_WIDTH: usize = 128;
const VALUE_HEADS: usize = 32;
const CONV_WIDTH: usize = 8192;
const CONV_TAPS: usize = 3;
const GDN_INNER: usize = 4096;

/// QSA geometry: 16 query and 2 KV heads of 256, with a 64-wide rotated slice.
const QSA_HEADS: usize = 16;
const QSA_KV_HEADS: usize = 2;
const QSA_WIDTH: usize = 256;
const QSA_ROTATE: u32 = 64;
const QSA_Q: usize = QSA_HEADS * QSA_WIDTH;
const QSA_KV: usize = QSA_KV_HEADS * QSA_WIDTH;
const QSA_FUSED: usize = 2 * QSA_Q;

/// One recurrent layer's bank, and the same layer's conv history: both doubled, because the
/// delta entry reads one state matrix while writing a complete successor, and the conv entry
/// reads the kept taps while writing the next three.
const STATE_BYTES: usize = VALUE_HEADS * GDN_WIDTH * GDN_WIDTH * 4;
const HISTORY_BYTES: usize = CONV_WIDTH * CONV_TAPS * 4;
const RECURRENT_BYTES: usize = 2 * (STATE_BYTES + HISTORY_BYTES);

/// One QSA cell across both BF16 banks: a 256-wide key row and a 256-wide value row for each
/// of the two KV heads.
const CELL_BYTES: usize = QSA_KV_HEADS * 2 * QSA_WIDTH * 2;

/// Launch geometry the entries check: one CTA per conv channel bank or GDN head, one CTA per
/// QSA head or row, one thread per column, and one thread per rotation pair.
const GDN_THREADS: u32 = GDN_WIDTH as u32;
const CONV_CTAS: u32 = (CONV_WIDTH / GDN_WIDTH) as u32;
const QSA_THREADS: u32 = QSA_WIDTH as u32;
const QSA_PAIRS: u32 = QSA_ROTATE / 2;

/// One Qwen4 layer's mixer state path: input projections, the mixer's entries, and the
/// projection back to the residual width.
///
/// `layer` is the target-layer index, so it names both the layer's tensors and its block.
/// `pos` is this token's cell, which selects the current recurrent banks by parity and is
/// the causal frontier of the attention selection. `bank` is the caller's whole layer state
/// and `layer_bytes` its planned size, which must be exactly the size this order carves.
///
/// Safety: the caller holds the card's context lease, has this card's context current on its
/// launch stream, and keeps `x`, `out`, `bank`, `card.spans`, `card.bad` and every resident
/// weight alive until that stream completes. `card` and `upload` must be the same card, and
/// `pos < tokens`.
pub(super) unsafe fn attention(
    card: &Card,
    upload: &Qwen4Upload,
    layer: usize,
    qsa: bool,
    pos: u32,
    x: CUdeviceptr,
    out: CUdeviceptr,
    bank: CUdeviceptr,
    eps: f32,
    rope_base: f32,
    tokens: usize,
    layer_bytes: usize,
) -> Result<(), String> {
    if !(1..=MAX_TOKENS).contains(&tokens) {
        return Err(format!(
            "Qwen4 layer {layer}: {tokens} tokens, the short path is 1-{MAX_TOKENS}"
        ));
    }
    if pos as usize >= tokens {
        return Err(format!(
            "Qwen4 layer {layer}: cell {pos} is past the {tokens}-token path"
        ));
    }
    // Safety: the caller established the lease, the current context and the lifetime of
    // every span the callee passes.
    let step = if qsa { qsa_layer } else { gdn_layer };
    unsafe {
        step(
            card,
            upload,
            layer,
            pos,
            x,
            out,
            bank,
            eps,
            rope_base,
            tokens,
            layer_bytes,
        )
    }
}

/// The recurrent stage: conv+L2 norm, the delta rule, the gated norm, then `ssm_out`.
///
/// The banks are chosen by the token's parity rather than swapped after each launch, so a
/// token reads bank `p` and writes bank `1-p`, and the next token reads what this one wrote.
/// A launch that failed leaves the successor half-written in the other bank, which the
/// caller discards with the session when it reads `bad`.
///
/// Safety: as [`attention`].
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_layer(
    card: &Card,
    upload: &Qwen4Upload,
    layer: usize,
    pos: u32,
    x: CUdeviceptr,
    out: CUdeviceptr,
    bank: CUdeviceptr,
    eps: f32,
    _rope_base: f32,
    _tokens: usize,
    layer_bytes: usize,
) -> Result<(), String> {
    if layer_bytes != RECURRENT_BYTES {
        return Err(format!(
            "Qwen4 layer {layer}: the plan sizes {layer_bytes} B of recurrent state, \
             this launch order carves {RECURRENT_BYTES} B"
        ));
    }
    let Spans {
        qkv_gate,
        beta_alpha,
        activated,
        readout,
        gated,
        ..
    } = card.spans;
    let bad = card.bad;
    let (odd, even) = if pos % 2 == 1 {
        (1u64, 0u64)
    } else {
        (0u64, 1u64)
    };
    let (state, next_state) = (
        bank + odd * STATE_BYTES as u64,
        bank + even * STATE_BYTES as u64,
    );
    let history_at = bank + (2 * STATE_BYTES) as u64;
    let (history, next_history) = (
        history_at + odd * HISTORY_BYTES as u64,
        history_at + even * HISTORY_BYTES as u64,
    );
    let (qkv, z) = (qkv_gate, qkv_gate + (CONV_WIDTH as u64) * 4);
    let filter = weight(upload, layer, "ssm_conv1d.weight")?;
    let norm = weight(upload, layer, "ssm_norm.weight")?;
    let dt = weight(upload, layer, "ssm_dt.bias")?;
    let a = weight(upload, layer, "ssm_a")?;
    let eps = f32_bits(eps);

    // Safety: every word names a live span of this card's layer bank, scratch or residency,
    // and the entries' own geometry checks retire the layer on a mismatch.
    unsafe {
        card.project(
            upload,
            &name(layer, "attn_qkv_gate.weight"),
            x,
            qkv_gate,
            HIDDEN as u32,
            (CONV_WIDTH + GDN_INNER) as u32,
        )?;
        card.project(
            upload,
            &name(layer, "ssm_beta_alpha.weight"),
            x,
            beta_alpha,
            HIDDEN as u32,
            (2 * VALUE_HEADS) as u32,
        )?;

        card.launch_state(
            State::GdnConvL2,
            (CONV_CTAS, 1, 1),
            (GDN_THREADS, 1, 1),
            &[qkv, history, filter, next_history, activated, eps, bad],
        )?;
        card.launch_state(
            State::GdnDelta,
            (VALUE_HEADS as u32, 1, 1),
            (GDN_THREADS, 1, 1),
            &[
                activated, beta_alpha, dt, a, state, next_state, readout, bad,
            ],
        )?;
        card.launch_state(
            State::GdnNormGate,
            (VALUE_HEADS as u32, 1, 1),
            (GDN_THREADS, 1, 1),
            &[readout, z, norm, eps, gated, bad],
        )?;
        card.project(
            upload,
            &name(layer, "ssm_out.weight"),
            gated,
            out,
            GDN_INNER as u32,
            HIDDEN as u32,
        )
    }
}

/// The cell stage: norm, rotate and append this token's key and value, attend the causal
/// prefix, gate, then `attn_output`.
///
/// The selection this milestone qualifies is the whole prefix: `cells` holds the identity
/// `0..tokens` (the session writes it once at open), and slot `i` is cell `i`, so
/// `n_cells = live = visible = pos + 1` keeps exactly the cells up to this token and masks
/// every later one. No block is ranked, pruned or streamed here.
///
/// Safety: as [`attention`].
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_layer(
    card: &Card,
    upload: &Qwen4Upload,
    layer: usize,
    pos: u32,
    x: CUdeviceptr,
    out: CUdeviceptr,
    bank: CUdeviceptr,
    eps: f32,
    rope_base: f32,
    tokens: usize,
    layer_bytes: usize,
) -> Result<(), String> {
    if layer_bytes != tokens * CELL_BYTES {
        return Err(format!(
            "Qwen4 layer {layer}: the plan sizes {layer_bytes} B for {tokens} cells, \
             this launch order carves {} B",
            tokens * CELL_BYTES
        ));
    }
    let Spans {
        q_gate,
        q,
        key,
        value,
        context,
        cells,
        gated,
        ..
    } = card.spans;
    let bad = card.bad;
    let k_pool = bank;
    let v_pool = bank + (tokens * CELL_BYTES / 2) as u64;
    let q_norm = weight(upload, layer, "attn_q_norm.weight")?;
    let k_norm = weight(upload, layer, "attn_k_norm.weight")?;
    let eps = f32_bits(eps);
    let base = f32_bits(rope_base);
    let frontier = u64::from(pos + 1);

    // Safety: every word names a live span of this card's layer bank, scratch, cell list or
    // residency; the appended cell is this token's own and an ascending prefix ends with it.
    unsafe {
        card.project(
            upload,
            &name(layer, "attn_q.weight"),
            x,
            q_gate,
            HIDDEN as u32,
            QSA_FUSED as u32,
        )?;
        card.project(
            upload,
            &name(layer, "attn_k.weight"),
            x,
            key,
            HIDDEN as u32,
            QSA_KV as u32,
        )?;
        card.project(
            upload,
            &name(layer, "attn_v.weight"),
            x,
            value,
            HIDDEN as u32,
            QSA_KV as u32,
        )?;

        // The query rows are read as the fused query|gate pairs and written tightly packed,
        // which is where the gate half is dropped; the key rows are 256 wide and alias their
        // own output.
        card.launch_state(
            State::QsaRmsNorm,
            (QSA_HEADS as u32, 1, 1),
            (QSA_THREADS, 1, 1),
            &[
                q_gate,
                q_norm,
                q,
                QSA_HEADS as u64,
                QSA_WIDTH as u64,
                (2 * QSA_WIDTH) as u64,
                eps,
                bad,
            ],
        )?;
        card.launch_state(
            State::QsaRmsNorm,
            (QSA_KV_HEADS as u32, 1, 1),
            (QSA_THREADS, 1, 1),
            &[
                key,
                k_norm,
                key,
                QSA_KV_HEADS as u64,
                QSA_WIDTH as u64,
                QSA_WIDTH as u64,
                eps,
                bad,
            ],
        )?;
        card.launch_state(
            State::QsaRope,
            (QSA_HEADS as u32, 1, 1),
            (QSA_PAIRS, 1, 1),
            &[
                q,
                QSA_HEADS as u64,
                QSA_WIDTH as u64,
                QSA_ROTATE as u64,
                base,
                u64::from(pos),
                bad,
            ],
        )?;
        card.launch_state(
            State::QsaRope,
            (QSA_KV_HEADS as u32, 1, 1),
            (QSA_PAIRS, 1, 1),
            &[
                key,
                QSA_KV_HEADS as u64,
                QSA_WIDTH as u64,
                QSA_ROTATE as u64,
                base,
                u64::from(pos),
                bad,
            ],
        )?;
        card.launch_state(
            State::QsaAppend,
            (QSA_KV_HEADS as u32, 1, 1),
            (QSA_THREADS, 1, 1),
            &[key, value, k_pool, v_pool, u64::from(pos), bad],
        )?;
        card.launch_state(
            State::QsaAttn,
            (QSA_HEADS as u32, 1, 1),
            (QSA_THREADS, 1, 1),
            &[
                q, k_pool, v_pool, cells, frontier, frontier, frontier, context, bad,
            ],
        )?;
        card.launch_state(
            State::QsaGate,
            (QSA_HEADS as u32, 1, 1),
            (QSA_THREADS, 1, 1),
            &[context, q_gate, gated, bad],
        )?;
        card.project(
            upload,
            &name(layer, "attn_output.weight"),
            gated,
            out,
            QSA_Q as u32,
            HIDDEN as u32,
        )
    }
}

/// The pack name a layer's tensor has.
fn name(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}")
}

/// One resident weight's device address: a row set or scalar this order reads directly
/// because no projection runs over it.
fn weight(upload: &Qwen4Upload, layer: usize, suffix: &str) -> Result<CUdeviceptr, String> {
    upload
        .tensor(&name(layer, suffix))
        .map(|placed| placed.device)
        .ok_or_else(|| format!("split 1 has no {}", name(layer, suffix)))
}

/// An `f32` argument as the low word of its launch slot, x86-64 little endian.
fn f32_bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}
