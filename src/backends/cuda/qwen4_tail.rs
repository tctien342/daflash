//! MOD-05 M2: the tail launches one Qwen4 decode step needs around the mixer — the
//! hyper-connection read and write, the routed block, the PLE block at layer 1, the token
//! row and the head.
//!
//! Every entry is one launch of `qwen4_tail.cu` (cubin `46ebb3ec…`; the file's own headers
//! state each entry's operand order, grid and block) on the card's current stream. Nothing
//! here allocates, validates a pack or decides which layer runs: [`super`] carves the spans
//! and orders the step, [`super::state_launch`] owns the mixer between the two halves.
//!
//! The two hyper-connection halves are the same three names with a different prefix
//! (`hc_attn_`, `hc_ffn_`), so the half is a value rather than a second function; the head's
//! read is the same order against the `output_hc_*` globals with no injection at all. The
//! token's table row and the PLE block sit on card 0, the head's read and the vocabulary row
//! on card 1, which is where the plan put them.
//!
//! Arithmetic belongs to `qwen4_tail.cu`; this file owns operand order and geometry.

use super::super::qwen4_upload::Qwen4Upload;
use super::{
    CUdeviceptr, Card, EXPERT_WIDTH, EXPERTS, HIDDEN, INJECT, RANK, SELECTED, STREAMS, Tail, WIDE,
    bits, name,
};
use libc::c_void;

/// One hyper-connection half: the mixer's read and the FFN's, which differ in prefix only,
/// and the head's, which is the same order without an injection.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Half {
    Attn,
    Ffn,
    Head,
}

/// One CTA per stream or channel bank, one thread per value: the geometry `qwen4_tail.cu`
/// declares for every grouped and elementwise entry.
const THREADS: u32 = 256;
const GROUPS: u32 = (HIDDEN / THREADS as usize) as u32;
const WIDE_GROUPS: u32 = (WIDE / THREADS as usize) as u32;
const EXPERT_GROUPS: u32 = (EXPERT_WIDTH / THREADS as usize) as u32;
const STREAM_CTAS: u32 = STREAMS as u32;
const ROUTER_CTAS: u32 = (EXPERTS / 4) as u32;
const ROUTER_BLOCK: u32 = 128;
const WARP: u32 = 32;

/// The token row and the residual seed: `hc_init` starts the row set as `hc` copies of the
/// table row.
///
/// Safety: the card's context is current, `token` is this step's token id, and both spans
/// are the card's own scratch.
pub(super) unsafe fn seed(card: &Card, upload: &Qwen4Upload, token: u32) -> Result<(), String> {
    let table = resident_of(upload, "token_embd.weight")?;
    // Safety: the resident IQ4_NL table and this card's two spans, at the entries' grid.
    unsafe {
        card.launch_tail(
            Tail::EmbedIq4nl,
            (GROUPS, 1, 1),
            (THREADS, 1, 1),
            &[table, u64::from(token), card.spans.embedding],
        )?;
        card.launch_tail(
            Tail::HcSeed,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[card.spans.embedding, card.spans.residual],
        )
    }
}

/// One hyper-connection read: the grouped norm of the row set, the rank bottleneck with its
/// injection weights, the gated mix, and the per-stream scatter weights.
///
/// **The operand order is the pinned graph's.** `hc_{attn,ffn}_down_inject.weight` is one
/// projection `[8192, 260]`: its first 256 outputs are the down rows `hc_lo` scales by `1/hc`
/// and gates, its last four are the injection weights `hc_mix` reads as `2 * sigmoid(x / hc)`.
/// The head's read has no injection — `output_hc_down.weight` is `[8192, 256]` — so `inject`
/// and `scatter` are both null there and only `mixed` is written.
///
/// Safety: as [`seed`]; `layer` names a target block this card holds, and is ignored for the
/// head.
pub(super) unsafe fn read(
    card: &Card,
    upload: &Qwen4Upload,
    half: Half,
    layer: usize,
) -> Result<(), String> {
    let spans = card.spans;
    let norm = resident_of(upload, &resident_name(half, layer, Part::Norm))?;
    let down = resident_name(half, layer, Part::Down);
    let up = resident_name(half, layer, Part::Up);
    let eps = bits(card.eps);
    let hidden = match half {
        Half::Head => RANK as u32,
        Half::Attn | Half::Ffn => (RANK + INJECT) as u32,
    };
    let (inject, scatter) = match half {
        Half::Head => (0, 0),
        Half::Attn | Half::Ffn => (spans.down_inject + (RANK * 4) as u64, spans.scatter),
    };
    // Safety: every word names a live span of this card's working set or residency, and the
    // entries' own geometry checks retire the layer on a mismatch.
    unsafe {
        card.launch_tail(
            Tail::HcNorm,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[spans.residual, norm, eps, spans.xn],
        )?;
        card.project(
            upload,
            &down,
            spans.xn,
            spans.down_inject,
            WIDE as u32,
            hidden,
        )?;
        card.launch_tail(
            Tail::HcLo,
            (1, 1, 1),
            (THREADS, 1, 1),
            &[spans.down_inject, spans.lo],
        )?;
        card.project(upload, &up, spans.lo, spans.gate, RANK as u32, WIDE as u32)?;
        card.launch_tail(
            Tail::HcMix,
            (GROUPS, 1, 1),
            (THREADS, 1, 1),
            &[spans.xn, spans.gate, inject, spans.mixed, scatter],
        )
    }
}

/// One block's second half: the FFN's hyper-connection read, the router and its selection,
/// the eight routed experts, the shared expert, the fold that writes the block output, and
/// the write back into the residual streams.
///
/// The router's weight is F32 in this pack, so [`Tail::RouterF32`] reads it directly; the
/// selection's worklist stays on the device in the routed entries' own group record
/// (`expert id, four slots`), which is why no expert id ever reaches the host.
///
/// Safety: as [`read`]; `layer` names a target block this card holds and `upload` placed its
/// expert planes there.
pub(super) unsafe fn routed(card: &Card, upload: &Qwen4Upload, layer: usize) -> Result<(), String> {
    // Safety: this card's context is current and the read's spans are its own.
    unsafe {
        read(card, upload, Half::Ffn, layer)?;
    }
    let spans = card.spans;
    let router = resident_of(upload, &name(layer, "ffn_gate_inp.weight"))?;
    let shared_in = resident_of(upload, &name(layer, "ffn_gate_inp_shexp.weight"))?;
    let gate_exps = name(layer, "ffn_gate_exps.weight");
    let up_exps = name(layer, "ffn_up_exps.weight");
    let down_exps = name(layer, "ffn_down_exps.weight");
    let gate_shexp = name(layer, "ffn_gate_shexp.weight");
    let up_shexp = name(layer, "ffn_up_shexp.weight");
    let down_shexp = name(layer, "ffn_down_shexp.weight");
    // Safety: as [`read`]; the worklist is this card's own and `route_groups` writes exactly
    // the eight records the routed entries read, each valid slot appearing once.
    unsafe {
        card.launch_tail(
            Tail::RouterF32,
            (ROUTER_CTAS, 1, 1),
            (ROUTER_BLOCK, 1, 1),
            &[router, spans.mixed, spans.router],
        )?;
        card.launch_tail(
            Tail::RouterTop8,
            (1, 1, 1),
            (WARP, SELECTED as u32, 1),
            &[spans.router, spans.ids, spans.weights],
        )?;
        card.launch_tail(
            Tail::RouteGroups,
            (1, 1, 1),
            (WARP, 1, 1),
            &[spans.ids, spans.groups],
        )?;
        card.launch_tail(
            Tail::SharedGate,
            (1, 1, 1),
            (ROUTER_BLOCK, 1, 1),
            &[shared_in, spans.mixed, spans.shared_scale],
        )?;
        card.project_routed(
            upload,
            &gate_exps,
            spans.mixed,
            spans.expert_gate,
            HIDDEN as u32,
            EXPERT_WIDTH as u32,
            0,
        )?;
        card.project_routed(
            upload,
            &up_exps,
            spans.mixed,
            spans.expert_up,
            HIDDEN as u32,
            EXPERT_WIDTH as u32,
            0,
        )?;
        for rank in 0..SELECTED {
            let at = (rank * EXPERT_WIDTH * 4) as u64;
            card.launch_tail(
                Tail::Swiglu512,
                (EXPERT_GROUPS, 1, 1),
                (THREADS, 1, 1),
                &[
                    spans.expert_gate + at,
                    spans.expert_up + at,
                    spans.expert_hidden + at,
                ],
            )?;
        }
        card.project_routed(
            upload,
            &down_exps,
            spans.expert_hidden,
            spans.parts,
            EXPERT_WIDTH as u32,
            HIDDEN as u32,
            1,
        )?;
        card.project(
            upload,
            &gate_shexp,
            spans.mixed,
            spans.shared_gate,
            HIDDEN as u32,
            EXPERT_WIDTH as u32,
        )?;
        card.project(
            upload,
            &up_shexp,
            spans.mixed,
            spans.shared_up,
            HIDDEN as u32,
            EXPERT_WIDTH as u32,
        )?;
        card.launch_tail(
            Tail::Swiglu512,
            (EXPERT_GROUPS, 1, 1),
            (THREADS, 1, 1),
            &[spans.shared_gate, spans.shared_up, spans.shared_hidden],
        )?;
        card.project(
            upload,
            &down_shexp,
            spans.shared_hidden,
            spans.shared,
            EXPERT_WIDTH as u32,
            HIDDEN as u32,
        )?;
        card.launch_tail(
            Tail::MoeFold,
            (GROUPS, 1, 1),
            (THREADS, 1, 1),
            &[
                spans.parts,
                spans.weights,
                spans.shared,
                spans.shared_scale,
                spans.block_out,
            ],
        )?;
        card.launch_tail(
            Tail::HcScatter,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[spans.block_out, spans.scatter, spans.residual],
        )
    }
}

/// Write the mixer's block output back into the residual streams, each stream scaled by its
/// own scatter weight.
///
/// Safety: the card's context is current, and both the output and the read's scatter weights
/// are this step's own.
pub(super) unsafe fn scatter(card: &Card) -> Result<(), String> {
    // Safety: this card's three spans, at the entry's grid.
    unsafe {
        card.launch_tail(
            Tail::HcScatter,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[
                card.spans.block_out,
                card.spans.scatter,
                card.spans.residual,
            ],
        )
    }
}

/// The PLE block: the token's 16 SSD rows projected into keys and a value, the per-stream
/// signed gate, the value broadcast over the streams, and the dilated causal conv whose
/// history advances in the same launch.
///
/// `rows` is the token's 16 rows as F32, decoded from split 2 on the host and already staged
/// in pinned host memory the caller keeps alive until this card's stream settles. The block
/// runs at `layer`, which must be inside this card's run. `ple_norm_key`
/// normalizes the projected key, `ple_norm_query` the hidden streams, and `ple_norm_conv` the
/// gated value the taps read; the conv's result aliases the residual, which the entry allows
/// because it adds `hidden + gated + silu(conv)` at each channel.
///
/// Safety: the card's context is current, `values` is `HIDDEN` F32 and stays alive through
/// the copy, and every span is this card's own.
pub(super) unsafe fn ple(
    card: &Card,
    upload: &Qwen4Upload,
    layer: usize,
    rows: *const c_void,
) -> Result<(), String> {
    if !(card.first..card.end).contains(&layer) {
        return Err(format!(
            "the PLE block runs at layer {layer}, card {} holds {}..{}",
            card.card, card.first, card.end
        ));
    }
    if rows.is_null() {
        return Err("the PLE block takes a staged row span".to_owned());
    }
    let spans = card.spans;
    let norm_key = resident_of(upload, &name(layer, "ple_norm_key.weight"))?;
    let norm_query = resident_of(upload, &name(layer, "ple_norm_query.weight"))?;
    let norm_conv = resident_of(upload, &name(layer, "ple_norm_conv.weight"))?;
    let taps = resident_of(upload, &name(layer, "ple_conv1d.weight"))?;
    let key_rows = name(layer, "ple_key.weight");
    let value_rows = name(layer, "ple_value.weight");
    let eps = bits(card.eps);
    // Safety: the copy is on the card's own stream, so it lands after this token's earlier
    // launches and before the block that reads it; it reads pinned memory the caller does not
    // reuse until this stream settles. The history span is `WIDE * PLE_HISTORY` long and was
    // cleared at open.
    unsafe {
        card.check_copy(
            (card.driver.memcpy_h_to_d_async)(spans.ple_emb, rows, HIDDEN * 4, card.stream),
            "stage the PLE rows",
        )?;
        card.project(
            upload,
            &key_rows,
            spans.ple_emb,
            spans.ple_key,
            HIDDEN as u32,
            WIDE as u32,
        )?;
        card.launch_tail(
            Tail::HcNorm,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[spans.ple_key, norm_key, eps, spans.ple_key],
        )?;
        card.launch_tail(
            Tail::HcNorm,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[spans.residual, norm_query, eps, spans.ple_query],
        )?;
        card.launch_tail(
            Tail::PleGate,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[spans.ple_key, spans.ple_query, spans.ple_gate],
        )?;
        card.project(
            upload,
            &value_rows,
            spans.ple_emb,
            spans.ple_value,
            HIDDEN as u32,
            HIDDEN as u32,
        )?;
        card.launch_tail(
            Tail::PleGated,
            (WIDE_GROUPS, 1, 1),
            (THREADS, 1, 1),
            &[spans.ple_value, spans.ple_gate, spans.ple_gated],
        )?;
        card.launch_tail(
            Tail::HcNorm,
            (STREAM_CTAS, 1, 1),
            (THREADS, 1, 1),
            &[spans.ple_gated, norm_conv, eps, spans.ple_norm],
        )?;
        card.launch_tail(
            Tail::PleConv,
            (WIDE_GROUPS, 1, 1),
            (THREADS, 1, 1),
            &[
                spans.ple_norm,
                taps,
                spans.residual,
                spans.ple_gated,
                spans.ple_history,
                spans.residual,
            ],
        )
    }
}

/// The head: the output hyper-connection read, and the vocabulary row its `mixed` feeds.
///
/// Safety: card 1's context is current and its residual row set holds the last layer's write.
pub(super) unsafe fn head(card: &Card, upload: &Qwen4Upload) -> Result<(), String> {
    // Safety: card 1's context is current and the read's spans are its own.
    unsafe {
        read(card, upload, Half::Head, 0)?;
    }
    // Safety: the resident Q6_K head and this card's own row, at the entry's grid.
    unsafe {
        card.project(
            upload,
            "output.weight",
            card.spans.mixed,
            card.spans.vocab,
            HIDDEN as u32,
            card.vocab,
        )
    }
}

/// Copy this card's row set into the shared host span, queued on its own stream.
///
/// Safety: the card's context is current, `pinned` is the session's portable span of at least
/// `bytes`, and the caller settles the stream before the other card reads it.
pub(super) unsafe fn cross_out(
    card: &Card,
    pinned: *mut c_void,
    bytes: usize,
) -> Result<(), String> {
    card.check_copy(
        // Safety: the source span is this card's and the copy is on its own stream.
        unsafe {
            (card.driver.memcpy_d_to_h_async)(pinned, card.spans.residual, bytes, card.stream)
        },
        "hand the row set over",
    )
}

/// Take the other card's row set out of the shared host span into this card's residual,
/// queued on this card's stream before anything reads the row set.
///
/// Safety: the other card's stream settled before the span was written.
pub(super) unsafe fn cross_in(
    card: &Card,
    pinned: *mut c_void,
    bytes: usize,
) -> Result<(), String> {
    card.check_copy(
        // Safety: the source is the portable span and the destination is this card's.
        unsafe {
            (card.driver.memcpy_h_to_d_async)(card.spans.residual, pinned, bytes, card.stream)
        },
        "take the row set over",
    )
}

/// Which of a half's three resident tensors a read wants.
#[derive(Clone, Copy)]
enum Part {
    Norm,
    Down,
    Up,
}

/// One of a half's resident tensors, by its pack name.
fn resident_name(half: Half, layer: usize, part: Part) -> String {
    match (half, part) {
        (Half::Head, Part::Norm) => "output_hc_norm.weight".to_owned(),
        (Half::Head, Part::Down) => "output_hc_down.weight".to_owned(),
        (Half::Head, Part::Up) => "output_hc_up.weight".to_owned(),
        (Half::Attn, Part::Norm) => name(layer, "hc_attn_norm.weight"),
        (Half::Attn, Part::Down) => name(layer, "hc_attn_down_inject.weight"),
        (Half::Attn, Part::Up) => name(layer, "hc_attn_up.weight"),
        (Half::Ffn, Part::Norm) => name(layer, "hc_ffn_norm.weight"),
        (Half::Ffn, Part::Down) => name(layer, "hc_ffn_down_inject.weight"),
        (Half::Ffn, Part::Up) => name(layer, "hc_ffn_up.weight"),
    }
}

/// One resident tensor's device address, for an entry that reads it directly.
fn resident_of(upload: &Qwen4Upload, name: &str) -> Result<CUdeviceptr, String> {
    upload
        .tensor(name)
        .map(|placed| placed.device)
        .ok_or_else(|| format!("split 1 has no {name}"))
}
