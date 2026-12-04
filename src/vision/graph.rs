//! The pinned Qwen3-VL vision tower as a CPU graph.
//!
//! Every operator, operand order and checkpoint name follows
//! `tools/mtmd/models/qwen3vl.cpp` of the pinned llama.cpp: the two patch
//! convolutions of the split Conv3D, the 2x2 spatial merge permutation, the
//! bilinear `align_corners` position resize, full unmasked attention with
//! vision M-RoPE, the tanh GELU blocks and the `qwen3vl_merger` projection.
//!
//! Values stay in `f32` and are laid out exactly as the reference tensors are:
//! GGML dimension zero is contiguous, so a `[width, rows]` checkpoint holds one
//! `width`-value row per row index. The three places where the reference narrows
//! to `f16` — the patch-convolution input and both GELUs — do the same here.
//!
//! Projections run through the packed F16 panels and attention through the
//! tiled score and fold kernels of `kernels`. Vision workers own disjoint
//! output rows until each projection or attention call joins.

use super::{
    Exec, VisionError,
    gguf::{
        D_HEAD, EPS, MERGER_IN, Matrix, N_EMBD, N_FF, N_HEAD, N_LAYER, POS_SIDE, PROJ_DIM,
        Projector,
    },
    half,
    image::Prepared,
    kernels::{self, Isa, KeyPanel, Layout, QUERY_BLOCK, TILE, TokenJob, token_jobs},
    pool::Team,
    tap::{Site, Tap},
};

/// `sqrt(2 / pi)` of the reference tanh GELU.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
/// Cubic coefficient of the reference tanh GELU.
const GELU_COEFFICIENT: f32 = 0.044_715;
/// Keep full microtiles together for the small-image projection path.
const SMALL_PROJECTION_ROWS: usize = 384;
/// Target activation work per participating thread, including the lead.
const GELU_GRAIN: usize = 200_000;

pub(crate) struct Output {
    /// `PROJ_DIM` values per image token, one token row at a time.
    pub values: Vec<f32>,
}

pub(crate) fn encode(
    projector: &Projector,
    prepared: &Prepared,
    exec: &Exec<'_>,
    tap: &mut dyn Tap,
) -> Result<Output, VisionError> {
    let px = prepared.grid.patches_x();
    let py = prepared.grid.patches_y();
    let patches = prepared.grid.patches();

    let mut raw = prepared.input.clone();
    observe(
        tap,
        Site::top("inp_raw"),
        &[prepared.grid.width, prepared.grid.height, 3],
        &mut raw,
    );

    // The reference feeds the patch convolution through an F16 im2col buffer.
    let pixels: Vec<f32> = raw
        .iter()
        .map(|value| half::to_f32(half::to_bits(*value)))
        .collect();
    let columns = patch_columns(&pixels, prepared.grid.width, px, py);
    exec.check()?;

    let mut patches0 = vec![0f32; patches * N_EMBD];
    matmul(
        exec.team,
        projector.isa,
        &projector.patch[0],
        &columns,
        patches,
        &mut patches0,
        Layout::RowMajor,
    )?;
    observe(
        tap,
        Site::top("patch_conv0"),
        &[px, py, N_EMBD],
        &mut patches0,
    );
    let mut patches1 = vec![0f32; patches * N_EMBD];
    matmul(
        exec.team,
        projector.isa,
        &projector.patch[1],
        &columns,
        patches,
        &mut patches1,
        Layout::RowMajor,
    )?;
    observe(
        tap,
        Site::top("patch_conv1"),
        &[px, py, N_EMBD],
        &mut patches1,
    );
    add_into(&mut patches0, &patches1);
    observe(
        tap,
        Site::top("patch_sum"),
        &[px, py, N_EMBD],
        &mut patches0,
    );

    let mut hidden = merge(&patches0, px, py);
    observe(
        tap,
        Site::top("patch_merge"),
        &[N_EMBD, patches],
        &mut hidden,
    );
    add_bias(&mut hidden, N_EMBD, &projector.patch_bias);
    observe(
        tap,
        Site::top("patch_bias"),
        &[N_EMBD, patches],
        &mut hidden,
    );

    let mut positions = position_patches(&projector.position, px, py);
    observe(
        tap,
        Site::top("pos_interp"),
        &[px, py, N_EMBD],
        &mut positions,
    );
    let mut merged_positions = merge(&positions, px, py);
    observe(
        tap,
        Site::top("pos_merge"),
        &[N_EMBD, patches],
        &mut merged_positions,
    );
    add_into(&mut hidden, &merged_positions);
    observe(
        tap,
        Site::top("inp_pos_emb"),
        &[N_EMBD, patches],
        &mut hidden,
    );

    for index in 0..N_LAYER {
        exec.check()?;
        hidden = block(projector, exec.team, tap, index, &hidden, patches, px)?;
    }
    merger(projector, exec.team, tap, hidden, patches)
}

fn block(
    projector: &Projector,
    team: &Team,
    tap: &mut dyn Tap,
    index: usize,
    hidden: &[f32],
    patches: usize,
    px: usize,
) -> Result<Vec<f32>, VisionError> {
    let layer = &projector.layers[index];
    let normed = norm(
        tap,
        hidden,
        patches,
        [
            Site::block("ln1_raw", index),
            Site::block("ln1_mul", index),
            Site::block("ln1", index),
        ],
        &layer.ln1,
        &layer.ln1_bias,
    );
    let mut qkv = vec![0f32; patches * 3 * N_EMBD];
    matmul(
        team,
        projector.isa,
        &layer.qkv,
        &normed,
        patches,
        &mut qkv,
        Layout::TokenMajor,
    )?;
    observe(
        tap,
        Site::block("qkv_mm", index),
        &[3 * N_EMBD, patches],
        &mut qkv,
    );
    add_bias(&mut qkv, 3 * N_EMBD, &layer.qkv_bias);
    observe(
        tap,
        Site::block("qkv_bias", index),
        &[3 * N_EMBD, patches],
        &mut qkv,
    );

    let mut query = gather(&qkv, patches, 0);
    rotate(&mut query, patches, px);
    observe(
        tap,
        Site::block("Qcur_rope", index),
        &[D_HEAD, N_HEAD, patches],
        &mut query,
    );
    let mut key = gather(&qkv, patches, N_EMBD);
    rotate(&mut key, patches, px);
    observe(
        tap,
        Site::block("Kcur_rope", index),
        &[D_HEAD, N_HEAD, patches],
        &mut key,
    );

    let value = gather(&qkv, patches, 2 * N_EMBD);
    let mut flattened = vec![0f32; patches * N_EMBD];
    attention(
        team,
        projector.isa,
        tap,
        index,
        &Operands {
            query: &query,
            key: &key,
            value: &value,
            patches,
        },
        &mut flattened,
    )?;
    observe(
        tap,
        Site::block("kqv_out", index),
        &[N_EMBD, patches],
        &mut flattened,
    );

    let mut attention = vec![0f32; patches * N_EMBD];
    matmul(
        team,
        projector.isa,
        &layer.attn_out,
        &flattened,
        patches,
        &mut attention,
        Layout::TokenMajor,
    )?;
    observe(
        tap,
        Site::block("attn_mm", index),
        &[N_EMBD, patches],
        &mut attention,
    );
    add_bias(&mut attention, N_EMBD, &layer.attn_out_bias);
    observe(
        tap,
        Site::block("attn_out", index),
        &[N_EMBD, patches],
        &mut attention,
    );

    let mut residual = attention;
    add_into(&mut residual, hidden);
    observe(
        tap,
        Site::block("ffn_inp", index),
        &[N_EMBD, patches],
        &mut residual,
    );

    let normed = norm(
        tap,
        &residual,
        patches,
        [
            Site::block("ln2_raw", index),
            Site::block("ln2_mul", index),
            Site::block("ffn_inp_normed", index),
        ],
        &layer.ln2,
        &layer.ln2_bias,
    );
    let mut up = vec![0f32; patches * N_FF];
    matmul(
        team,
        projector.isa,
        &layer.ffn_up,
        &normed,
        patches,
        &mut up,
        Layout::TokenMajor,
    )?;
    observe(tap, Site::block("ffn_up", index), &[N_FF, patches], &mut up);
    add_bias(&mut up, N_FF, &layer.ffn_up_bias);
    observe(
        tap,
        Site::block("ffn_up_b", index),
        &[N_FF, patches],
        &mut up,
    );
    gelu_rows(team, &mut up, N_FF);
    observe(
        tap,
        Site::block("ffn_gelu", index),
        &[N_FF, patches],
        &mut up,
    );

    let mut down = vec![0f32; patches * N_EMBD];
    matmul(
        team,
        projector.isa,
        &layer.ffn_down,
        &up,
        patches,
        &mut down,
        Layout::TokenMajor,
    )?;
    observe(
        tap,
        Site::block("ffn_down", index),
        &[N_EMBD, patches],
        &mut down,
    );
    add_bias(&mut down, N_EMBD, &layer.ffn_down_bias);
    observe(
        tap,
        Site::block("ffn_out", index),
        &[N_EMBD, patches],
        &mut down,
    );

    add_into(&mut down, &residual);
    observe(
        tap,
        Site::block("layer_out", index),
        &[N_EMBD, patches],
        &mut down,
    );
    Ok(down)
}

/// Merger: the post norm is the merger's own norm, then the 2x2 reshuffle is a
/// reinterpretation of the `[N_EMBD, patches]` buffer as `[MERGER_IN, patches/4]`.
fn merger(
    projector: &Projector,
    team: &Team,
    tap: &mut dyn Tap,
    hidden: Vec<f32>,
    patches: usize,
) -> Result<Output, VisionError> {
    let tokens = patches / (MERGER_IN / N_EMBD);
    let normed = norm(
        tap,
        &hidden,
        patches,
        [
            Site::top("post_ln_raw"),
            Site::top("post_ln_mul"),
            Site::top("post_ln"),
        ],
        &projector.post_ln,
        &projector.post_ln_bias,
    );
    let mut up = vec![0f32; tokens * MERGER_IN];
    matmul(
        team,
        projector.isa,
        &projector.merger[0],
        &normed,
        tokens,
        &mut up,
        Layout::TokenMajor,
    )?;
    observe(tap, Site::top("ffn_up"), &[MERGER_IN, tokens], &mut up);
    add_bias(&mut up, MERGER_IN, &projector.merger_bias[0]);
    observe(tap, Site::top("ffn_up_b"), &[MERGER_IN, tokens], &mut up);
    gelu_rows(team, &mut up, MERGER_IN);
    observe(tap, Site::top("ffn_gelu"), &[MERGER_IN, tokens], &mut up);

    let mut down = vec![0f32; tokens * PROJ_DIM];
    matmul(
        team,
        projector.isa,
        &projector.merger[1],
        &up,
        tokens,
        &mut down,
        Layout::TokenMajor,
    )?;
    observe(tap, Site::top("ffn_down"), &[PROJ_DIM, tokens], &mut down);
    add_bias(&mut down, PROJ_DIM, &projector.merger_bias[1]);
    observe(tap, Site::top("embeddings"), &[PROJ_DIM, tokens], &mut down);
    Ok(Output { values: down })
}

/// Layer norm over each `N_EMBD` row, then the reference weight and bias.
fn norm(
    tap: &mut dyn Tap,
    input: &[f32],
    rows: usize,
    sites: [Site; 3],
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mut out = vec![0f32; rows * N_EMBD];
    for (row, target) in input.chunks_exact(N_EMBD).zip(out.chunks_exact_mut(N_EMBD)) {
        let mut sum = 0f64;
        for &value in row {
            sum += f64::from(value);
        }
        let mean = (sum / N_EMBD as f64) as f32;
        let mut variance = 0f64;
        for (value, target) in row.iter().zip(target.iter_mut()) {
            *target = value - mean;
            variance += f64::from(*target) * f64::from(*target);
        }
        let scale = 1.0 / (((variance / N_EMBD as f64) as f32) + EPS).sqrt();
        for value in target.iter_mut() {
            *value *= scale;
        }
    }
    observe(tap, sites[0], &[N_EMBD, rows], &mut out);
    for row in out.chunks_exact_mut(N_EMBD) {
        for (value, weight) in row.iter_mut().zip(weight) {
            *value *= weight;
        }
    }
    observe(tap, sites[1], &[N_EMBD, rows], &mut out);
    for row in out.chunks_exact_mut(N_EMBD) {
        for (value, bias) in row.iter_mut().zip(bias) {
            *value += bias;
        }
    }
    observe(tap, sites[2], &[N_EMBD, rows], &mut out);
    out
}

/// `out[row][token] = weights[row] . input[token]` through the packed panels.
///
/// Workers write complete, contiguous token rows. The two patch convolutions
/// transpose after joining to preserve the reference's channel-plane layout.
fn matmul(
    team: &Team,
    isa: Isa,
    weights: &Matrix,
    input: &[f32],
    tokens: usize,
    out: &mut [f32],
    layout: Layout,
) -> Result<(), VisionError> {
    let cols = weights.cols();
    let rows = weights.rows();
    if input.len() != tokens * cols || out.len() != tokens * rows {
        return Err(VisionError::Tensor("invalid projection geometry".into()));
    }
    let compute = |target: &mut [f32]| {
        let project = |first, chunk: &mut [f32]| {
            let count = chunk.len() / rows;
            let operands = &input[first * cols..][..count * cols];
            weights.gemm(isa, operands, count, chunk, rows, Layout::TokenMajor)
        };
        // A small batch loses too many full microtiles if every participant
        // starts its own tail. Share whole tiles and handle the one remainder.
        if (TILE..=SMALL_PROJECTION_ROWS).contains(&tokens) {
            let tiled = tokens / TILE * TILE;
            let (full, tail) = target.split_at_mut(tiled * rows);
            team.try_for_rows(full, TILE * rows, |tile, chunk| project(tile * TILE, chunk))?;
            if !tail.is_empty() {
                project(tiled, tail)?;
            }
            Ok(())
        } else {
            team.try_for_rows(target, rows, project)
        }
    };
    match layout {
        Layout::TokenMajor => compute(out),
        Layout::RowMajor => {
            let mut temporary = vec![0.0; out.len()];
            compute(&mut temporary)?;
            team.for_rows(out, tokens, |first, chunk| {
                for (row, target) in chunk.chunks_exact_mut(tokens).enumerate() {
                    for (token, value) in target.iter_mut().enumerate() {
                        *value = temporary[token * rows + first + row];
                    }
                }
            });
            Ok(())
        }
    }
}

fn observe(tap: &mut dyn Tap, site: Site, shape: &[usize], data: &mut [f32]) {
    if let Some(replacement) = tap.observe(site, shape, data) {
        debug_assert_eq!(replacement.len(), data.len());
        if replacement.len() == data.len() {
            data.copy_from_slice(&replacement);
        }
    }
}

/// F16 patch-convolution operands: one `PATCH * PATCH * 3` column per patch,
/// ordered as the reference im2col buffer (channel, kernel row, kernel column).
fn patch_columns(pixels: &[f32], width: usize, px: usize, py: usize) -> Vec<f32> {
    let plane = width * py * 16;
    let mut columns = vec![0f32; px * py * 16 * 16 * 3];
    for y in 0..py {
        for x in 0..px {
            let column = &mut columns[(x + px * y) * 16 * 16 * 3..][..16 * 16 * 3];
            for channel in 0..3 {
                for row in 0..16 {
                    let source = channel * plane + (y * 16 + row) * width + x * 16;
                    let target = channel * 256 + row * 16;
                    column[target..target + 16].copy_from_slice(&pixels[source..source + 16]);
                }
            }
        }
    }
    columns
}

/// The 2x2 merge permutation of the reference graph: patch `(x, y)` of a
/// `[width, height, channels]` buffer lands on token `t` at channel `c`.
fn merge(source: &[f32], px: usize, py: usize) -> Vec<f32> {
    let patches = px * py;
    let mut out = vec![0f32; patches * N_EMBD];
    for token in 0..patches {
        let (x, y) = merge_token(token, px);
        let target = &mut out[token * N_EMBD..][..N_EMBD];
        for (channel, value) in target.iter_mut().enumerate() {
            *value = source[channel * patches + x + px * y];
        }
    }
    out
}

/// Token order of the merged patch grid: the `x` parity is the fastest index,
/// then the `y` parity, then the merged column and row.
fn merge_token(token: usize, px: usize) -> (usize, usize) {
    let half_width = px / 2;
    let x = 2 * ((token / 4) % half_width) + (token & 1);
    let y = 2 * (token / (2 * px)) + ((token >> 1) & 1);
    (x, y)
}

/// The learned positions of the merged token grid, in the encoder's token order:
/// the bilinear `align_corners` resize followed by the 2x2 merge permutation.
/// A device encoder uploads exactly this tensor instead of repeating the resize.
pub(crate) fn merged_positions(position: &[f32], px: usize, py: usize) -> Vec<f32> {
    let patches = position_patches(position, px, py);
    merge(&patches, px, py)
}

/// Bilinear `align_corners` resize of the learned position grid to the patch
/// grid, in the reference `[width, height, channels]` layout.
fn position_patches(position: &[f32], px: usize, py: usize) -> Vec<f32> {
    let mut out = vec![0f32; px * py * N_EMBD];
    let scale_x = (px - 1) as f32 / (POS_SIDE - 1) as f32;
    let scale_y = (py - 1) as f32 / (POS_SIDE - 1) as f32;
    for y in 0..py {
        let fy = y as f32 / scale_y;
        let y0 = (fy.floor() as i64).clamp(0, POS_SIDE as i64 - 1) as usize;
        let y1 = ((fy.floor() as i64) + 1).clamp(0, POS_SIDE as i64 - 1) as usize;
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..px {
            let fx = x as f32 / scale_x;
            let x0 = (fx.floor() as i64).clamp(0, POS_SIDE as i64 - 1) as usize;
            let x1 = ((fx.floor() as i64) + 1).clamp(0, POS_SIDE as i64 - 1) as usize;
            let dx = (fx - x0 as f32).clamp(0.0, 1.0);
            for channel in 0..N_EMBD {
                let at = |column: usize, row: usize| {
                    position[(column + POS_SIDE * row) * N_EMBD + channel]
                };
                out[x + px * (y + py * channel)] = at(x0, y0) * (1.0 - dx) * (1.0 - dy)
                    + at(x1, y0) * dx * (1.0 - dy)
                    + at(x0, y1) * (1.0 - dx) * dy
                    + at(x1, y1) * dx * dy;
            }
        }
    }
    out
}

fn add_into(target: &mut [f32], source: &[f32]) {
    for (value, addend) in target.iter_mut().zip(source) {
        *value += addend;
    }
}

fn add_bias(target: &mut [f32], width: usize, bias: &[f32]) {
    for row in target.chunks_exact_mut(width) {
        for (value, bias) in row.iter_mut().zip(bias) {
            *value += bias;
        }
    }
}

/// A useful grain is roughly 200k elements per participant. The lead handles
/// narrow merger calls alone; wide FFN batches amortize waking the helpers.
fn gelu_rows(team: &Team, values: &mut [f32], width: usize) {
    team.for_rows_grain(values, width, GELU_GRAIN.div_ceil(width), |_, rows| {
        for value in rows {
            *value = gelu(*value);
        }
    });
}

/// The reference tanh GELU. `ggml_vec_gelu_f32` narrows its input and its
/// output to F16 through a lookup table, so this does the same.
fn gelu(value: f32) -> f32 {
    if value <= -10.0 {
        return 0.0;
    }
    if value >= 10.0 {
        return value;
    }
    let input = half::to_f32(half::to_bits(value));
    let inner = SQRT_2_OVER_PI * input * (1.0 + GELU_COEFFICIENT * input * input);
    half::to_f32(half::to_bits(0.5 * input * (1.0 + inner.tanh())))
}

/// One projection slice of the fused QKV tensor, `[D_HEAD, N_HEAD, patches]`.
fn gather(qkv: &[f32], patches: usize, offset: usize) -> Vec<f32> {
    let mut out = vec![0f32; patches * N_EMBD];
    for token in 0..patches {
        let source = &qkv[token * 3 * N_EMBD + offset..][..N_EMBD];
        out[token * N_EMBD..][..N_EMBD].copy_from_slice(source);
    }
    out
}

/// Vision M-RoPE. `ggml_rope_multi` with `GGML_ROPE_TYPE_VISION` and equal
/// sections rotates the first half of the channel pairs by the patch row and
/// the second half by the patch column, pairing channel `i` with `i + D_HEAD/2`.
/// The frequency step uses `n_dims = D_HEAD / 2`, the rotated width, so the
/// exponent is `-2 / (D_HEAD / 2)` and each section restarts from its own
/// position at the section boundary.
fn rotate(values: &mut [f32], patches: usize, px: usize) {
    let step = 10_000f32.powf(-2.0 / (D_HEAD / 2) as f32);
    let half = D_HEAD / 2;
    let mut cosine = [0f32; D_HEAD / 2];
    let mut sine = [0f32; D_HEAD / 2];
    for token in 0..patches {
        let (x, y) = merge_token(token, px);
        let (mut theta_row, mut theta_column) = (y as f32, x as f32);
        for pair in 0..half {
            if pair == half / 2 {
                theta_column = x as f32;
            }
            let theta = if pair < half / 2 {
                theta_row
            } else {
                theta_column
            };
            cosine[pair] = theta.cos();
            sine[pair] = theta.sin();
            theta_row *= step;
            theta_column *= step;
        }
        for head in 0..N_HEAD {
            let base = (head + N_HEAD * token) * D_HEAD;
            for pair in 0..half {
                let (cos, sin) = (cosine[pair], sine[pair]);
                let low = values[base + pair];
                let high = values[base + pair + half];
                values[base + pair] = low * cos - high * sin;
                values[base + pair + half] = low * sin + high * cos;
            }
        }
    }
}

/// The three projection slices one block's attention reads, each token-major
/// with `N_EMBD` values per patch.
struct Operands<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    patches: usize,
}

/// Full attention over every patch, written into `flattened` as the reference
/// `[N_EMBD, patches]` rows.
///
/// One head is the job unit. Its scores for a block of [`QUERY_BLOCK`] queries
/// are recorded into a reused tile and then folded into a running maximum,
/// normalizer and weighted value sum, using one score tile per worker. The
/// reference `kq` tensor alone is `n_heads * patches^2` values, 256 GiB at the
/// official 16384-token cap. A verifier that compares whole tensors asks for the
/// materialized form, which is only used at fixture sizes.
fn attention(
    team: &Team,
    isa: Isa,
    tap: &mut dyn Tap,
    index: usize,
    operands: &Operands<'_>,
    flattened: &mut [f32],
) -> Result<(), VisionError> {
    let &Operands {
        query,
        key,
        value,
        patches,
    } = operands;
    let mut mixed = vec![0f32; patches * N_EMBD];
    if tap.materializes() {
        let mut scores = vec![0f32; N_HEAD * patches * patches];
        for (head, recorded) in scores.chunks_exact_mut(patches * patches).enumerate() {
            let keys = KeyPanel::build(key, patches, head);
            record_queries(isa, query, &keys, head, patches, recorded)?;
        }
        observe(
            tap,
            Site::block("kq", index),
            &[patches, patches, N_HEAD],
            &mut scores,
        );
        for row in scores.chunks_exact_mut(patches) {
            softmax_row(row);
        }
        observe(
            tap,
            Site::block("kq_softmax", index),
            &[patches, patches, N_HEAD],
            &mut scores,
        );
        let whole = TokenJob {
            token: 0,
            tokens: patches,
        };
        for (head, target) in mixed.chunks_exact_mut(patches * D_HEAD).enumerate() {
            let recorded = &scores[head * patches * patches..][..patches * patches];
            kernels::attend_normalized(isa, recorded, value, patches, head, whole, target)?;
        }
    } else {
        team.try_for_rows(&mut mixed, patches * D_HEAD, |first, chunk| {
            let mut tile = vec![0f32; QUERY_BLOCK.min(patches) * patches];
            for (i, head) in chunk.chunks_exact_mut(patches * D_HEAD).enumerate() {
                let head_id = first + i;
                let keys = KeyPanel::build(key, patches, head_id);
                for block in token_jobs(patches, QUERY_BLOCK) {
                    let recorded = &mut tile[..block.tokens * patches];
                    kernels::scores(isa, query, &keys, head_id, block, recorded)?;
                    kernels::attend(
                        isa,
                        recorded,
                        value,
                        patches,
                        head_id,
                        block,
                        &mut head[block.token * D_HEAD..][..block.tokens * D_HEAD],
                    )?;
                }
            }
            Ok(())
        })?;
    }
    observe(
        tap,
        Site::block("kqv", index),
        &[D_HEAD, patches, N_HEAD],
        &mut mixed,
    );
    flatten_heads(&mixed, patches, flattened);
    Ok(())
}

/// Record one head's whole score region for a replay: `[key, query]` rows in
/// query-major order, which is the reference `kq` tensor of that head.
fn record_queries(
    isa: Isa,
    query: &[f32],
    keys: &KeyPanel,
    head: usize,
    patches: usize,
    recorded: &mut [f32],
) -> Result<(), VisionError> {
    for block in token_jobs(patches, QUERY_BLOCK) {
        let target = &mut recorded[block.token * patches..][..block.tokens * patches];
        kernels::scores(isa, query, keys, head, block, target)?;
    }
    Ok(())
}

/// Scaled softmax of one query row over its keys, with the reference
/// `kq_scale = 1 / sqrt(d_head)`. Vision attention has no mask.
fn softmax_row(row: &mut [f32]) {
    let scale = 1.0 / (D_HEAD as f32).sqrt();
    let mut max = f32::NEG_INFINITY;
    for value in row.iter() {
        max = max.max(*value * scale);
    }
    let mut sum = 0f32;
    for value in row.iter_mut() {
        *value = (*value * scale - max).exp();
        sum += *value;
    }
    let inverse = 1.0 / sum;
    for value in row.iter_mut() {
        *value *= inverse;
    }
}

/// Heads back into the reference `[N_EMBD, patches]` row order: channel
/// `d + D_HEAD * head` of each token.
fn flatten_heads(mixed: &[f32], patches: usize, out: &mut [f32]) {
    for token in 0..patches {
        let target = &mut out[token * N_EMBD..][..N_EMBD];
        for head in 0..N_HEAD {
            let source = &mixed[(token + patches * head) * D_HEAD..][..D_HEAD];
            target[head * D_HEAD..][..D_HEAD].copy_from_slice(source);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::kernels::QUERY_TILE;
    use crate::vision::tap::Site;

    /// The reference positions walk `ty, tx, dy, dx`, so the token index is
    /// merge-group order with the `x` parity fastest.
    #[test]
    fn merge_token_order_matches_the_reference_positions() {
        let order: Vec<(usize, usize)> = (0..8).map(|token| merge_token(token, 4)).collect();
        assert_eq!(
            order,
            [
                (0, 0),
                (1, 0),
                (0, 1),
                (1, 1),
                (2, 0),
                (3, 0),
                (2, 1),
                (3, 1)
            ]
        );
        // Every patch of the grid appears exactly once.
        let mut seen: Vec<(usize, usize)> = (0..4 * 2).map(|token| merge_token(token, 4)).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 4 * 2);
    }

    #[test]
    fn merge_applies_the_two_by_two_permutation() {
        let (px, py) = (4, 2);
        let patches = px * py;
        let mut source = vec![0f32; patches * N_EMBD];
        for channel in 0..N_EMBD {
            for y in 0..py {
                for x in 0..px {
                    source[channel * patches + x + px * y] = (1000 * channel + 10 * y + x) as f32;
                }
            }
        }
        let merged = merge(&source, px, py);
        for token in 0..patches {
            let (x, y) = merge_token(token, px);
            for channel in [0usize, 1, 37, N_EMBD - 1] {
                assert_eq!(
                    merged[token * N_EMBD + channel],
                    (1000 * channel + 10 * y + x) as f32
                );
            }
        }
    }

    #[test]
    fn position_resize_is_identity_at_the_learned_grid() {
        let side = POS_SIDE;
        let position: Vec<f32> = (0..side * side * N_EMBD)
            .map(|index| (index % 97) as f32 * 0.25)
            .collect();
        let resized = position_patches(&position, side, side);
        let merged = merge(&resized, side, side);
        for token in 0..side * side {
            let (x, y) = merge_token(token, side);
            assert_eq!(
                merged[token * N_EMBD..][..N_EMBD],
                position[(x + side * y) * N_EMBD..][..N_EMBD],
            );
        }
    }

    #[test]
    fn position_resize_picks_the_grid_corners() {
        let position: Vec<f32> = (0..POS_SIDE * POS_SIDE * N_EMBD)
            .map(|index| (index % 1000) as f32)
            .collect();
        let resized = position_patches(&position, 2, 2);
        let at = |column: usize, row: usize, channel: usize| {
            position[(column + POS_SIDE * row) * N_EMBD + channel]
        };
        for channel in [0usize, 5, N_EMBD - 1] {
            assert_eq!(resized[4 * channel], at(0, 0, channel));
            assert_eq!(resized[4 * channel + 1], at(47, 0, channel));
            assert_eq!(resized[4 * channel + 2], at(0, 47, channel));
            assert_eq!(resized[4 * channel + 3], at(47, 47, channel));
        }
    }

    #[test]
    fn small_projection_preserves_both_layouts_with_a_tile_tail() {
        let (tokens, cols, rows) = (2 * TILE + 3, 7, 19);
        let weights = Matrix::pack_f16_le(
            cols,
            rows,
            &(0..rows * cols)
                .flat_map(|i| half::to_bits((i % 17) as f32 / 31.0).to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let input: Vec<_> = (0..tokens * cols).map(|i| i as f32 / 47.0).collect();
        let isa = Isa::detect();
        for (layout, stride) in [(Layout::TokenMajor, rows), (Layout::RowMajor, tokens)] {
            let mut expected = vec![f32::NAN; tokens * rows];
            let mut actual = expected.clone();
            weights
                .gemm(isa, &input, tokens, &mut expected, stride, layout)
                .unwrap();
            matmul(
                &Team::default(),
                isa,
                &weights,
                &input,
                tokens,
                &mut actual,
                layout,
            )
            .unwrap();
            assert_eq!(expected, actual);
        }
    }

    /// `ggml_vec_gelu_f32` narrows through an F16 table, so the encoder must
    /// return F16-representable values, not the plain f32 tanh GELU.
    #[test]
    fn gelu_narrows_to_f16_like_the_reference_table() {
        for (input, expected) in [
            (1.0f32, 0.841_308_6f32),
            (-0.5, -0.154_296_88),
            (2.0, 1.955_078_1),
            (0.1, 0.053_955_078),
            (-3.0, -0.003_637_313_8),
            (5.0, 5.0),
        ] {
            let value = gelu(input);
            assert_eq!(value, expected, "gelu({input})");
            assert_eq!(
                half::to_f32(half::to_bits(value)),
                value,
                "gelu({input}) is not F16-representable"
            );
        }
        assert_eq!(gelu(-10.0), 0.0);
        assert_eq!(gelu(-10.5), 0.0);
        assert_eq!(gelu(10.0), 10.0);
        assert_eq!(gelu(12.5), 12.5);
        // The reference is visibly coarser than the plain f32 formula.
        assert_ne!(
            gelu(1.0),
            0.5 * (1.0 + (SQRT_2_OVER_PI * 1.044_715f32).tanh())
        );
    }

    #[test]
    fn softmax_is_scaled_by_the_inverse_head_root() {
        let patches = 2;
        let scale = 1.0 / (D_HEAD as f32).sqrt();
        let mut scores = vec![0f32; N_HEAD * patches * patches];
        // Head 0, query 0 is the first row: keys score 0 and 2, all else zero.
        scores[1] = 2.0;
        for row in scores.chunks_exact_mut(patches) {
            softmax_row(row);
        }
        let row = &scores[0..patches];
        let (high, low) = ((2.0 * scale).exp(), (0.0f32 * scale).exp());
        assert!((row[1] - high / (high + low)).abs() < 1e-7);
        assert!((row[0] - low / (high + low)).abs() < 1e-7);
        for head in 0..N_HEAD {
            for query in 0..patches {
                let row = &scores[patches * (query + patches * head)..][..patches];
                let sum: f32 = row.iter().sum();
                assert!((sum - 1.0).abs() < 1e-6, "head {head} query {query}");
            }
        }
    }

    /// Four patches, uniform attention: every score matches, so the mixed
    /// values are the mean of `V` and each head lands in its own channel range.
    #[test]
    fn attention_averages_uniformly_when_scores_match() {
        let patches = QUERY_TILE;
        let mut query = vec![0f32; patches * N_EMBD];
        let mut key = vec![0f32; patches * N_EMBD];
        let mut value = vec![0f32; patches * N_EMBD];
        for token in 0..patches {
            for head in 0..N_HEAD {
                for d in 0..D_HEAD {
                    let at = token * N_EMBD + head * D_HEAD + d;
                    query[at] = 1.0;
                    key[at] = 1.0;
                    value[at] = (token * 2) as f32;
                }
            }
        }
        let keys = KeyPanel::build(&key, patches, 0);
        let block = TokenJob {
            token: 0,
            tokens: patches,
        };
        let mut recorded = vec![0f32; patches * patches];
        kernels::scores(Isa::detect(), &query, &keys, 0, block, &mut recorded).unwrap();
        assert!(
            recorded
                .iter()
                .all(|score| *score == f32::from(D_HEAD as u8))
        );
        let mut weights = recorded.clone();
        for row in weights.chunks_exact_mut(patches) {
            softmax_row(row);
        }
        let expected = 1.0 / patches as f32;
        assert!(
            weights
                .iter()
                .all(|weight| (*weight - expected).abs() < 1e-6)
        );

        let mut flattened = vec![0f32; patches * N_EMBD];
        attention(
            &Team::default(),
            Isa::detect(),
            &mut super::super::NoTap,
            0,
            &Operands {
                query: &query,
                key: &key,
                value: &value,
                patches,
            },
            &mut flattened,
        )
        .unwrap();
        // Mean of `V` over the four tokens: 0, 2, 4, 6 -> 3.
        for token in 0..patches {
            for head in 0..N_HEAD {
                for d in 0..D_HEAD {
                    assert_eq!(flattened[token * N_EMBD + head * D_HEAD + d], 3.0);
                }
            }
        }
    }

    /// The frequency step uses the rotated width `D_HEAD / 2`, and each
    /// section restarts from its own position: pair `p` of a patch at row `y`
    /// rotates by `y * step^p` for `p < D_HEAD/4` and by `x * step^(p-D_HEAD/4)`
    /// after that. Values below come from the pinned capture of the fixture.
    #[test]
    fn rope_uses_the_rotated_width_and_restarts_each_section() {
        let patches = 4;
        let mut values = vec![0f32; patches * N_EMBD];
        // Pair 18 starts the column section: token 1 is patch (x=1, y=0).
        values[N_EMBD + 18] = 1.0;
        // Pair 1 is in the row section: token 2 is patch (x=0, y=1).
        values[2 * N_EMBD + 1] = 1.0;
        // A 4x1 patch grid has the same token order as a 2x2 one.
        rotate(&mut values, patches, 4);
        // The first column pair rotates by exactly the column position, 1 radian.
        assert!((values[N_EMBD + 18] - 0.540_302_3).abs() < 1e-6);
        assert!((values[N_EMBD + 18 + D_HEAD / 2] - 0.841_471).abs() < 1e-6);
        // The second row pair rotates by the first step, 10000^(-2/36) =
        // 0.5994842, not 10000^(-2/72).
        assert!((values[2 * N_EMBD + 1] - 0.825_626_7).abs() < 1e-6);
        assert!((values[2 * N_EMBD + 1 + D_HEAD / 2] - 0.564_216_7).abs() < 1e-6);
        // Untouched pairs and tokens keep their zero.
        assert_eq!(values[0], 0.0);
        assert_eq!(values[3 * N_EMBD + 4], 0.0);
    }

    struct Materializing;

    impl Tap for Materializing {
        fn materializes(&self) -> bool {
            true
        }

        fn observe(&mut self, _: Site, _: &[usize], _: &[f32]) -> Option<Vec<f32>> {
            None
        }
    }

    /// The release path folds online; the replay path normalizes the recorded
    /// tensor and mixes those weights. They differ only by summation order.
    #[test]
    fn online_and_replayed_attention_agree() {
        let patches = 8;
        let mut query = vec![0f32; patches * N_EMBD];
        let mut key = vec![0f32; patches * N_EMBD];
        let mut value = vec![0f32; patches * N_EMBD];
        for token in 0..patches {
            for head in 0..N_HEAD {
                for d in 0..D_HEAD {
                    let at = token * N_EMBD + head * D_HEAD + d;
                    query[at] = (token as f32 * 0.25 - d as f32 * 0.5).sin();
                    key[at] = (d as f32 * 0.125 + token as f32).cos();
                    value[at] = (token as f32 * 3.0 + d as f32).cos();
                }
            }
        }
        let mut online = vec![0f32; patches * N_EMBD];
        attention(
            &Team::default(),
            Isa::detect(),
            &mut super::super::NoTap,
            0,
            &Operands {
                query: &query,
                key: &key,
                value: &value,
                patches,
            },
            &mut online,
        )
        .unwrap();
        let mut replayed = vec![0f32; patches * N_EMBD];
        attention(
            &Team::default(),
            Isa::detect(),
            &mut Materializing,
            0,
            &Operands {
                query: &query,
                key: &key,
                value: &value,
                patches,
            },
            &mut replayed,
        )
        .unwrap();
        assert!(online.iter().all(|value| value.is_finite()));
        let (mut error, mut magnitude) = (0f64, 0f64);
        for (produced, reference) in online.iter().zip(&replayed) {
            error += (f64::from(*produced) - f64::from(*reference)).powi(2);
            magnitude += f64::from(*reference).powi(2);
        }
        let relative = (error / magnitude).sqrt();
        assert!(relative < 1e-6, "replay differs by {relative:.3e}");
    }

    #[test]
    fn patch_columns_follow_the_im2col_order() {
        let (px, py, width) = (2, 1, 32);
        let height = 16;
        let pixels: Vec<f32> = (0..width * height * 3).map(|index| index as f32).collect();
        let columns = patch_columns(&pixels, width, px, py);
        for (patch, (x, y)) in [(0, (0, 0)), (1, (1, 0))] {
            let column = &columns[patch * 16 * 16 * 3..][..16 * 16 * 3];
            for channel in 0..3 {
                for row in 0..16 {
                    for column_pixel in 0..16 {
                        let source = channel * width * height
                            + (y * 16 + row) * width
                            + x * 16
                            + column_pixel;
                        assert_eq!(
                            column[channel * 256 + row * 16 + column_pixel],
                            pixels[source]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bias_and_residual_are_per_row() {
        let mut values = vec![1f32; 6];
        add_bias(&mut values, 3, &[0.5, 0.25, 0.125]);
        assert_eq!(values, [1.5, 1.25, 1.125, 1.5, 1.25, 1.125]);
        add_into(&mut values, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(values, [2.5, 3.25, 4.125, 5.5, 6.25, 7.125]);
    }
}
