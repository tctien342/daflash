# Vision encoder (AUX-05)

Private CPU encoder for the image tower of Qwen3.8-Flash-Next: the
`qwen3vl_merger` mmproj of `unsloth/Qwen3.8-Flash-Next-GGUF` at revision
`f5d175de2cf7f720d45d6064019a81fcf056e986`, file `mmproj-F16.gguf`
(904,004,000 bytes, SHA-256
`1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980`, 334
tensors). The expected release identity is pinned in [gguf.rs](gguf.rs).
Vision opens in operator-trust mode: it checks size, header, tensor ranges and
required geometry, but does not hash the projector. The operator must supply
the exact release bytes.

There is no serving caller, GPU path, video path or public API in this slice.
`src/lib.rs` declares `mod vision;` so the encoder stays compiled and checked.
Vision has a persistent worker pool, independent of decode.

## Entry points

| Item | Purpose |
| --- | --- |
| `Pool::open(path, config)` | Start the pinned workers and validate and pack the operator-trusted projector once on the lead worker. |
| `budget::select(table, budget, floor, team)` | Choose request limits from measured warm-encode costs for the same worker placement. Returns an error if no measured tier fits. |
| `plan(image, width, height, limits)` | Resolve the pixel grid and the cache key without preprocessing, for a cache lookup. |
| `pool.submit(rgb8, width, height, limits)` | Transfer the owned RGB8 buffer to the bounded queue without blocking. |
| `ticket.wait()` / `ticket.cancel()` | Wait for the whole embedding or request cancellation. Dropping the ticket requests cancellation too. |

`encode_with` and the `Tap` hook are private. The release path always uses
`NoTap`, which compares and substitutes nothing and materializes no attention
tensor.

## Data flow

1. `image`: validate the RGB8 buffer and the token budget, `smart_resize` to a
   multiple of 32 pixels inside the budget, Pillow-compatible bicubic resize,
   then `(pixel / 255 - 0.5) / 0.5` in the pinned `inp_raw` order (`x` fastest,
   then `y`, then channel).
2. `graph`: F16-narrow the pixels as the reference im2col does, run both patch
   convolutions of the split Conv3D, merge the 2x2 patch groups, add the patch
   bias and the bilinearly resized learned positions, run 27 blocks (layer norm,
   fused QKV, vision M-RoPE, full unmasked attention, output projection,
   residual, layer norm, tanh-GELU FFN, residual) and the merger (post norm,
   `linear_fc1`, tanh GELU, `linear_fc2`).
3. `key`: digest the media, the preprocessing parameters, the resolved grid, the
   token cap and the projector identity.

Output is `Embedding { key, grid, values }` with `PROJ_DIM = 2560` values per
image token, in the token order of the reference (merge-group order).

## Kernels

Projections run from immutable 16-channel panels packed once at load:
`data[(panel * cols + k) * 16 + lane]` holds the F16 operand of output channel
`panel * 16 + lane` at input index `k`. One panel step therefore decodes two
8-lane weight rows and reuses them for four (`TILE`) image tokens, so the
weight stream is read once per token tile instead of once per token. The AVX2
leaf keeps one `f32` accumulator per 8-lane group and token, decodes F16 with
`vcvtph2ps`, and fuses with FMA; the portable leaf uses one accumulator per
channel and token. Both write either the GGML `[rows, tokens]` (`TokenMajor`) or
the patch convolutions' `[width, height, channels]` (`RowMajor`) layout, and the
last panel stores only its real channels.

Attention records the unscaled scores of up to 64 queries in one head against
every key, then folds 4-query × 16-key tiles into a running maximum, normalizer and weighted
value sum, rescaling the accumulator only when a block raises the maximum.
Scores are the vector lane of the query-key leaf, so the reduction over
`d_head` needs no horizontal sum, and the value mix keeps eight `d_head` lanes
per vector with one broadcast weight. Each worker reuses a score buffer of
`min(64, patches) * patches` values across heads, never the full
`n_heads * patches^2` score tensor.

## Numerics

F16 operands are decoded exactly and accumulated in `f32`, on both the AVX2 and
the portable path; only the summation order differs, and the fixture gates below
cover both. Three places narrow to F16 because the pinned CPU reference does: the
patch-convolution input, and both tanh GELUs, whose reference implementation
(`ggml_vec_gelu_f32`) rounds through an F16 lookup table. RoPE uses the pinned `ggml_rope_multi` rules:
`n_dims = D_HEAD / 2` for the frequency step, equal sections, pairing channel
`i` with `i + D_HEAD / 2`, row positions first and column positions second with
a restart at the section boundary. Position resize is bilinear with
`align_corners` on the learned 48x48 grid, transposed exactly as the reference
reshapes it.

## State and side effects

`Projector` is immutable after `open` and holds only the packed panels and the
decoded small vectors. Startup reads a bounded header and then the checked
ranges through one open descriptor. The largest read buffer is one 42.5 MB
matrix, in addition to approximately 904 MB for the packed panels and decoded
vectors. Startup compares file and path stats before publishing and logs
`hash skipped` with device, inode, size, mtime and ctime. The stat record is not
authentication. The embedding key uses the expected release digest, not a
measured file digest; reuse across opens requires the operator to supply the
exact release bytes. `encode` allocates scratch per call and retains none.
Cancellation is checked before the patch convolutions and between blocks. A
failed or cancelled encode publishes no embedding.

The lead runs one image at a time. Helpers write disjoint complete token rows
for GEMM and whole heads for attention, joining at each kernel boundary.
Projections with up to 384 input rows divide work at microtile boundaries,
so only the lead handles a partial tile. GELU uses fewer workers when there
are not enough full rows for about 200,000 values per participant; narrow
calls run on the lead without a channel send or join. The patch convolutions
transpose only after their GEMM joins to preserve the reference layout.
The order of accumulation within a row does not depend on thread count.
Pool shutdown stops admission, cancels unfinished requests and
joins the team.

Attention never materializes the score tensor of the whole tower. The reference
`kq` tensor is `n_heads * patches^2` values, 256 GiB at the official
16384-token cap; a verifier that compares whole tensors asks for the
materialized form, which is only used at fixture sizes.

## Errors

`VisionError::Asset` (identity, metadata, tensor geometry), `Tensor` (operand
decode), `Image` (dimensions, buffer length, token budget), `Pool` (startup or
worker failure), `QueueFull` (no waiting slot) and `Cancelled`.

## Verification

`cargo test --offline --locked --lib vision` covers the preprocessing, key,
geometry and operator fixtures without any asset: the Pillow-compatible resize
against the pinned C++ implementation (digest fixtures), the smart resize of the
project fixture (397x277 -> 352x256, 88 tokens), the merge permutation, the
position resize, the F16-table GELU, RoPE, softmax, attention, the cache-key
acceptance cases (identical dimensions with different content, changed cap,
changed grid, changed projector), and the kernel differentials: panel packing,
both GEMM layouts against an `f64` reference with token and channel tails, split
token jobs against the serial run, recorded scores against their dot products,
the online fold against a full-row `f64` softmax with a late maximum, AVX2
against the portable path, and normalized weights against the online result.
The ISA is detected, not assumed, so a host without AVX2 exercises the portable
leaf and the differential still compares two independent implementations of the
same values through `Isa::Portable`.

The asset-dependent fixture is ignored by default; see
[reference.rs](reference.rs) for the exact invocation. Without a trace, it runs
the pinned pool with the production tiled attention path and writes
`embeddings.f32le` and `key.txt`. With `DAFLASH_TRACE_DIR` it runs a single-thread
replay and materializes scores for all 638 checkpoints. It rejects missing or
malformed captures, shape mismatches, non-finite values and per-operator
relative L2 above 1e-5. Teacher forcing (`DAFLASH_TEACHER_FORCING=1`)
substitutes each reference value so the following operator runs on exact inputs;
the tiled online fold is checked by differential tests and the unforced pool
embedding gate, not by the materialized replay.

See [the reference fixture](../../tools/vision-reference/README.md) for the
pinned CPU comparison and cross-build control.
