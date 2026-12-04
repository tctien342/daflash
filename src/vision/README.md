# Vision encoder (AUX-05)

**Contracts:** [tools-media](../../modules/tools-media/README.md) (AUX-05). This page describes the implementation; the contracts above are the specification.

Private CPU encoder for the image tower of Qwen3.8-Flash-Next: the
`qwen3vl_merger` mmproj of `unsloth/Qwen3.8-Flash-Next-GGUF` at revision
`f5d175de2cf7f720d45d6064019a81fcf056e986`, file `mmproj-F16.gguf`
(904,004,000 bytes, SHA-256
`1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980`, 334
tensors). The expected release identity is pinned in [gguf.rs](gguf.rs).
Vision opens in operator-trust mode: it checks size, header, tensor ranges and
required geometry, but does not hash the projector. The operator must supply
the exact release bytes.

The opt-in CPU image route uses a persistent worker pool on cores disjoint
from text decode. There is no GPU path, video path, or image embedding cache.
Chat and Messages adapters carry inline PNG in a single user turn with optional
system text. They do not combine images with tools or conversation history.
Messages counting decodes and plans the same prompt as generation but does not
run the projector or admit a text slot. Responses remains text-only.

Enable the CPU route at startup with `--vision-projector PATH --vision-cores
ID[,ID...]`. Both flags are required; without them the process does not inspect
or change CPU affinity for Vision. The listed Linux CPUs must be in the initial
task affinity and leave at least one CPU for text. The serving and startup
threads inherit the remaining mask, and the image pool alone uses the named
cores. SMT sibling overlap is refused. CPU thread-count flags apply to the
remaining text affinity. Vision is incompatible with hybrid serving selected
by either `--gpu-experts` or the `gpu.hybrid` startup preset. The CLI uses an
aggregate cap of 88 image cells.

## Entry points

| Item | Purpose |
| --- | --- |
| `Pool::open(path, config)` | Start the pinned workers and validate and pack the operator-trusted projector once on the lead worker. |
| `png_input::decode(bytes, max_pixels)` | Decode one bounded still PNG into an owned RGB8 buffer; refuse what the policy does not name instead of guessing a conversion. |
| `budget::select(table, budget, floor, team)` | Choose request limits from measured warm-encode costs for the same worker placement. Returns an error if no measured tier fits. |
| `plan(image, width, height, limits)` | Resolve the pixel grid and the cache key without preprocessing, for a cache lookup. |
| `pool.submit(rgb8, width, height, limits)` | Transfer the owned RGB8 buffer to the bounded queue without blocking. |
| `ticket.wait()` / `ticket.cancel()` | Wait for the whole embedding or request cancellation. Dropping the ticket requests cancellation too. |

`encode_with` and the `Tap` hook are private. The release path always uses
`NoTap`, which compares and substitutes nothing and materializes no attention
tensor.

## Data flow

0. `png_input`: check the signature, IHDR, bit depth and color type, the pixel
   count against the caller's cap and then the whole chunk stream, and decode
   into an owned RGB8 buffer. The decoded pixel limit and the projected image
   token limit are independent: resize happens after bounded PNG decoding.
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

## PNG input

Requests are bounded to four images, 768 KiB combined compressed PNG bytes,
and 1,048,576 combined decoded pixels. The configured aggregate image-cell
budget is 1–256 cells. Count and create apply the same limits; projected cells
and vision wrappers both count against context.

Client media arrives as PNG bytes; the encoder takes one owned row-major RGB8
buffer `width * 3` bytes wide. `decode` is the only step between them.

Only 8-bit RGB and 8-bit RGBA still images decode. Grayscale, palette, 16-bit,
other depths and APNG are refused with a static message, and a translucent pixel
is refused rather than dropped: the pinned `mtmd` loader hands `stb_image` three
channels, which discards alpha and changes what the remaining pixels mean. A
later slice that needs those inputs widens the policy explicitly.

Bounds apply in this order and the first four need no decode work: signature and
IHDR layout, unknown compression/filter/interlace methods, bit depth and color
type, `width * height` against the caller's cap, then the decoder's own budget.
The decoder never allocates the image: this module allocates exactly
`width * height * channels` bytes after the cap check and the library fills it.
Its auxiliary allocations are capped by one fixed 8 MiB budget per image —
metadata chunks, inflate windows and unfilter rows — independent of the image,
so a hostile header cannot raise it. `Reader::finish` then walks the remaining
chunks to a complete `IEND`; a stream truncated after its pixel data is refused
instead of returned. Every decoder failure collapses to the single message
`PNG data is truncated or corrupt`, so no error text carries attacker bytes.

RGBA is compacted in place after every alpha byte is checked, so a translucent
frame allocates nothing beyond the honest 4-byte-per-pixel buffer and the result
is exactly `width * height * 3` bytes. The caller feeds `decoded.rgb`,
`decoded.width` and `decoded.height` to `plan` or `pool.submit` unchanged.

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

## One-card CUDA candidate

`device` is the candidate device encoder for the same graph. Nothing in the
release path calls it: the CPU pool above stays the serving route. Derived
material is under Basalt's MIT licence; see [NOTICE](NOTICE) and
[LICENSE.basalt](LICENSE.basalt).

The image is `src/backends/cuda/qwen4_vision.cu`, built outside Cargo with
`nvcc --shared -Xcompiler -fPIC -O3 --gpu-architecture=sm_120 -o qwen4_vision.so
src/backends/cuda/qwen4_vision.cu -lcublas`. `device.rs` loads it with `dlopen`,
so no Cargo build, test or binary links CUDA or cuBLAS and the CPU tests need no
toolkit. The image takes exactly one visible card and refuses any other count.

`DeviceEncoder::open(image, projector, max_tokens)` reads the Qwen4 release
through the checked GGUF index (`gguf::device_source`): the same header and
range validation as the CPU loader, no panel packing, and its own identity —
899,283,200 bytes, projection width 2,048 and the pinned layer-norm epsilon,
where the QFN projector keeps 904,004,000 bytes and width 2,560. The image owns
the weight plan: it names every slot in upload order and this side verifies
dtype, element count, row width and byte span before each upload, so a
plan/source mismatch fails at load instead of producing a wrong encode. The
learned position grid stays on the host; the bilinear resize and the merge
permutation are the CPU graph's own (`graph::merged_positions`) and are uploaded
per encode, so the two paths cannot drift on positions.

Weights and memory: an F16 matrix stays resident in its stored width and is
widened exactly into one reusable `f32` scratch immediately before the product
that reads it, on the same stream; norm and bias vectors stay `f32` because the
file stores them that way. The arena is 1,312,538,624 bytes at the 1024-token
cap — 847.5 MiB of F16 weights and 404.2 MiB of bounded workspace, which
includes the one 81 MiB widen scratch — under a 1.5 GiB hard cap that refuses an
over-cap plan before any allocation. Workspace is allocated for the open-time
cap, so a smaller image uses less of it.

Numerics: the configured ggml FP32 fallback, `ggml_vec_dot_f16_f32` — F16
weights widened exactly, `f32` products and accumulation. Attention is
materialized in a bounded 512-query tile with float Q/K/V, i.e. the pinned mtmd
graph with flash attention off; there is no BF16 and no TF32 anywhere. The two
patch convolutions run as two separate products and are added, so each keeps its
own accumulation. The tanh GELU is the pinned CUDA unary kernel's
(`ggml_cuda_op_gelu_single`), computed in `f32` with no narrowing and no clamps;
the CPU path's F16 table form stays in `graph`, because that is what the CPU
reference runs.

`DeviceEncoder::encode` returns the same `graph::Output` shape: 2,048 values per
image token in merge order, the device projection width (the crate's `PROJ_DIM`
is the QFN CPU width of 2,560 and is not used here). The pinned projector
declares no DeepStack layer and the shared loader refuses one, so the output is
the merger embedding alone: one `main` chunk, no second branch.

The candidate runner is `vision::device::runner::device_fixture_encodes`, an
ignored test that reads `DAFLASH_VISION_SO`, `DAFLASH_VISION_MMPROJ`,
`DAFLASH_VISION_RGB8`, `DAFLASH_VISION_WIDTH`, `DAFLASH_VISION_HEIGHT`,
`DAFLASH_VISION_MIN_TOKENS`, `DAFLASH_VISION_MAX_TOKENS` and `DAFLASH_VISION_OUT`
and writes `<prefix>.f32le` (token-major `f32`, `tokens` rows of `row_width`)
plus `<prefix>.json`. The suffixes are appended, so a dotted candidate prefix
keeps its own extension. The sidecar holds `tokens`, `row_width`, a `chunks`
table (`name`/`offset`/`width`), the grid as pixel pair plus patch pair with
`patch` and `merge`, `tokens_x`/`tokens_y`, the list of three measured encodes
and the card identity. Its `vram` block carries `cudaMemGetInfo` readings
sampled before the first allocation, while an encode's work is still queued,
and at the lowest sampled point, beside the exact `arena_bytes`. The peak is
that sampled minimum — one in-flight query inside each encode's reported time,
not a continuous high-water mark.

## Errors

`VisionError::Asset` (identity, metadata, tensor geometry), `Tensor` (operand
decode), `Image` (dimensions, buffer length, token budget, PNG policy and decode
failures), `Pool` (startup or worker failure), `QueueFull` (no waiting slot) and
`Cancelled`. PNG failures use `Image` with one of a fixed set of static
messages; they never echo the file's own bytes.

## Verification

`cargo test --offline --locked --lib vision` covers the preprocessing, key,
geometry and operator fixtures without any asset: the PNG policy cases (exact
RGB bytes, opaque RGBA compaction, translucent alpha, 16-bit, grayscale, APNG,
the pixel cap including a zero cap, an oversized header alone and truncation
inside IDAT, between IDAT and IEND and inside IEND's CRC), the Pillow-compatible resize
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

## Dependencies

`png` is pinned to one patch, `=0.18.1`, with default features and its pure-Rust
inflate backend; there is no C zlib and no second image codec. Resolved added
versions and licences: `png` 0.18.1, `bitflags` 2.13.2, `crc32fast` 1.5.6,
`fdeflate` 0.3.7, `flate2` 1.1.11 and `miniz_oxide` 0.8.9 plus 0.9.1 (MIT OR
Apache-2.0, with `miniz_oxide` also MIT OR Zlib OR Apache-2.0), `adler2` 2.0.1
(0BSD OR MIT OR Apache-2.0) and `simd-adler32` 0.3.10 (MIT). `zlib-rs` 0.6.9 is
flate2's optional backend: it is in the lockfile but not built or linked.
