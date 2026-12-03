# QFN vision CPU reference

AUX-05 correctness fixture for the official Unsloth `mmproj-F16.gguf` at revision
`f5d175de2cf7f720d45d6064019a81fcf056e986` (904,004,000 bytes, SHA-256
`1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980`). It uses
only the projector, not the text weights. `vision-reference` calls the pinned
llama.cpp mtmd preprocessor and CPU encoder with flash attention disabled.

Build from a clean llama.cpp `918fe468dbaae80bcdaf975c1b368023f2578ead` checkout
(`LLAMA_DIR` below). On an x86-64 host with AVX2, FMA and F16C:

```sh
work=$(mktemp -d)
for isa in avx2 avx; do
    case "$isa" in avx2) wide=ON ;; *) wide=OFF ;; esac
    cmake -S tools/vision-reference -B "$work/$isa" -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_DIR="$LLAMA_DIR" -DGGML_NATIVE=OFF -DGGML_AVX=ON \
      -DGGML_AVX2="$wide" -DGGML_FMA="$wide" -DGGML_F16C="$wide" -DGGML_BMI2="$wide"
    cmake --build "$work/$isa" --target vision-reference -j 2
done
python3 -B tools/vision-reference/fixture.py generate "$work/results"
for image in a b; do
    "$work/avx2/vision-reference" "$MMPROJ" "$work/results/$image.rgb" \
      397 277 64 96 2 "$work/results/$image.primary.f32le"
    "$work/avx/vision-reference" "$MMPROJ" "$work/results/$image.rgb" \
      397 277 64 96 2 "$work/results/$image.control.f32le"
done
"$work/avx2/vision-reference" "$MMPROJ" "$work/results/a.rgb" \
  397 277 64 96 2 "$work/results/a.trace.f32le" "$work/results/trace"
```

The two interleaved RGB8 fixtures have the same size and different pixels. The
explicit 96-token cap forces a resize to 352 × 256, then 88 tokens × 2560 f32le
values. The traced run captures full operator boundaries for teacher forcing;
`shapes.txt` lists GGML fastest-axis-first dimensions and operator names. The
patch convolutions are captured at their matrix products, with the same flat
order as the subsequent `[patch_x, patch_y, channels]` layout for a single image.
Do not use teacher-forced embeddings for the whole-image score.

Run the Rust fixture in release mode. The first two encodes use no captured
operands; the third compares and substitutes each reference output so every
following operator starts from exact reference operands.

```sh
export DAFLASH_MMPROJ="$MMPROJ" DAFLASH_RGB_WIDTH=397 DAFLASH_RGB_HEIGHT=277
export DAFLASH_MIN_TOKENS=64 DAFLASH_MAX_TOKENS=96
for image in a b; do
    out="$work/results/$image.rust"
    DAFLASH_RGB="$work/results/$image.rgb" DAFLASH_OUT_DIR="$out" \
      cargo test --offline --locked --release --lib vision::reference::pinned_fixture_encodes -- --ignored
    mv "$out/embeddings.f32le" "$work/results/$image.rust.f32le"
    mv "$out/key.txt" "$work/results/$image.cache-key"
done
python3 -B tools/vision-reference/fixture.py score "$work/results"
DAFLASH_RGB="$work/results/a.rgb" DAFLASH_OUT_DIR="$work/results/teacher" \
  DAFLASH_TRACE_DIR="$work/results/trace" DAFLASH_TEACHER_FORCING=1 \
  cargo test --offline --locked --release --lib vision::reference::pinned_fixture_encodes -- --ignored --nocapture
```

The whole-image gate requires different keys and relative L2 at most
`max(1e-3, 1.25 × control)` for both images against the AVX2 build. The operator
replay gate is relative L2 at most `1e-5` at every checkpoint. These are
numerical correctness checks, not performance measurements or qualification of
serving.

## Broadwell CPU timing

Use the release library test executable printed by `cargo test --release
--offline --locked --lib --no-run` as `RUNNER`, and the AVX2 runner above as
`REFERENCE`. Run timing from the repo root on Linux. Reserve the exact trial in
the shared benchmark ledger. Interleaved relative comparisons on the scope's
assigned cores do not use the bench lease. Check that both arms fit in memory
before starting. The CPU scaling matrix covers 64, 256, and 1024 image tokens.

```sh
python3 -B tools/vision-reference/fixture.py bench-inputs "$work/inputs"
taskset -c 24-29 python3 -B tools/vision-reference/benchmark.py scaling \
  --runner "$RUNNER" --reference "$REFERENCE" --projector "$MMPROJ" \
  --fixtures "$work/inputs" --output "$work/scaling.json"
```

Scaling uses square RGB8 fixtures of side `32 * sqrt(tokens)`. Within a cell,
both engines stay loaded. The harness alternates them, with one warm-up each
before collecting samples. It records core placement,
binary and fixture hashes, separate first-open startup timings, and UTC
endpoints and load averages around each encode. Encode times include preprocessing through
embedding publication and exclude startup, fixture generation, RGB file reads
and embedding validation. With five samples, nearest-rank p95 equals the
observed maximum; it is not a production tail estimate. Select smaller groups
with `--cells` or `--threads` as needed and report the actual repeat counts.
Process high-water RSS includes startup and is not an encode-scratch estimate.

For decode isolation, use `isolation` with `--runner`, `--projector`, a fresh
`--output` and `--eval "$DAFLASH" --pack "$PACK" --tokens 64 --cores 25,26,27,28,29 --decode-cores 24`.
The harness runs the real `daflash eval` CLI with mmap weights and explicit
token IDs in A/B/A/B order (decode alone versus sustained vision). It times
completed decode positions, including CLI overhead, starts vision after
position 1 and discards positions 1 and 2. Every measured interval must overlap
active vision at least 95% in the concurrent arms, and the final logits digest
must match across arms. Use identical decode affinity across all arms and keep
physical cores and SMT siblings disjoint from vision.

Use `matched` with the scaling command's arguments to compare `a.rgb`, `b.rgb`
and the 1024-token `large.rgb` at the same 1- and 6-thread counts. With
`bench-inputs`, `large.rgb` and `1024.rgb` are identical; reuse those cells.
The harness sends one `encode` line per sample in interactive mode. Rust
startup logs `hash skipped` and file stats; the operator must supply the exact
release file. First-open samples reflect the current page cache and background
load, not cold-start qualification.

### Broadwell small-image result

A clean build of `7c6e12e` on six pinned Broadwell cores gave the following
encode times, from five paired samples after one warm-up per engine. The
llama.cpp reference is CPU-only with flash attention disabled. The 88-token
images use the same geometry and different RGB8 data.

| Tokens / fixture | Rust median | llama.cpp median | Rust observed max |
| --- | ---: | ---: | ---: |
| 64 / square | 1.339 s | 2.193 s | 1.383 s |
| 88 / A | 1.873 s | 3.082 s | 1.975 s |
| 88 / B | 1.853 s | 3.082 s | 1.869 s |

These measurements characterize warm compute for the measured geometry and
placement, not queue wait, a tail-latency guarantee, or all aspect ratios.

### 4096 tokens: partial CPU observations

At six workers, llama.cpp completed one timed encode in 902.523 s; Rust's
timed encode did not finish before the cutoff. Their warm-ups took 913.794 s
and 1156.804 s respectively; the Rust warm-up overlapped a brief bandwidth
probe. At three workers, only the Rust warm-up completed (1572.128 s).
Neither trial produced a complete measured pair. Do not use these samples
as a median, a parity result, or a cap tier. The CPU matrix excludes 4096
tokens; that workload belongs to a future GPU encoder.

### CPU image input correctness probe

`mtmd-text-reference` uses the same pinned CMake checkout as `vision-reference`.
It keeps the entire image in one mtmd microbatch, uses CPU-only execution
with mmap weights, F32 K/V and flash attention disabled, and emits the text
chunk IDs, image grid, position span, actual token count and first logits.
It also reports greedy token IDs before detokenization. One whole image per
microbatch matters for QFN's PLE predecessor lookup at repeated temporal
positions.

Generate the fixed 96×64 RGB8 non-square image and its prompt with
`python3 -B tools/vision-reference/text_fixture.py fixture "$SHARD1" "$WORK"`
(requires Python Jinja2). The prompt is rendered from the checked template in
shard 1, with the image placeholder replaced by the mtmd media marker. Run the
reference with the shard, projector, generated prompt and image paths,
`MIN_TOKENS=1`, `MAX_TOKENS=6`, and a microbatch of at least 32. Save stdout
and use `--dump-projected FILE --dump-logits FILE`. Run the Rust probe
`vision::reference::text::projected_prompt` with the same projected file
and grid (`DAFLASH_VISION_GRID=3,2`). It also requires
`DAFLASH_VISION_PACK`, `DAFLASH_VISION_ROWS`, `DAFLASH_VISION_LOGITS`,
`DAFLASH_VISION_CORES`, and `DAFLASH_VISION_QUESTION` (from `question.txt`). Instead of
`DAFLASH_VISION_ROWS`, set `DAFLASH_VISION_PNG` and
`DAFLASH_VISION_PROJECTOR` to exercise the native PNG and projector path.

`text_fixture.py compare same-operands REF_LOG REF_LOGITS RUST_LOG RUST_LOGITS`
requires identical text IDs and logical/rotary counts, then checks the
first logit row at relative L2 ≤ `1e-5`. Use `compare greedy` for the separate
native image encode smoke and its first eight greedy IDs. Verify that the
same projected file was used by both engines for the first gate. These are
correctness checks, not latency or throughput claims.
