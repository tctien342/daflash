# Packed-row kernel tables

`ggml_tables.rs` supplies the IQ2_S and IQ3_XXS grids to the scalar row kernels
in [`../kernels.rs`](../kernels.rs). The constants are copied from
[`ggml-common.h` at `918fe468`](https://github.com/ggml-org/llama.cpp/blob/918fe468dbaae80bcdaf975c1b368023f2578ead/ggml/src/ggml-common.h)
and retain the upstream [MIT notice](GGML-LICENSE). The block reader builds a
bounded index from the packed byte slice and reads the grid word in
little-endian lane order. These tables are immutable and introduce no runtime
dependency, owned buffer, or error path. The row entry points validate the
packed size before accessing them.

See the [KER-01/04 contract](../../modules/kernels/README.md) and run
`cargo test --offline --locked --lib kernels` for the C-reference golden checks.

## Shared Q5_0 down offer (KER-01, KER-04, DEV-02)

`q5_linked::offer_q5_down` is a common decision for one ready, raw ordered
F32 down projection. It borrows the caller's bound Q5_0 down plane (2,560
rows at 440 bytes per row) and the real 640 post-SiLU values. The caller owns
tensor and plane identity; the checked view guarantees the exact packed layout.

Missing proof or an AVX2 mask declines before scanning or allocating. On the
positive path, check the bounded activation and every packed scale, reserve
one private 2,560-word result, and recheck the held worker before the AVX2
executor. There is no other heap scratch, batching wait, or partial publication.
Only a pre-touch decline permits the unchanged raw scalar continuation. An
allocation error propagates; after the executor enters there is no scalar retry.

Proof creation, the AVX2 executor, and entry observations exist only in
x86-64 Linux unit tests. No non-test caller can mint a native proof. The fixture
supplies proof and policy but cannot select an executor itself. Separate counters
record common-offer, executor, and row-leaf entry; an off-graph replay cannot
establish linked dispatch.

Focused selector `kernels::q5_linked::q5_linked_admission_leaves_output_private`
is ignored by default. The exact `--ignored` run requires a permitted held
singleton CPU and actual positive proof. It compares a
valid native call with refusal after corrupting only the last block's scale, and
checks that masked and absent-proof cases never enter the executor. The separate
MoE fixture uses the shared caller and an independent ordered oracle. Neither
fixture qualifies release discovery, native placement, or a production route.

## Opt-in projection activations (KER-01, KER-04, DEV-02)

Call `prepare_projection_input(weight_dtype, input)` once and reuse its
`PreparedInput::dot_row(packed_row)` for each row of that weight dtype. F32
borrows the checked input; other formats allocate one compact, owned buffer.
Rows may be unaligned. Preparation rejects unsupported weight types, empty or
partial blocks, overflowing byte counts, non-finite input, non-finite converted
values or scale intermediates, and failed workspace reservation. The dot checks
the packed row length and does not requantize or allocate per row. Q8_0 and
Q6_K use the pinned Broadwell lane order: eight integer partials per block,
a fused block-scale multiply-add in each lane, then the kernel's horizontal
sum. Q6_K applies the -32 code offset to paired 16-lane activation sums.
F32 follows the pinned four eight-lane fused accumulators, horizontal reduction,
and scalar tail. Other prepared dots accumulate in row order in f32. The CPU
graph chooses prepared operands for supported packed projections; the raw
`decode_row` and `dot_row` entry points are unchanged. The [SIMD registry](simd/README.md)
can select ISA-specific prepared dots; the same activation representation is
used for all leaves and the portable fallback.

`PreparedInput::q8_blocks` gives internal device code a typed borrow of the
same checked Q8_0 or Q8_K blocks and their logical width. It neither encodes nor
copies. The caller retains the operand for the lifetime of the borrow and
selects the device dot by the original weight dtype. F32 and BF16 have no Q8
view.

| Stored weight types | Prepared type | Conversion |
|---|---|---|
| F32 | F32 | Borrow unchanged |
| BF16 | BF16 | Round-to-nearest, ties-to-even (RNE) |
| Q2_0, Q5_0, Q8_0, IQ4_NL | Q8_0 | 32 lanes, `d = max_abs / 127` stored as FP16 RNE; multiply by f32 `127 / max_abs`, then RNE |
| Q6_K, IQ2_S, IQ3_XXS, IQ4_XS | Q8_K | 256 lanes, `id = -127 / first_signed_absmax`, `d = 1 / id` stored as f32, RNE quants and sixteen signed sums of 16 quants |

Provenance: [GGML at `918fe468dbaae80bcdaf975c1b368023f2578ead`](https://github.com/ggml-org/llama.cpp/tree/918fe468dbaae80bcdaf975c1b368023f2578ead/ggml/src):
`ggml-cpu/ggml-cpu.c` (`type_traits_cpu`), `ggml-cpu/arch/x86/quants.c`
(`quantize_row_q8_0`, AVX/AVX2, and `ggml_vec_dot_q6_K_q8_K` AVX2 for the lane
structure above), `ggml-quants.c` (`quantize_row_q8_K_ref`)
and `ggml-impl.h` (`ggml_compute_fp32_to_bf16`). Both pinned x86 and arm call
the same Q8_K ref; its zero branch writes d and quants but skips sums. This
implementation explicitly yields an all-zero block. NEON Q8_0 uses `1 / d`
with the **unrounded f32** `d`; its RNE can therefore still differ from AVX2.
The standalone Q8_0 C ref instead uses `roundf` (ties away from zero).

### Local synthetic differential

Run the offline kernel tests and replay the separate t37w `quant-dot-vectors-v2`
export against the original Mac receipt. The replay verifies both JSON hashes,
the blob hash and each weight/input/prepared slice hash before passing the
packed weights and activations to the actual Rust row functions.

```sh
cargo test --offline --locked
cargo clippy --offline --locked --all-targets -- -D warnings
rustfmt --check --edition 2024 --style-edition 2024 src/kernels.rs
r=/tmp/daflash-oracle-t37g
python3 -B src/kernels/activation/replay.py \
  "$r/quant-dot-vectors-v2" "$r/quant-dot-run-final/quant-dot-results.json"
```

| Artifact | SHA-256 |
|---|---|
| Original `quant-dot-results.json` | `9f02683998362dbccb884a3d581aa89987373fd5a7f434db67d17f80a6887bd8` |
| v2 `manifest.json` | `dfef6e2c470d1b86e94c2d5ca54ea2cbace3bae653002f988e6cbdadabffe6e9` |
| v2 `vectors.bin` | `a7cdeb3124b1e7688b8b2c25e8485795e20cb485916eccfb70d1ccfae1773767` |

Export recipe: in the oracle checkout, run
`LLAMA_DIR=<pinned source> BUILD_DIR=<private build> VECTORS_DIR=<new path> tools/qfn-reference/tests/quant-dot/run.sh`.
That fixture uses `ggml_quantize_chunk` on synthetic weights, the CPU trait's
`from_float` on activations, and independent single-thread `ggml_mul_mat`.
The replay is specific to the recorded Mac bundle, not a general export reader.

**Observed on Darwin arm64 (NEON, not AVX2), Rust 1.96.0:** five cases per
dtype (`dyadic_grid`, `q8_ties`, `zero_scale`, `signed_extremes`, `random`).
All 50 encodings matched this bundle, including Q8_K block sums. This is not a
portable Q8_0 byte oracle. The replay checks row-order f32 roundoff against the
independent f64 dequantized dot when the activation bytes match; it reports
errors versus GGML `mul_mat` separately. These are observed maxima, not thresholds.

| Weight | Original Rust vs Mac | Prepared Rust vs Mac |
|---|---:|---:|
| F32 | 1.91e-6 | 1.91e-6 |
| BF16 | 7.21e-3 | 9.54e-7 |
| Q8_0 | 7.38e-2 | 7.15e-7 |
| Q6_K | 9.16e-2 | 1.72e-5 |
| Q5_0 | 5.05e-2 | 4.77e-6 |
| Q2_0 | 1.90e-2 | 1.91e-6 |
| IQ2_S | 3.09e-2 | 2.86e-6 |
| IQ3_XXS | 6.81e-2 | 1.62e-5 |
| IQ4_XS | 7.10e-2 | 1.14e-5 |
| IQ4_NL | 1.59e-2 | 4.77e-7 |

The Q6_K prepared column predates the lane-structure change above and is not a
post-change measurement; the x86 evidence for that change is the fixed-input
layer-0 `blk.0.attn_qkv.weight` replay against the pinned kernel (KER-04):
identical Q8_K encoder bytes, and 10240 of 10240 rows bit-exact, where the
row-order f32 dot was 7.5e-7 relative away.

The separate [C++ witness](activation/oracle_witness.cpp) uses pinned native
GGML, plus a scalar transcription of the pinned x86 converter (no x86 execution).
With max `0x3e99999a` and lanes `±0x3b6836d4` (f32 magnitudes), both scale
fields are `d6 18` LE, but AVX2 source rules produce `±1` while native Mac
produces `±2`. Rust checks the full x86-derived bytes. Selecting those lanes
with weights `+1, -1`, Rust and native `vec_dot` over x86-source activation
bytes both produce `0.00472259521`; native `vec_dot` over NEON-converted bytes
produces `0.00944519043`. With an exact multiplier of 128, both RNE converters
map `±0.5` to zero while the C ref gives `±1`; zero blocks give all zeros.

```sh
# LLAMA_DIR and BUILD_DIR from the quant-dot export build above
out=$(mktemp -d)
lib="$BUILD_DIR/llama.cpp/ggml/src"
c++ -std=c++17 -O2 -ffp-contract=off -I"$LLAMA_DIR/ggml/include" \
  -I"$LLAMA_DIR/ggml/src" src/kernels/activation/oracle_witness.cpp \
  "$lib/libggml.a" "$lib/libggml-cpu.a" "$lib/libggml-base.a" -lm -o "$out/witness"
"$out/witness"
```

No x86 accumulation, graph integration, G1 recovery, model-quality or
performance conclusion follows from these synthetic rows.
