# Quantized matvec fixture — stored dtype vs real GGML CPU `mul_mat`

**Scope.** A local, deterministic fixture over the pinned GGML CPU implementation
(`ggml-org/llama.cpp` @ `918fe468dbaae80bcdaf975c1b368023f2578ead`). It measures how a stored
weight dtype's matvec differs from a **dequantized-weight × f32-input** dot, and separates the
difference caused by **activation quantization** from the difference caused by the kernel's
accumulation. It does **not** run a model, does not access the guest, and does not claim to explain
the full-model G1 result.

Path: `tools/qfn-reference/tests/quant-dot/`. No runner/CLI files are touched.

## What one case does

For each stored physical dtype of the pinned UD-IQ4_XS pack (`f32`, `bf16`, `q8_0`, `q6_K`, `q5_0`,
`q2_0`, `iq2_s`, `iq3_xxs`, `iq4_xs`, `iq4_nl`):

1. Build a deterministic f32 row with splitmix64 (uniform `[-1, 1)`) and quantize it with
   `ggml_quantize_chunk()` — a **valid packed row**, `n = 3 × lcm(stored block, vec_dot block)`
   (96 for block-size-1 types), so every case has at least three blocks.
2. Dequantize that exact row with ggml's own `to_float()` (the Q8_K dot-only type is decoded from
   its documented block layout).
3. Build an adversarial f32 activation and quantize it with
   `ggml_get_type_traits_cpu(vec_dot_type)->from_float` — the **same conversion `ggml_mul_mat`
   uses for `src1`** (this is the vec_dot type's converter, not the stored type's).
4. Run the real `ggml_mul_mat()` on a one-thread CPU graph.
5. Compute, in f64:
   * `dot_f32` = Σ dequantized_weight × **original f32** activation (the dequantized-weight ×
     f32-input reference used by the Rust CPU path),
   * `dot_deq` = Σ dequantized_weight × **dequantized** activation,
   * `dot_f32_f32acc` = the same as `dot_f32` but accumulated in f32 (closer to a scalar kernel).

`|upstream − dot_f32|` is the end-to-end difference; `|upstream − dot_deq|` isolates the kernel's
accumulation; `|dot_deq − dot_f32|` isolates activation quantization.

## Cases

| case | vector | purpose |
|---|---|---|
| `dyadic_grid` | multiples of `2^-7` with `max = 127·2^-7` | exactly representable on the Q8 grid; control |
| `q8_ties` | half-grid values `(k+0.5)·2^-7` | Q8 rounding/ties |
| `zero_scale` | all zeros | zero scale path, no NaN/Inf |
| `signed_extremes` | `±4`, `±3.999`, `0`, `±1e-3` | signed extremes and dynamic range |
| `random` | deterministic uniform `[-1, 1)` | representative spread |

## Source-level traits (from this run)

| stored type | `vec_dot_type` | activation converter | `vec_dot` |
|---|---|---|---|
| `f32` | `f32` | `ggml_cpu_fp32_to_fp32` | `ggml_vec_dot_f32` |
| `bf16` | `bf16` | `ggml_cpu_fp32_to_bf16` | `ggml_vec_dot_bf16` |
| `q8_0` | `q8_0` | `quantize_row_q8_0` | `ggml_vec_dot_q8_0_q8_0` |
| `q6_K` | `q8_K` | `quantize_row_q8_K` | `ggml_vec_dot_q6_K_q8_K` |
| `q5_0` | `q8_0` | `quantize_row_q8_0` | `ggml_vec_dot_q5_0_q8_0` |
| `q2_0` | `q8_0` | `quantize_row_q8_0` | `ggml_vec_dot_q2_0_q8_0` |
| `iq2_s` | `q8_K` | `quantize_row_q8_K` | `ggml_vec_dot_iq2_s_q8_K` |
| `iq3_xxs` | `q8_K` | `quantize_row_q8_K` | `ggml_vec_dot_iq3_xxs_q8_K` |
| `iq4_xs` | `q8_K` | `quantize_row_q8_K` | `ggml_vec_dot_iq4_xs_q8_K` |
| `iq4_nl` | `q8_0` | `quantize_row_q8_0` | `ggml_vec_dot_iq4_nl_q8_0` |

`vec_dot_type` is a source-level property of the pinned CPU type traits and is the same on x86.
**The converter implementation is not byte-identical across architectures**: t389 confirmed that
Q8_0 NEON computes `id = 1/(max/127)` while the Broadwell path uses `127/max` (and stores `d` with
its own rounding). The nominal grid is the same, but `act_q` bytes can differ at rounding
boundaries, and the `vec_dot` accumulation is architecture specific (see “ISA” and “Witness”).

## Recorded run (Darwin arm64, Apple M5 Pro)

`host_os=Darwin 27.2.0 arm64`, `neon=1 dotprod=1 matmul_int8=1 sve=0 sme=1 avx2=0 avx512=0 fma=0
f16c=0`. One thread, plain CPU graph, no repacking/extra buffer types. **The table below is the
observed maximum on this host for these five vectors, not a bound.** Another ISA may be equal,
smaller or larger; the x86 reference must be regenerated or measured against its own converter. The
`dyadic_grid` control is exact on this host (`act_err = 0` for every type, and
`|upstream − dot_f32| ≤ 4.6e-7`).

| type | vec_dot | n | max abs(up − f32) | max abs(up − deq) | max abs(deq − f32) | max activation error |
|---|---|---:|---:|---:|---:|---:|
| `f32` | `f32` | 96 | 3.15e-07 | 3.15e-07 | 0 | 0 |
| `bf16` | `bf16` | 96 | 7.21e-03 | 2.38e-07 | 7.21e-03 | 1.95e-03 |
| `q8_0` | `q8_0` | 96 | 7.38e-02 | 5.29e-07 | 7.38e-02 | 1.56e-02 |
| `q6_K` | `q8_K` | 768 | 9.16e-02 | 2.44e-06 | 9.16e-02 | 1.57e-02 |
| `q5_0` | `q8_0` | 96 | 5.05e-02 | 1.07e-06 | 5.05e-02 | 1.56e-02 |
| `q2_0` | `q8_0` | 192 | 1.90e-02 | 1.07e-06 | 1.90e-02 | 1.56e-02 |
| `iq2_s` | `q8_K` | 768 | 3.09e-02 | 4.54e-07 | 3.09e-02 | 1.57e-02 |
| `iq3_xxs` | `q8_K` | 768 | 6.81e-02 | 3.89e-06 | 6.81e-02 | 1.57e-02 |
| `iq4_xs` | `q8_K` | 768 | 7.10e-02 | 1.09e-06 | 7.10e-02 | 1.57e-02 |
| `iq4_nl` | `q8_0` | 96 | 1.59e-02 | 2.72e-07 | 1.59e-02 | 1.56e-02 |

Reading the table:

* **Controls pass.** `f32` must have zero activation quantization and does (`3e-7` is f32
  accumulation). Every type's `dyadic_grid` case has `act_err = 0`, and `|upstream − dot_deq|` is
  ≤ `4.6e-6` there.
* **The end-to-end difference is dominated by activation quantization.** `|up − deq|` is
  `2e-7 … 4e-6` (kernel accumulation), while `|deq − f32|` is `2e-2 … 9e-2` on the adversarial
  cases.
* `q8_0`/`q6_K` reach `~9e-2` on `signed_extremes`/`q8_ties`; the activation error is at most half
  a Q8 step (`~1.6e-2` for the `±4` range, `~3.9e-3` for the `2^-7` grid).
* `q2_0` (block 64, `q8_0` activation) is smaller on these vectors (`1.9e-2`) but follows the same
  mechanism.
* The `zero_scale` case produces exact zeros with no NaN/Inf for every type.

These are **one-row, three-block matvecs**, not model layers. A relative error of a few `1e-3` per
matvec can accumulate across 48 layers and thousands of matvecs, but this fixture does **not**
establish that it explains the full-model G1 mismatch (whose relative L2 was `0.1 … 0.3`). It does
establish that a dequantized-weight × f32-input kernel is a **different numerical contract** from
upstream's activation-requantizing `vec_dot`, and it gives the per-dtype bound to implement against.

## ISA and portability

`vec_dot_type` is portable; the converter and the dot are not byte-portable.

* **Converter.** The Q8_0/Q8_K conversion is selected and implemented per architecture. The same
  `vec_dot_type` therefore does **not** imply byte-identical `act_q`: Q8_0 NEON uses
  `id = 1/(max/127)`, Broadwell uses `127/max`, and the stored `d` follows each path's rounding.
  At a tie (`x·id = k + 0.5`) the rounded byte can differ by one. Treat `act_q` and
  `expected_dot_deq`/`expected_upstream` as **host-specific witnesses**, not cross-platform goldens.
* **Dot.** `ggml_vec_dot_*` selects NEON/DOTPROD/MATMUL kernels here and AVX2/FMA kernels on the
  x86 host; even with the same `act_q` the last accumulation ulps can differ.
* **Portable inputs.** `weights.bin`, `act.f32le`, the dtype/block geometry and the f64
  `expected_dot_f32_f64` are the portable part of the export (the f64 sum is order-fixed and exact
  for f32 operands). `expected_dot_f32_f32acc` is compiler/ISA-order-dependent.
* **Bounds vs observations.** The table values are observed maxima on this Mac. Do not publish them
  as universal bounds; regenerate on the target or report the observed difference.

### Witness: same vec_dot_type, different converter bytes

The export contains a small `witnesses` array outside the 50 counted vectors. It evaluates the two
Q8_0 scale formulas in f32 for nearby `max` values and finds a tie where they round differently.
Example from this host: `max = 1.00000179f` (`0x3f80000f`), `id_neon = 0x42fdffe3`,
`id_broadwell = 0x42fdffe2`, tie `k=0` → `q_neon = 1`, `q_broadwell = 0`. This is arithmetic
evidence of the converter difference, not an x86 measurement and not a model vector. It is counted
separately (`counts.vectors = 50`, `counts.witnesses = 8`) so the admitted 50-case set is unchanged.

### Q8_K zero scale and `bsums`

`quantize_row_q8_K_ref` zeroes `d` and `qs` for an all-zero block but **does not write `bsums`**.
A zero `bsums` array is only guaranteed when the destination block was explicitly zero-initialized.
The fixture allocates `act_q` zero-filled, so its zero-scale bytes include zero `bsums`; a Rust
consumer must zero-initialize its block (or its `bsums`) to match byte-for-byte. This is also why a
zero-scale test must check the destination initialization, not just the input.

## Build and run

```sh
LLAMA_DIR=<pinned llama.cpp tree> BUILD_DIR=<private build dir> \
  tools/qfn-reference/tests/quant-dot/run.sh
```

or manually:

```sh
cmake -S tools/qfn-reference/tests/quant-dot -B <private-build> \
  -DLLAMA_DIR=<pinned tree> -DCMAKE_BUILD_TYPE=Release
cmake --build <private-build> --target quant-dot -j
<private-build>/quant-dot --out <private-build>/quant-dot-results.json
```

The build adds the pinned tree as a CPU-only subdirectory (Metal/CUDA/Vulkan/BLAS/curl off) and
links only `ggml`. It does not modify the tree. Exit code `0` means the controls passed; `2` means a
control failed; `3` is a setup/quantization failure.

## Recorded artifacts

* Source: `quant_dot.cpp`, `CMakeLists.txt`, `run.sh` (hashes below).
* Result JSON: all per-type/per-case values plus `weight_f32_sha256`, `weight_packed_sha256`,
  `act_sha256`, `act_q_sha256`, `host_os`, `host_caps`, `vec_dot_type`, `from_float`, `vec_dot`.
* Two runs of the same binary produced byte-identical JSON:
  `sha256 9f02683998362dbccb884a3d581aa89987373fd5a7f434db67d17f80a6887bd8` (includes `host_os`).
  The hash is printed by `run.sh`; a re-run on another machine will differ in `host_caps` and in the
  last digits of the accumulation terms. The baseline JSON schema and this hash are unchanged by the
  vector export; the export is a separate directory with its own manifest.
* **Vector export:** `--export DIR --expect-commit <sha>` writes `vectors.bin` + `manifest.json`
  into a directory that must not exist yet (exclusive creation). The format, slicing recipe and
  Rust consumption rules are in [`VECTORS.md`](VECTORS.md). The export contains 50 counted vectors
  (10 types × 5 cases) plus 8 converter witnesses, all finite; the generator refuses to write if any
  value is non-finite, any zero-scale dot is nonzero, or any write fails.
* No result file is committed; the JSON is a private run artifact.

## Caveats

* Synthetic weights, not the model: the comparison excludes weight-quantization error because both
  sides use the same packed bytes. `weight_rel_l2` is reported for information.
* One row per case, no attention/MoE/residual context, one thread.
* The `q8_ties` vector is a tie only for Q8 converters; BF16/F32 represent those values exactly.
* No imatrix is needed for these ten types (`ggml_quantize_requires_imatrix` is checked); a
  deterministic all-ones vector is passed only if a future type requires one.
* The export is synthetic only: no model shard, tokenizer or adapter bytes are included, and the
  weights are generated from the documented splitmix64 seed.
* No model, guest, service, GPU, lease or physical trial is involved. This fixture informs a Rust
  kernel implementation; it does not revise any G1 result.
