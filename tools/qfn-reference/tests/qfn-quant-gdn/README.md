# Reduced QFN Q8_0 GDN output differential (DEV-02 / KER-04)

## Protocol (frozen before capture)

**Question and prediction.** Does prepared activation input make the ordinary Rust
graph closer to native upstream when only the first GDN output projection is
Q8_0? Predict strictly lower relative L2 for prepared at all 12 positions and
pooled, and strictly lower pooled relative L2 of the packed-minus-exact-F32 delta.
This is a diagnostic, not a dispatch or release gate.

- Reuse the exact [qfn-f32 base](../qfn-f32/README.md), but do not run it. Preserve
  its 48 layers (36 GDN/12 QSA), PLE, HC, MoE, width 32 and vocabulary 64. Replace
  only `blk.0.ssm_out.weight`, shape `[64,32]`, with exactly 64 Q8_0 blocks:
  two 32-lane blocks in each of 32 output rows. For zero-based row `r` and
  row-local block `b`, store little-endian FP16 scale
  `(17 + ((13*r + 7*b) % 16)) * 2^-15`. Each byte `v` of
  `SHA256(b"qfn-quant-gdn-v1" + bytes([r,b]))` gives one int8 lane
  `(1 + v%80) * (-1 if v&128 else 1)`. Thus each lane is nonzero and each
  dequantized weight is bounded by 0.078125 in absolute value. The F32 twin
  stores exactly the same dequantized values; FP16 scales and small integer
  products are exactly representable in F32. This is not quantization of the
  old projection. The pinned physical schema also uses Q8_0 for this operator
  but at `[6144,2560]`, not this reduced shape.
- Preserve metadata bytes, descriptor names/order/shapes, unrelated dtypes and
  all 1,223 unrelated tensor payloads. Only this dtype, payload, and necessary
  offsets/alignment change. Verify bytes in the fixture builder and through the
  actual Rust loader; verify the twin with the actual Rust Q8_0 row decoder.
- Run pinned upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with the
  existing CPU-only local `qfn-logits` (exact binary hash pinned in the harness),
  on the new pair only. One thread, F32 K/V, flash attention disabled, requested
  context 64, one sequence and one decode call per ID. No tokenizer or implicit BOS.
- On Rust use the ordinary `QfnCpu::step` and reduced geometry in
  `cpu::f32_diff::reduced_config`. In a private source copy only,
  `cpu::quant_gdn_diff::capture_reduced_qfn_quant_gdn` binds a `VerifiedShard` via
  `QfnCpu::bind` and records full logits from three independent processes:
  packed raw, packed prepared, and F32 twin raw. A `#[cfg(test)]` branch in
  `cpu::packed::Packed::mv_plane` selects only the named Q8_0 tensor in prepared
  mode; it calls the existing `prepare_projection_input` once and reuses the
  result across 32 row dots. Assert exactly one such call per position in that
  arm, none otherwise. No logits recomposition or graph/operator reimplementation.
  No shipped schema, assertions, source, release binary or serving path changes.
- Fixed IDs `7,3,11,7,5,19,2,22,7,13,3,5` at positions 0–11. Includes PLE EOS
  (5), text EOS (2), GDN conv history, PLE's oldest tap (position 9), and QSA
  pool competition from position 7. Do two passes in fixed order: Rust twin,
  packed raw, packed prepared; upstream twin, packed. Each of the five streams
  must have independently fresh graphs, the right position/ID order, exactly
  3,072 bytes of logits (12 × 64 f32le), finite and distinct rows with
  `max - min > 1e-3`, and byte-identical repeats. Stop on the first failed
  capture check, preserve logs and remaining artifacts, and do not retry.
- **Controls:** Rust raw-packed and Rust twin must be bit-identical. The F32
  twin must agree across engines at the inherited qfn-f32 direct bounds:
  per-component error `<= 1e-4 + 2e-4 * abs(ref)` and row relative L2 `<= 5e-4`.
  Require at least one upstream packed-minus-twin component with magnitude
  `> 1e-4` (the inherited absolute floor), otherwise the conversion signal
  is too small for this diagnostic. Failed execution, validity or attribution
  controls are inconclusive, not a numerical win or loss.
- **Decision:** after the controls, measure full-logit relative L2
  `||rust - upstream||2 / ||upstream||2` in f64 per row and pooled over 768
  components. Also compare
  `D_rust = rust_packed - rust_twin` with
  `D_upstream = upstream_packed - upstream_twin` (f64 subtraction of captured
  f32 values). Prepared supports the prediction only if all 12 direct
  relative L2 values and both pooled errors strictly decrease. Otherwise
  report **no consistent improvement**, even if some metrics improve.
  Report max absolute component error, inherited bound violations, and
  max-abs and L2 sensitivity per row for each delta, plus pooled delta
  relative L2. The direct bounds on packed logits and the delta component
  bound are descriptive, not additional acceptance tests. A zero delta norm
  does not yield a per-row relative score. No new gates or fixtures after capture.
- The twin holds stored weights constant. Subtraction isolates the effect of
  switching projection arithmetic **within each engine**: native side includes
  activation conversion and dot/reduction differences against native F32.
  Rust preparation uses Broadwell rounding but scalar row-order f32
  accumulation. The native Mac path has its own SIMD arithmetic and graph
  numerics; this is not a same-activation kernel test. No physical-pack,
  performance, x86/other-ISA, production dispatch, or G1 claim.

## Build and replay offline

From the DaFlash root, with local Cargo dependencies already cached:

```sh
ulimit -c 0
python3 -B tools/qfn-reference/tests/qfn-quant-gdn/run.py prepare
# Set attempt and protocol_sha to the path and SHA-256 printed by prepare.
python3 -B "$attempt/harness/run.py" capture "$attempt" "$protocol_sha"
```

`prepare` only checks the pinned inputs, generates fixtures, snapshots the
source/harness and builds the isolated ignored test (no graph execution).
`--base` and `--runner` may change paths, not pinned digests. The scratch
directory contains the original selected source and the exact patched source,
the dedicated Cargo target, and separate exclusive output directories.
`protocol.json` freezes their identities, the fixture proof, test hook, build
and capture commands. `capture` requires the protocol digest from preparation
and verifies the frozen files before running. Use a new prepared attempt for
deliberate replay; existing capture directories are never reused or overwritten.
The receipt and logs are written even if a control or prediction fails.

## Observed local run

**Supports the predeclared expectation.** Prepared reduced full-logit relative
L2 at all 12 positions. Pooled relative L2 fell from `6.4246873475e-2` to
`6.0231565037e-6`, and pooled packed-minus-twin relative L2 fell from `1.0` to
`9.1619294305e-5`. The exact F32 twin comparison had pooled relative L2
`5.3761739125e-6` and passed the inherited bounds at all 12 positions.
Rust packed raw and Rust F32 twin matched bit-for-bit; their delta is zero.
The upstream packed-minus-twin max absolute change was `7.1236565709e-2`,
above the frozen `1e-4` sensitivity floor. Prepared reproduced that change
with maximum component error `5.2154064178e-6` across the 12 rows.

For the direct comparison, maximum absolute component error was
`7.1235582232e-2` raw and `5.6531280279e-6` prepared. Raw passed 0/12 rows
(745/768 component violations); prepared passed 12/12 (0/768). The reported
descriptive delta bound had 749 raw and zero prepared component violations.
The first raw direct violation was position 0, token 7, vocab ID 0: absolute
error `7.1416329592e-4`, limit `1.0284296796e-4`.

| Pos / ID | Packed rel L2 raw / prepared | Packed max component error raw / prepared | Delta sensitivity upstream / Rust prepared (max abs) | Prepared delta max component error |
| --- | ---: | ---: | ---: | ---: |
| 0 / 7 | 4.678e-3 / 1.424e-6 | 2.131e-3 / 7.385e-7 | 2.130e-3 / 2.131e-3 | 7.004e-7 |
| 1 / 3 | 2.282e-2 / 3.887e-6 | 1.092e-2 / 2.056e-6 | 1.092e-2 / 1.092e-2 | 1.892e-6 |
| 2 / 11 | 2.234e-2 / 3.491e-6 | 1.229e-2 / 1.565e-6 | 1.229e-2 / 1.229e-2 | 1.505e-6 |
| 3 / 7 | 1.799e-2 / 2.756e-6 | 7.040e-3 / 1.207e-6 | 7.039e-3 / 7.039e-3 | 1.557e-6 |
| 4 / 5 | 2.213e-2 / 2.337e-6 | 9.555e-3 / 1.162e-6 | 9.554e-3 / 9.555e-3 | 1.848e-6 |
| 5 / 19 | 2.401e-2 / 5.117e-6 | 1.465e-2 / 2.325e-6 | 1.465e-2 / 1.465e-2 | 1.371e-6 |
| 6 / 2 | 3.384e-2 / 6.000e-6 | 1.671e-2 / 2.727e-6 | 1.671e-2 / 1.671e-2 | 2.086e-6 |
| 7 / 22 | 4.436e-2 / 9.158e-6 | 2.304e-2 / 4.292e-6 | 2.304e-2 / 2.304e-2 | 4.441e-6 |
| 8 / 7 | 7.976e-2 / 8.734e-6 | 4.379e-2 / 5.372e-6 | 4.379e-2 / 4.379e-2 | 3.979e-6 |
| 9 / 13 | 4.126e-2 / 5.389e-6 | 2.138e-2 / 3.129e-6 | 2.138e-2 / 2.138e-2 | 5.215e-6 |
| 10 / 3 | 8.825e-2 / 8.519e-6 | 4.430e-2 / 3.874e-6 | 4.430e-2 / 4.430e-2 | 4.113e-6 |
| 11 / 5 | 1.478e-1 / 7.132e-6 | 7.124e-2 / 5.653e-6 | 7.124e-2 / 7.124e-2 | 3.546e-6 |

Raw delta sensitivity is zero at every row; its per-row delta max error equals
upstream sensitivity. The receipt also records L2 sensitivity, per-row errors,
bound counts and first violations. This is an end-to-end logit effect of changing
one projection's arithmetic, not a measurement of the local activation error
or a demonstration of equal intermediate states.

**Validity.** All ten fresh captures had 12 distinct finite rows by 64 floats
(3,072 bytes each); minimum span across streams was `0.77422279`. All five
streams repeated byte-for-byte. The loader verified 1,223 unchanged payloads,
equal metadata and 2,048 exact dequantized lanes in each Rust process.
Prepared used the hook exactly once per position; the other two Rust arms never
used it. Upstream confirmed 48 layers, 1,223 F32 + 1 Q8_0 tensors on packed,
1,224 F32 tensors on twin, CPU-only, one thread and F32 K/V with flash attention
off. Requested context 64 was padded to 256 upstream, as in the retained F32 run.

**Provenance.** macOS 27.2.1 arm64, Rust 1.96.0; repository revision
`6da79e71b097e9140a8d02927f9201d63a00dd5c` plus the local source copies recorded
in `protocol.json`. The old base was reused only as construction/check input;
old logits and the quant-head result were read as evidence, not used for
scoring. The pinned runner was reused, and the new fixtures, Rust executable,
all ten dumps and their receipts were produced here. No old/base or physical
reference inference ran. The first compile-only scratch preflight stopped on a
serving-dependent model test import (`/local/private-path`);
removing only that test module from the scratch manifest of source modules fixed
it before freeze. Both preflights produced identical fixture hashes; only the
frozen attempt ran inference. No score retries or other fixture variants.

Evidence: `/local/private-path`.
The original selected sources and the exact test-only source modifications are
in `original-source/` and `rust-source/`. `protocol.json` records the binder and
hook, all 1,223 payload hashes, the exact commands/environments and input hashes;
`receipt.json` references that protocol by hash. To verify the original output
without another capture, `cd` into the evidence directory and run
`shasum -a 256 -c SHA256SUMS`. All 129 entries checked. Independent offline
rescoring of the stored files reproduced the verdict and pooled errors.
`rustfmt --check --edition 2024 quant_gdn_diff.rs` and the existing tools and
reference Python unit suites (7 and 15 tests) also passed.

| Artifact | SHA-256 |
| --- | --- |
| `protocol.json` | `e0fa1b9eb6b0398fcae2ee8784da39f713206c789be0195b913ac2ec4b4044b8` |
| `receipt.json` | `fed26f337de6f76ab30dc939e4cd8a9673d7fa9f444d5e2fce3ebd2b4ee98df2` |
| `SHA256SUMS` | `9e2b3bb8692e2e7fb27362cfd92397b8d3fdd70f2985eac2863cf77984b11e66` |
| New `fixtures/packed.gguf` | `8e5eae632e5b3c7a0ad22accce1223113a3b71cc8b12ca4a76ca024e660272e7` |
| New `fixtures/twin.gguf` | `98b8d484f9286f54a566bd69365f5c380c39a992c754b0dfedf08df937a67584` |
| New packed projection bytes (2,176 bytes) | `fa5544f14115f8384cd66fa6785fc1cff4904ea6cae0692d95c315c4f086fdb3` |
| New twin projection bytes (8,192 bytes) | `0114ace357a30e3627e4cdcf69052e8e7fc22bc6e14b4ece7c82e7ce631fcbc8` |
| New Rust test binary | `becbd814db89e5710f268c4379d199d2f51d0bd4e4ea84b1656e9a2bd4648cf4` |
| Reused base GGUF | `bbbca2f60d1e9380e6b586dc6d6a4cc1fd943d3b41286a1cc916188b4fc99c45` |
| Reused native runner | `b15ea93ed623dc583d18dfff52926ad9d0b229becc1ce91f1c71aa2ec6069033` |
| Rust raw and twin `logits.f32le` | `289a0f93f26146ca4b0d4ed73fe6ede6f6fcffab2c9d24d92abba591c56baefe` |
| Rust prepared `logits.f32le` | `6817f6198aa429a69183d5a31fbe448c734d2146b4bac082f4176f0659317596` |
| Upstream packed `logits.f32le` | `6dcb15590032e6144d579dfe8f0745ddf6aa9ce7bbdc7009866d42a26f4fa369` |
| Upstream twin `logits.f32le` | `95f9224f24beba740aa1697a747985b10659caef8b1dce13e93791ccf04d7aa9` |

This result applies only to the frozen synthetic geometry and native arm64
runner. The physical G1 verdict, shipped dtype assertions and production
dispatch remain unchanged.
