# Reduced QFN Q8_0 output-head diagnostic (KER-04 / DEV-02 / MOD-02)

## Protocol (before capture)

**Question:** Do Rust's opt-in prepared-input dots bring full-vocabulary logits closer to the pinned native GGML result than Rust's unconverted-f32-input dots, when all three paths use the very same stored Q8_0 head? This is a local correctness diagnostic, not a performance test, production dispatch decision, or G1 rerun.

- Use only the preserved synthetic `base.gguf` from `/tmp/daflash-qfn-f32-evidence.CPuI8S/` (SHA-256 `bbbca2f60d1e9380e6b586dc6d6a4cc1fd943d3b41286a1cc916188b4fc99c45`). Keep its exact 48-layer trunk (36 GDN, 12 QSA, HC and MoE in each layer, PLE before zero-based layer 1), width 32, vocab 64 and logical context 64. Make one fixture by packing only `output.weight` to Q8_0 (64 rows of one 34-byte block), and an F32 companion with identity rows 0–31 and zero rows 32–63. Apart from head dtype, payload and necessary offset changes, keep the original metadata/descriptors and tensor payloads. Use the pinned GGML scalar Q8_0 **weight** packing rule; only the Rust activation conversion is varied in the A/B.
- Bind both fixtures through the private test to the real `QfnCpu`. Recover 32 f32 activations from the identity graph's logits. On that exact Rust vector, run the original `dot_row` with unconverted f32 and `prepare_projection_input` once followed by its `dot_row` for each of the 64 rows. Both Rust paths slice the same Q8_0 `TensorView`; the native reference opens that same GGUF. Validate the recomposed raw result against ordinary `QfnCpu::step` on the Q8_0 fixture bit-for-bit, at every position and logit. No cloned graph operators, altered production dispatch or extra upstream variants (no upstream F32 or identity captures).
- Use the preserved unpatched executable `/tmp/daflash-oracle-t37g/repo-native-build/qfn-logits`, upstream `918fe468dbaae80bcdaf975c1b368023f2578ead`, SHA-256 `b15ea93ed623dc583d18dfff52926ad9d0b229becc1ce91f1c71aa2ec6069033`. CPU only, one thread, F32 K/V, flash attention off, one sequence, one decode per ID, no implicit BOS. Native graph trunk arithmetic may differ from Rust; this is not a same-activation three-way kernel test. The all-F32 evidence is context only, not subtracted from this comparison.
- Fixed IDs `7,3,11,7,5,19,2,22,7,13,3,5`, zero-based positions 0–11. Includes PLE EOS (5) and text EOS (2), GDN conv history, PLE dilation through the oldest tap at position 9, and QSA pool completions and competition from position 7. Capture every vocab ID 0–63 at each position, in position-major f32le form (768 floats / 3,072 bytes per path). Require finite values, span `max - min > 1e-3` for every full vector and every recovered width-32 activation, and no identical position vectors within each stream. Verify ID/position order and receipt/layout. Run two independent fresh Rust test processes (both candidate paths on the same readout in each) and two independent fresh native processes (Q8_0 fixture only); require byte-for-byte repeatability per path and for the hidden readout.
- **Primary metric and decision:** in f64, relative L2 is `||candidate - reference||2 / ||reference||2`, computed both per position (64 components) and pooled over 768 components. Answer **yes** only if prepared has strictly lower relative L2 at all 12 positions **and** pooled. Otherwise report no consistent improvement, with the direction/count of row changes. Validity failures are inconclusive, not numerical losses. Also report max absolute logit error per row and globally, raw vs. prepared change per row, and failure counts/first violation under the existing qfn-f32 bounds: all components `abs(error) <= 1e-4 + 2e-4 * abs(reference)` and each row relative L2 `<= 5e-4`. These secondary bounds report residual mismatch; they do not decide the A/B. No threshold adjustment, greedy-ID gate, or extra captures to rescue a result.
- Freeze the fixture, packed head, executable, source and protocol digests in `protocol.json` in the attempt directory before any logits. `capture` verifies those digests before launching either engine. Preserve failed captures and reports. This is native Mac arm64, not the x86/Broadwell golden: activation rounding, SIMD reductions and other graph arithmetic may differ. Neither outcome generalizes to other dtypes/operators or the real pack. The original frozen G1 remains **0/12**, untouched.

## Run locally, offline

From the integrated repository root:

```sh
ulimit -c 0
python3 -B tools/qfn-reference/tests/qfn-quant-head/run.py prepare
python3 -B tools/qfn-reference/tests/qfn-quant-head/run.py capture "$attempt"
```

Set `attempt` to the directory printed by `prepare`. If the recorded inputs have moved, supply `prepare --base /path/to/base.gguf --runner /path/to/qfn-logits`; neither override relaxes the pinned SHA-256 check. That step only writes synthetic fixtures, builds the private ignored Rust test with Cargo offline, and freezes the inputs; it does not run the graph or the reference. `capture` writes a fresh `receipt.json`, with exact subprocess commands, artifact digests and full per-position metrics. Existing output files are never replaced. No network, guest, real-pack bytes, or G1 outputs are needed.

## Observed local run

**Yes.** Prepared input reduced relative L2 error against native GGML at **12/12** positions and over all 768 logits (`5.372830902e-3` raw → `1.121482798e-7` prepared). Global max absolute error fell from `4.408061504e-3` to `8.940696716e-8`. Under the unchanged secondary bounds, raw passed **0/12** rows with **702/768** violating components; prepared passed **12/12** with zero violating components. The first raw violation was position 0, token 7, vocab ID 0: reference `-0.09324247390031815`, raw `-0.09408071637153625`, absolute error `8.382424712e-4`, limit `1.186484948e-4`. Prepared had no violation. The raw diagnostic failure and the original frozen real-pack G1 failure (**0/12**) are separate results.

Both Rust processes matched ordinary `QfnCpu::step` bit-for-bit for all 768 recomposed raw logits. Each stream repeated byte-for-byte across two fresh processes, with distinct finite vectors in order and minimum row spans `0.75644556` (raw), `0.75726742` (prepared), `0.75726745` (reference), `1.78299510` (Rust hidden). The real loader verified that both companion fixtures' metadata and every non-head tensor's shape, dtype and payload match the base. Upstream logged 48 layers, 1,223 F32 tensors and one Q8_0 tensor. It reported requested context 64 with effective padded context 256, the same as the earlier F32 fixture. Only the Q8_0 graph was captured upstream here.

| Position | Token | Raw rel L2 | Prepared rel L2 | Raw max abs error | Prepared max abs error | Max abs prepared − raw | Violating components (raw/prepared) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7 | 0.0042358859 | 1.2884645e-7 | 0.0021250248 | 5.9604645e-8 | 0.0021249652 | 57/0 |
| 1 | 3 | 0.0059871810 | 1.2450890e-7 | 0.0030207336 | 8.9406967e-8 | 0.0030207634 | 61/0 |
| 2 | 11 | 0.0058118940 | 1.0070147e-7 | 0.0027564317 | 5.9604645e-8 | 0.0027564317 | 58/0 |
| 3 | 7 | 0.0049516918 | 1.1684293e-7 | 0.0030332208 | 7.4505806e-8 | 0.0030332133 | 59/0 |
| 4 | 5 | 0.0049141574 | 1.1146441e-7 | 0.0018968731 | 5.9604645e-8 | 0.0018969327 | 57/0 |
| 5 | 19 | 0.0038389581 | 1.1397467e-7 | 0.0020427685 | 8.9406967e-8 | 0.0020427741 | 56/0 |
| 6 | 2 | 0.0074352881 | 1.1427564e-7 | 0.0044080615 | 8.9406967e-8 | 0.0044080615 | 61/0 |
| 7 | 22 | 0.0054457669 | 8.1343054e-8 | 0.0033349693 | 5.9604645e-8 | 0.0033349395 | 60/0 |
| 8 | 7 | 0.0052005804 | 1.3298284e-7 | 0.0025441051 | 7.4505806e-8 | 0.0025441349 | 58/0 |
| 9 | 13 | 0.0050615190 | 1.1707137e-7 | 0.0025082529 | 8.9406967e-8 | 0.0025082529 | 61/0 |
| 10 | 3 | 0.0053262647 | 9.6184414e-8 | 0.0029165372 | 5.9604645e-8 | 0.0029165372 | 56/0 |
| 11 | 5 | 0.0060119600 | 8.9545819e-8 | 0.0033166111 | 5.9604645e-8 | 0.0033166111 | 58/0 |

macOS 27.2.1 arm64, Rust 1.96.0, integrated `task/m1-quant-graph` worktree at `6da79e71b097e9140a8d02927f9201d63a00dd5c` plus local sources. Ran the `prepare` and `capture` commands above; also ran `cargo test --offline --locked --lib --target-dir "$attempt/target"` (**110 passed, 3 ignored**), `rustfmt --check --edition 2024 src/cpu/quant_head_diff.rs`, and `python3 -B -m unittest discover -s tools -p 'test_*.py'` (**7 passed**). The attempt is `/local/private-path`. `protocol.json` records frozen sources, fixture/input hashes and the build command; `receipt.json` records both candidates' captures, both reference captures, subprocess arguments and exact full-row metrics.

| Artifact | SHA-256 |
| --- | --- |
| `protocol.json` | `f9d57ff52f7e624ad6064bf8e2cd01ee796f48b7b3eaf3619d1d83d52ded0b85` |
| `receipt.json` | `9b3b6a4520b6a6673c581b1ad5897cad49f23a94e2f6152ba3ee7207ff27e0fc` |
| `q8_head.gguf` | `ae9b39da398b91aa47d9de60be1d0650465c67b6c4456f3b611f2afdc881dc1c` |
| `identity_head.gguf` | `7b93cdfe21cac49dcd3640315847ed9826976a508f87e65ab0d1d684fe84dbe3` |
| `output.weight.q8_0` (2,176 bytes) | `943ce6bd33c40ad2c8146d9723b9a805f9d84fc164d08f741b8ea0bc6920081f` |
| Rust libtest executable | `07a3f8a99d46363c2542af3258f7b39c75c473fc74ba37f12f7cb952e6011326` |
| `candidate.{1,2}/raw.f32le` | `43de510da64d00a2693f65c12b2df5cac5cd6eda19d2711fe57c913924cb7105` |
| `candidate.{1,2}/prepared.f32le` | `2ef6df7f47d3142a0c546eabe79a10eaf3586e93b8c64ee1d30e8c2ee429ca4c` |
| `candidate.{1,2}/hidden.f32le` | `529e9b1cc70326f788ec6e1f21939ccb8fee9abf0e5b5fb0abd09e89ac8817f8` |
| `reference.{1,2}/reference.f32le` | `1109b8d2192d89dc0c6b35baa0fd0a2cc55a2a7e23adf1179be0c8e1995a3ede` |

**Integrated replay.** The main checkout ran the ignored Rust diagnostic on the saved GGUF pair; the raw, prepared and hidden dumps matched the owner captures byte-for-byte. The coordinator independently rescored the stored upstream reference: all 12 rows improved, with 702 raw and zero prepared component violations. Integrated receipt `/tmp/daflash-g1-head-replay-t37g-b1x_i60v/replay.json`, SHA-256 `3aba380d95acf960f9c502c6c828f361d710277cb426adad5711e6dc20599e8b`. No new native reference was needed. The original UD-IQ4_XS `output.weight` is actually Q6_K, shape `[2560, 248320]`, not the single-block Q8_0 head tested here.

The Rust A/B changes only activation conversion, so stored-weight error cannot explain the difference between those two paths. The prepared kernel still accumulates in Rust's scalar row order, not native GGML's integer/SIMD reduction, and the reference runs its own trunk. This result establishes closeness for one Q8_0 block per row in one reduced fixture on arm64; it neither supplies an x86 golden nor explains or clears G1. No real-pack, mixed-dtype, multiblock, throughput or production-dispatch claim follows.
