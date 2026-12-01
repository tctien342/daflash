# Reduced all-F32 QFN graph differential (DEV-02 / MOD-02)

This is a local diagnostic following the valid failed real-pack G1. It does not qualify G1. It runs the unmodified pinned llama.cpp `qwen4exp` graph and DaFlash `QfnCpu::step` on the **same** synthetic GGUF. Python generates weights and compares bytes; it does not implement any forward operators.

## Protocol (set before comparison)

- Pinned upstream: `918fe468dbaae80bcdaf975c1b368023f2578ead`; use the CPU-only `qfn-logits` executable built from that tree. One thread, F32 K/V, flash attention disabled, one sequence and one decode call per explicit ID. No tokenizer execution, implicit BOS, original pack, MTP, network or guest.
- Keep 48 target layers (36 GDN / 12 QSA, PLE before zero-based layer 1). Reduce embedding to 32, HC to width 32 × 4 and rank 4, QSA to 4 Q heads / 2 KV heads × 16 and 2 indexer heads × 16, GDN to 2 K groups / 4 V heads × 16, MoE to 4 routed experts (choose 2) plus a shared expert, vocabulary and context to 64. Keep four-tap GDN and PLE kernels, PLE dilation 3 and distinct PLE/text EOS IDs. QSA keeps one 4-cell pool plus any incomplete tail; from position 7 it has at least two complete pools and only one fits the budget. These are intended branches, not a claim of execution if upstream stops first.
- IDs `7,3,11,7,5,19,2,22,7,13,3,5`: PLE pad/EOS is 5, tokenizer EOS is 2. This spans GDN conv history, PLE's oldest tap (position 9), and QSA pool creation, reuse, competition and tails. Compare **all 64 vocabulary logits** at each of the 12 zero-based positions, including position 0. Each engine starts fresh in each case and writes a 3,072-byte f32le dump, position-major, vocab-ID order. Each side must repeat byte-for-byte in a second fresh process.
- Start with the nonzero `base` fixture, then sign-flip selected weight tensors in one family at a time without changing graph topology or unrelated bytes. Probes: `gdn` (layer 0 output projection), `qsa` (layer 3 output projection), `hc` (layer 0 attention inject), `routed` and `shared` (respective layer 0 MoE down projection), `ple` (layer 1 dilated conv), `output` (vocabulary projection). Compare full logits of each probe and full per-position **probe-minus-base** vectors. These are graph-output sensitivity probes, not intermediate tensor comparisons or proofs of every internal operation. For each probe and each engine at least one logit must move by more than `1e-3` versus base. All rows must have finite values and `max - min > 1e-3`; position vectors must not all be equal. Greedy match is never an acceptance criterion.
- Direct full-vector gate: every component must satisfy `|cand - ref| <= 1e-4 + 2e-4*|ref|` (f64 comparator) and each row's relative L2 must be `<= 5e-4`. Probe-minus-base uses the same component bound with the reference delta, without relative L2 (some deltas may be exactly zero). The absolute floor allows ordinary F32 accumulation/activation differences near zero; the relative bound scales with signal. Keep and report any failure at these fixed thresholds; a numerical mismatch is not an invalid capture. Record reference/candidate digests separately and report first violating component in position/vocab order. `receipt.json` distinguishes parity, mismatch, invalid capture and upstream stop.

## Run offline

From the DaFlash root, with Cargo's locked dependencies already cached and a local pinned upstream runner:

```sh
python3 -B tools/qfn-reference/tests/qfn-f32/run.py \
  /tmp/daflash-oracle-t37g/repo-native-build/qfn-logits
```

The script prints its new temporary directory. Keep that directory for raw GGUFs, logits, runner receipts, stdout/stderr and commands. It checks the runner's CPU-only selftest and verifies reported arch, context, IDs, positions and layout on completed captures. A reference execution failure stops at the first such case; the candidate dump is retained, but is not an oracle. Never point the harness at any G1 output file. `QfnCpu::bind` is called only inside a private ignored Rust test over `VerifiedShard` mappings. No pinned schema check is relaxed or production graph code replaced. To rerun an individual candidate capture, see the recorded Cargo command and env in the attempt's `receipt.json`.

The runner can be built beforehand from an already-local tree using the [reference build instructions](../../README.md). This harness does not build or patch upstream.

## Observed local run

macOS 27.2.1 arm64, Rust 1.96.0, `task/m1-cpu` worktree at `6da79e71b097e9140a8d02927f9201d63a00dd5c` plus local sources. The native reference binary SHA-256 was `b15ea93ed623dc583d18dfff52926ad9d0b229becc1ce91f1c71aa2ec6069033`. Command: `ulimit -c 0; python3 -B tools/qfn-reference/tests/qfn-f32/run.py /tmp/daflash-oracle-t37g/repo-native-build/qfn-logits`. It returned 0; each engine repeated byte-identically in all eight cases. `cargo test --offline --locked --lib cpu` separately returned 30 passed, one ignored (the external fixture capture).

The reference log confirms `qwen4exp`, 48 layers, and 1,224 F32 tensors. The runner requests `--ctx 64`, matching the training metadata and the Rust logical limit; upstream pads the effective context/cache to 256, including the indexer cache. The 12 actual positions are identical. Reference logs identify F32 main/indexer K cache, F32 main V cache and the enabled fused HC pre/combine/post and top-k mask paths. The indexer uses an F16 visibility mask, not an F16 weight or KV row. At positions 7–11 only one of at least two visible QSA pools fits, so this is not the within-budget degenerate case.

| Case | Direct rows passed | Direct max abs | Direct worst relative L2 | Delta max abs error | Reference / candidate max change from base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 12/12 | `4.98e-6` | `1.13e-5` | — | — |
| GDN | 12/12 | `6.05e-6` | `9.95e-6` | `5.80e-6` | `0.911131 / 0.911131` |
| QSA | 12/12 | `7.66e-6` | `1.36e-5` | `8.69e-6` | `0.850224 / 0.850225` |
| HC | 12/12 | `9.40e-6` | `2.10e-5` | `1.15e-5` | `0.515600 / 0.515603` |
| Routed MoE | 12/12 | `6.82e-6` | `1.27e-5` | `6.81e-6` | `0.467356 / 0.467357` |
| Shared MoE | 12/12 | `5.95e-6` | `1.03e-5` | `6.12e-6` | `0.474392 / 0.474392` |
| PLE | 12/12 | `3.16e-6` | `6.82e-6` | `5.26e-6` | `1.113995 / 1.113997` |
| Output | 12/12 | `4.98e-6` | `1.13e-5` | `9.95e-6` | `1.240461 / 1.240454` |

Delta rows passed 84/84. **First mismatch/blocker: none.** Base GGUF SHA-256 `bbbca2f60d1e9380e6b586dc6d6a4cc1fd943d3b41286a1cc916188b4fc99c45` (4,039,776 bytes). Base reference logits SHA-256 `e67748c33c5c2f4c835379838c517e3f51d0148a79b5b6c9603b84c6cf56232f`; base candidate logits SHA-256 `3b3dfa26ccd9e54e5e4070d69f6a0bc84d32936fc635370881d864af2ebe430c`. Both have minimum row span above `0.75`. The full local artifacts were copied to `/tmp/daflash-qfn-f32-evidence.CPuI8S/`. Its `receipt.json` records all probe digests, per-row metrics, and the exact commands with their original paths (SHA-256 `752eb726d60d0de844ad2655c534619d6f564ea9f345c127162bbcc2dae5f4f0`). If the temporary path expires, the command above regenerates the fixture. As a comparator check, adding `0.01` to candidate base position 2, vocab ID 9 in memory (no artifact change) reported that exact first mismatch.

**Integrated checkout replay.** The coordinator ran the explicitly ignored Rust capture once for each of the eight retained synthetic GGUFs and compared all 3,072 bytes per output with the corresponding preserved candidate capture. All eight matched; the reference was reused, not rerun. Private replay receipt `/tmp/daflash-qfn-f32-integrated.QMJUF5/replay.json`, SHA-256 `10f61bc944a99a6d8568c203c1d50df49504da7f8137ff0a7552af61f1f97c8b`.

The tested outputs agree within the declared tolerances on this reduced synthetic geometry. It does **not** identify the pack failure or clear pinned/native dimensions, quantized projections or PLE gathers, upstream merged weight layouts, long-context behavior, MTP, or a different ISA. The probes are evidence of end-to-end sensitivity, not equivalence of intermediate activations or state. Preserve the failed G1 artifacts and verdict.
