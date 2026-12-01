# CPU reference logits for QFN

This page records how the CPU path earns its G1 correctness evidence, and what that evidence does
**not** cover. It is the project-level summary; the executable procedure, build files and tests live
in [`tools/qfn-reference`](../tools/qfn-reference/README.md).

## Why an independent reference

`docs/model-assets.md` states that findings from the custom Basalt pack do not establish bitwise
equivalence with the upstream GGUF. The Basalt container also replaced the PLE table with Q8_0,
while the pinned UD-IQ4_XS shards carry the native IQ4_NL PLE. A parity claim therefore needs logits
from the same four shards, produced by an implementation that is not the CPU path under test.

The reference is the **pinned upstream** implementation of the architecture
(`ggml-org/llama.cpp` @ `918fe468dbaae80bcdaf975c1b368023f2578ead`, `src/models/qwen4exp.cpp`,
sha256 `5f51da12…e6745ab`), built CPU-only with every GPU/BLAS backend disabled. It is not a second
Rust implementation, not a stored golden set, and not a Basalt run.

## Method

1. **Identity.** Record the upstream commit, the pack shard digests, both binaries' sha256, the
   compiler/build flags, the CPU variant line, the thread count and the exact token list.
2. **Load acceptance.** `qfn-logits --load-only` proves the upstream loader accepts the real pack
   before any weight data is read. The pack's first shard is header-only; this is the first
   stop/go check.
3. **Reference capture.** `qfn-logits` evaluates explicit token IDs one at a time (one decode call
   per token, no ubatch churn), with F32 K/V, flash attention disabled, the model restricted to the
   CPU device, and `n_gpu_layers = 0`. It writes every position's full f32 logit row plus the greedy
   ID (lowest ID on ties) and a JSON receipt.
4. **Repeat control.** The same command must produce a byte-identical logits file. If it does not,
   the reference is not usable and no comparison is scored.
5. **Comparison.** `tools/qfn-reference/compare_logits.py` applies predeclared per-position gates
   over the full vocabulary: greedy equality at non-fragile positions (reference top-1 minus top-2
   margin ≥ 0.01), cosine ≥ 0.9999, relative L2 ≤ 1e-3, `|candidate[g_ref] − reference[g_ref]|` ≤
   0.02. It writes a strict-JSON receipt with both artifact digests.

The candidate must supply the same layout (`daflash eval --all-logits`), one row per position.
`daflash eval --logits` writes only the final position and is not comparable position by position.
The protocol fixture has **12** positions; both files must be exactly `12 × 248320 × 4 = 11,919,360`
bytes.

## Build and run

See [`tools/qfn-reference/README.md`](../tools/qfn-reference/README.md) for the full commands. Two
builds matter:

* **Native** on the evidence host, with `GGML_NATIVE` recorded. This is the reference binary.
* **Static x86_64 Linux** via `build-x86-linux.sh` (private Zig toolchain, baseline AVX2/FMA/F16C/
  BMI2 for Broadwell and later) when the evidence host cannot build directly. It was verified
  statically — ELF type/arch, static link, ISA presence, no GPU symbols — but not executed on this
  Mac; run `--selftest` on the evidence host before the reference.

The reference requests mmap and does not explicitly check every weight payload. Actual page residency, I/O volume, peak RAM and the runtime bottleneck depend on the host and selected experts; none are established by this correctness protocol. The DaFlash candidate uses a different loader that copies and verifies all four shards.

## What a pass establishes

For the recorded positions and conditions: the CPU graph, PLE representation, GDN recurrence, QSA
attention path, hyper-connection mixers, MoE routing and vocabulary head agree with upstream's
implementation of the same pack within the published bounds. That is the G1 clause "golden tokens or
logits under published tolerances" for this artifact.

## What it does not establish

* Bitwise equality, or parity for other packs, KV types, thread counts or ISAs.
* The QSA indexer's top-k **selection** branch: up to 2048 cells every complete block fits the
  budget, so the short fixture runs the dense branch. Selection needs a separate ≥ 2049-cell case.
* MTP/speculative decoding, long-context RoPE drift, throughput or capacity.
* GPU behaviour of any kind.

## Status

The static x86 runner passed CPU selftest and loaded the original pack. Its two fresh-process captures were byte-identical. The frozen DaFlash candidate failed the unchanged comparison: **0/12 passing rows**, three non-fragile greedy mismatches. See the [receipts and replay instructions](evidence/g1-20261129/README.md). The later prepared-Q6_K v4 comparison (private development receipt) reused the same reference and thresholds, captured 12 finite rows, and again passed **0/12**. The single authorized v4 start is consumed. Do not recollect either capture. Use retained rows and independent reduced fixtures to localize a reproducible divergence; final logits alone do not identify an operator.

In the reduced Q8_0 head diagnostic (private development receipt), the separate F32 identity-head control passed 12/12, the raw Q8_0 path passed 0/12 (702/768 components outside the reduced bound), and the prepared path passed 12/12. Every stream repeated byte-for-byte. Replacing the upstream head does not observe the input used by the active Q8_0 graph. The same-active-graph follow-up (private development receipt) observed the finished input producer, bound its live bytes to the actual Q8_0 `MUL_MAT`, and verified that observation did not change either engine’s final logits. Actual input passed 12/12 and raw output 0/12. Holding the exact upstream F32 input and 2,176 packed weight bytes fixed, raw replay passed 0/12 (702/768 components outside the bound), while prepared replay passed 12/12. This isolates a reduced Q8_0 arithmetic discrepancy. It does not identify the first divergence in the graph or the cause of the original Q6_K result.

A separate synthetic Q6_K matrix test (private development receipt) fixes one width-2,560 F32 input and four packed ten-block rows. Prepared input improves direct and packed-minus-decoded-twin error for all four outputs against pinned native GGML, and all four prepared outputs meet the declared bound. Maximum direct error fell from 2.52708435 to 1.52587891e-5; both decoded F32 controls and each row’s last-block scale control passed. This test runs outside the model graph and does not explain the original G1 failure or qualify a dispatch change.

The next discriminating boundary is the actual F32 operand consumed by the original `output.weight` multiply after final HC reduction. An input outside tolerance would establish divergence before the head; passing inputs would still require same-word replay with authenticated packed rows, strides and consumer identity to separate binding from arithmetic. The retained original receipts contain logits only, not that operand pair or row binding. Offline original attribution stops at this evidence gap; no further original invocation is authorized.

## G1 protocol v2 (December 1, 2026)

Version 1 above stays the record for the November runs. From December 1, 2026, G1 is scored with
version 2. The change was decided before any v2 result existed.

**Why v1 changed.** Version 1 required raw-logit cosine ≥ 0.9999 and relative L2 ≤ 1e-3 on every
row. Those bounds are tighter than a correct independent implementation of a quantized model can
meet. Operator tests in GGML accept a normalized MSE of 1e-7 per op, which is about 3e-4 relative
L2. Every projection also re-quantizes its activation to Q8_0, so an upstream difference of about
1e-6 flips a few codes and grows to about 2e-3 in one layer. That was measured at
`blk.1.hc_attn_up` with layer 0 matching to 1.5e-6. Over 48 layers, rounding drift alone can exceed
the v1 bounds without any error in a formula. Engines that compare against a reference model use
distribution-level metrics instead: KL divergence and top-1 agreement in llama.cpp `perplexity
--kl-divergence`, or a mean `exp(|Δ logprob|)` ≤ 1.05 in NVIDIA NeMo RL.

Version 2 has two tiers. A candidate passes only if both pass.

1. **Per-layer correctness, teacher-forced.** For each layer, feed it the reference's residual and
   state, then compare the layer's output with the reference. Every layer must land within relative
   L2 ≤ 1e-4. This tier catches wrong formulas, which rounding drift cannot hide.
2. **End-to-end distribution.** Use the 12-position fixture above, plus a 128-token prompt captured
   by the same `qfn-logits` reference once the comparator supports it. Compute KL(reference ‖
   candidate) on full-vocabulary softmax rows. The candidate must meet all of these:
   - mean KL ≤ 1e-3 nats, and no position above 1e-2 nats;
   - greedy agreement at every non-fragile position (reference top-1 margin ≥ 0.1 logit);
   - `|log p_candidate(g_ref) − log p_reference(g_ref)|` ≤ 0.05 at every position.

The mean-KL bound is set below the measured gap between Q8_0 and F16 weights in llama.cpp
(around 1e-3 or more). A pass therefore means the candidate differs from the reference by less than
a quantization step would. Raw-logit cosine, relative L2 and `|Δ logit|` stay in the receipt as
diagnostics, not as gates. A failure is still a failure: these bounds are not relaxed after a
result.

## G1 protocol v3 (December 1, 2026)

Version 2's absolute tier-2 bounds cannot be met by the reference itself. The same pinned llama.cpp
(`918fe468`) built two ways disagrees with itself on the 12-position fixture: AVX2/FMA against
SSE4.2/AVX scores mean KL 0.0696 and max KL 0.246, with greedy 12/12 and 2/12 rows passing v2.
A free-running DaFlash trace shows why. The residual error grows layer by layer from 1.5e-6 after
layer 0 to 2.3e-3 at layer 1, 2.3e-2 at layer 3 and 0.215 at layer 47, while isolated projections
on reference operands match to about 1e-6. This QFN pack amplifies activation re-quantization
differences, so two correct engines diverge. Version 3 scores DaFlash against that measured spread.

Version 3 was fixed before any candidate was scored on the 128-token prompt. That prompt is the
primary test; the 12-position fixture is secondary.

1. **Operator correctness.** Every projection and elementwise operator, given the reference's exact
   operands, must match the reference output within relative L2 ≤ 1e-5. This is the same
   per-operator standard GGML applies, where `test-backend-ops` uses a normalized MSE of 1e-7.
   Per-layer teacher-forced numbers are kept as diagnostics.
2. **Model-level agreement within the reference's own spread.** Two or more control pairs set the
   floor. Each pair is pinned llama.cpp `918fe468` against a different build of itself: the
   SSE4.2/AVX build, plus a third variant: AVX-512 where the host has it, otherwise AVX2 without
   FMA, or a scalar build if runtime allows. Every control and the
   candidate is scored against `rep1` on the 12-position fixture and the 128-token prompt. Let
   `F_mean` and `F_max` be the largest mean KL and max KL over the controls, and `A` the lowest
   greedy agreement rate at non-fragile positions (margin ≥ 0.1). On the 128-token prompt, the
   candidate passes if:
   - mean KL ≤ 1.25 × `F_mean`;
   - max KL ≤ 1.25 × `F_max`;
   - greedy agreement ≥ `A` − 1/128.

   The 12-position fixture is reported with the same three numbers but does not gate on its own.
3. **No regressions.** `cargo test --offline --locked` stays green.

Version 2 remains the record of the first tier-1 and tier-2 runs on December 1, 2026.

## Ownership

`tools/qfn-reference/**` and this page are maintained with `KER-04`/`DEV-02`; the G1 protocol,
thresholds and token fixture are owned by the coordinator that runs the evidence host, and changes
to them are a new protocol version, not an edit after results.
