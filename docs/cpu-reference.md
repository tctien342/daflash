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

The static x86 runner passed CPU selftest and loaded the original pack. Its two fresh-process captures were byte-identical. The frozen DaFlash candidate failed the unchanged comparison: **0/12 passing rows**, three non-fragile greedy mismatches. See the [receipts and replay instructions](evidence/g1-20261129/README.md). The capture protocol is complete for this identity; do not recollect the same rows to investigate a failed comparison.

## Ownership

`tools/qfn-reference/**` and this page are maintained with `KER-04`/`DEV-02`; the G1 protocol,
thresholds and token fixture are owned by the coordinator that runs the evidence host, and changes
to them are a new protocol version, not an edit after results.
