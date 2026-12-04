# DaFlash documentation

- [Automatic FlashAttention dispatch](flash-attention.md) defines QFN integration, RTX 5060 Ti qualification and the subsequent CUDA and Vulkan rollout.
- [Loop guard](loop-guard.md) detects repetition loops in generated output and escalates from a sampler nudge to steering text (visible in thinking, private in answers) and a clean stop (DEC-07).
- [Adding a model family](model-families.md) covers MoE routing, optional capabilities, shared runtime boundaries and qualification.
- [Qwen4 support](qwen4.md) specifies Qwen4 as `qwen4exp` variants: geometry, dense FFN, tokenizer, template, assets and qualification.

Follow a request through the [interactive architecture diagram](architecture.html) to explore topologies with zero to four GPUs, data paths, wire protocols and examples. The [design and integration milestones](design.md) define cross-module responsibilities, implementation order and the evidence required to enable each capability. Use the [module contracts](../modules/README.md) to implement and test behavior.

- [Web Panel configuration](panel-config.md) defines YAML persistence, per-setting hot apply and live LoRA registration.
- [Release acceptance matrix](acceptance.md) tracks evidence and open contract gates.
- [Bounded CPU Chat admission plan](plans/2026-11-29-bounded-chat-admission.md) is a proposal, not enabled. Validated-ready FIFO, slot-only waiting versus waiting for CPU bytes, and pre-200 error responses (including `429` for queue saturation and `504` versus `429` for expiry) are pending approval. The current route still refuses immediately; no positive queue limits or defaults are approved.
- [CPU partial prefill implementation plan](plans/2026-11-29-partial-prefill.md) records the integrated same-request continuation, its tests and limits.
- [Reduced CPU-to-HTTP receipt](evidence/reduced-cpu-wire/README.md) follows two committed CPU tokens through streaming and buffered Chat, checks publication on quota denial, and records FIN/drain/reuse with one slot and with three other active requests.
- [Physical G1 result](evidence/g1-20261129/README.md) records the authenticated pack, reproducible captures and failed parity gate.
- [Prepared CPU candidate](evidence/g1-prepared-candidate/README.md) records the isolated cross-build and why the guest preflight stopped before evaluating the original pack.
- [Single GDN projection differential](../tools/qfn-reference/tests/qfn-quant-gdn/README.md) follows input conversion through a reduced mixed-trunk graph using an exactly dequantized twin.
- [Local activation-conversion differential](evidence/quant-dot-arm64/README.md) separates a synthetic single-matvec result from the physical G1 failure.
- [Synthetic QFN output-head comparison](../tools/qfn-reference/tests/qfn-quant-head/README.md) tests one Q8_0 projection on a reduced F32 graph.
- [CPU reference protocol](cpu-reference.md) describes the independent 12-position logits comparison and its limits.
- [QFN assets and evidence](model-assets.md) identifies the upstream GGUF and the accepted Basalt results.
- The [NVIDIA runbook](nvidia.md) covers ownership, preflight checks, leases and handoff.
- The [benchmark protocol](benchmark.md) defines manifests, evidence reuse, retries, and how to establish correctness and performance.
- The [simulator guide](../sim/README.md) describes fixtures that run on a Mac.
- The [tools reference](../tools/README.md) lists entry points and side effects.

The HTML links to public sources and historical reports in the adjacent NvidiaLLM workspace. Update the owning module's README when a contract changes, then update the diagram if the data path or policy changes.
