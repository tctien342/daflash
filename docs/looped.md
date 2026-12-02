# Looped (recurrent-depth) adapters

**PRO-07 · Open.** This page specifies how DaFlash serves a recurrent-depth ("looped") adapter over an unchanged base pack. The first target is `alesha-pro/Looped-Qwen3.8-Flash-Next`, read on 2026-12-02. Its claims below are the publisher's own and have not been reproduced here.

## What the first adapter is

- **A trained overlay, not an inference recipe.** The base Qwen3.8-Flash-Next weights stay frozen and unedited. The adapter adds about 70.2M FP32 parameters in `ckpt_final.safetensors` (268 MB), with its configuration in `ckpt_final.json` (version 3, architecture `qwen4_exp`). It is MIT-licensed; the base model keeps its own licence.
- **Looped core.** Layers `core_start = 16` up to `core_end = 32` (end-exclusive, to be confirmed against the reference) run T passes. With T = 2 the effective depth grows from 48 to 64 layers. The publisher evaluates T = 1, 2 and 3; the configuration declares `num_passes = 4` and `max_passes = 8`.
- **Per-pass pieces.** Pre-folded per-pass LoRA covers the core's GDN and QSA routing and output projections, the MoE router and the shared expert (`lora_rank 16`, `lora_alpha 32`, `router_lora_rank 16`). A gated workspace entry and a cross-pass HC mixer use rank 128, and per-pass conditioning is enabled. A coda LoRA covers the last 8 layers (`coda_lora_rank 16`). There is no halting or early-exit rule: T is fixed per request.
- **Reference implementations.** The Strata engine branch `feat/looped-qwen4exp` and a vLLM 0.34+ plugin (`LoopedQwen4ExpForCausalLM`). llama.cpp does not support it, and no GGUF of the adapter is published.
- **Reported results.** The publisher reports, on 731 paired items with vLLM FP8 on an H200, T = 1 at 84.68% against T = 2 at 85.64% with 34.2% fewer generated tokens. The gain is uneven: LiveCodeBench rises, AIME 2025 and HumanEval+ Direct fall, and each suite is a single run with small n. On one RTX 3090, decode drops from 132.6 tok/s stock to about 91 tok/s looped.

## Model names

A configured adapter registers aliases on its base model ID. No new request field is added.

```
<id>      := <base>[<context-suffix>][:looped[:t<N>]]
examples  := qwen3.8-flash-next:looped
             qwen3.8-flash-next:looped:t3
             qwen3.8-flash-next-256k:looped:t2
```

- `:looped` uses the operator's configured default pass count. The default is 2, the publisher's evaluated setting.
- `:t<N>` selects N passes, with 1 ≤ N ≤ `max_passes`. A value above the operator's qualified maximum is rejected before admission with the binding's error (API-06), not clamped.
- The context suffix keeps its PRO-01 meaning and applies to the base part.
- `/v1/models` lists each `:looped` alias only when its adapter is loaded and the route has passed the qualification below for that N.
- The operator names the adapter in the startup YAML: path, expected digest, base revision and default and maximum passes. The Panel shows it read-only.

## Loading (LOD-02, PRO-02)

- Pin the overlay by SHA-256 and verify it against the declared base revision, architecture, core range, ranks and tensor shapes before publication. A mismatch makes only the `:looped` aliases unavailable; the base model keeps serving (LOD-05).
- Accept the published safetensors overlay directly, or a converted overlay with its own manifest. Never rewrite the base pack. Keep the adapter in FP32 unless a lower precision passes its own gate.
- Each adapter tensor has one owner and an immutable generation. Replacing the file publishes a new generation only after validation.

## Execution (MOD-02, PRO-03)

- The graph runs layers below `core_start` once, the core range T times, then the remaining layers once. In each pass, apply that pass's folded LoRA, conditioning, workspace entry and cross-pass mixer at exactly the points the reference applies them. Additive LoRA follows PRO-03: compute the packed base projection once and add the adapter term.
- The MoE router LoRA changes routing per pass. Routing decisions, top-K and weights are recomputed in every pass and grouped per pass (KER-02).
- With T = 1, check whether the adapter path is bitwise identical to the base path. Record either outcome; do not assume it.

## State, memory and cache

- GDN recurrent state, conv history and QSA K/V for core layers are kept separately per pass, as in the reference. Per-slot state therefore grows by (T − 1) times the core layers' state. Admission, budgets and SCH-03 reservations use the T-specific size.
- Prefix and checkpoint identity (CAC-03) includes the adapter digest, T and mode. A checkpoint from the base model or from another T never matches.
- In the core, decode reads its dense weights T times and touches up to T times as many routed experts per token, because routing differs per pass. Expert residency and the cost model must count those reads. Placement may keep the core's hot experts resident first.

## Drafting (DEC-01, DEC-06)

MTP and suffix drafting stay disabled on `:looped` routes until they are qualified for that N. The base MTP head was trained on stock hidden states, so its acceptance rate must be measured, not assumed. The publisher's DFlash bridges are not part of DaFlash.

## Qualification

1. **Operator level.** On reference operands from the pinned reference, each per-pass LoRA term, the workspace entry, the cross-pass mixer and per-pass routing match within rel-L2 ≤ 1e-5, at one position with nonzero history and for every pass.
2. **Model level.** The G1 v3 method applies for each served N, at least N = 2. The candidate is scored on a held-out prompt against the pinned reference, inside 1.25× the reference's own cross-build or cross-engine spread.
3. **Cost.** Report decode tok/s and committed tok/s for N = 1, 2 and 3 against the base on the same route, plus state bytes per slot and expert bytes per token.

The adapter is advertised only for the N values and routes that passed. Benchmark claims cite DaFlash measurements, never the publisher's.
