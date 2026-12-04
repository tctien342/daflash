# Adding a model family

**MOD-04 · Open.** DaFlash starts with Qwen3.8-Flash-Next (QFN). The extension target is a second GGUF model family, including MoE models with different routing or state layouts. Qwen4 shares QFN's `qwen4exp` GGUF architecture and is specified as a variant of that family in [Qwen4 support](qwen4.md) (MOD-05). A development fixture establishes the extension boundary; a named model needs its own qualification before the API advertises it.

## Family selection and ownership

The loader authenticates a revision and provides checked metadata and tensor ranges. The models module selects a family from declared architecture metadata and validates that family's supported schema and variant. Aliases and filenames are display identifiers. An unknown architecture, ambiguous variant or unsupported layout fails before model publication, with the revision and offending metadata, tensor or operation in the diagnostic. A new revision or quant of an existing family can reuse its implementation when validation succeeds. Preserve the current QFN validator and its pinned checks as the first family implementation.

| Owner | Contract when adding a family |
|---|---|
| Models | Declare tensor names, shapes, quant layouts, tokenizer, template, special tokens, layer graph, positions and RoPE, state layout and capabilities. Keep family-specific constants inside this boundary. A small Rust dispatch on architecture is sufficient for the first two families. |
| MoE graph | Specify the actual router scoring, grouping, top-K selection, normalization, scaling, expert activation/projections, shared-expert contribution and combine order. Provide the selected expert IDs and coefficients for each row. Grouped execution and fused kernels must preserve that family's numerical semantics. |
| Scheduler, cache and transport | Reuse the slot pool, batching, device placement, expert residency, single-flight transfers and memory budgets. Placement follows graph dependencies. Include model/revision and tensor identity in expert keys, and model plan, tokenizer/template, numerical profile and state layout in prefix/checkpoint compatibility. A checkpoint from another family must miss or be explicitly rejected. |
| Kernels and backends | Resolve every required operation against its dtype, layout, shape and numerical profile. A supported CPU implementation is a valid fallback when placement and state transfer are feasible. Withhold a route if any mandatory operation is missing; other qualified routes remain available. |

Each family declares PLE, recurrent state, shared experts, MTP, vision, LoRA target projections and phase-specific K overrides independently. A family without PLE allocates no PLE backing or cache. A family without MTP can serve target-only. Explicit requests for unavailable capabilities receive a specific error before admission. Context aliases and scaling use the family's validated position limits. Tail skip and drafter residency bias require family-specific eligibility and quality evidence before use.

## Procedure and acceptance

1. Identify the upstream architecture, immutable pack revision, shard digests, tokenizer/template, tensor inventory and an independent reference for the new family. Record required versus optional operations. Use existing evidence where its inputs and scope match.
2. Add the smallest second-family fixture that differs materially from QFN: for example, attention plus routed experts with no PLE, recurrent state or MTP. Run it through the normal loader, plan resolver, CPU executor, slot admission and text API. Verify it starts without allocating absent components.
3. Against an independent golden, check rendered token IDs, router IDs and weights, expert combination, logits and greedy tokens. Exercise prefill, decode and checkpoint restore at a chunk boundary. Use declared tolerances and handling of top-K ties. Include wrong-shape tensors, unsupported ops/quants and incompatible adapter and checkpoint cases.
4. Run the existing QFN regression fixtures through the same entry points. Exercise two revisions or families in sequence, including a colliding logical expert ID and identical prompt text. Verify there is no stale expert, prefix, checkpoint or adapter reuse. Simultaneous multi-model serving is a separate capability.
5. Record fixture results separately from real-model and backend receipts in the [acceptance matrix](acceptance.md). Qualify and expose only the specific model revision, feature set and backend route that passed. The family extension gate remains open until the second-family fixture passes; passing it alone cannot qualify a production model.

The [model contract](../modules/models/README.md) owns MOD-04. Use the [benchmark protocol](benchmark.md) for additional measurements attributable to a new implementation.

**Adapters over a family.** A recurrent-depth adapter such as [Looped-Qwen3.8-Flash-Next](looped.md) is not a new family: it reuses the base family's schema and adds a validated overlay, extra passes over a layer range and its own aliases (PRO-07).
