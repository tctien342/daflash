# Architecture and acceptance milestones

The November 29, 2026 specification targets Qwen3.8-Flash-Next GGUF. Unsloth documents a native context of 256K. Before advertising either extended alias on a machine, test it with a long-context fixture and verify that the configuration has enough memory. A future Qwen 4 model must pass the model contract and tensor/graph checks before DaFlash advertises support. [Model guide](https://unsloth.ai/docs/models/qwen3.8-next)

## Ownership at module boundaries

| Boundary | Data passed across | When the result takes effect |
|---|---|---|
| Wire → model/profile → pool | Normalized request, exact tokens and media, model/LoRA/RoPE fingerprint, quality, deadline, cancellation and output limit | The pool checks slot and byte capacity. The alias sets the context ceiling and position configuration. |
| Cache → slot | Prefix/image handles, tokens actually restored, materialized recurrent/KV boundary | Acquire the lease before attaching pages. An edited branch starts at the nearest valid checkpoint. |
| Scheduler → backend | Batch with valid shapes and dtypes, row-to-slot/epoch map, dependency fence, route and byte budget | The backend confirms the capability and holds buffers through completion. Each physical card has one budget. |
| Drafter → verifier → slot | Proposed tokens, distributions needed for sampling, position and per-row speculative state | The target verifies each request. Only committed tokens can enter the stream, throughput count or shared prefix. |
| Loader/transport → cache | Model revision, tensor range, representation version, destination device and one producer per load | Publish READY after the fence signals. Canceling one waiter preserves work needed by others. |
| Tool/vision → continuation | Call ID, validated arguments, versioned result and scratch ownership | Resume the correct session and phase. A retry reuses the receipt of a completed tool call. |
| Telemetry → scheduler/recovery | Queues, jitter, bandwidth under load, hits/misses, transfer bytes, thermal and memory pressure, scoped errors | Replan at a safe boundary. Resume from the last published output or return an explicit error to the slot. |

Allocate pages, blocks and operations as needed. Four slots share the pool without reserving four maximum-size contexts. Each request has its own ceiling and shares immutable pages by handle. Measure PCIe P2P per card pair in each direction. Probe ReBAR mapping support and measure its cost. The scheduler may leave a device idle if using it would delay the batch join.

## Implementation order

| Milestone | Smallest working slice | Acceptance criteria |
|---|---|---|
| 0 · Contracts | Specification IDs, lease and evidence ownership, simulation and logic replay | The [Mac simulator](../sim/README.md) passes cancellation/reuse, shared DMA, queue jitter and zero-CUDA cases. Two processes cannot own the same trial. |
| 1 · CPU inference | Read GGUF shards and metadata, validate tensors and tokenizer, and serve one lossless slot from HTTP to token on a complete CPU backend | Exercise tokenizer output, numerical operators and sampling using focused Rust fixtures. Reuse the [existing Basalt evidence](model-assets.md) for the original engine. Check SSE, cancellation and usage. Start on a machine without GPU drivers. |
| 2 · Pool and cache | Four slots, copy-on-write prefixes and checkpoints, admission, tool resumption and recovery | Exercise mixed prefill/decode, fork/edit, exhausted budgets, cancellation and slot reuse, and corrupt checksums. Check bytes and outputs per row. |
| 3 · CUDA | Kernels for the actual quantized operators, transport and asynchronous model loading | Test one GPU, then two in an exclusive window. Compare correctness on the same GGUF. Measure cold start, TTFT, aggregate committed tok/s, p95/p99, bytes per link and RSS on matched workloads. |
| 4 · Basalt-X features | CPU/GPU MTP, batched verification, vision, mini-tools, LoRA, thinking profiles, APIs and quality profiles | Replay each module's fixtures, including interleaved profiles/adapters. Run long comparisons for lossy policies and exact speculative sampling before enabling them by default. |
| 5 · Mixed backends | Qualify Vulkan operators individually. Place unsupported operations on CPU. | Cover Vulkan-only, CUDA plus Vulkan and asymmetric three- and four-GPU topologies. Check fallback, failover, physical-card deduplication, numerical agreement and transfer costs at realistic sizes. |

Each milestone needs a receipt identifying the model revision, quantization and capabilities exercised. Driver detection, a successful mmap or build, or an HTTP 200 response alone cannot qualify a backend or context alias.

## Decisions that depend on measurements

| Question | Deciding experiment | Default pending evidence |
|---|---|---|
| Does CPU Q2_0 drafting help this machine? | Fix target, sampling and input. Compare CPU draft, GPU draft and MTP off on committed tok/s, acceptance by position, DRAM/NUMA traffic and verifier batch occupancy. | Select only kernels that match the probed ISA and actual layout. Keep portable CPU and target-only paths. |
| Should an expert's resident RAM copy be released after it reaches VRAM? | Under the same budget, compare RSS/PSS, major faults, reloads, p95 inter-token gaps and NVMe/PCIe bytes. | Use GGUF as backing, unpin after the fence and bound staging. Keep frequently used experts in host memory when refaults are expensive. |
| Can CPU verification or a peer GPU finish a batch earlier? | Compare queue, transfer and compute time through the join at identical batch sizes, including the shared PCIe root and DRAM. | Split work at boundaries with valid state. Keep the reference path until a benefit is established. |
| Where should a prefill chunk run when most of its experts are not in VRAM? | For chunk lengths from 64 to 8192 tokens, compare three options: compute on CPU with the NUMA placement, upload each touched expert once and compute the chunk on GPU, or split by expert residency. Include PCIe bytes, eviction of hot decode experts and the decoding slots' p95 token gap. | Short chunks: resident experts on GPU and the rest on CPU. Long chunks: upload-once on GPU when measured cheaper, without evicting experts that active decode slots hit. |
| Which expert residency policy gives the highest hit rate at the real per-card budgets (CAC-08)? | Replayed llama.cpp prefill routes for docs, code and agentic text (2026-12-02): LRU is within 0.5–2.5 points of Belady with both cards; frequency pinning loses at every budget. | **Decided:** LRU per device, recency-ordered warm start, capacity across both cards; revisit only with lookahead prefetch evidence. |
| When should QSA K/V leave VRAM (CAC-07, future)? | At contexts of 32K, 128K and 256K, compare full K/V in VRAM, host-pinned full history with the indexer-selected working set on device, and NVMe-backed history. Measure VRAM per slot, PCIe bytes per token, staging overlap with the GDN layers, and decode p50/p95. | Deferred. Keep K/V in VRAM while it fits; above that, prefer host tiering to admitting fewer slots or shorter contexts once measured. |
| Can NVMe replace the RAM tier for prefix and session state (CAC-06, future)? | On agentic traces, compare RAM-tier and NVMe-primary pools of the same capacity: committed tok/s, TTFT under light and heavy load, restored-token share, bytes written per hour against the drive's endurance, and the direct-I/O throughput the actual filesystem allows. | Deferred. Keep RAM plus NVMe checkpoints (CAC-04/05). |
| When does model-free suffix drafting pay off? | On CPU-only, hybrid and GPU routes, compare suffix drafting, MTP and target-only on agentic, tool/JSON and open-chat traces. Measure committed tok/s, accepted depth, extra expert bytes and recurrent-state checkpoint cost. | Off until measured. Then enable per route and workload class with adaptive k, and fall back when acceptance drops. |
| What quality do tail skip, a drafter residency preference or narrower precision achieve? | Isolate each policy. Compare logits and acceptance against the reference and run a long harness with agent and tool fixtures. | Default to lossless. Each profile enables its specified policies under the constraints in its README. |
| When can DaFlash advertise an extended context or a new device pair? | Test the 256K/512K/1M boundaries, long-range retrieval and peak memory. Measure peer links in both directions under contention. | Publish capabilities for the model, kernel version, driver and configuration that passed. |

## Wire versions and references

The initial wire target covers OpenAI Responses and Chat Completions, plus Anthropic Messages version 2026-10-21 and its 2023-06-01 compatibility path. The [protocol contract](../modules/protocols/README.md) defines endpoint, field and event coverage. When upstream changes, record the date/version and a fixture of actual events. Test streaming, terminal errors and cancellation before updating the advertised capability. [OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) · [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create) · [Anthropic migration](https://platform.claude.com/docs/en/api/migration-2026-10-21)

Historical sources for ported features, quality and topology appear alongside the corresponding decisions in the [architecture diagram](architecture.html). The contract ID in the module README governs implementation and testing. Propose a specification change if two documents prescribe different behavior for the same input.
