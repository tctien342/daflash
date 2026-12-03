# DaFlash modules

These directories define the logical boundaries of the Rust engine. Each README specifies the contract for implementing and reviewing changes. Names such as `SlotLease` describe the data that crosses a boundary. Multiple modules can share a crate. Split a crate when a build dependency, ABI, or fault-isolation requirement calls for it.

| Layer | Module and contract | State owned or output produced |
| --- | --- | --- |
| L0 · Protocols | [protocols](protocols/README.md) · API | Normalized requests, logical history, provider-specific SSE |
| L0 · Tools and media | [tools-media](tools-media/README.md) · AUX | Tool execution journal, image embeddings, transcripts |
| L1 · Models | [models](models/README.md) · MOD | Tokenizer, template, graph and state manifest |
| L1 · Numerical contract | [profiles](profiles/README.md) · PRO | Resolved aliases, LoRA, RoPE, phase-specific K and quality |
| L1 · Startup | [loader](loader/README.md) · LOD | Mappings, immutable generations, per-route readiness |
| L2 · Scheduling | [scheduler](scheduler/README.md) · SCH | Admission and reservations for devices, links and NUMA resources |
| L3 · Active sessions | [slots](slots/README.md) · SLT | Commit frontier, RNG, credit, phase, grammar and generation |
| L3 · Token execution | [decode](decode/README.md) · DEC | Drafting, verification, grammar and per-slot commit proposals |
| L4 · Data | [cache](cache/README.md) · CAC | Residency index, branches, checkpoints and leases |
| L4 · Transfers | [transport](transport/README.md) · XFR | Single-flight DMA, staging and dependency events |
| L5 · Compute | [kernels](kernels/README.md) · KER | Kernel registry and eligibility for fusion and batching |
| L5 · Devices | [backends](backends/README.md) · DEV | CPU, CUDA and Vulkan allocations and submissions |
| L6 · Operations | [recovery-telemetry](recovery-telemetry/README.md) · OPS | Worker generations, recovery, traces and replay |

## Contracts and code

`modules/` holds the **specification**: what each module must do, its contract IDs and its acceptance criteria. Source directories hold the **implementation**: entry points, types, current limits and how to test them. Contract text lives only here. A source README links to the contracts it implements and describes the code; it never restates a contract. When behaviour changes, update the contract here first, then the code and its README, then the [acceptance matrix](../docs/acceptance.md).

| Module (contract IDs) | Implemented in | State |
| --- | --- | --- |
| [protocols](protocols/README.md) (API) | `src/wire`, `src/request.rs`, `src/config`, `web/panel` | Chat, Messages and Responses served; [served wire matrix](protocols/api-matrix.md) |
| [tools-media](tools-media/README.md) (AUX) | `src/tools_media`, `src/vision` | Tool core on fixtures, client tool calls on Chat, CPU image encoder |
| [models](models/README.md) (MOD) | `src/model`, `src/manifest.rs`, `src/assets.rs` | QFN schema, tokenizer, renderer |
| [profiles](profiles/README.md) (PRO) | `src/profiles` | Lossless policy, context aliases, `:looped` selectors without execution |
| [loader](loader/README.md) (LOD) | `src/loader`, `src/pack.rs`, `src/pack` | Verified shards, mmap and trusted mapping, disk PLE |
| [scheduler](scheduler/README.md) (SCH) | `src/scheduler`, `src/serving` (step loop, startup queue) | Byte admission, stall-free CPU steps |
| [slots](slots/README.md) (SLT) | `src/slots` | Shared pool, nonblocking claim and grant |
| [decode](decode/README.md) (DEC) | `src/decode` | Verifier fixtures only; MTP and drafting open |
| [cache](cache/README.md) (CAC) | `src/cpu` (checkpoint and owned-state transfer), `src/serving/session.rs` | No dedicated directory yet; mostly specification |
| [transport](transport/README.md) (XFR) | `src/transport` (test-only), staging in `src/backends/cuda` | Mostly specification |
| [kernels](kernels/README.md) (KER) | `src/kernels`, `src/kernels.rs`, `src/kernels/simd`, CUDA sources in `src/backends/cuda` | Scalar oracle, AVX2 for all prepared dtypes, SM120 entries |
| [backends](backends/README.md) (DEV) | `src/backends` (inventory, CUDA), `src/cpu` (CPU backend), `src/cpu/numa` | CPU pools by default; CUDA opt-in in eval |
| [recovery-telemetry](recovery-telemetry/README.md) (OPS) | `src/telemetry` | Live statistics snapshot |

Directories that compose several modules rather than own one: `src/cpu` (the CPU graph executor, backend for DEV-02 and the model graph of MOD-02), `src/serving` (routes that join protocols, scheduler, slots and the executor) and `src/config` (the startup YAML shared by protocols and the Panel). Contract identifiers are permanent; directory names may differ from module names (`models` is `src/model`, `protocols` is `src/wire`, `recovery-telemetry` is `src/telemetry`).

## Request lifecycle

1. The API authenticates the request and prepares the model input. The loader returns a lease on a revision with the required capabilities. The profile resolver fixes the numerical contract before state lookup.
2. The scheduler obtains a slot and a budget for the next step. The cache returns the frontier restored from the prefix. The slot creates a writable tail, and the scheduler batches the remaining suffix.
3. Transport and kernels receive views and dependency events. The backend tags each completion with its owner and generation. The registry, supervisor and scheduler exchange events or immutable snapshots.
4. Decode returns a verification decision. The slot checks the generation and commits atomically. The API renders SSE from the commit log. On credit exhaustion, EOS, cancellation or failure, the slot drains submitted work. Shared pages remain live while leased.
5. The supervisor handles failures at their affected scope. Telemetry records outcomes, including cancellations. Routes may change only at boundaries where state ownership is known.

## Shared conventions

- Every model, repack, backend, adapter and checkpoint descriptor has a version or digest. Device resources carry a device ID and worker generation. Stale handles cannot access new allocations.
- Each piece of state has one writer. Borrowers hold leases through the final consumer event. Public output comes only from committed tokens and tool results. Queues, retries, I/O and memory all have budgets.
- Map every behavior change to a contract ID such as `SLT-02`, a test and its evidence. Add a contract before or alongside any new behavior that lacks an ID. IDs survive changes to symbol names and line numbers. Each module's README is its entry point.
- Each module defines acceptance criteria for the planned engine. Mocks and the simulator can verify ownership and policy choices. Verify numerical parity, driver behavior, bandwidth and throughput gains on the corresponding hardware backend.
