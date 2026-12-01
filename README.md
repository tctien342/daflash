# DaFlash

DaFlash is a Rust inference engine design for Qwen3.8-Flash-Next GGUF. It aims to maximize **total committed output tokens per second** on the hardware the operator makes available. All slots share one pool. The scheduler accounts for cache residency, transfer paths and device latency. A CPU-only machine must support the full inference path. CUDA is the first GPU backend. Vulkan support rolls out by kernel family and can operate alongside CUDA on a different physical GPU.

**Status (November 29, 2026).** DaFlash has a CPU-only Rust pack inspector. It verifies the four pinned GGUF shards, checks the QFN tensor schema, and decodes a native PLE row. On the original pack, `eval` produced 12 complete finite vocabulary rows, but **none passed the predeclared tolerances** against two byte-identical pinned upstream CPU captures. See the [physical result](docs/evidence/g1-20261129/README.md). The CPU Chat route is for development; it is not qualified for lossless serving. See the [acceptance matrix](docs/acceptance.md) for implementation and qualification, and the [handoff](PROGRESS.md) for work in progress. Simulation figures and historical Basalt-X results are not DaFlash inference measurements.

### Build and inspect

Use Rust 1.96 or later. On a fresh checkout, run `cargo fetch --locked` with network access once, then:

```sh
cargo test --offline --locked
cargo build --release --offline --locked
./target/release/daflash inspect /path/to/UD-IQ4_XS --weight-budget-gib 88
```

To run one target step for numerical comparison, supply the same files and an explicit token ID; no chat template, sampler or token stream is involved. `--logits` creates a new file containing one little-endian f32 for each vocabulary entry at the final position. Use `--all-logits` instead for one such row per consumed ID, concatenated in token order. Only use a dump after a successful exit and matching digest. Compare the complete vector with an independently verified reference before claiming accuracy.

```sh
./target/release/daflash eval /path/to/UD-IQ4_XS --weight-budget-gib 88 --tokens 9707 --logits token-9707.f32le
```

For the initial **loopback-only CPU qualification route**, load the same pack, construct the tokenizer and run the startup graph canary:

```sh
./target/release/daflash serve /path/to/UD-IQ4_XS --weight-budget-gib 88 \\
  --listen 127.0.0.1:8891 --slots 1 --context 1024
# From another terminal, after the listener is ready:
curl -N http://127.0.0.1:8891/v1/chat/completions -H 'Content-Type: application/json' \\
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello?"}],"temperature":0,"max_tokens":1,"stream":true,"stream_options":{"include_usage":true}}'
```

Omit `--slots` for a shared pool of four workers, or set an explicit cap from one to four on this qualification build. The slot cap limits concurrency; it does not qualify the maximum context or reserve memory for every request. `--state-budget-mib` sets one logical CPU sequence-state budget shared by active requests (default 1024 MiB). Each job reserves its next step before running and keeps that reservation until the state is dropped. The cap includes staged recurrent updates, but excludes immutable weights, logits, operator scratch and allocator overhead; it is not an RSS ceiling.

The initial binding accepts a user message and an optional leading system message. The optional DaFlash `context_limit` applies to the rendered prompt plus `max_tokens`. Exceeding either the request or operator limit is a pre-admission error, not silent truncation. It does not expose the extended aliases. Greedy text generation, SSE and nonstreaming use the same target graph, tokenizer and slot channel. The first emitted delta can be reasoning text. See [wire limits](modules/protocols/README.md) and [qualification status](docs/acceptance.md) before using the route.

Supply the **directory containing the four original files** listed in [model assets](docs/model-assets.md), not a repacked Basalt model. This first importer makes read-only anonymous snapshots so concurrent changes to the source cannot affect verified tensor views. It requires **93,672,359,738 bytes for weights alone** (87.24 GiB), plus memory for indexes and process overhead. A machine without that RAM should run the small tests instead. The explicit budget is a ceiling, not a reservation from the OS. Demand-paged file backing remains an open loader milestone. On the shared NVIDIA guest, use the [lease](docs/nvidia.md) and [ledger](docs/benchmark.md) before collecting a receipt.

| Task | Start here |
|---|---|
| Follow a request through the engine, caches and devices | [Offline architecture diagram](docs/architecture.html) |
| Find the owner, inputs, outputs, invariants and acceptance criteria for a behavior | [Module contracts](modules/README.md) |
| Choose the first implementation milestone and check module boundaries | [Architecture and acceptance milestones](docs/design.md) |
| Assign agent work, describe a commit or hand off evidence | [Contributor instructions](AGENTS.md) |
| Work on the shared NVIDIA host | [NVIDIA runbook](docs/nvidia.md) |
| Find and reuse an existing measurement | [Benchmark protocol](docs/benchmark.md) |
| Run fixtures on a Mac | [Simulator](sim/README.md) and [tools](tools/README.md) |
| Find a project skill | [Skill index](.agents/skills/README.md) |

Run these commands from the repository root to inspect the toolchain, test the simulator contracts and see how device contention affects placement.

```sh
python3 tools/doctor.py
cargo test --offline --locked --manifest-path sim/Cargo.toml
cargo run --quiet --offline --locked --manifest-path sim/Cargo.toml -- mixed
```

The initial checkout uses the local Git branch `main` and a project commit hook. The simulator requires a Rust toolchain that supports edition 2024. Operational tools use Python 3.10+ and the standard library on macOS or Linux. The first simulator build creates `sim/target/`. Open the standalone HTML directly in a browser. Historical evidence links resolve when the `../NvidiaLLM` workspace is alongside this checkout.
