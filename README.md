<div align="center">

# ⚡ DaFlash

**An adaptive Rust inference engine for Qwen3.8-Flash-Next GGUF**
**that turns whatever hardware you have into committed tokens per second.**

`CPU-only laptop` → `one GPU` → `many GPUs` → `CUDA + Vulkan mixed`: same binary, same model files, no hand tuning.

<br/>

<img src="docs/assets/daflash-architecture.svg" alt="DaFlash architecture: protocols feed an adaptive scheduler that prices every step against live device costs, a kernel registry picks the fastest qualified kernel, and work lands on CPU, CUDA and Vulkan devices while discovery and telemetry feed measured costs back." width="100%"/>

</div>

## Why DaFlash

Most engines ask you to pick a backend, a layer split and a context size before they start. DaFlash finds out what the machine can do and then uses all of it.

- **🧭 Discovers the machine.** At startup and after any device change it probes CPU ISA (AVX2, AVX-512, NEON), NUMA nodes and every GPU. Cards seen through both CUDA and Vulkan are deduplicated by UUID and PCI address, and a missing driver only disables that route.
- **📏 Measures, never assumes.** PCIe and P2P bandwidth is measured per card pair in each direction, ReBAR support and its cost are probed, and queue depth, jitter, heat and memory pressure are watched live.
- **🧮 Spends every byte.** Host RAM, each card's VRAM, every copy engine, PCIe link and NUMA node is a budget in one shared pool. Hot experts stay resident on the GPU, cold ones stream from host memory, and nothing reserves four maximum-size contexts it will never use.
- **🎯 Places each step by cost.** The scheduler prices queue, transfer and compute time for every candidate device. It leaves a GPU idle if joining would only delay the batch.
- **🛟 Degrades without failing.** If an operator has no qualified kernel on a device, it runs on CPU instead. If a device is lost, its work is replanned at a safe boundary.
- **✅ Lossless by default.** Output only streams from committed tokens. Lower-precision or speculative policies must earn their place against reference logits.

### One engine, every configuration

| Your machine | What DaFlash does with it |
|---|---|
| 🖥️ **CPU only**, no GPU drivers | Runs the full model path on CPU with ISA-matched kernels and NUMA-aware memory. The binary starts without CUDA, cuBLAS or a Vulkan loader installed. |
| 🎮 **One GPU** | Moves the hottest experts and attention onto the card within its VRAM budget, streams the rest from host RAM, and keeps the CPU computing alongside. |
| 🎮🎮 **Two or more GPUs** | Gives each card its own budget and generation, places experts across cards and prices P2P against host staging per direction. Ignores a card when using it would not pay off. |
| 🧩 **CUDA + Vulkan mixed** | Runs Vulkan on non-NVIDIA cards one operator family at a time beside CUDA, with the CPU covering any gaps. |

> These are the engine's design targets. The table below shows which ones are already qualified.

## Progress

*Updated December 3, 2026.*

| Milestone | Status | Where it stands |
|---|:---:|---|
| **0 · Contracts and simulator** | ✅ Done | 13 modules and 72 contracts are specified. The simulator, 173 tool tests and more than 750 engine tests pass. |
| **1 · CPU inference** | ✅ Correct · 🔄 Fast | **G1 parity is closed:** on a held-out 128-token prompt DaFlash matches pinned llama.cpp more closely than llama.cpp matches itself across builds (mean KL 0.0128, greedy 114/117), and every operator family passes within 7.7e-7. CPU decode is about **20x faster than the first serial engine** with identical logits: per-node worker pools, AVX2 kernels for all ten quantized dtypes (2.34x) and parallel GDN (another 1.6x). Chat, Messages and Responses answer real requests, and pools are on by default in `serve`. |
| **2 · Pool and cache** | 🟡 Partial | Weights map straight from the shards (0.27 GiB anonymous memory instead of 87.5 GiB). The listener opens in milliseconds, and text is ready about 2 s after start with a warm page cache. Up to four requests share the CPU pool (0.44 tok/s for one request, 0.98 tok/s aggregate for four). A stall-free step scheduler is written and under review; batched multi-row execution is in progress. |
| **3 · CUDA** | 🔄 Active | The hybrid route serves real requests on two RTX 5060 Ti cards and passes the G1 gate with logits bitwise identical to the CPU-expert path. Mixers (GDN, QSA, HC), router, output head and routed experts run on the GPUs with one shared CUDA context per card, batched expert waves, parallel two-card uploads and a per-card LRU cache. `serve` decodes about **10 tok/s** for one request (up from 0.93 tok/s CPU-only); time to first token is 11 s for a 133-token prompt and about 49 s for 1,035 tokens using chunked and layer-major prompt prefill. Next: a device-driven step that removes per-layer host round trips, shared with the MTP verifier. |
| **4 · Basalt-X features** | 🟡 Partial | Client tool calling and engine-run mini-tools during thinking work on Chat Completions with the real model; PNG image input reaches the text graph on the CPU route. The CPU image encoder for the official projector beats llama.cpp at equal thread counts. **MTP:** the official draft head loads and accepts on average 2.1 (code) to 2.5 (agentic) tokens per step at depth 3; the multi-row verifier is being built. Looped recurrent-depth adapters (`<model>:looped`) and tiered QSA K/V are specified. LoRA is open. |
| **5 · Mixed backends** | 🟡 Early | Device discovery and deduplication pass on mocks. A NUMA bandwidth probe, per-node pools and node-bound arenas run on the reference host. Vulkan is planned. |

**Operator surface.** `GET /healthz`, live statistics at `GET /v1/engine/stats`, and an opt-in loopback Panel that shows them and applies the default `max_tokens` atomically. The [served wire matrix](modules/protocols/api-matrix.md) lists exactly which fields each endpoint and provider version accepts.

<details>
<summary><b>Contract coverage by layer</b>: 44 of 72 contracts have fixture or reduced evidence, 0 are release-qualified</summary>

<br/>

`▰` reduced, fixture or partial evidence · `▣` simulation only · `▱` open · `◇` future. No contract is closed until it passes on the real model and hardware; see the [acceptance matrix](docs/acceptance.md).

| Layer | Module | Coverage | |
|---|---|---|---:|
| L0 | Protocols · API | `▰▰▰▰▰▰▱` | 6/7 |
| L0 | Tools and media · AUX | `▰▰▰▰▰` | 5/5 |
| L1 | Models · MOD | `▰▰▰▱` | 3/4 |
| L1 | Profiles · PRO | `▰▰▱▱▱▱▱` | 2/7 |
| L1 | Loader · LOD | `▰▰▰▰▱` | 4/5 |
| L2 | Scheduler · SCH | `▰▰▰▣▣▱` | 3/6 |
| L3 | Slots · SLT | `▰▰▰▰` | 4/4 |
| L3 | Decode · DEC | `▰▰▰▰▱▱` | 4/6 |
| L4 | Cache · CAC | `▰▰▰▰▰◇◇` | 5/7 |
| L4 | Transport · XFR | `▣▱▱▱▱` | 0/5 |
| L5 | Kernels · KER | `▰▰▰▰▱▱` | 4/6 |
| L5 | Backends · DEV | `▰▰▰▱▱` | 3/5 |
| L6 | Recovery and telemetry · OPS | `▰▱▱▱▱` | 1/5 |

</details>

Simulator figures and historical Basalt-X results are not DaFlash inference measurements. Decode speed is not yet competitive; the serving routes are for development until the speed and release gates pass.

## Quick start

Use Rust 1.96 or later. On a fresh checkout, run `cargo fetch --locked` once with network access, then:

```sh
cargo test --offline --locked
cargo build --release --offline --locked
./target/release/daflash inspect /path/to/UD-IQ4_XS --weight-budget-gib 88
```

Point DaFlash at the **directory containing the four original GGUF files** listed in [model assets](docs/model-assets.md), not a repacked Basalt model. Add `--mmap-weights` to serve tensors straight from the shards through the shared page cache: the original pack then needs about 7 GiB of resident memory instead of 87 GiB, provided the shard files stay unmodified while the process runs. `--trust-weights` additionally skips the full payload hash for a pack you keep immutable, which cuts startup from minutes to seconds. Without a flag, DaFlash maps only fs-verity-sealed shards and otherwise copies the pack into memory (93,672,359,738 bytes).

<details>
<summary><b>Run one step for numerical comparison</b></summary>

`eval` takes explicit token IDs, with no chat template, sampler or token stream. `--logits` writes one little-endian f32 per vocabulary entry for the final position, and `--all-logits` writes one row per consumed ID. Use a dump only after a successful exit and matching digest, and compare the whole vector against an independently verified reference before claiming accuracy.

```sh
./target/release/daflash eval /path/to/UD-IQ4_XS --weight-budget-gib 88 --mmap-weights --tokens 9707 --logits token-9707.f32le
```

</details>

<details>
<summary><b>Serve Chat Completions on loopback (development route)</b></summary>

```sh
./target/release/daflash serve /path/to/UD-IQ4_XS --weight-budget-gib 88 --mmap-weights --trust-weights \
  --listen 127.0.0.1:8891 --slots 1 --context 1024
# From another terminal, once the listener is ready:
curl -N http://127.0.0.1:8891/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello?"}],"temperature":0,"max_tokens":1,"stream":true,"stream_options":{"include_usage":true}}'
```

- **Endpoints.** The same loopback listener serves OpenAI `POST /v1/chat/completions` and `POST /v1/responses`, Anthropic `POST /v1/messages`, the matching token-count routes, and `GET /healthz` with live, count and text readiness. Requests sent before text is ready wait in a bounded startup queue (`--startup-admission-seconds`, default 120).
- **CPU threads.** `serve` and `eval` use every allowed CPU through per-node pools by default; `--cpu-threads N [--numa-policy local|spread]` sets the pool and `--cpu-threads 1` keeps the serial engine.
- **Slots.** Omit `--slots` to get a shared pool of four workers, or set a cap from one to four. The cap limits concurrency; it does not reserve memory for every request.
- **State budget.** `--state-budget-mib` sets one logical CPU sequence-state budget shared by active requests (default 1024 MiB). It covers staged recurrent updates but not weights, logits or scratch, so it is not an RSS ceiling.
- **Accepted input.** The route accepts a user message and an optional leading system message. `context_limit` covers the rendered prompt plus `max_tokens`, and exceeding a limit is rejected before admission, never silently truncated.
- **Output.** Greedy generation, SSE and non-streaming responses share the same graph, tokenizer and slot channel. The first delta can be reasoning text.

See the [wire limits](modules/protocols/README.md) and [acceptance matrix](docs/acceptance.md) before relying on the route.

</details>

<details>
<summary><b>Try the scheduler simulator on any machine</b></summary>

```sh
python3 tools/doctor.py
cargo test --offline --locked --manifest-path sim/Cargo.toml
cargo run --quiet --offline --locked --manifest-path sim/Cargo.toml -- mixed
```

The simulator needs a Rust toolchain with edition 2024 support. The tools need Python 3.10+ and the standard library on macOS or Linux.

</details>

## Find your way around

| I want to… | Start here |
|---|---|
| Follow a request through the engine, caches and devices | [Detailed architecture diagram](docs/architecture.html) |
| Find the owner, inputs, outputs and acceptance for a behavior | [Module contracts](modules/README.md) |
| See the milestones and module boundaries | [Architecture and acceptance milestones](docs/design.md) |
| Check what is qualified and what is open | [Acceptance matrix](docs/acceptance.md) |
| Contribute, assign agent work or describe a commit | [Contributor instructions](AGENTS.md) |
| Work on the shared NVIDIA host | [NVIDIA runbook](docs/nvidia.md) |
| Find or reuse a measurement | [Benchmark protocol](docs/benchmark.md) |
| Run fixtures on a Mac | [Simulator](sim/README.md) and [tools](tools/README.md) |
| Use a project skill | [Skill index](.agents/skills/README.md) |

<sub>The checkout uses the local branch `main` with a project commit hook. Historical evidence links resolve when the `../NvidiaLLM` workspace sits next to this checkout.</sub>
