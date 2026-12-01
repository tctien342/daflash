# Benchmarking and evidence reuse

**BEN-01 · One comparison per decision.** Before running, record the question, independent variable, primary metric, acceptable regression or error budget, replicate count and stopping condition. The scheduler's primary metric is **aggregate committed output tokens per second** over a common measurement window. Four slots may finish at different times. Divide total committed tokens across all slots by their shared wall-clock interval. Include canceled and failed requests in the result table, with their reason and the number of tokens returned.

## Find and reuse evidence

1. Query the measuring host's ledger with `status`. Search NvidiaLLM reports by model, checkpoint, harness, route, cache mode and slot count. Reuse matching hashed prompts, seeds, workloads, individual cells or traces. Inspect the original artifact for the numbers shown on a dashboard.
2. **An exact match** requires all manifest fields and measurement units to agree. Before importing a historical receipt, check provenance, source-file digest and validity checks, then use `reserve` and `finish`. Record the original path and SHA-256 under `source`. If the binary ID, prompt ID, load or cache state is missing, retain the data as a reference or fixture. Leave unknowns unfilled.
3. **A/B comparisons** require two distinct keys. Hold everything except the variable under test fixed, including seed, replicate and measurement window. A scheduler change can compare two binary digests if corpus, build flags and all other settings match. A switch from a native pipe to SSE, a different quantization or context, or a different prompt split requires a separate comparison. Report the manifest differences.
4. If one cell is missing, keep the valid results and reserve only that cell. Simulation, correctness, quality and measured GPU runs have separate identities. One trace can support multiple offline analyses. Collect a new counter only if the question needs it. Keep the planned replicate count after results arrive.

| Historical source | Reusable material | Comparison limits |
|---|---|---|
| Adaptive single-slot benchmark (private development receipt) | Chat Completions fixture, 1K–32K prompts, seed, warmup and TTFT method | One slot, 256 output tokens, zero prefix reuse. The native pipe used different inputs and a different pool. |
| Short-suffix prefill at long context (private development receipt) | Separate matched/fresh/restore/refill measurements and length distributions for replay | Observed traffic had different suffixes and media. Refill falls inside prefill time. Count it once. |
| MrGips 256K (private development receipt) | Corpus, digest, per-session checkpoints and a quality rubric for namespaces/thinking | Distinguish completed, reviewed and checkpoint-only runs. Verify each artifact before reuse. |

These links use the NvidiaLLM workspace adjacent to DaFlash. For handoffs outside the lab, include the receipt and the smallest authorized copy of each necessary artifact, preserving its digest.

## Manifest and ledger

**BEN-02 · Trial identity.** The [simulation manifest](../examples/bench.json) defines the fields. The `key` is the SHA-256 of the full manifest serialized as canonical JSON with sorted object keys. Array order is significant for adapters, GPUs and load events. Use explicit units, integer counts and a fixed structure per protocol version. Run timestamps, output paths, agent names, PIDs and reservation tokens belong in the receipt. Exclude them from the manifest.

| Group | Required identity for an actual measurement |
|---|---|
| engine | Running binary hash, source commit and dirty diff, compiler/build flags, harness and client revisions. |
| model | SHA-256 for all GGUF shards, tokenizer and chat template, versioned and weighted adapter list, alias, effective context and RoPE. |
| environment | Machine ID, CPU/NUMA/RAM, GPU UUIDs/drivers/backends, PCIe topology/P2P, ReBAR, placement, power limits and external load permitted by the protocol. |
| workload | Request/input ID and media fixture digests, route/wire version, arrival schedule, requested concurrency, output limit and sampling. |
| policy | Resolved quality and thinking settings, MTP and verifier configuration, cold/warm/prefix-hit state and cache seed, frozen tuning profile or initial automatic-policy snapshot. |
| trial | Simulation, correctness, quality or hardware measurement, versioned protocol including warmup and measurement window, sampling seed and predetermined replicate index. |

**BEN-03 · Write ownership.** Run [bench.py](../tools/bench.py) with Python 3 on the host that owns the ledger. All agents in the same measurement domain use **one fixed path on that host's local disk**, including agents operating from a Mac. The NVIDIA guest ledger is `/var/lib/daflash/bench.sqlite3`. Invoke the CLI on the guest over SSH. On first use, a task authorized to create project data creates the parent directory on local storage with `install -d -m 700 /var/lib/daflash`. If the ledger moves, give all agents the new path before accepting more runs. Keep SQLite off NFS and share a single database across checkouts and agents. Use a separate ledger for Mac simulation. A writer can coordinate runs, so grant access only to trusted workers. Each CLI operation uses a short transaction that ends before the workload runs.

This example runs from the DaFlash root on a Mac and uses a ledger shared across that account's worktrees. Automated smoke tests use temporary directories to isolate fixtures from recorded evidence. `key` only reads the manifest. Other commands may create the database file and table.

```sh
mkdir -p "$HOME/Library/Application Support/DaFlash"
bench_db="$HOME/Library/Application Support/DaFlash/bench.sqlite3"
python3 tools/bench.py key examples/bench.json
python3 tools/bench.py --db "$bench_db" status examples/bench.json
python3 tools/bench.py --db "$bench_db" reserve examples/bench.json --owner mac-dry-run
```

| Reserve result | Action |
|---|---|
| Exit 0, reserved | Keep the token. If the trial needs GPU time, verify exclusive NVIDIA access before starting the workload. |
| Exit 10, complete | Read the evidence in the returned JSON and reuse it. |
| Exit 11, running | Check the owner and attempt. Wait for the worker or take independent work. |
| Exit 2 | Use stderr to correct the manifest, path or database error. |

Store raw output durably by `key/attempt` on the authorized host and hash files after closing them. For each replicate, produce a JSON receipt with the `key`, named `checks` for conditions **actually verified**, and `measurements` following the protocol schema. This example represents a simulator fixture.

```json
{"key":"<hash printed by the key command>","checks":{"simulation_completed":true},"measurements":{"fixture_steps":4}}
```

When evidence depends on external logs or samples, include `source` and an `artifacts` list with location, byte size and SHA-256. The `finish` command verifies the key, named checks and presence of measurements and stores the full JSON receipt in the database. Before reuse, verify units, contents and attached-file digests. Remove personal prompts, access tokens and out-of-scope production content before exporting receipts.

```sh
python3 tools/bench.py --db "$bench_db" finish examples/bench.json --token "$RUN_TOKEN" --evidence /path/to/result.json
python3 tools/bench.py --db "$bench_db" status examples/bench.json
```

If the response to `finish` is lost, check status or resend the same token and receipt. Completed receipts are immutable. If a validity check fails, save failure evidence separately and call `abort ... --token TOKEN --reason TEXT`. If a valid experiment measured a regression, use `finish` with the passing validity checks and report the regression, including error counts, in measurements. The ledger retains unfavorable candidate results.

**BEN-04 · Recovery.** After an SSH disconnect, inspect the worker/job on the authority host, contact the owner and check the device lease. Elapsed time alone cannot release a claim. After confirming the worker stopped, read the latest `attempt` and record that confirmation with `recover MANIFEST --attempt N --reason TEXT`. A new `reserve` then starts a fresh attempt. The old token expires. The ledger rejects stale generations and state transitions and retains the owner, timestamps and reason for each attempt. A key reservation prevents duplicate trials. GPU access and production coordination apply across all keys.

## Validation and measurement gates

| Gate | Exercise | Pass condition |
|---|---|---|
| G0 · Mac replay | Synthetic or de-identified traces, GPU jitter, cancellation, copy bytes, reuse and device loss. Check token, slot and capacity accounting. | The changed branch ran and invariants held. Mac/Python timings describe the local harness. |
| G1 · CPU correctness | Golden tokens or logits under published tolerances, and sampling probabilities. Cover native QFN and its aliases, LoRA stacks, thinking/answering, cancel/rollback, tool JSON and cache serialization. | Results meet the changed feature's contract. A new backend runs the same lossless fixture as the CPU reference. |
| G2 · Device smoke | In an authorized window, check the actual model/backend and output semantics. For scheduling or MTP changes, run at least two overlapping slots. Exercise cancellation and restore per slot. Use one consolidated command. | Health, executable identity and capabilities match. The trace is complete, with valid results and no OOM. |
| G3 · Paired measurements | Select the fewest cells that answer the question. Keep warmup separate. Alternate A/B and B/A blocks with matched seeds, power, load and cache state. Report repeats, raw samples and dispersion. Report sample count for p95/p99 and use enough samples to interpret them. | Report aggregate committed tok/s, request count, TTFT, inter-token latency, per-request throughput, errors and cancellations. Mark differences within noise as inconclusive. |
| G4 · Quality and release | Predefine tests by quality and phase for tail skip, dtype/K changes and residency-biased routing. Include long agent/tool tasks, repeated seeded sampling and short canaries. | Meet the profile's quality threshold. Isolate drafter-only changes against the target reference. Measure acceptance, rollback and actual committed tok/s. |

Expand the matrix to cover the module being changed. For the loader, measure cold process startup, warm OS page cache, readiness, first token and page faults. For cache, cover prefix/copy-on-write/LoRA/RoPE at 256K/512K/1M where resources permit. For compute, compare scalar and SIMD, CPU and GPU drafting, and verifier batches of 1 and 4. For transport, exercise P2P, host staging, mixed CUDA/Vulkan, 3–4 GPUs, Vulkan-only and CPU-only. Mark unavailable configurations **hardware qualification pending**. A trace of the matching topology can still check logic on the Mac. Flushing system caches, changing power limits or stopping shared services requires a confirmed maintenance window.

**BEN-05 · Metric breakdown.** For prefill, record total prompt tokens, matched prefix tokens, tokens actually restored, fresh tokens and native elapsed time. Measure TTFT from request submission to the first content token the user receives. Record the first protocol event and thinking token separately where applicable. For decode, record committed/drafted/rejected tokens, verifier batch length, queue time and CPU/GPU overlap. For cache and transport, record bytes per link and direction, hits/refaults/evictions by tier, RSS, file-backed and pinned pages, VRAM, NVMe reads, waits and link speed under load. Distinguish requested application bytes, observed DMA bytes and estimates. Count overlapping intervals once.

**DaFlash CPU logits.** The [pinned CPU reference procedure](cpu-reference.md) uses explicit IDs and per-position f32le dumps. A candidate dump that passes shape, finiteness and digest checks is an input to comparison, not a parity receipt. Keep the compare result even when it fails.

**Handoff.** Record the manifest key and attempt for each A/B cell, units, decision, reused evidence, unqualified workloads, errors and reasons for reruns. Identify simulated and hardware-measured data. Keep the receipt, minimum raw data and reproduction command. Reference existing immutable model, cache and corpus artifacts by identity to avoid duplicate storage.
