# Adaptive scheduling and admission

The scheduler is the sole writer of compute, memory and bandwidth reservations. It takes ready rows, numerical profiles, cache and loader leases, transfer-route estimates and worker availability. Each step returns a microbatch or background job with a device, offsets, reserved resources and dependencies. The executor owns submission. The scheduler must preserve the request's routing and quality contract under load.

| ID | Contract |
| --- | --- |
| SCH-01 | Maximize total committed output tokens divided by workload wall time, including waits. Track TTFT, p95 token gap and starvation separately. Use aging and a bounded wait window so older requests progress. Compare immediate execution with waiting for another row, enabling/disabling MTP or changing its length, and adjusting batch size, chunk size and active slots up to the cap. |
| SCH-02 | Filter candidates by capability, identity, quality, readiness and capacity before comparing costs. Estimate result arrival at the join using dependencies, queueing, compute and transfer, accounting for overlap in the DAG. Penalize p95 jitter measured for the matching operation, shape and quantization. Update reservations after each group. Compute a token/expert row once unless replay has a recorded reason. |
| SCH-03 | Share one resource budget across demand, restore, warmup, sealing and checkpoints, repacking, CPU drafting and KV. Account for each copy engine, PCIe uplink or P2P hop, NUMA/DRAM, NVMe and VRAM. A host copy into a pinned ring reads the source and writes the destination. DMA then reads the pinned copy. Count actual bytes by direction, size and concurrent traffic. Estimate link bandwidth from observations under load. |
| SCH-04 | When GPU1 has frequent compute delays, consider assigning new groups to a peer or CPU with the necessary data and kernels. Compare arrival at the join, including the drafter's DRAM traffic. When the link is the bottleneck, keep resident groups on GPU1 and defer background transfers. Use EWMA or quantiles over comparable samples, uncertainty thresholds, hysteresis, cooldown and budgeted probes. Fall back to a safe policy when counters are unavailable. Tune only among qualified variants. |
| SCH-05 | Continuously form ragged batches across slots when the kernel supports per-row K, adapter, grammar, layout and mask. Bucket rows when a kernel requires shared parameters. Chunk short and long prefills. Batches are stall-free: every step first includes one row for each slot that is decoding and has credit, then fills the remaining step budget with prefill tokens from waiting slots. Size the prefill chunk from measured step cost so that the decoding slots' p95 token gap stays within its target, and give the oldest waiting prompt its chunk first (SCH-01 aging). A long prompt never pauses streams that are already generating; it only lengthens their steps within that target. When no slot is decoding, prefill takes the whole step budget. Reassign a helper GPU at a committed offset after all required events complete. Reuse the layer's expert demand table and run resident groups while waiting for a single-flight transfer. |
| SCH-06 | Release all reservations when work has drained after completion, failure or cancellation. A slowdown cannot transfer ownership of already-submitted work. Maintain a stable fallback policy. Key tuning profiles by topology, ISA, driver, model and kernel revision and invalidate stale profiles. |

## CPU serving byte admission (SCH-03, SCH-06, SLT-01)

The CPU text route uses one fixed byte budget per serving engine. A job needs
both an available slot and enough bytes for its next step. The charge covers
logical mutable CPU sequence-state payload: committed and staged GDN state,
QSA K/V and indexer state (including temporary row overlap during commit), and
PLE history and token IDs. It excludes immutable model weights (mapped or
decoded), operator scratch and logits, spare vector capacity and reallocations,
metadata and allocator overhead, request/response buffers, and thread stacks.
This is not an RSS limit or a predictor of total memory use.

Reserve the CPU's checked first-step requirement before starting a slot job.
Transfer the reservation with the job and grow it as needed using the CPU's
checked requirement at the actual committed position before issuing each
subsequent step. Do not divide the budget into per-slot quotas or reserve an
alias's full context. Return a distinct capacity error when the next step
cannot fit even in an otherwise empty engine. If peers hold the required
bytes, deny admission or stop growth immediately; do not queue, poll or retry
while holding existing bytes. Retain the high-water charge until the state
is dropped and the last CPU reader has drained. Detaching a response alone
does not release bytes.

**CPU partial prefill (SCH-05).** The [serving cursor](../../src/serving/prefill.rs) consumes a positive bounded number of prompt IDs, preserving a per-token slot grant and the position and charge of a single sequence. The Mac fixture moves a pending cursor between workers; the running Chat route advances the next chunk immediately on its original worker. No cross-request fairness or continuous batching is claimed; the stall-free mixed policy above is not yet implemented.

**CPU acceptance.** With a cap that fits one prefill and its later growth but
not two first steps, deny the second byte reservation even when a slot is
free. Disconnect the client while the first prefill is blocked inside the
synchronous step and verify bytes remain charged until that step returns.
Then re-admit, grow before the next step and reclaim on completion. Check
failed growth preserves existing charges and slot admission failure returns
the unstarted job's charge. Run `cargo test --offline --locked --lib scheduler`
for the slot/byte fixtures. `model::tests::pinned_geometry_four_cpu_permits_share_one_default_budget` applies the estimator to the pinned schema and advances four logical reservations in lockstep. At the default 1 GiB cap, each initial charge is 235,804,684 bytes. All four reach position 643; at position 644 two can grow, and the third needs 30,720 more bytes with only 12,240 free. A different mix of sequence lengths gives a different boundary. No model state is allocated by this fixture; it is not a four-slot capacity or RSS qualification. The [charged reduced graph](../../src/serving/README.md) exercises actual CPU stepping and drain separately. The [internal checkpoint fixture](../../docs/evidence/cpu-checkpoint-review/stage-b.md) uses the same byte ledger to charge concurrent source, seal and restored child payloads, including retained decision rows and copied prefix IDs. This additional accounting is not active on the release serving route.

**Acceptance.** Start a 32K-token prompt while three slots are decoding. Their p95 token gap stays within the target, no decoding slot misses a step, and the long prompt completes in bounded time. Replay four slots with a virtual clock. A finishes during B's prefill, C waits for the calculator and D restores from NVMe. B must be able to switch GPU groups without repeating or skipping a row. Inject and remove an isolated GPU1 spike, sustained jitter, shared-link congestion and DRAM load independently. Record every assignment, join time, aging, committed tok/s, bytes/token and tuner overhead. Before making the policy the default, compare with a fixed policy on the same inputs under both normal and disturbed conditions.
