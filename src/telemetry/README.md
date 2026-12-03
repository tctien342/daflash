# Telemetry

Two producers live here. [`stats`](stats.rs) is the live bounded snapshot a
management route serves. The commit-frontier journal and its replay next to it
are an internal candidate for
[OPS-01–04](../../modules/recovery-telemetry/README.md) and
[SLT-03/04](../../modules/slots/README.md) whose only caller today is the
library test target.

## Live statistics

`Stats::spawn()` starts one detached collector thread and returns a clonable
handle, or `None` when the thread cannot be created; that case is reported as
`stats::unavailable()`. Every producer holds one clone:

```rust
stats.emit(Event::Begin { request_id, started, prompt_tokens });
stats.emit(Event::Output { request_id, at });
let envelope = stats.snapshot();               // serde_json::Value for the route
```

`emit` offers the event to one bounded `SyncSender` with a single `try_send` and
returns without waiting, formatting or retaining anything. The collector folds
the lane into an accumulator and publishes a finished JSON image roughly every
200 ms, also when nothing happened. `snapshot` clones that image under a short mutex and
adds `age_ms`, so a reader never touches producer state or a half-built body.
Formatting runs on the collector thread, never on inference.

### Envelope

```json
{
  "version": 1,
  "status": "ok",
  "snapshot": { "sequence": 42, "generation": 1, "...": "..." },
  "dropped_events": 0
}
```

| Field | Meaning |
| --- | --- |
| `version` | Envelope schema version, currently `1`. |
| `status` | `ok`, `stale` or `unavailable`. |
| `snapshot` | The image, or `null` when the counters cannot be trusted. |
| `dropped_events` | Events this collector refused, monotonic for its life. |

`unavailable` means no collector exists. `stale` with a payload means the image
is older than two seconds — a stopped or panicked collector. `stale` with
`null` means there is no image, either because no lifecycle has reported yet or
because the lane lost an event.

### Gap, staleness and replacement

A refused event is a gap: a full lane and a disconnected one are both lost and
both counted. A lost `Begin` or `Output` cannot be reconstructed from later
events, and a `Startup` proves neither the current slots nor the missing
history, so **nothing in this module repairs a gap**: the snapshot stays `null`
for the rest of that collector's life, including a read that happens before the
collector noticed. Metrics are never synthesized to hide the loss.

A malformed event is the same kind of gap. One `Begin` opens one request and
every other event must name a live one: a token, `Decode` or `End` for an
unknown ID, or a second `Begin` for a live ID, is not counted as an orphan
token and marks the lifecycle stale. A repeated `Decode` for a live request is
idempotent.

Recovery means replacing the producer: a new engine build creates a new `Stats`
and a new collector with its own counters. A `Startup` on a healthy lifecycle
only refreshes readiness, queue depth, warmup and the CPU budget.

The collector holds no reference to the producers; when the last `Stats` clone
is dropped the lane disconnects and the thread returns.

### Image

| Field | Meaning |
| --- | --- |
| `sequence` | Publish counter of this collector, starting at one. |
| `generation` | This collector's process-lifetime ID, taken at `Stats::spawn` and never reused inside one process. A phase change never advances it; a replacement collector takes a higher one. |
| `uptime_ms` | Since the collector started. |
| `startup` | `live`, `count_ready`, `text_ready`, `queue_depth`, `warmup`. |
| `scheduler` | `active_slots`, `queued_slots`, `cpu_step`. |
| `requests` | `begun`, `ended`, the live list and the retired list. |
| `devices` | `cpu`: `state_budget_bytes`, `memory_used_bytes`, `execution`. |
| `windows` | The named trailing windows. |
| `totals` | Token counters and `samples_dropped`. |

`startup.live` is the bound listener this snapshot's process serves from, the
same liveness its health route reports. `startup.queue_depth` is the startup
admission queue beside the listener, separate from the scheduler queue.
`warmup` is `{"state": "pending" | "running" | "finished" | "skipped",
"advised_bytes": n | null}`: only a run or a finished pass reports advised
bytes.

`scheduler.active_slots` is the live request count. A live request owns its slot
immediately because the serving route admits Q=0 requests today, so
`queued_slots` is `0`, and a request waiting for startup is counted in
`startup.queue_depth` instead, never in both.

`scheduler.cpu_step` is null until a CPU dispatcher has retired a step. It
keeps only the latest step: `sequence`, `decode_rows`, `prefill_rows`,
`retired_decode_rows`, `retired_prefill_rows`, `waves`, `estimate_ms`,
`elapsed_ms`, `target_ms` and cumulative `overruns`. Selected and retired
row counts can differ on cancellation or failure. Steps that complete
between publications may not be observed, and the sequence can skip in a
reader's samples without implying collector event loss.

`devices.cpu` is `{"state_budget_bytes": <configured logical bytes> | null,
"memory_used_bytes": null, "execution": <report> | null}` — the budget is the
configured logical figure, and nothing here measures physical usage, so that
value stays `null` rather than being estimated.

`devices.cpu.execution` reports the CPU execution the build actually configured:
`{"policy": "serial" | "local" | "spread", "threads": n, "pools": [{"node": id,
"cpus": [id, ...]}]}`. `pools` is every group whose workers are pinned and empty
exactly for `serial`, which is one thread on the caller with no probe. `null`
means the build has not published a choice yet, which is not the serial route.

Each live request carries `id`, `phase` (`prefill` from `Begin` until the
producer's `Decode` event, the only writer of that field; an output token does
not move it), `prompt_tokens`, `age_ms`, `fresh_prefill_tokens`,
`reused_prefill_tokens`, `output_tokens`, `ttft_ms`, `itl_ms` and
`truncated`. IDs come from the producer: they stay distinct when a slot is
reused, and this module never derives identity from the dispatcher's slot
key. Request state is bounded by the slots the route
admits.

`requests.recent_ended` keeps the last 16 completed requests, most recently
ended first, so a short request's final intervals survive its `End`. Each entry
carries `id`, `output_tokens`, `ttft_ms`, `itl_ms` and `truncated` with the
values the live entry had at `End`, including the inter-token interval to the
final token, plus `first_output_ms` and `last_output_ms`: integer-valued
millisecond offsets from the collector's start (rounded to three decimals), and
`null` when the request produced no output. They are content-free — no prompt,
text, token IDs or HTTP identity — and a lane gap hides them with the rest of
the payload; retention never invents a summary for a request whose `Begin` was
lost. A live entry and a retired one never describe the same request in one
image.

### Windows and units

`windows` holds `10s` and `60s`, each `{name, window_ms, elapsed_ms,
truncated, fresh_prefill_tokens_per_s, reused_prefill_tokens_per_s,
output_tokens_per_s, ttft_ms, itl_ms}`.

Rates divide a window's exact token count by `elapsed_ms`, or are `null` before
any time elapsed. `elapsed_ms` is the smaller of the window and the time since
the lifecycle baseline. `truncated` is true when the window covers less than
its own length, and when retained samples were evicted inside it: a shorter
observation is marked, not extrapolated.

`ttft_ms` and `itl_ms` are `{p50, p95, samples}`, or `{"p50": null, "p95":
null, "samples": 0}` without samples. Quantiles are nearest-rank over the
retained samples. Milliseconds are rounded to three decimals.

Times are the producer's `Instant`s, not wall-clock. TTFT is the first
committed output's `at` minus the request's `started`, where `started` is the
CPU offer (preflight) entry, so a listener or startup wait is not included; it
is not an SSE frame time. Inter-token latency is the gap between consecutive
outputs of the same request. Reuse before the first output is prefill-phase
time to first byte, not TTFT. The CPU route has no reuse path today and
`ReusedPrefill` has no production caller, so it exists only for a scripted
fixture; `reused_prefill_tokens` stays `0` unless a producer measures one.

Times from different slot threads may not be globally ordered, so a window
keeps or drops a sample by comparing its own time with the cutoff instead of
assuming the retention deque is sorted. Events for one request do arrive in the
order it emitted them, because there is one lane.

### Bounds

| Bound | Value |
| --- | --- |
| Lane | 4096 events; one `try_send` per event, and a refused offer counts a drop. |
| Events per tick | 1024 absorbed before the next publish, so publishing cannot be starved. |
| Timing samples | 8192 for the windows, 1024 per live request. |
| Live requests | the slots the route admits. |

A token flood costs at most one bounded `try_send` per token. Nothing here
waits for a reader, a queue or a device, and no reader blocks a producer
beyond the mutex a clone of an `Arc` takes.

### Verification

`cargo test --locked --offline --lib telemetry::stats` runs the deterministic
accumulator fixtures (exact rates, window expiry, phase, gap latch, malformed
lifecycle, sample caps, envelope age and `unavailable`), the per-spawn
generation check, the full-lane drop check and the concurrent reader/request
check. `cargo test --locked --offline --lib telemetry::` also
runs the journal checks below. These prove the accounting and the lane
behaviour; they are not a live Panel, route or browser result.

## Capture and replay

One recorder appends fixed-size `Event` values to a `Journal` with a positive
record limit. The journal retains the first records in capture order. On
overflow it counts every subsequent offer without retaining it; the count
saturates at the integer limit. Sealing consumes the recorder and returns a
read-only, in-memory capture. Replay needs only that capture and the Rust
standard library. It has no clock, device, engine, socket, or checkpoint
dependency. Its work state is bounded by the retained record count.

A capture starts before the first observed worker generation and slot epoch.
IDs belong to this capture, not to users, devices, or the network. Worker
generations advance per worker, epochs per slot, and attempt numbers and
publication IDs per lease; each numbered sequence starts at one. A trusted
observer must record these events in the order the owning transitions took
effect. The test adapter orders its observations with gates; acquiring a log
mutex after an unsynchronized production call would not establish that order.

| Observation | What replay checks |
| --- | --- |
| `WorkerReady`, `WorkerLost`, `Open` | New work needs the current live generation and exact slot epoch. Loss fences every lease of that generation without fencing an independent worker. Opening a reused slot needs retirement of its prior lease. |
| `Start`, `Finish` | At most one output attempt is in flight per lease. Only success at the owning compute boundary advances the output-attempt frontier. Failure, detached completions, and stale/duplicate callbacks do not. A rejected callback for an older issued attempt cannot retire a newer grant. |
| `Publish`, `Dequeue`, `AckCalled` | A local publish ID consumes one accepted attempt exactly once and in order. Dequeue and ack-call IDs advance independently. The ack event records that the local consumer called `ack()` after delivery to its sink; it is not a channel ack receipt or proof of client receipt. |
| `Cancel`, `Retire` | Detachment prevents further acceptance and publication but preserves the historical frontiers. Drain/release needs its own observation; neither detachment nor an ack call implies retirement. |

Replay returns per-lease observed frontiers (including any still in-flight
attempt) in stable key order. Overflow, gaps, and missing prerequisites give
no frontier. Contradictory transitions also give no frontier. Sealing an
untruncated capture does not prove the observer reported everything; a
consistent capture describes observations through its last record, not the
final state of the incident.

The schema cannot carry prompts, token IDs, logits, model state, tool
arguments, text, or device logs. It covers ordered, synchronous output
attempts with one local publication per accepted decision, not prefill grants,
model or profile provenance, trace correlation, performance counters,
asynchronous context destruction, resume/checkpoint matching, tool
idempotency, or a persistent trace format. Those remain separate gates.

## Verification

`cargo test --locked --offline --lib telemetry::` runs the offline state
checks and the [real reduced CPU slot adapter](tests/README.md).
