# Commit-frontier journal

Internal candidate for [OPS-01–04](../../modules/recovery-telemetry/README.md)
and [SLT-03/04](../../modules/slots/README.md). The library test target is the
only caller. This code does not collect production telemetry, control workers,
or authorize recovery.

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
