# Synchronous CPU slots

`SlotPool::try_submit` admits one job, or reports `Full` without queuing it.
`SlotPool::set_active_limit(n)` changes the admission limit within `1..=construction capacity`; `active_limit()` returns that limit. Shrinking does not cancel existing jobs or change credit. New claims must wait outside the pool or receive `Full` while the number of occupied slots is at or above the limit, even if the surviving workers have high slot IDs. Raising the limit does not spawn workers. An out-of-range value returns `InvalidActiveLimit` without changing the limit.

`SlotWriter::step` reserves one synchronous CPU operation, including during
prefill. The operation runs without pool/channel locks. Its result returns to
the writer only if the slot, epoch and step sequence still match an active
request. The job owns its mutable model state and stops on `SlotCancelled`.

`SlotWriter::commit` publishes committed deltas; returning from the job publishes
its sole `End` receipt after those deltas. The job returns the model/engine's
typed outcome, not a wire frame. The non-cloneable `SlotReceiver` must acknowledge
each event after delivery. Queue plus unacknowledged events share one credit cap;
a full channel blocks only its own producer. Dropping or canceling a receiver
detaches it, discards pending events, and wakes its worker. The caller owns the
deadline and detects transport disconnects. A closed channel without a receipt
is not successful completion.

The pool owns at most one join handle per slot. Reuse waits for CPU drain and
terminal acknowledgment or detachment; the next submission joins the retired
worker before replacing it. Shutdown cancels all channels before joining their
workers. The module depends only on the Rust standard library.

Run `cargo test --offline --locked --lib slots`. See [SLT-01–04](../../modules/slots/README.md)
for the milestone boundary and fixtures.
