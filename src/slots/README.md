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
worker before replacing it. Shutdown cancels every channel before joining any
worker. It takes the current handles out of the pool and joins without a pool
or channel lock. Cancellation does not interrupt a reserved synchronous
operation or release its job-owned byte charge. The late result cannot publish,
and the job returns its charge when it exits.

Pool Drop and the private test-only owning shutdown entry share this operation.
The test entry reports each handle present at shutdown as joined normally,
joined with a panic, or skipped because it belongs to the calling thread. A
worker that owns the last pool reference can cancel itself and join peers, but
skipping its own handle does not mean that it exited. A worker already reaped
by replacement is not reported. Panic payloads returned by join are kept until
all non-self joins finish, then dropped without locks. A payload destructor may
still unwind or abort; shutdown guarantees this order, not a normal return in
that case. Drop ignores join outcomes, and there is no public shutdown API.
The module depends only on the Rust standard library.

The SLT-02 to SLT-04 ownership boundary is observed, not extended, by the
test-only `channel::grant_witness` child registered from `channel.rs`. It observes
the SLT-02 owner, epoch and sequence identity and the SLT-04 drain-before-reuse
transition. For SLT-03, publication still requires an active owner with no
in-flight reservation. Its observer binds to a real `SlotWriter`'s channel allocation and
epoch, reads bookkeeping under the existing channel state mutex, and compares a
presented observation with the reservation in flight, returning `Current`,
`Stale` or `Inactive`. It cannot reserve, complete, publish, cancel or retire a
slot: a match is evidence, and `SlotWriter::step` completion remains decisive.
The fixture `old_slot_grant_observation_is_not_current_after_reuse` shows a real
observation from a canceled epoch going stale after same-slot reuse even when
its physical slot and step sequence repeat; run it with the exact selector
`slots::channel::grant_witness::old_slot_grant_observation_is_not_current_after_reuse`.

Run `cargo test --offline --locked --lib slots`. See [SLT-01–04](../../modules/slots/README.md)
for the milestone boundary and fixtures.
