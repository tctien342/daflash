# Bounded pending admission policy

[`Gate<P>`](../admission.rs) is the standard-library-only policy core for
[Task 1](../../../docs/plans/2026-11-29-bounded-chat-admission.md#task-1-prove-the-bounded-policy-core-with-a-virtual-clock-no-runtime-caller).
It is built only in the crate's unit test target. Neither HTTP nor the CPU slot
pool calls it.

## Entry points and ownership

- One writer serializes `offer`, `advance`, `cancel` and `close`. The caller
  validates prepared input, permanent feasibility, positive-lane configuration
  (`0 < Q <= C`, positive `Bq` and `Tq`), and computes the checked logical cost
  of retaining the payload and inline record. This cost is not CPU state and
  is not measured by the core. The owner supplies nondecreasing monotonic
  decision ticks sampled inside the serialized transition and a checked slot
  availability revision. Neither sequence nor revision should be wrapped.
- On a valid positive-lane offer, checked `OfferSeq` records serialized ingress
  and breaks equal-tick ties. Tickets belong to one gate lifetime; the caller
  must not route an old handle into a replacement gate. A waiter owns only
  its pending input, never a slot epoch, prefill grant or CPU reservation.
  `probe` attempts the checked non-waiting claim: `NoSlot` must not charge.
  Other outcomes grant or reject; in particular, `ByteBusy` is terminal.
- A nonempty FIFO prevents bypass. Only its live head can retry, only after a
  strictly newer revision if it already probed. A fresh head can probe at the
  same revision as its predecessor. At `now >= ingress + Tq`, expiry wins
  over claim, even with no revision change. Backwards time, deadline or ticket
  overflow fail closed before probe. `Q=0` here means no waiting or queue
  accounting; the real Q=0 adapter stays on its existing byte-first path.
- The gate preallocates a deque for `Q` pending records plus a deque for `Q`
  expiry IDs. The backing storage is separate from the logical live limit
  `Bq` (record capacity times inline record size plus effect capacity times
  ID size, excluding allocator overhead). An offer over either live bound,
  including checked byte-sum overflow, never links or debits. `Bq` does not
  constrain an immediate grant. No allocation grows either deque on offer.
- Unlinking an exact ticket moves the payload into a grant or into a
  caller-owned retirement batch. Each unlink removes the pending record
  once. Retired payloads still count until the driver destroys the batch.
  Repeated or stale operations do not touch a replacement. Closing stops
  later offers/claims and clears live inputs, not effects already produced
  by an earlier transition.

## Terminal effects and future adapter

Self-expiry returns `Expired` once. Expiry found by another operation removes
at most the existing `Q` entries and records their IDs (implying `Expired`)
without retaining their payloads or charges. Consume all IDs using
`drain_expired` after the transition; dropping the iterator early only consumes
IDs it yielded. Until the remaining IDs are read, another timed operation
fails closed without probing or linking. Exact cancel and close can still
clear live inputs. Once effects are consumed, a lookup of a retired ticket
returns `Gone` (or `Stopped` after close). No global tombstones are kept.

The [private real-resource adapter](../../serving/admission/README.md)
uses deferred transitions. It retires expired inputs before offering a new
candidate, disposes of the old inputs outside the transition, and only then
reuses their bytes and makes the expiry effects observable. The original
single-writer policy fixtures also cover synchronous retirement without a lock.
The pool, not this gate, validates the final slot/byte claim. Transport liveness
and real-clock delivery are still outside this test-only scope.

## Verification

Run `cargo test --offline --locked --lib scheduler::admission::tests`.
The virtual-clock fixtures cover four active claims and at least two waiting
offers, equal-tick FIFO and no bypass, independent count/byte bounds, the
three deadline boundaries, exact cancellation/close, single drop/refund,
revision gating, checked exhaustion, and a partially consumed expiry iterator.
This is policy evidence for SLT-01 and SCH-01/03/06. SLT-03/04 active frontier and
drain remain regression obligations; there is no wire, actual slot reuse,
latency, throughput or model qualification evidence in this target.
