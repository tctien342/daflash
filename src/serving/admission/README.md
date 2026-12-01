# Private CPU admission adapter

**Contracts:** SLT-01/03/04, SCH-01/03/06.
This is the internal, library-test portion of
[bounded Chat admission, Task 2](../../../docs/plans/2026-11-29-bounded-chat-admission.md#task-2-connect-admission-policy-to-the-real-slotmeasure-free-cpu-ledger).
It has no release, wire, CLI or socket caller.

- A single driver owns the wave-1 gate. The fixed reduced route validates
  prompt IDs, context plus one output ID, and initial feasibility before
  parking. Pending input owns no CPU state, slot epoch or output credit.
  Queue cost is the inline record plus its boxed IDs; this is not RSS.
- Retirement unlinks exactly once and moves the still-charged input out.
  Destroy retired payloads before spending reclaimed bytes, returning
  expiry effects or making another transition. Effects are bounded by the
  old queue plus at most one rejected candidate. Positive admission rejects
  temporary CPU byte contention immediately when a slot is eligible.
- Q=0 uses the same byte-first helper as `CpuChat::start`: the debit
  releases the byte ledger mutex before taking the pool mutex.
  Q>0 has one writer (no extra arbiter mutex): pool lock, short channel
  inspection, release the channel guard, check the claim tick, short ledger
  debit, and claim the epoch under the same pool lock. No path holds both a
  channel and ledger guard or holds the ledger guard while entering the pool.
  A tick at the ingress deadline is expired, even if the slot freed.
- The shared claim/launch path joins the old worker and spawns outside
  locks. An unlaunched claim owns a prompt, permit and epoch, in that
  drop order; only after refund does abandoning the epoch signal reuse.
  Launched jobs move the same precharge into the existing charged CPU
  binder; worker-local graph destruction precedes refund. Detached work
  drains under its original epoch. A claimed start is a unique value,
  not a pending ticket; discard it to cancel before launch.
- The fixed test-only notice has one coalesced pool revision. A channel
  reports a transition to detached and drained, not merely worker return;
  a delivered but unacknowledged End still occupies its slot. Raising the
  active limit can also hint. Signals and waits run outside pool/channel
  locks. A hint is not an epoch or a reservation: snapshot before probing,
  compare before waiting, and recheck the real pool. After removing a head,
  the driver may check its successor at the same revision.
- Close retires pending inputs and stops further claims. The driver owns
  any already-moved claims and receivers; it drops those and lets the pool
  drain/join without holding an admission or byte lock.

Run `cargo test --offline --locked --lib serving::admission::tests` for
real reduced CPU drain, two validated waiters, non-bypass after coalesced
releases, strict virtual deadlines, abandonment, failed CPU work and
refund, and the immediate byte-first path. This does not implement a
production clock, connection lifecycle, wire errors, or a byte wait;
it is not throughput, original-model, driver or end-to-end qualification.
