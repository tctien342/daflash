# CPU sequence-state byte admission

`CpuByteBudget::new(limit_bytes)` creates one engine-wide budget. Clones share
a ledger; a short mutex protects only its counters. The scheduler uses just
the Rust standard library. It does not infer costs from a context limit or
allocate CPU state.

The serving caller supplies the checked absolute byte count from
`cpu::next_step_state_bytes` at the committed position. Reserve at position zero
before slot submission or state allocation. Move the unique
`CpuByteReservation` into the job with the exact pack to bind. The
[charged session](../serving/README.md) owns the bound graph and permit
together; its `step` calls `try_grow_to` before each later CPU step.
The charge only increases. Drop the state before the guard, including on unwind.
A dropped receiver is not a drain notification. If submission fails, the
unstarted closure owns and drops the reservation.

`CpuByteAdmissionError::TooLarge` means a step exceeds the full limit;
`Full` means the additional bytes are unavailable right now. Neither failure
changes existing charges. Do not wait for budget with a live session; return a
failure and let that job drain. `used_bytes` reports reserved payload, not
allocator or OS memory.

Run `cargo test --offline --locked --lib scheduler`. See the
[SCH-03, SCH-06 and SLT-01 CPU scope](../../modules/scheduler/README.md) for
accounting exclusions and the disconnect/drain fixture.

## Test-only logical-budget observation (SCH-03/06, OPS-01/02)

A unit-test budget can attach a two-fact observation buffer before its first
reservation. Successful nonzero charges and refunds finalize a fact or a drop
under the existing ledger mutex. Denial and zero leave both counts unchanged.
No other lock, allocation, I/O, wait or callback is added to the mutation.

Only the fixture's owner handle can drain or copy a cut; the OPS collector gets
sealed read-only values and cannot sample or lock the ledger. Closing the
observation freezes its sequence and loss, preserves buffered facts for drain,
and refuses later cuts without stopping budget accounting. This is a scripted
unit-test handshake, not a concurrent mailbox, a live gauge, or a public API.

## Bounded pending admission candidate (M2 Task 1)

The [internal policy core](admission/README.md) exercises the pending portions
of SLT-01 and SCH-01/03/06: validated-ingress FIFO, checked input count and
logical bytes, deadline decisions and exact ticket retirement. Pending inputs
do not own a slot epoch or commit frontier (SLT-03/04). Active slot, grant and
drain semantics are unchanged. The module is compiled only for unit tests;
there is no serving caller or change to the default immediate path.
