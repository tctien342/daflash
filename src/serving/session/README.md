# Private CPU checkpoint acceptance plan

> **For agentic workers:** Use todo tools to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Exercise a detached CPU frontier once, with two authorized independent continuations and no prefix replay. This is the predeclared gate, not a passing receipt.

**Architecture:** The internal library test target calls the same typed CPU bind, prepare, commit and checked frontier-copy implementation. The session boundary owns authority, prefix provenance and decision rows; each mutable child and immutable seal owns its real ledger charge. Slot grants retire tentative results before the worker can use them.

**Tech Stack:** Rust, the native scalar CPU graph, `CpuByteBudget`, `SlotPool`, and the existing reduced synthetic mapped GGUF fixture.

## Global constraints

- Partial proof for CAC-03/04, SLT-03 and SCH-03 only: no release caller, network, prefix lookup, COW, persistence, other principals, or real model/PLE inputs.
- The session owns `session.rs` and `session/`; a separate owner writes CPU source. The neutral scheduler accounting change and integration require the approved ABI.
- Count logical payload bytes and real operations, not RSS, allocator capacity, traffic, timings, or G1 numerical qualification.

## Ownership and entry points

`checkpoint.rs` is linked only by the existing library test target. A trusted worker binds a position-zero charged source and supplies its owner capability, ledger, exact graph generation, schema, native profile, approved prefix and continuation limit. `Source::prefill` is the only operation that advances that source. It consumes the borrowed, immutable authorized IDs; the last step precharges its row, tags the actual returned row with the resulting graph generation and position in the same grant, and keeps them together after retirement. `Source::seal` accepts neither a row nor an offset from the caller. It checks the tag against the live frontier and copies only that retained decision. An unsuccessful copy does not consume the single successful seal allowance.

`Seal::restore` checks the same owner, ledger, graph generation, schema, profile, prefix and frontier. It also checks that the request cannot extend the authorized continuation. The immutable CPU owner holds the prefix, state, row and their reservation; a child holds its own writable state, row and reservation. Each copy is tentative inside a separate grant. Neither a row nor a child is exported from the grant before retirement; a worker that loses a child step grant drops that child rather than reading a privately committed row. Dropping a seal does not revoke already retired children. There is no release caller, public lookup, or output publication.

## Test cases

- [ ] Run `cargo test --offline --locked --lib private_checkpoint` on the integrated, fingerprinted source. Use a context-9 reduced graph with ratio-3 QSA in layer 3; active GDN, PLE, HC, MoE and head remain in the path. Construct two independent charged replay controls in a different ledger. Each control consumes `P = [0, 2, 0, 2, 2]`, its forced suffix (`[0, 2]` or `[2, 0]`), and its own greedy successor. Record position and all vocabulary `f32::to_bits` in order at positions 5–8.
- [ ] From one authorized source, consume the five prefix IDs exactly once through synchronous grants. Seal at position 5 with the actual successful row. At this frontier the reduced fixture has 3,504 logical state bytes, including the partial QSA raw tail. Advance or drop the source. Assert two restores of the same immutable seal start at 5 with the retained bits and zero deltas for real CPU attempt, prepare and commit counters for each install. Run A and B through the distinct suffixes and greedy successor; compare all rows and greedy IDs with their controls. Interleave the children, assert distinct suffix rows, and check that stepping A did not change the seal or B. Expected work per child: matched 5, restored 5, replayed 0, fresh 3. Also test the graph's component invariants for GDN/PLE/QSA state rather than relying on fixture argmax.
- [ ] Test each identity rejection on its own: different owner with the same prefix, different graph binding with identical weights and config, different ledger with the same byte limit, wrong schema, wrong profile, and altered prefix with the same length. Reject an invalid tag/frontier before copy. Assert no CPU copy or step, no destination publication, unchanged charge and unchanged survivor pos/row; perform a valid continuation afterward.
- [ ] Set seal and restore overlap independently to one byte short (existing owners still charged). Assert the failure precedes all destination allocations and copying, leaves no charge behind, and keeps the source or seal intact. Test exact intermediate ledger use at source, seal and both live children and in different drop orders. At p5 the seal needs 3,536 B (3,504 state + 12 row + 20 prefix); restore needs 6,688 B (6,676 next-state peak + 12 row). The first child step needs 6,700 B (two co-live rows). With the child's existing 6,688 B reservation, leave 11 B available and deny before the CPU attempt; the old row, tag, position and charge must survive. Release the blocker and verify that the step succeeds with exactly 12 B more.
- [ ] Inject an error and panic after real destination allocation during state copy. The partial destination must drop before its permit, leaving only existing owners which can still restore. In a separate slot fixture, hold a tentative restored child in a granted closure and signal that it has been created; detach the consumer before letting the closure return. Prove its charge remains through the drain, no child escapes the failed grant, the canceled worker cannot obtain another grant, and the prior seal can restore afterward. Use channel synchronization, not sleeps or polling. A later cancellation must not silently revoke a separately owned existing permit.

No test may replace the graph, state, row, ledger, or successful restore with a mock. Counters observe the actual entry points; fault hooks interrupt the actual copy path.
