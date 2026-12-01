# Internal greedy verification and materialization

**Contracts:** DEC-02 (reduced target rows), DEC-03 (greedy), DEC-05 (candidate isolation), SLT-03/04 (enqueue or discard on detach).

The library test target registers [`verification.rs`](../verification.rs). The fixture supplies two teacher-forced IDs: the first target winner and an ID that the target does not select. It binds a charged, reduced QFN CPU to the normal graph and prefills `[0, 2, 0]`. For the second decision row, it binds and prefills a separate charged graph, consumes the first proposed ID there, and drops that branch. It neither copies live state nor runs the rejected ID. The accepted wave-1 verifier selects the one-token prefix and a target correction. A separate charged target-only replay supplies the expected ordered IDs, positions, and all successor logit bits.

Each selected ID runs a full CPU step under `SlotWriter::step`. The worker owns the advanced graph and its byte permit until `SlotWriter::commit` checks the current epoch and credit and enqueues a delta. Only then can it count usage or return the continuation. This is enqueue, not client ACK. The consumer uses one credit and acknowledges each event. On success it receives two deltas followed by one length terminal with usage two.

The detach test holds the correction after the CPU step retires but before enqueue. The first, already delivered token remains counted. Detach withholds the correction and terminal, denies further grants, and drops the advanced owner and permit. The original slot remains occupied while the worker is held. The CPU did advance privately: there is no rollback or resume of that owner. Channel waits and gates are bounded and no sleeps or polling are used.

Run `CARGO_BUILD_JOBS=1 cargo test --offline --locked --lib serving::verification::` with a lane-specific `CARGO_TARGET_DIR`. This fixture does not exercise production speculation, sampled verification, bonus/EOS/phase transitions, ragged batches, HTTP, original-pack accuracy, or a speed-up. The frozen [verifier tests](../../decode/README.md) cover the pure decision boundary separately.
