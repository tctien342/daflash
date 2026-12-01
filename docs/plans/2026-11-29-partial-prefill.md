# Same-request CPU prefill continuation implementation plan

> **For agentic workers:** Use the M2 task to track implementation and verification. An open checkbox is not evidence of support.

**Goal:** Yield after a bounded number of target prefill tokens and resume the same prompt exactly once, without losing its state reservation or publishing prompt tokens.

**Architecture:** The request owns its rendered token IDs. One movable prefill state owns both those IDs and a charged CPU executor. The CPU's committed position is the only token cursor. Each prompt token still runs inside an individual `SlotWriter::step`; a chunk is not a single uninterruptible grant. No shared lookup by text, change of principal, new endpoint, queue or disk checkpoint in this slice.

**Tech stack:** Rust standard library, `QfnCpu`, `CpuByteBudget`, `SlotPool`, the reduced mapped QFN fixture. Run on Mac with Cargo offline and locked. Do not touch the frozen G1 candidate or guest.

## Prerequisites and ownership

- [x] CPU can move across threads without copying tensor or state buffers; compare against `cpu::owned_tests::owned_cpu_resumes_bit_exactly_after_source_drop_and_thread_transfer`.
- [x] A cancelled slot cannot publish the result of a granted charged step, and quota remains occupied until teardown; see `cpu::charged_drain_tests::cancelled_charged_prefill_drains_before_clean_readmission`.
- [x] Pick up the serving owner's charged session. A successful transfer moves the unique permit with the graph; failure drops the graph before the permit. Check actual source, re-run the handoff fixture and preserve its independent reference logits. Do not start a second writer in `src/serving.rs` before pickup.

## 1. Pin the boundary with a reduced-graph test

Owner: CPU/serving integrator. Add the test beside the charged session's reduced binder. Use the same QSA ratio-three geometry, fixed IDs and independent full-prefix control as `src/cpu/owned_tests.rs`. Pass prompt `[0, 2, 0, 2, 2, 0]`. Exercise a yield at position 4, where the QSA has a completed pool and one raw tail row. A second run splits at positions 1, 3 and 5. For each split:

- [x] Pass a positive token quantum smaller than the remaining prompt. Assert the CPU position advanced by exactly `min(quantum, remaining)` and no output delta has been published. Never use an event count as a token count.
- [x] Transfer the still-charged state to the continuation. Check `budget.used_bytes()` while neither worker is stepping: the permit is still held. Do not drop and reacquire it, or charge the new request a second time for the prefix.
- [x] Resume at the committed position, with **no replacement prompt parameter**. Compare the complete last-prompt logit vector by `f32::to_bits` to a fresh executor that consumed all six IDs uninterrupted. Apply the same greedy decision on both and compare the next row as well. Observe only actual graph results.

## 2. Implement the request-owned cursor

- [x] In `src/serving`, encapsulate the immutable rendered prompt and the charged CPU state. At entry the graph must be at position zero. Reject an empty prompt before a step. Use `NonZeroUsize` for the maximum steps per call. Compute the slice from `cpu.position()` using checked conversion and a remaining-length bound, not unchecked `start + quantum` arithmetic.
- [x] For each granted ID, charge and advance the CPU within `SlotWriter::step`. An unfinished chunk needs no retained logit vector: drop each intermediate result. On the final prompt token, move its actual logits out exactly once, together with the session for decode. Do not recompute the last prompt token. The completed branch cannot be resumed as prefill.
- [x] Exercise the same code from the existing generation loop. Keep the current sole worker and per-token cancellation grant: returning a partial cursor alone does not schedule another slot or promise fairness. Do not expose CPU state via client-provided JSON or add a second implementation of prefill.

## 3. Reject partial success on error or cancellation

- [x] Deny budget growth at the next real position using a live peer reservation. Assert no prompt token was published, no successful completion or usage was produced, and the old request releases its bytes on teardown. A late step can commit inside its detached graph, but must not return a continuation to another worker or request.
- [x] Run the focused tests before and after implementation: `cargo test --offline --locked --lib prefill_continuation`. Verify the command actually selected the intended tests. Then run `cargo test --offline --locked`, `cargo fmt -- --check` and `cargo clippy --offline --locked --all-targets -- -D warnings`.
- [x] Record source identity, exact split positions, bitwise comparisons and limitations in [the acceptance matrix](../acceptance.md) and [handoff](../../PROGRESS.md). A local pass would cover same-request prefill only. Peer-prefix sharing, parking encrypted or serialized state, RNG/grammar resume, a public cancellation route and measured continuous batching require separate evidence.

**Integrated receipt (Mac).** The four focused tests passed in the main checkout; the full suite passed 127 library, 2 CLI and 2 integration tests, with 3 ignored by default. All-target Clippy, format and Linux-musl release cross-build passed. Logs and SHA-256 file list: `/local/private-path`, manifest `378a94dfe31452cd0d413fc6e823c4b41dc121ff5f3929609c18197f137a6229`. A disposable negative control swapped only the last two prompt IDs on resume from position 4, preserving the number of charged steps. The exact split test failed on logit 0 (exit 101; `split-negative.log`); the integrated sources still match the manifest. The 32-token production loop stays on its original worker. Worker-to-worker transfer, quota denial and cancellation were exercised on the reduced fixture, not the original pack.
