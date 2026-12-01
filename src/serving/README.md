# Charged CPU sessions

**Contracts:** SCH-03, SCH-06, SLT-03, SLT-04; prerequisite for CAC-03 and CAC-04.

The [Chat caller](../serving.rs) renders the prompt and validates the context before reserving anything. `CpuAdmission::reserve` captures a validated `Arc<QfnPack>` and charges the engine's shared CPU state budget for position zero. Only this admission can bind that pack. When submission fails, dropping it returns the bytes. When submission succeeds, the worker binds the graph inside a synchronous slot grant. The startup canary uses the same session API without a slot.

`ChargedCpu::step(id)` grows the unique reservation from the bound graph's actual position before consuming a token. The state is dropped before the permit, including on unwind. A failed bind holds the charge in its error until the synchronous result drains. Moving the session does not recharge it or release its bytes; it transfers no published output, tokenizer state, request authorization or slot ownership. It does not serialize a checkpoint or by itself enable reuse across requests.

[Partial prefill](prefill.rs) moves the rendered prompt and charged executor into a single cursor. `Prefill::advance` derives its next slice from the graph's committed position. Every ID goes through its own synchronous slot grant; an unfinished chunk retains no logits and emits no deltas. Only the last prompt token's actual logits enter decode. Production advances chunks of at most 32 on the same worker; this is not a shared run queue. Run `cargo test --offline --locked --lib prefill_continuation` for split, denial, cancellation and boundary cases.

`generate_after_bind` is the shared boundary for production and the [reduced CPU wire fixture](cpu_wire_tests.rs). The fixture replaces admission and rendering but exercises the same prefill, greedy, materialization and publication loop over a real socket. Run `cargo test --offline --locked --lib serving::cpu_wire_tests` for committed-token delivery, quota denial and (on Mac) FIN during a granted prefill step followed by clean readmission.

Run `cargo test --offline --locked --lib charged_` for local reduced-graph handoff, cancellation and teardown fixtures. The [handoff test](../cpu/charged_session_tests.rs) resumes on a different worker after the source/config handles are gone, denies competing admission until release, and compares successor logits with uninterrupted execution. These are logical byte charges, not RSS or a physical multi-slot serving qualification.

The [internal checkpoint proof](session/README.md) is linked only in the library test target. It restores an authorized CPU frontier with its decision row and uses the real byte ledger and slot grants. The release serving route has no checkpoint caller.
