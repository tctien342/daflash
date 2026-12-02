# Charged CPU sessions

**Contracts:** SCH-03, SCH-06, SLT-03, SLT-04; prerequisite for CAC-03 and CAC-04.

The [Chat caller](../serving.rs) renders the prompt and validates the context before reserving anything. `CpuAdmission::reserve` captures a validated `Arc<QfnPack>` and charges the engine's shared CPU state budget for position zero. Only this admission can bind that pack. When submission fails, dropping it returns the bytes. When submission succeeds, the worker binds the graph inside a synchronous slot grant. The startup canary uses the same session API without a slot.

`ChargedCpu::step(id)` grows the unique reservation from the bound graph's actual position before consuming a token. The state is dropped before the permit, including on unwind. A failed bind holds the charge in its error until the synchronous result drains. Moving the session does not recharge it or release its bytes; it transfers no published output, tokenizer state, request authorization or slot ownership. It does not serialize a checkpoint or by itself enable reuse across requests.

[Partial prefill](prefill.rs) moves the rendered prompt and charged executor into a single cursor. `Prefill::advance` derives its next slice from the graph's committed position. Every ID goes through its own synchronous slot grant; an unfinished chunk retains no logits and emits no deltas. Only the last prompt token's actual logits enter decode. Production advances chunks of at most 32 on the same worker; this is not a shared run queue. Run `cargo test --offline --locked --lib prefill_continuation` for split, denial, cancellation and boundary cases.

## CPU execution pools

[`CpuSelection`](cpu_pools.rs) is the one CPU-execution choice. With neither
`--cpu-threads` nor `--numa-policy` the CPU route takes `Auto`: every CPU in the
affinity-intersected topology, local when one NUMA node can run work and spread
over the executable nodes otherwise; one runnable CPU, or a platform with no
topology to read, stays serial. `--cpu-threads 1` is `Serial` and reads no
topology, so a policy beside it is inert. An explicit `N >= 2` is a
`CpuPoolConfig`: the startup worker builds it once with
[`CpuPoolConfig::build`](cpu_pools.rs), keeps the single `Arc<CpuExecution>` in the
coordinator and binds the canary and every session through
`QfnCpu::with_execution`. `local` takes the lowest node whose allowed CPUs can
hold every thread, `spread` deals threads round robin over the allowed nodes in
ascending order; both read this process's effective affinity, and a count the
mask cannot cover, a policy without a count or an explicit GPU/CPU mix is refused
rather than replaced. An automatic selection that this host cannot discover or
pin fails startup; it never serves serial behind the listener that is already
answering. `eval` makes the same choice, except that the GPU-expert and QSA/GDN
mixer routes build no pool when the flag is absent. No arena, homing plan,
migration or bandwidth probe is part of this path. `/v1/engine/stats` publishes
the groups actually pinned under `devices.cpu.execution`.

`generate_after_bind` is the shared boundary for production and the [reduced CPU wire fixture](cpu_wire_tests.rs). The fixture replaces admission and rendering but exercises the same prefill, greedy, materialization and publication loop over a real socket. Run `cargo test --offline --locked --lib serving::cpu_wire_tests` for committed-token delivery, quota denial and (on Mac) FIN during a granted prefill step followed by clean readmission.

Run `cargo test --offline --locked --lib charged_` for local reduced-graph handoff, cancellation and teardown fixtures. The [handoff test](../cpu/charged_session_tests.rs) resumes on a different worker after the source/config handles are gone, denies competing admission until release, and compares successor logits with uninterrupted execution. These are logical byte charges, not RSS or a physical multi-slot serving qualification.

The [internal checkpoint proof](session/README.md) is linked only in the library test target. It restores an authorized CPU frontier with its decision row and uses the real byte ledger and slot grants. The release serving route has no checkpoint caller.
