# Charged CPU sessions

**Contracts:** [scheduler](../../modules/scheduler/README.md) (SCH), [slots](../../modules/slots/README.md) (SLT), [loader](../../modules/loader/README.md) (LOD-01, LOD-03) and [protocols](../../modules/protocols/README.md). This page describes the implementation; the contracts above are the specification.

**Contracts:** SCH-03, SCH-06, SLT-03, SLT-04; prerequisite for CAC-03 and CAC-04.

The [Chat caller](../serving.rs) renders the prompt and validates the context before reserving anything. `CpuAdmission::reserve` captures a validated `Arc<QfnPack>` and charges the engine's shared CPU state budget for position zero. Only this admission can bind that pack. When submission fails, dropping it returns the bytes. When submission succeeds, the worker binds the graph inside a synchronous slot grant. The startup canary uses the same session API without a slot.

`ChargedCpu::step(id)` grows the unique reservation from the bound graph's actual position before consuming a token. The state is dropped before the permit, including on unwind. A failed bind holds the charge in its error until the synchronous result drains. Moving the session does not recharge it or release its bytes; it transfers no published output, tokenizer state, request authorization or slot ownership. It does not serialize a checkpoint or by itself enable reuse across requests.

[Partial prefill](prefill.rs) moves the rendered prompt and charged executor into a single cursor. `Prefill::advance` derives its next slice from the graph's committed position. Every ID goes through its own synchronous slot grant; an unfinished chunk retains no logits and emits no deltas. Only the last prompt token's actual logits enter decode. This cursor drives the blocking callers, not the QFN plain-text dispatcher. Run `cargo test --offline --locked --lib prefill_continuation` for split, denial, cancellation and boundary cases.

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

## Opt-in hybrid route

On Linux x86-64, `serve --gpu-experts` selects the eval CUDA expert path and
requires an effective slot count of one. The `DAFLASH_EXPERT_*`,
`DAFLASH_QSA_*`, `DAFLASH_GDN_*` and `DAFLASH_HC_*` options are the same as in
eval. The CUDA Driver is opened dynamically. The hybrid backend uses a serial
host graph unless `--cpu-threads` selects a pool.

The startup YAML can opt in without `--gpu-experts`:

```yaml
gpu:
  hybrid:
    cubin_dir: /absolute/path/to/cubins
```

The directory supplies `qsa.cubin`, `gdn.cubin`, `hc.cubin`, `experts.cubin`
and `head_q6_v2.cubin`. The preset selects full QSA, all QSA/GDN layers, HC,
GPU0 head, and device misses with batched prepared experts, arena storage and
host combine. Explicit legacy environment values override the corresponding
settings or image paths. Set `DAFLASH_EXPERT_BATCH=0` to disable the preset's
expert batching. If batching stays on, overrides must retain prepared
projection, arena storage and device misses. This batching is within a single
token step, not across requests. The preset defaults to one slot when the slot limit
is omitted. An explicit effective limit other than one is rejected before
startup. With neither the preset nor the CLI opt-in, the CPU route ignores
GPU environment settings.

The YAML preset enables pressure-aware dense chunks of 32 tokens. When
the rendered prompt has 512–2048 tokens and leaves room to decode, it uses
layer-major prefill with a mixer tile of 512 instead. The chunk path retains
its expert arenas; the layer-major path retires its prompt arenas and opens
empty stock decode arenas. Both pass the last prompt logits and the settled
frontier to the ordinary text/tool decode loop under the existing slot
ownership. Cancellation discards the result of in-flight work when it returns,
and failures never retry on a mutated graph. Prompts beyond 2048 tokens
choose scalar prefill before graph open, subject to the same serving context
limit. Within the inherited dense preset, set `DAFLASH_SERVE_LAYER_PREFILL_MIN`
to 0 to use chunks for all eligible prompts, or to 512 or 1024 to set the
layer-major threshold. Explicit dense and chunk-width overrides retain their
previous routes.

Set `DAFLASH_HYBRID_PREFILL=0` or `DAFLASH_DENSE_PREFILL=0` to restore scalar
prefill. Set `DAFLASH_HYBRID_PREFILL` to 2–512 to override the chunk width when
dense mode is enabled. Legacy `--gpu-experts` without a preset requires both a
width and `DAFLASH_DENSE_PREFILL=1` to opt in. Dense prefill requires all GDN
and full QSA layers, HC, GPU0 head and batched prepared experts. An incompatible
legacy GPU override drops the inherited prefill default; an explicit dense
request with missing prerequisites fails before opening CUDA. The cubins must
include the dense prefill entries.

The startup canary evaluates one input through the requested GPU graph before
readiness.
Each admitted request opens its own graph and device contexts on its slot worker,
then closes them before terminal publication. It uses the same tokenizer, greedy
output loop, slot cancellation and CPU state ledger as the blocking CPU route.
There is no cross-request GPU residency reuse. The serve context bounds device
frontier capacity; the CPU state ledger does not measure or reserve VRAM. Device
initialization and prompt prefill count towards request latency.

## CPU text dispatch

The [dispatcher](step_dispatch.rs) starts after the QFN canary. Each
accepted request already owns a slot and its initial charge. Only the
dispatcher advances that session or publishes its output. It lends distinct
charged graphs to joined CPU waves and retires token output with the
corresponding slot grant. The slot's reader can return credit, detach or
acknowledge the terminal receipt without waiting for model work. The
dispatcher checks the frontier again before issuing each causal row.

The dispatcher and the blocking loop share greedy decision and token
materialization. The [reduced CPU wire fixture](cpu_wire_tests.rs) runs
the blocking loop over a real socket. Run
`cargo test --offline --locked --lib step_dispatch` for reduced-graph
ragged dispatch, or `cargo test --offline --locked --lib serving::cpu_wire_tests`
for blocking-path delivery, quota denial and (on Mac) FIN followed by
readmission.

Run `cargo test --offline --locked --lib charged_` for local reduced-graph handoff, cancellation and teardown fixtures. The [handoff test](../cpu/charged_session_tests.rs) resumes on a different worker after the source/config handles are gone, denies competing admission until release, and compares successor logits with uninterrupted execution. These are logical byte charges, not RSS or a physical multi-slot serving qualification.

The [internal checkpoint proof](session/README.md) is linked only in the library test target. It restores an authorized CPU frontier with its decision row and uses the real byte ledger and slot grants. The release serving route has no checkpoint caller.
