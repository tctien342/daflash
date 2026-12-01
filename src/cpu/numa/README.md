# CPU execution and NUMA placement

Contracts: DEV-01, DEV-02, CAC-01/02 and SCH-03/06. See [NUMA execution](../../../docs/cpu-numa.md).

`CpuExecution` owns worker groups, not the pack or sequence frontier. It is shared
explicitly by the caller; `QfnCpu::new` stays serial. `QfnCpu::with_execution` opts
in to pinned workers over the original immutable mapping without moving weights.
A pool owns its own affinity-pinned workers. Cancellation never lets a job borrow a dead
caller frame: a dispatched job owns its input, its retained tensor mapping and its output
chunk. Callers join and check all chunks before concatenating in row order. The enclosing
CPU step retains its existing staged frontier and does not commit on a failed chunk.

Dense execution prepares the same activation once and uses the same row dot as the
serial path. In an unplaced run, small projections remain on the caller. Routed
expert jobs execute complete gate, up and down planes without nested dispatch.
The caller folds individual results in serial top-K order, then adds the shared
expert. Order within a pool or across pools cannot change the reduction order.

For explicit physical homing, build a `HomingPlan` from the validated pack,
per-node bandwidth and caller-admitted memory budgets. It assigns whole expert
triples and disjoint dense row ranges. `place` copies the assigned bytes into
fresh, node-bound, read-only arenas and checks every page. It does not migrate
shared pages or change task memory policy. The token and PLE gather tables and
startup vectors remain mapped; a routed layer limit leaves later expert triples
on the original mapping. Do not infer per-token local reads from total arena
residency or treat partial placement as full placement.

`CpuExecution::on_nodes` checks the actual node/CPU membership and caller mask.
`QfnCpu::with_homed_execution` accepts only pools matching the exact ordered node
IDs of the layout. A single node uses one pool with no placement operation.
Arena allocation, policy or residency failures return an error before a layout
can be bound. Upper-level admission must check node capacity and cgroup
headroom before allocating, and keep those allocations charged while sessions
hold them. Repeat the residency query around timed cells.

Run `cargo test --offline --locked --lib cpu::numa` and the pinned 12-position
identity fixture. Use the probe's verified cells, not theoretical channel rates,
for the measured-bandwidth policy.
