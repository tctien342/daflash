# CPU execution and NUMA placement

Contracts: DEV-01, DEV-02, CAC-01/02 and SCH-03/06. See [NUMA execution](../../../docs/cpu-numa.md).

`CpuExecution` is a session-bound worker and weight-plan handle, not a process-global option.
A conventional CPU bind stays serial; a caller opts in with an immutable execution handle.
A pool owns its own affinity-pinned workers. Cancellation never lets a job borrow a dead
caller frame: a dispatched job owns its input, its retained tensor mapping and its output
chunk. Callers join and check all chunks before concatenating in row order. The enclosing
CPU step retains its existing staged frontier and does not commit on a failed chunk.

Dense execution prepares the same activation once and uses the same row dot as the serial
path. Splitting changes row scheduling only. Small projections remain on the caller. A
single requested node requires no page-placement operation. Do not interpret intended
placement as verified residency or change CPU runtime defaults based on unchecked affinity.
Test with `cargo test --offline --locked --lib cpu::numa` and the pinned 12-position identity fixture.
