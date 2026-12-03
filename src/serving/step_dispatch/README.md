# CPU wave execution

The [dispatcher](../step_dispatch.rs) converts the scheduler's row plan into
causal waves. Each wave lends at most one exclusive graph reference per
session with its expected position, input ID and whether to retain logits.
The model executor validates the wave's frontiers before starting it, joins
every admitted row, and returns outcomes in input order. It has no slot
or response authority. The fallback uses one caller per row, not a job on
the same CPU worker pool that the row will join.

The dispatcher does not start a failed slot's suffix. It keeps each slot's
state charge through the synchronous join, then retires the grant or drops
the session. An already-running row may advance a detached session; its
result cannot publish or be applied to a new epoch.

`cargo test --offline --locked --lib step_dispatch` exercises failure of
one prefill row, credit exhaustion and return, and detachment during a
granted wave on reduced CPU graphs.
