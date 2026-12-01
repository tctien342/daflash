# Reduced CPU slot observer

`slot_adapter.rs` runs a real `SlotPool` and `SlotWriter` with the existing
reduced charged CPU job. The adapter supplies capture-local lease and attempt
IDs because the channel's owner and reservation are private. It records
success only after the real call returns successfully and records an ack
call only after local delivery to the one-item test collector. Worker gates
give a known event order and teardown joins the worker before recording
retirement.

The fixture cancels both inside a granted step and after accepted compute
but before publish. Both privately advance the graph; only the latter has
an observed compute commit. Neither publishes, obtains another grant, or
allows early readmission. A separate run delivers two real deltas, leaves the
second unacknowledged, and rejects an invalid-token CPU attempt without moving
the graph frontier. The workers release their logical byte charges.

Run `cargo test --locked --offline --lib telemetry::tests::slot_adapter`.
Stale and duplicate callback injection is exercised in the offline reducer;
the existing [slot tests](../../slots/tests.rs) check actual channel identities.
No production instrumentation or wire connection is used.
