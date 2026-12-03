# Ragged planner fixtures

[`tests.rs`](tests.rs) passes synthetic credit-ready slots and measured wave
widths to the [CPU planner](../ragged.rs). A virtual clock advances on each
joined wave. The tests check the ordered row plan, contiguous positions,
oldest-first prefill, the target over a 32K prompt, and decode priority when
mandatory rows exceed the budget. They need no model pack, actual clock,
executor or output channel; credit and graph retirement are tested in the
[dispatcher fixtures](../../serving/step_dispatch/README.md).

Run `cargo test --offline --locked --lib scheduler::ragged`.
