# CPU-to-wire cancellation fixtures

`fin.rs` runs in test builds on macOS and Linux. The retained Linux x86_64 check ran the unchanged single-slot and four-slot fixtures. It uses the parent fixture’s in-process HTTP server, verified reduced graph, byte budget and one-slot pool. The existing prefill observer holds a granted step on bounded channels. A read-only slot marker checks the detached request’s epoch and sequence; waiting for retirement does not hold the pool mutex. The assertions cover role-only EOF, a private late CPU commit, pre-drain HTTP 429 and the first fresh submission after drain. No serving API or release behavior changes.

`survivors.rs` uses the same observer, server and assertions with four slots and one byte ledger. It checks a fifth POST is rejected for lack of a slot, then replaces one cancelled request while three peers remain live. Each peer’s original socket must deliver its own tokens and usage. A separate direct CPU control for each prompt checks the output; it is not a separate numerical backend.

Run `cargo test --offline --locked --lib serving::cpu_wire_tests -- --nocapture`. See the [receipt and limits](../../../docs/evidence/reduced-cpu-wire/README.md#fin-and-reuse-of-a-single-slot).
