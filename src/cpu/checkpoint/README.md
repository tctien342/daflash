# Internal CPU checkpoint proof

**Contracts:** CAC-03/04, SLT-03, SCH-03 (bounded RAM proof only).

[`../checkpoint.rs`](../checkpoint.rs) validates and copies the typed CPU frontier using a reservation from the real scheduler ledger. Only the owning session may authorize access and establish that the prefix and decision row came from the same committed step. The CPU component does not implement lookup, publication or slot policy.

The library test target alone links the checkpoint implementation. `instrumentation.rs` counts operations on the calling thread and can pause or fail after copying a nonempty destination buffer. `tests.rs` binds the real scalar graph to synthetic mapped weights, checks exact row bits against uninterrupted execution, and exercises denial and partial-copy cleanup. Run `cargo test --offline --locked --lib cpu::checkpoint::tests`.
