# Log-store catalog

[OPS-02](../../../modules/recovery-telemetry/README.md).
The library test target exercises one transition, `DeletePending -> Absent`.
There is no filesystem, disk writer, configuration or release caller.

`catalog.rs` reads the selected, authenticated inventory, with a charge for every
verified entry and an explicit unknown if a root or charge cannot be verified.
The future writer owns both catalog publication and the native proof: exact
store, base generation, enrolled root, owned name and pending intent; absence
under that intent; successful root barrier. The pure planner compares these
facts, does not produce them, and cannot choose a different reclaim candidate.

The returned candidate removes only that intent. Confirmation requires a
separate verified observation of the exact successor through `CURRENT`,
including the publication/reopen barriers and revalidation. Tests construct
this observation explicitly; no native constructor or catalog-to-proof
conversion exists. A wrong or absent confirmation is not credit; keep the last
confirmed charge or expose usage as unavailable. Derive usage from the
verified inventory, never from a separate persisted credit. This layer does not choose a victim, implement
append/seal/framing, or decide Darwin volume and durability primitives. Cap
changes and unknown-root behavior are unchanged.

Focused check: `cargo test --offline --locked --lib telemetry::log_store::catalog::`.
Integrated test-target check: `cargo test --offline --locked --lib telemetry::`.
