# Log-store accounting

[OPS-02](../../../modules/recovery-telemetry/README.md).
The library test target exercises `DeletePending -> Absent` and append admission
and accounting. There is no filesystem, disk writer, configuration or release caller.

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
verified inventory, never from a separate persisted credit. This layer does
not choose victims or change cap policy.

`append.rs` uses a private V1 fixture format: a 12-byte little-endian header
and a typed 24-byte lifecycle or 32-byte gap payload, for exact frames of
36 or 44 bytes. It uses the same verified catalog for active extents, retained
closed and temporary files, and pending deletes. The sole simulated writer
holds one admission at a time and checks the exact catalog, active identity,
and offset before issuing the stored frame. Reservations do not change the
charge. A measured short append charges its full extent, including the torn
bytes, and fences further append. An unverified outcome leaves usage unknown
and also fences; this fixture has no reset or reopen operation. No candidate,
unlink, or absence alone authorizes byte credit.

The frame layout is not a release format. Native file identity, write outcome,
seal/recovery, platform barriers and durability are outside this cut.

Focused check: `cargo test --offline --locked --no-default-features --lib telemetry::log_store::append::tests::versioned_frame_append_preserves_verified_byte_charge -- --exact`.
Integrated test-target check: `cargo test --offline --locked --no-default-features --lib telemetry::`.
