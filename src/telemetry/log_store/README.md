# Log-store accounting

[OPS-02](../../../modules/recovery-telemetry/README.md).
The library test target exercises `DeletePending -> Absent` and append admission
and accounting. Unix fixtures use private files. There is no production
filesystem adapter, disk writer, configuration or release caller.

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

The frame layout is not a release format. No native catalog, seal/recovery,
platform barrier or durability is qualified.

The Unix unit-test witness in `append/file.rs` binds one newly created regular
file to a fixture segment by descriptor device/inode. It uses the existing
admission and settlement states, checks the bound descriptor's extent just
before one positional write without append mode, and verifies that rename
cannot redirect that write to a replacement name. This is single-writer
fixture evidence, not an atomic extent-and-write operation. The short case
submits one strict frame prefix deliberately; it is not a kernel short-write
claim. Full extent without a completion acknowledgment stays fenced.

File witness: `cargo test --offline --locked --no-default-features --lib telemetry::log_store::append::file::descriptor_local_append_respects_ticket_and_fence -- --exact`.

`append/file/reopen.rs` inspects one old Active file in a private Unix fixture.
The fixture closes the only writable descriptor, retaining a pinned directory
and read-only inode anchor. Reopen is read-only, relative to that directory,
and refuses links, nonregular or substituted files, and a failed identity or
extent recheck. It must observe EOF within a byte budget before classifying a
structural frame prefix. The catalog charges the entire measured extent,
including a tail. This fixture cannot authenticate `CURRENT`, resume append,
infer a seal, or establish restart or durability behavior.

Reopen witness: `cargo test --offline --locked --no-default-features --lib telemetry::log_store::append::file::reopen::old_active_reopen_measures_only_the_bound_inode -- --exact`.

Focused check: `cargo test --offline --locked --no-default-features --lib telemetry::log_store::append::tests::versioned_frame_append_preserves_verified_byte_charge -- --exact`.
Integrated test-target check: `cargo test --offline --locked --no-default-features --lib telemetry::`.
