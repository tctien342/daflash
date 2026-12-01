# Internal PLE-only pack acquisition

**Contracts:** LOD-02/04, CAC-01. `disk_ple` is linked only for library tests. Ordinary `QfnPack::open`, inspect, eval and serve are unchanged.

A trusted caller identifies one PLE-only entry in an ordered manifest of original shard lengths and digests and supplies its separately trusted imported footer pin. The candidate checks cache-independent snapshot bytes, reopens that backing first, checks the authenticated original revision, split and tensor descriptor, then takes ordinary snapshots of companion shards only. All indices must pass the split validator and the caller's model schema check. A mixed, missing, mismatched or corrupt PLE shard is not eligible for snapshot fallback. The PLE table is deliberately absent from generic tensor lookup.

The acquired pack is consumed to install one cache on a shared budget. The CPU sees only callback-scoped leased row bytes. Its binder and charged session share the same pack geometry and cache; a dispatcher outside the graph owns cache fill progress. The Merkle adapter authenticates buffered reads, not file immutability. No new public loading or storage policy is introduced.

Run `cargo test --offline --locked --lib cpu::ple_source_tests -- --nocapture` after linking the backing, I/O and cache candidates. See the [CPU fixture](../cpu/ple_source_tests/README.md) for what this does not qualify.
