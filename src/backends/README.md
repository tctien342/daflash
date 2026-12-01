# Optional backend inventory candidate

This directory implements the host-side inventory and eligibility slice of
[DEV-01, DEV-04 and DEV-05](../../modules/backends/README.md). It is not
registered in the CPU library or binary. The isolated `backend_inventory`
and `q5_down` test targets use this inventory; there is no serving selector.

- An `InventorySource` describes a coherent snapshot for its backend with
  `count` and `describe`. It can report an unavailable, incompatible, out-of-memory,
  or lost driver/device. More than 16 reported devices rejects that backend
  before reading records; another backend can still be read. Each record may
  advertise 1–8 exact, well-formed packed matvec variants with valid tensor byte
  geometry. An invalid list makes that record ineligible without hiding other
  records. The inventory copies only bounded metadata; native handles and
  buffers stay with their owner.
- UUIDs are 16 bytes in native API UUID order (not driver UUIDs). Nil UUIDs and
  out-of-range PCI fields are unknown. PCI evidence requires all four fields:
  a 16-bit domain, 8-bit bus, device 0–31 and function 0–7. A match on either
  field correlates records transitively. A field with contradictory claims
  within a group is not evidence of separation. Retain at most one usable
  route per group; retain two groups only when they disagree on a known
  UUID or PCI address. Prefer comparable identity evidence over wholly
  ambiguous reports, then CUDA, then identity completeness, identity order,
  and ordinal. These rules can under-offer devices (for example, on one
  shared PCI address); they are not scheduling policy or a partitioning
  contract. The selected route carries only its own capability and memory
  classification; there is no VRAM reservation or shared-host accounting here.
- `Inventory::check` is side-effect-free. Check the latest snapshot for a
  retained backend/ordinal and generation, then exact dtype, input width,
  row count and numerical contract. Capabilities refer to packed contiguous
  weight rows, not to a graph or shape/dtype range. Issues report dropped
  aliases or ambiguous routes and flag conflicting identity claims, including
  on a retained route. Errors are local to an inventory record or backend;
  an unavailable route does not prevent CPU execution.
- A route handle is advisory and scoped to the adapter owner's lifetime. The
  owner must not recycle a generation for an ordinal on replacement or loss
  and must validate it against live state before touching any resource.
  Snapshot checks do not pin a generation, manage queues, or authorize an
  allocation or replay. The inventory itself neither loads nor calls a driver;
  the opt-in CUDA adapter owns the Driver and native handles.

Verify with `cargo test --offline --locked --test backend_inventory`. Fixtures
cover bounded enumeration, distinct and aliased devices, conflicts and unknown
identity, per-route eligibility, errors and stale generations. The CPU fallback
fixture calls the existing scalar packed-row kernel on synthetic data; it does
not exercise runtime routing. See [CUDA packed projections](cuda/README.md)
for the opt-in real-device check and its limits.
