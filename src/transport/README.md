# Bounded host transfers

This internal candidate performs a CPU byte copy from immutable host backing
into private staging. The staging allocation is itself the read-only
destination once the fence signals; there is no second copy or write into a
caller-owned destination buffer. The module uses the Rust standard library.
It has no serving, cache, device or simulator caller. Test-only registration
does not enable a route.

## Identity and ownership

- `HostTransfers::request(key, &source)` checks a nonempty source range against
  the actual `Arc<Vec<u8>>` and checks the destination offset plus length for
  overflow. The destination offset identifies the range represented by the
  resulting lease; indices into the returned slice start at zero. There is no
  existing destination allocation to size-check. The caller assigns the model
  or object revision and stable domain, allocation, generation and layout
  identifiers at both endpoints. The key also contains both byte offsets
  and their common length. This copy neither interprets nor converts layouts.
- An exact pending or still-leased ready match joins the same result. A join
  must present the same immutable source backing, not just a matching
  descriptor. A different backing under a live key is a source conflict.
  The caller must not relabel changed bytes with an old identity. Transport
  does not verify model provenance or maintain a generation registry.
- The owner alone admits and signals. A new fill returns an opaque fence and
  a reader lease; a joined fill returns only a reader lease. The pending
  owner holds the source and its private staging even when every reader drops.
  Consumers can poll or wait on a lease. Do not block the only thread that
  drives the owner. A borrowed slice cannot outlive its lease.
- The owner calls `signal(fence, Ok(()))` to copy the validated range and
  publish exactly one immutable result. Publication follows the copy and the
  release of the producer's source reference. The signal reports the actual
  number of bytes copied. `signal(fence, Err(error))` drops the buffers before
  publishing the same scoped error to all leases. Retry is a new request;
  transport does not enqueue or retry work. Owner drop fails pending fills
  and does not revoke ready leases.
- The fence identifies a particular flight, not just its key or endpoint
  generations. Retaining a fence does not retain data. Duplicate, foreign and
  retired-flight signals have no effect on a newer fill, including a retry
  with the exact same key. When a pending generation is retired, its owner
  signals `GenerationRetired` before replacing it. Distinct live generations
  otherwise remain independent. In the host path only the owner ever touches
  mutable staging, so that terminal failure is a safe drain. This rule is not
  a definition of how to drain a real asynchronous device.

## Bounds and verification

The fixed allowance charges the destination payload before allocation. Denial
returns the needed and available byte counts without queueing or acquiring
source ownership. Allocation failure returns the charge. Success keeps the
charge in the same allocation until the last lease drops, including leases
which outlive the owner. Failed or orphaned fills release it at completion.
Ready lookup keeps weak references only and prunes expired entries before
admitting a new fill. The allowance is for logically owned staging bytes:
existing source backing, metadata, client tokens and allocator overhead
are not charged. It is neither an RSS limit nor a NUMA/pinning policy.

Run `CARGO_BUILD_JOBS=1 cargo test --offline --locked --lib transport::`.

Scope within the [transport](../../modules/transport/README.md) and
[cache](../../modules/cache/README.md) contracts:

| Contract | Evidence here | Still outside this target |
| --- | --- | --- |
| XFR-02 | Host-only path; no probe, mapping or VRAM access | ReBAR permission/aperture and NUMA/hardware evidence |
| XFR-03 | Checked real host copy and deterministic success/failure fence before publication | D2H/H2D, both hop reservations, coherency and mixed-vendor interoperability |
| XFR-04 | Full-key dedupe, exact byte counts/content, cancellation, common failure, retry and duplicate/stale/foreign fences | Scheduler priority policy, backend events and cache integration |
| XFR-05, CAC-01, CAC-02 | Deny before allocation, drain source, hold charge through final reader and refund on failure/exit | Pinned ring, mmap/cache eviction, device/CPU tiling, checkpoints, and cross-tier measurements |

The existing [simulator fixture](../../sim/README.md) covers logical
placement and slot reuse; it does not copy data. These tests do not establish
physical readiness, bandwidth, or numerical parity.
