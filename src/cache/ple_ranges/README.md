# Shared packed PLE ranges (CAC-01, LOD-04)

This internal candidate serves immutable packed bytes, not session state,
from one authorized backing per store. It uses the standard library. The
loader owns the capability and trust root; the transport adapter owns the
verified read and per-path telemetry. Neither the production graph nor a
route or selector is registered here.

- Construct one `RangeCache::new(source, budget, config)` per generation.
  Clone the cache for slots and the **same** `Budget` for generation
  rollover. Retire old stores explicitly before admitting a replacement
  if their unleased residents should be released. The effective key is
  the store's authenticated backing digest and packed layout, plus the
  checked absolute byte span. `Source::plan` runs before every hit/join,
  even when a containing span is resident. It must reject foreign ranges
  and keep each requested fill bounded. The adapter must bind pack
  revision, shard, authenticated footer/geometry, and layout together.
- Submit `demand` or `prefetch`; a separate owner drains `next_fill` and
  runs each `Fill`. `next_fill` can also fail queued demands before
  returning `None`; `None` does not mean all issued work has finished.
  Queue depth is bounded by flights, not by waiters for a shared fill.
  A queued prefetch joined by demand runs as demand. Demand may reclaim
  unleased LRU entries or receive typed queue/budget denial. Prefetch
  cannot evict, may not spend demand headroom, and pauses under pressure.
  The outer scheduler decides when to resume. Issued synchronous I/O
  drains; it is not forcibly preempted. Adjacent rows can be submitted as
  one authorized span. Covered requests get exact borrowed subranges,
  with no merge/copy allocation. Arbitrary partially overlapping ranges
  are not merged.
- A dispatch reserves padded exact destination, aligned workspace
  (including proofs, block expansion or bounce), and speculative
  byte-coverage bits **together** before allocating. The worker gets
  exclusive writable slices; the adapter must not allocate hidden data
  buffers or retain access after return. It reports fetched bytes even
  on error. After verification, the workspace is freed/refunded before
  publication. On failure no bytes are published; on success the
  destination itself becomes immutable, not a second copy. A waiter can
  be dropped before a blocking wait, or taken when `is_ready` is true.
  Do not block the only dispatcher in `wait`. A cancel-aware async
  driver, wait/deadline correlation, and request scheduling are external.
- Live waiters, leases and `CompletionHold` prevent reclaim of the
  buffer. A completion hold refers to the same allocation; the actual
  backend must hold it until the consumer event signals. There is no
  physical pin, DMA test, or uncharged pin/copy API. This is a hard
  logical buffer-byte cap, not malloc overhead, metadata, stack control
  state, address-space size, reclaimable OS file pages or RSS. CPU
  decoded activations are graph scratch, not packed PLE residency.
- Stats count admitted demand bytes (including later cancellations or
  budget denials), delivered lease bytes, and explicit bytes returned
  by the read API (including failed reads). Prefetch useful counts
  distinct packed bytes leased out, unused counts the remainder once
  a published allocation dies. Overfetch is explicit fetched minus
  packed span bytes for a published prefetch, floored at zero.
  Unpublished speculative traffic is counted separately in
  `prefetch_discarded_fetch`, not in overfetch or retained-unused.
  Demand traffic, per-route attempt/fallback, proof/data split,
  time/latency and physical device counters are not inferred.

From the checkout root in private scratch:

```sh
export CARGO_BUILD_JOBS=1
scratch=$(mktemp -d)
export PLE_CACHE_SCRATCH="$scratch"
rustfmt --edition 2024 --check src/cache/ple_ranges/mod.rs
rustc --edition=2024 -D warnings --test src/cache/ple_ranges/mod.rs -o "$scratch/cache-tests"
"$scratch/cache-tests" --nocapture
```

The fixture generates a 4,096-byte ordinary file as a stand-in for
packed data and uses read-only positional I/O. It tests authorized joined
demand, byte-exact adjacent/hot ranges, staging refund, pressure,
completion holds, rollover, actual short I/O, and retirement. It has
no production integration, authenticated restart, mmap, direct I/O,
physical measurements or route qualification. These remain open under
the [full acceptance gate](../../../modules/loader/README.md#disk-backed-ple-acceptance).
