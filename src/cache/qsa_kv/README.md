# Host block store for streamed QSA K/V (CAC-07)

Implementation notes for the host tier of [CAC-07](../../../modules/cache/README.md).
`Store` keeps the full-history K and V of the Qwen4 route's ten sparse-attention
layers ([MOD-05](../../../docs/qwen4.md#streaming-qsa-kv-cac-07-required-for-this-route))
as opaque BF16 blocks: bytes are copied verbatim and never interpreted, so a
block read back carries the values the writer stored, NaN payloads and signed
zeros included.

## How it behaves

- One `Store` per pool, `&mut` access, no interior locking. `pool_tokens`
  defaults to 1,048,576 and may be configured up to 4,194,304; `ram_budget`
  defaults to 32 GiB and may be zero. A full default pool is 20 GiB of payload
  (1,048,576 tokens × 10 layers × 2,048 B per token) before each slot's tail
  padding. That figure is not a capacity guarantee: the configured budget and
  the lock decide what is storable.
- `admit` reserves pool tokens and mints a slot handle. A handle is valid only
  in the store that minted it and is never reissued, so a released handle stays
  rejected. `release` purges the slot's blocks, recycles their cells and refunds
  its tokens.
- A block groups four tokens of one layer at 2,048 B per token. The grouping is
  this store's own, so a caller may read any set of published blocks in any
  order. The last block of a slot is short, and the padding that fills its cell
  is neither returned nor charged to the token reservation.
- Blocks are write-once. An unpublished key, a wrong length, an out-of-range
  layer or block, an unadmitted slot and an update of a published block are all
  refused before a byte is copied or returned.
- `pack_selected` turns one bounded selection into the two contiguous planes a
  device ring reads: the K plane first, then the V plane, each at 1,024 B per
  selected token as BF16 `[selected][2][256]`, so a 2,048-token selection is one
  4 MiB span. `ids` are absolute token indices in the caller's order with
  duplicates kept; the planes carry exactly that sequence. It borrows published
  blocks instead of copying them out one at a time, never returns the padding of
  a short block, and refuses an over-budget selection, an unadmitted token, an
  unpublished block, a wrong extent and an out-of-range layer before a byte of
  `dst` changes.

## Residency and failure

Reserved tokens are a logical reservation, not pages, locked memory or RSS:
`admit` maps nothing. Slabs of at most 2 MiB are mapped page-aligned and locked
on demand, their cells are recycled after a release, and `stats().locked_bytes`
never exceeds `ram_budget`. A capacity or lock failure is raised before
publication, so the refused block holds no cell and every block published
earlier stays readable. Unlocked pages are never reported as pinned. First touch
belongs to the writing caller: there is no NUMA placement and no CUDA
registration.

## Boundary

No disk tier, eviction, promotion, prefix sharing, restart, device ring
(XFR-05), scheduler or model caller, and no measurement. This is the host block
store, not the causal tail path. Built for Linux x86-64, where the slab
arithmetic matches 4 KiB pages. `pack_selected` fills a host buffer the caller
owns; the pinned bounce, the copy into a ring, the device context and every
device-side lifetime belong to `src/backends/cuda/qwen4_kv.rs`.

## Provenance

The block and cell accounting follows the elastic KV arena in Basalt
8471072850205167958f474f5898f1a5fb8d8902
`src/models/qwen4exp/decode/kv_arena.cpp` (`page_bytes`, `page_cells`, `need`).
No Basalt source is copied: that file and the `pinned.cu`, `staged_copy.cpp` and
`vmm.cpp` behind it are CUDA virtual-memory management, pinned registration and
peer staging, and its `conversation_store.cpp` container serves checkpoint
chains (CAC-05) rather than fixed reusable K/V cells.

## Verification

```sh
cargo test --offline --locked --lib qsa_kv
```

Four fixtures: opaque bit patterns across two slots and layers, including short
tails and one nonsequential selection; both admission limits with release and
handle non-reuse; a two-cell budget where the refusal keeps old bytes bitwise
and the released cells are reused; and a packed selection with a repeat and a
reversal that checks both planes bitwise and every refusal against untouched
output. No throughput, PCIe, resident-set or device figure is claimed.
