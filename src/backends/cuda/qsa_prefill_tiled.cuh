#pragma once

#include <stddef.h>
#include <stdint.h>

// R19 private prefill cut: page-tiled causal QSA attention over prompt
// positions.
//
// Source-only asset, standalone: this file and `qsa_prefill_tiled.cu` depend on
// no other DaFlash cut, so they are a second translation unit beside
// `qsa_full.cu` and add exactly one symbol. Nothing here allocates, uploads,
// launches or sequences; the owner stages every span, pins the launch and reads
// `status` after the settle, exactly like the per-position entries it replaces.
//
// ## What it replaces, and where it is used
//
// `qsa_full_device.rs::execute_chunk` runs, per position, Preprocess ->
// [Score if `(pos + 1) / kPool > kMaxPools`] -> Select -> the 1-row selected
// entry -> Gate. At 2048 positions the measured `cuda_qsa` phase is 20.17 s
// (`comparison.json` at 2048) and the fit `29.6 us * rows + 1.72e-7 * rows^2 / 2`
// per layer puts ~17.3 s of that in the 1-row attention launches: 2048 launches
// of 24 CTAs (or 6), each row re-reading its whole visible prefix. This entry is
// one launch per chunk with 16 CTAs per arena page, 2 rows and 12 query heads per
// CTA, one K/V tile load shared by both rows: 16x fewer launches and ~6x less
// shared-memory-fill traffic per cell-row.
//
// The owner arms it explicitly (`QsaDevice::arm_tiled_prefill`) and only the
// prompt-chunk path uses it. The scalar path, the per-position chunk path and
// every stock buffer stay exactly what they are.
//
// ## Supported span, and why the descriptor disappears
//
// `daflash_qsa_select_v1` keeps `min(blocks, kMaxPools)` complete pools in
// ascending pool order and then the `visible % kPool` incomplete tail, where
// `visible = pos + 1` and `blocks = visible / kPool`; it ranks only when
// `blocks > kMaxPools`. So `keep * kPool + tail == visible` for every
// `visible <= kPool * (kMaxPools + 1) = 2052`, i.e. `pos <= 2050`: below that
// boundary the selection *is* the causal prefix `0 .. visible - 1`, and the
// entry can read it without a `Row`/`Cell` list. 2048 is the last complete pool,
// 2049..2051 are an incomplete pool that no complete pool speaks for, and 2052 is
// the first position whose selection drops pools. `kSupportedVisible` is that
// boundary; a chunk that would cross it is served by the untouched per-position
// path instead, so no position ever attends a selection this entry cannot
// reproduce.
//
// ## Numeric contract
//
// This cut is deliberately **not** bit-identical to either selected variant: the
// game master accepts a non-bitwise prefill mixer when prompt-end KL and the T4
// G1 gate hold. It walks `daflash_qsa_selected_f32_online_v2`'s order -- 8-cell
// tiles from cell 0, one ordered 32-lane dot per cell, the same shuffle tree for
// `warp_score`, the same running peak and `alpha = exp(peak - next_peak)` rescale,
// the same `kAccumSlack` guards, the same final divide by mass -- so it is the
// same function of the same operands as that variant, and sharing a loaded tile
// between two rows changes staging, never a reduction order.
//
// Two declared differences from the per-position entries, both confined to the
// failure surface: a K/V amplitude failure in a shared tile refuses the CTA's row
// group instead of only the rows that would have read it, and the operand set is
// arithmetic rather than descriptor-validated (there is no descriptor; the
// structural bounds below are what remains).
//
// ## Geometry and status span
//
// Grid `page_count * kCtasPerPage` blocks of `kThreads` (12 warps: the twelve
// query heads of one KV head); the block index decomposes as
// `(page - page_first, kv_head, row group)`. Each CTA owns two consecutive rows of
// its page and one KV head, and keeps both rows' peak, mass and accumulator in
// registers.
//
// One status word per (position index, KV head, row group). The owner's chunk
// status span is `[batch * CHECK][batch * status_stride][encode word]` and this
// entry writes **16 words per position at the caller's `status_stride`**
// (`status_stride` is the selected variant's per-position status width, 24 for
// the ordinary variant), never past `positions * status_stride`. A stride below
// `kCtasPerPage` cannot hold the span and the launch is refused, so a session
// opened with the online variant's 6-word stride must not arm this cut.
// `kStatusNotRun` (0) is what a launch that did not match the pinned geometry
// leaves behind, so a refused launch reads as a failure.
//
// ## Fence and ownership
//
// The entry reads only cells the stream already published: a chunk's Preprocess
// launches order every K/V cell before this launch, and the launch boundary is
// the fence (the same rule the per-position loop relies on). Writes stay
// single-writer: one context row per CTA, one status word per (position, KV head,
// row group), and no cell, index row or descriptor is written at all.
namespace daflash::qsa_prefill_tiled {

// Pinned geometry of the QSA mixer (mirrors `qsa_selected_f32.cuh` and
// `qsa_device.rs`).
inline constexpr uint32_t kQHeads = 24;
inline constexpr uint32_t kKvHeads = 2;
inline constexpr uint32_t kHeadWidth = 256;
inline constexpr uint32_t kHeadsPerKv = kQHeads / kKvHeads;
inline constexpr uint32_t kRowWords = kQHeads * kHeadWidth;
inline constexpr uint32_t kKvCellWords = kKvHeads * kHeadWidth;
inline constexpr uint32_t kPool = 4;
inline constexpr uint32_t kMaxPools = 512;
inline constexpr uint32_t kMaxSelected = kPool * kMaxPools + kPool - 1;
// The last visible end whose selection is the causal prefix.
inline constexpr uint32_t kSupportedVisible = kMaxSelected;
// Physical cells per arena page, and the frozen page reversal that maps a
// logical cell onto one.
inline constexpr uint32_t kPageCells = 16;
inline constexpr uint32_t kMaxArenaCells = 262144;
inline constexpr uint32_t kMaxPages = kMaxArenaCells / kPageCells;
// The chunk bound the owner reserves (`PREFILL_MAX_ROWS` in the device module).
inline constexpr uint32_t kMaxRows = 512;

inline constexpr uint32_t kWarp = 32;
inline constexpr uint32_t kLaneWords = kHeadWidth / kWarp;
inline constexpr uint32_t kWarps = kHeadsPerKv;
inline constexpr uint32_t kThreads = kWarp * kWarps;
inline constexpr uint32_t kTileCells = 8;
inline constexpr uint32_t kRowsPerGroup = 2;
inline constexpr uint32_t kHeadsPerWarp = 2;
inline constexpr uint32_t kRowGroups = kPageCells / kRowsPerGroup;
inline constexpr uint32_t kCtasPerPage = kKvHeads * kRowGroups;

// The selected cut's amplitude contract: a positive finite magnitude inside this
// pipeline's structural ceiling.
inline constexpr float kLimitCeiling = 1.0e4f;
inline constexpr float kScale = 0.0625f;

// Same numeric codes as `qsa_selected_f32::Status`, so the owner's existing
// `STATUS_OK` comparison reads this entry's span unchanged.
enum Status : uint32_t {
    kStatusNotRun = 0,
    kStatusOk = 1,
    kStatusInvalidDescriptor = 2,
    kStatusInvalidRequiredCell = 3,
    kStatusNumericError = 4,
};

static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4);
static_assert(kQHeads == 24 && kKvHeads == 2 && kHeadWidth == 256);
static_assert(kHeadsPerKv * kKvHeads == kQHeads && kLaneWords * kWarp == kHeadWidth);
static_assert(kPageCells == kRowsPerGroup * kRowGroups);
static_assert(kCtasPerPage == 16 && kThreads == 384 && kWarps == 12);
static_assert(kWarps == kRowsPerGroup * (kHeadsPerKv / kHeadsPerWarp));
static_assert(kSupportedVisible == kMaxSelected && kMaxSelected == 2051);
static_assert(kMaxPages == 16384 && kMaxArenaCells >= kSupportedVisible);

// The one path decision: this entry may serve a chunk only when no position of
// it opens more pools than the selector can keep. Overflow-safe because every
// branch compares before it adds.
__host__ __device__ __forceinline__ bool tiled_supported(uint32_t first, uint32_t positions) {
    return positions >= 1 && positions <= kMaxRows && first <= kSupportedVisible &&
           positions <= kSupportedVisible - first;
}

// Logical cell `pos` lives in physical page `pages - 1 - pos / kPageCells` at
// offset `pos % kPageCells`. The owner freezes this reversal when it opens the
// arena, so the entry derives every slot from `arena_pages` alone.
__host__ __device__ __forceinline__ uint32_t physical_slot(uint32_t pages, uint32_t pos) {
    return (pages - 1u - pos / kPageCells) * kPageCells + pos % kPageCells;
}

// Cells a supported position attends: the complete pools plus the incomplete
// tail, which together are the prefix `0 .. visible - 1`.
__host__ __device__ __forceinline__ uint32_t visible_cells(uint32_t pos) { return pos + 1u; }

// Tiles one row walks: 8-cell tiles from cell 0, the last one partial.
__host__ __device__ __forceinline__ uint32_t tile_count(uint32_t visible) {
    return (visible + kTileCells - 1u) / kTileCells;
}

// Cells a tile at `base` covers for one row, `1 .. kTileCells`.
__host__ __device__ __forceinline__ uint32_t tile_cells(uint32_t visible, uint32_t base) {
    const uint32_t remaining = visible - base;
    return remaining < kTileCells ? remaining : kTileCells;
}

// A tile never straddles an arena page: `base` is a multiple of 8, so its slots
// are `physical_slot(pages, base) .. +kTileCells - 1`, contiguous.
__host__ __device__ __forceinline__ bool tile_is_contiguous(uint32_t pages, uint32_t base) {
    return base % kTileCells == 0 && base < pages * kPageCells &&
           physical_slot(pages, base) + kTileCells - 1u < pages * kPageCells &&
           physical_slot(pages, base + kTileCells - 1u) ==
               physical_slot(pages, base) + kTileCells - 1u;
}

// First page of a position, and the pages one chunk covers.
__host__ __device__ __forceinline__ uint32_t page_of(uint32_t pos) { return pos / kPageCells; }

__host__ __device__ __forceinline__ uint32_t pages_covering(uint32_t first, uint32_t positions) {
    return page_of(first + positions - 1u) + 1u - page_of(first);
}

// Rows of `page` that belong to the chunk, `[lo, hi)`. A page shared with an
// earlier chunk contributes only its later positions.
__host__ __device__ __forceinline__ void page_rows(uint32_t page, uint32_t first, uint32_t positions,
                                                   uint32_t* lo, uint32_t* hi) {
    const uint32_t page_lo = page * kPageCells;
    const uint32_t chunk_hi = first + positions;
    *lo = page_lo > first ? page_lo : first;
    *hi = (page_lo + kPageCells) < chunk_hi ? (page_lo + kPageCells) : chunk_hi;
}

// Rows of `page` owned by `row_group`, `[lo, hi)` clamped to the page's rows. A
// group whose first row is past the page's last row is empty, never inverted.
__host__ __device__ __forceinline__ void group_rows(uint32_t lo, uint32_t hi, uint32_t row_group,
                                                    uint32_t* group_lo, uint32_t* group_hi) {
    const uint32_t first_row = lo + row_group * kRowsPerGroup;
    const uint32_t past_row = first_row + kRowsPerGroup;
    *group_lo = first_row < hi ? first_row : hi;
    *group_hi = past_row < hi ? past_row : hi;
}

// Status word of one (position, KV head, row group) at the caller's stride: one
// writer per word, and never past `positions * status_stride`.
__host__ __device__ __forceinline__ uint32_t status_index(uint32_t first, uint32_t pos,
                                                          uint32_t kv_head, uint32_t row_group,
                                                          uint32_t status_stride) {
    return (pos - first) * status_stride + kv_head * kRowGroups + row_group;
}

// The pages one launch covers must lie inside the chunk's own pages; a
// subsection is legal, an overrun is not.
__host__ __device__ __forceinline__ bool pages_inside(uint32_t first, uint32_t positions,
                                                      uint32_t page_first, uint32_t page_count) {
    return page_count >= 1 && page_count <= kMaxRows && page_first >= page_of(first) &&
           page_first <= kMaxPages - page_count &&
           page_first + page_count <= page_of(first + positions - 1u) + 1u;
}

}  // namespace daflash::qsa_prefill_tiled

#if defined(__CUDACC__)
// Grid `page_count * kCtasPerPage` blocks of `kThreads`. `first`/`positions` bound
// the chunk the owner staged, `page_first`/`page_count` the subsection this launch
// covers, `arena_pages` the frozen page map, `status_stride` the caller's
// per-position status width and `status_words` the span it reserved
// (`positions * status_stride`). Scalars rather than a descriptor record, so the
// owner's existing parameter-buffer launcher carries them unchanged.
extern "C" __global__ void daflash_qsa_prefill_tiled_v1(
    const float* query, const float* key, const float* value, float* context_pregate,
    uint32_t* status, uint32_t first, uint32_t positions, uint32_t page_first,
    uint32_t page_count, uint32_t arena_pages, uint32_t status_stride, uint32_t status_words,
    float q_limit, float k_limit, float v_limit);
#endif
