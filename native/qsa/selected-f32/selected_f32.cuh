#pragma once

#include <stddef.h>
#include <stdint.h>

namespace daflash::qsa_selected_f32 {

inline constexpr uint32_t kQHeads = 24;
inline constexpr uint32_t kKvHeads = 2;
inline constexpr uint32_t kHeadWidth = 256;
inline constexpr uint32_t kHeadsPerKv = kQHeads / kKvHeads;
inline constexpr uint32_t kRowWords = kQHeads * kHeadWidth;
inline constexpr uint32_t kStorageCells = 2112;
inline constexpr uint32_t kPool = 4;
inline constexpr uint32_t kMaxPools = 512;
inline constexpr uint32_t kMaxSelected = kPool * kMaxPools + kPool - 1;
inline constexpr uint32_t kMaxRows = 4;
inline constexpr uint32_t kTileCells = 8;
inline constexpr uint32_t kWarp = 32;
inline constexpr uint32_t kOnlineWarps = 4;
inline constexpr uint32_t kOnlineCtasPerRow = kQHeads / kOnlineWarps;
inline constexpr uint32_t kOrdinaryCtasPerRow = kQHeads;

struct Row {
    uint32_t cell_offset;
    uint32_t cell_count;
    uint32_t q_pos;
    uint32_t readable_end;
};

struct Cell {
    uint32_t key_pos;
    uint32_t physical_slot;
};

// All lengths are element counts in the units indicated. Both KV capacities
// count full physical cells, each containing two contiguous F32 heads.
struct Extents {
    uint32_t rows;
    uint32_t row_records;
    uint32_t cell_records;
    uint32_t key_cells;
    uint32_t value_cells;
    uint32_t query_f32;
    uint32_t context_f32;
    uint32_t score_f32;
    uint32_t status_u32;
};

enum Status : uint32_t {
    kNotRun = 0,
    kOk = 1,
    kInvalidDescriptor = 2,
    kInvalidRequiredCell = 3,
    kNumericError = 4,
};

static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4 && sizeof(Status) == 4);
static_assert(sizeof(Row) == 16 && alignof(Row) == 4);
static_assert(offsetof(Row, cell_offset) == 0 && offsetof(Row, cell_count) == 4 &&
              offsetof(Row, q_pos) == 8 && offsetof(Row, readable_end) == 12);
static_assert(sizeof(Cell) == 8 && alignof(Cell) == 4);
static_assert(offsetof(Cell, key_pos) == 0 && offsetof(Cell, physical_slot) == 4);
static_assert(sizeof(Extents) == 36 && alignof(Extents) == 4);
static_assert(offsetof(Extents, rows) == 0 && offsetof(Extents, row_records) == 4 &&
              offsetof(Extents, cell_records) == 8 && offsetof(Extents, key_cells) == 12 &&
              offsetof(Extents, value_cells) == 16 && offsetof(Extents, query_f32) == 20 &&
              offsetof(Extents, context_f32) == 24 && offsetof(Extents, score_f32) == 28 &&
              offsetof(Extents, status_u32) == 32);
static_assert(kHeadsPerKv % kOnlineWarps == 0 && kHeadWidth % kWarp == 0);
static_assert(kOnlineCtasPerRow == 6 && kOrdinaryCtasPerRow == 24 && kMaxSelected == 2051);

}  // namespace daflash::qsa_selected_f32

#if defined(__CUDACC__)
extern "C" __global__ void daflash_qsa_selected_f32_online_v1(
    daflash::qsa_selected_f32::Extents ext,
    const daflash::qsa_selected_f32::Row* rows,
    const daflash::qsa_selected_f32::Cell* cells,
    const float* query, const float* key, const float* value,
    float* context_pregate, uint32_t* status);

extern "C" __global__ void daflash_qsa_selected_f32_ordinary_v1(
    daflash::qsa_selected_f32::Extents ext,
    const daflash::qsa_selected_f32::Row* rows,
    const daflash::qsa_selected_f32::Cell* cells,
    const float* query, const float* key, const float* value,
    float* context_pregate, float* scores, uint32_t* status);
#endif
