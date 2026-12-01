#pragma once

#include <stddef.h>
#include <stdint.h>

// KER-03 private source cut for the M8 pinned QSA layer. The owner
// (`qsa_device.rs`) supplies every extent and amplitude limit; nothing here
// assumes the arena is the native context length or that an operand has the
// magnitude of some captured fixture.
//
// One call scores one query row against the caller's selected cells, scans the
// completed pools exactly once and writes the pre-gate context. The owner keeps
// the selector, the gate, the output projection and the logical-to-physical
// map; this cut only reads physical cells the owner names.
namespace daflash::qsa_selected_f32 {

inline constexpr uint32_t kQHeads = 24;
inline constexpr uint32_t kKvHeads = 2;
inline constexpr uint32_t kHeadWidth = 256;
inline constexpr uint32_t kHeadsPerKv = kQHeads / kKvHeads;
inline constexpr uint32_t kRowWords = kQHeads * kHeadWidth;
inline constexpr uint32_t kKvCellWords = kKvHeads * kHeadWidth;
inline constexpr uint32_t kPool = 4;
inline constexpr uint32_t kMaxPools = 512;
inline constexpr uint32_t kMaxSelected = kPool * kMaxPools + kPool - 1;
inline constexpr uint32_t kTileCells = 8;
inline constexpr uint32_t kWarp = 32;
inline constexpr uint32_t kOnlineWarps = 4;
inline constexpr uint32_t kOnlineCtasPerRow = kQHeads / kOnlineWarps;
inline constexpr uint32_t kOrdinaryCtasPerRow = kQHeads;
// Structural arena bound: the native context length in physical cells. It
// bounds what an owner can make this cut address, so a corrupt descriptor
// cannot claim an extent no legal arena has.
inline constexpr uint32_t kMaxArenaCells = 262144;
// Structural amplitude bound for this f32 pipeline: |q|, |k|, |v| above it can
// make the ordered dot or the weighted sum overflow before any guard could
// read the result. The owner derives each call's tighter limit from the data.
inline constexpr float kLimitCeiling = 1.0e4f;
inline constexpr float kScale = 0.0625f;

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
// count full physical cells, each containing two contiguous F32 heads. The
// three limits are the largest magnitude this call may read; `score_f32` is
// zero for the online entry, which reduces inside the CTA.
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
    float q_limit;
    float k_limit;
    float v_limit;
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
static_assert(sizeof(Extents) == 48 && alignof(Extents) == 4);
static_assert(offsetof(Extents, rows) == 0 && offsetof(Extents, row_records) == 4 &&
              offsetof(Extents, cell_records) == 8 && offsetof(Extents, key_cells) == 12 &&
              offsetof(Extents, value_cells) == 16 && offsetof(Extents, query_f32) == 20 &&
              offsetof(Extents, context_f32) == 24 && offsetof(Extents, score_f32) == 28 &&
              offsetof(Extents, status_u32) == 32 && offsetof(Extents, q_limit) == 36 &&
              offsetof(Extents, k_limit) == 40 && offsetof(Extents, v_limit) == 44);
static_assert(kHeadsPerKv % kOnlineWarps == 0 && kHeadWidth % kWarp == 0);
static_assert(kOnlineCtasPerRow == 6 && kOrdinaryCtasPerRow == 24 && kMaxSelected == 2051);
static_assert(kMaxArenaCells % 16 == 0 && kMaxArenaCells >= kMaxSelected);

}  // namespace daflash::qsa_selected_f32

#if defined(__CUDACC__)
// The names carry the descriptor's ABI version: `Extents` grew when the fixed
// fixture ceilings became descriptor limits, so an image built against the
// earlier layout cannot be resolved by this host and vice versa.
//
// Grid `rows * 6` blocks of 128 threads (4 warps, one query head each); tile,
// running peak and accumulator are one CTA's static shared/register state, so
// the reduction is online and no global score scratch exists.
extern "C" __global__ void daflash_qsa_selected_f32_online_v1(
    daflash::qsa_selected_f32::Extents ext,
    const daflash::qsa_selected_f32::Row* rows,
    const daflash::qsa_selected_f32::Cell* cells,
    const float* query, const float* key, const float* value,
    float* context_pregate, uint32_t* status);

// Grid `rows * 24` blocks of one warp: one query head per CTA, three passes over
// the sealed cell list, and `score_f32 >= gridDim.x * kMaxSelected` of global
// score scratch owned by the caller.
extern "C" __global__ void daflash_qsa_selected_f32_ordinary_v1(
    daflash::qsa_selected_f32::Extents ext,
    const daflash::qsa_selected_f32::Row* rows,
    const daflash::qsa_selected_f32::Cell* cells,
    const float* query, const float* key, const float* value,
    float* context_pregate, float* scores, uint32_t* status);
#endif
