// KER-03 private source cut; no host/runtime path. See README.md.
#include "qsa_selected_f32.cuh"

#include <cuda_runtime.h>
#include <math.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This private source cut targets sm_120 only"
#endif

namespace {
using namespace daflash::qsa_selected_f32;

constexpr uint32_t kFullWarp = 0xffffffffu;
constexpr uint32_t kLaneWords = kHeadWidth / kWarp;
constexpr uint32_t kKvCellWords = kKvHeads * kHeadWidth;
// At most `kMaxSelected` ordered f32 additions, each within its own exact real
// limit: the rounding of that sum stays below (n - 1) * 2^-24 < 1.3e-4
// relative, so this allowance keeps a legitimate operand inside the guard while
// still catching a real overflow. The reviewed cut could omit it because its
// ceilings were fixture magnitudes far above the operands they admitted.
constexpr float kAccumSlack = 1.01f;

struct Tile {
    float keys[kTileCells][kHeadWidth];
    float values[kTileCells][kHeadWidth];
    uint32_t slots[kTileCells];
};
static_assert(sizeof(Tile) == 16416 && sizeof(Tile) <= 17 * 1024);

__device__ __forceinline__ bool aligned(const void* ptr, uintptr_t alignment) {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

// Untouched NOT_RUN is the failure signal if an invalid launch cannot establish
// one exclusive, in-bounds status writer for each expected CTA.
__device__ __forceinline__ bool can_address_status(Extents e, const uint32_t* status,
                                                  uint32_t ctas, uint32_t threads) {
    return (e.rows == 1 || e.rows == 2 || e.rows == 4) &&
           gridDim.x == e.rows * ctas && gridDim.y == 1 && gridDim.z == 1 &&
           blockDim.x == threads && blockDim.y == 1 && blockDim.z == 1 &&
           e.status_u32 == gridDim.x && aligned(status, alignof(uint32_t));
}

__device__ __forceinline__ void finish(uint32_t* status, Status code) {
    // All callers arrive uniformly, including the last, only partly filled tile.
    __syncthreads();
    if (threadIdx.x == 0) status[blockIdx.x] = code;
}

// A limit is usable only if it is a positive finite magnitude inside this
// pipeline's structural bound; the owner passes a per-call limit it derived from
// the data it staged, so a finite ordered comparison rejects NaN and infinity.
__device__ __forceinline__ bool valid_limit(float limit) {
    return limit > 0.0f && limit <= kLimitCeiling;
}

__device__ __forceinline__ bool valid_arena(uint32_t cells) {
    return cells >= 1 && cells <= kMaxArenaCells;
}

// The largest |score| the ordered dot can produce for this call's operands.
__device__ __forceinline__ float score_limit(Extents e) {
    return kScale * (static_cast<float>(kHeadWidth) * e.q_limit * e.k_limit) * kAccumSlack;
}

__device__ __forceinline__ bool spans(Extents e, const Row* rows, const Cell* cells,
                                      const float* q, const float* k, const float* v,
                                      const float* out) {
    return e.row_records == e.rows && e.cell_records >= e.rows &&
           e.cell_records <= e.rows * kMaxSelected &&
           valid_arena(e.key_cells) && valid_arena(e.value_cells) &&
           valid_limit(e.q_limit) && valid_limit(e.k_limit) && valid_limit(e.v_limit) &&
           e.query_f32 == e.rows * kRowWords && e.context_f32 == e.query_f32 &&
           aligned(rows, alignof(Row)) && aligned(cells, alignof(Cell)) &&
           aligned(q, 16) && aligned(k, 16) && aligned(v, 16) && aligned(out, 16);
}

__device__ __forceinline__ bool valid_row(Row row, Extents e) {
    if (row.cell_count == 0 || row.cell_count > kMaxSelected ||
        row.cell_offset > e.cell_records || row.cell_count > e.cell_records - row.cell_offset ||
        row.q_pos >= row.readable_end) return false;
    // q_pos + 1 cannot overflow because readable_end is an exclusive u32 bound.
    const uint32_t visible = row.q_pos + 1;
    const uint32_t pools = visible / kPool;
    const uint32_t keep = pools < kMaxPools ? pools : kMaxPools;
    return row.cell_count == keep * kPool + visible % kPool;
}

// Row slice bounds are already checked. Do not make a K/V pointer here. The
// owner proves logical-to-physical mapping and liveness; a number in range
// cannot prove which generation or page actually owns that cell.
__device__ __forceinline__ bool valid_cell(const Cell* list, uint32_t index, Row row,
                                         Extents e, Cell cell) {
    if (cell.key_pos > row.q_pos || cell.key_pos >= row.readable_end ||
        cell.physical_slot >= e.key_cells || cell.physical_slot >= e.value_cells ||
        (index != 0 && cell.key_pos <= list[index - 1].key_pos)) return false;
    const uint32_t visible = row.q_pos + 1;
    const uint32_t tail = visible % kPool;
    const uint32_t complete = row.cell_count - tail;
    if (index >= complete) return cell.key_pos == visible - tail + (index - complete);
    return cell.key_pos < visible - tail && cell.key_pos % kPool == index % kPool &&
           (index % kPool == 0 || cell.key_pos - list[index - 1].key_pos == 1);
}

__device__ __forceinline__ size_t kv_head_offset(uint32_t slot, uint32_t kv_head) {
    return size_t(slot) * kKvCellWords + size_t(kv_head) * kHeadWidth;
}

// For finite limit this ordered comparison also rejects NaN and infinities.
__device__ __forceinline__ bool within(float x, float limit) {
    return x >= -limit && x <= limit;
}

__device__ __forceinline__ bool mass_ok(float mass, uint32_t count) {
    return mass >= 1.0f && mass <= static_cast<float>(count) * kAccumSlack;
}

__device__ __forceinline__ float shifted_exp(float delta) {
    return delta == 0.0f ? 1.0f : expf(delta);
}

__device__ __forceinline__ bool unit(float x) {
    return x >= 0.0f && x <= 1.0f;
}

__device__ __forceinline__ float warp_score(float partial) {
    // Every lane participates; only lane zero's reduction is broadcast.
    const uint32_t lane = threadIdx.x % kWarp;
    for (uint32_t step = kWarp / 2; step != 0; step /= 2) {
        const float other = __shfl_down_sync(kFullWarp, partial, step);
        if (lane < step) partial = __fadd_rn(partial, other);
    }
    return __fmul_rn(__shfl_sync(kFullWarp, partial, 0), kScale);
}

__device__ __forceinline__ bool load_q(const float* q, uint32_t lane, float limit,
                                       float (&words)[kLaneWords]) {
    bool ok = true;
    for (uint32_t i = 0; i < kLaneWords; ++i) {
        words[i] = q[i * kWarp + lane];
        ok &= within(words[i], limit);
    }
    return ok;
}

}  // namespace

extern "C" __global__ void daflash_qsa_selected_f32_online_v2(
    Extents e, const Row* rows, const Cell* cells, const float* query,
    const float* key, const float* value, float* context_pregate, uint32_t* status) {
    constexpr uint32_t threads = kWarp * kOnlineWarps;
    if (!can_address_status(e, status, kOnlineCtasPerRow, threads)) return;
    if (!spans(e, rows, cells, query, key, value, context_pregate) || e.score_f32 != 0) {
        finish(status, kInvalidDescriptor);
        return;
    }

    const uint32_t r = blockIdx.x / kOnlineCtasPerRow;
    const uint32_t group = blockIdx.x % kOnlineCtasPerRow;
    const uint32_t head = group * kOnlineWarps + threadIdx.x / kWarp;
    const uint32_t kv_head = (group * kOnlineWarps) / kHeadsPerKv;
    const uint32_t lane = threadIdx.x % kWarp;
    const size_t out_base = size_t(r) * kRowWords + head * kHeadWidth;
    const Row row = rows[r];
    if (!valid_row(row, e)) {
        finish(status, kInvalidDescriptor);
        return;
    }
    const Cell* const list = cells + row.cell_offset;
    float q[kLaneWords];
    if (__syncthreads_or(!load_q(query + out_base, lane, e.q_limit, q))) {
        finish(status, kNumericError);
        return;
    }

    __shared__ Tile tile;
    float peak = 0.0f;  // Unused until the first nonempty tile has a peak.
    float mass = 0.0f;
    float acc[kLaneWords] = {};
    for (uint32_t base = 0; base < row.cell_count; base += kTileCells) {
        const uint32_t remaining = row.cell_count - base;
        const uint32_t count = remaining < kTileCells ? remaining : kTileCells;
        bool bad = false;
        if (threadIdx.x < count) {
            const uint32_t i = base + threadIdx.x;
            const Cell cell = list[i];
            bad = !valid_cell(list, i, row, e, cell);
            if (!bad) tile.slots[threadIdx.x] = cell.physical_slot;
        }
        // Also publishes valid slots to the whole CTA before the tile load.
        if (__syncthreads_or(bad)) {
            finish(status, kInvalidRequiredCell);
            return;
        }
        for (uint32_t i = threadIdx.x; i < count * kHeadWidth; i += threads) {
            const uint32_t t = i / kHeadWidth;
            const uint32_t d = i % kHeadWidth;
            const size_t off = kv_head_offset(tile.slots[t], kv_head) + d;
            const float k = key[off];
            const float v = value[off];
            bad |= !within(k, e.k_limit) || !within(v, e.v_limit);
            tile.keys[t][d] = k;
            tile.values[t][d] = v;
        }
        if (__syncthreads_or(bad)) {
            finish(status, kNumericError);
            return;
        }

        float logits[kTileCells];
        float next_peak = peak;
        for (uint32_t t = 0; t < count; ++t) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < kLaneWords; ++i) {
                dot = __fadd_rn(dot, __fmul_rn(q[i], tile.keys[t][i * kWarp + lane]));
            }
            const float score = warp_score(dot);
            bad |= !within(score, score_limit(e));
            logits[t] = score;
            if ((base == 0 && t == 0) || score > next_peak) next_peak = score;
        }
        const float alpha = base == 0 ? 0.0f : shifted_exp(__fsub_rn(peak, next_peak));
        bad |= !unit(alpha);
        mass = __fmul_rn(alpha, mass);
        for (uint32_t i = 0; i < kLaneWords; ++i) acc[i] = __fmul_rn(alpha, acc[i]);
        for (uint32_t t = 0; t < count; ++t) {
            const float p = shifted_exp(__fsub_rn(logits[t], next_peak));
            bad |= !unit(p);
            mass = __fadd_rn(mass, p);
            for (uint32_t i = 0; i < kLaneWords; ++i) {
                acc[i] = __fadd_rn(acc[i], __fmul_rn(p, tile.values[t][i * kWarp + lane]));
            }
        }
        peak = next_peak;
        bad |= !mass_ok(mass, base + count);
        // No warp can replace shared tile data until every warp is done with it.
        if (__syncthreads_or(bad)) {
            finish(status, kNumericError);
            return;
        }
    }

    bool bad = false;
    const float limit = e.v_limit * static_cast<float>(row.cell_count) * kAccumSlack;
    for (uint32_t i = 0; i < kLaneWords; ++i) {
        bad |= !within(acc[i], limit);
        acc[i] = __fdiv_rn(acc[i], mass);
        bad |= !within(acc[i], limit);
    }
    if (__syncthreads_or(bad)) {
        finish(status, kNumericError);
        return;
    }
    for (uint32_t i = 0; i < kLaneWords; ++i) {
        context_pregate[out_base + i * kWarp + lane] = acc[i];
    }
    finish(status, kOk);
}

extern "C" __global__ void daflash_qsa_selected_f32_ordinary_v2(
    Extents e, const Row* rows, const Cell* cells, const float* query,
    const float* key, const float* value, float* context_pregate, float* scores,
    uint32_t* status) {
    if (!can_address_status(e, status, kOrdinaryCtasPerRow, kWarp)) return;
    if (!spans(e, rows, cells, query, key, value, context_pregate) ||
        e.score_f32 != gridDim.x * kMaxSelected || !aligned(scores, 16)) {
        finish(status, kInvalidDescriptor);
        return;
    }

    const uint32_t r = blockIdx.x / kOrdinaryCtasPerRow;
    const uint32_t head = blockIdx.x % kOrdinaryCtasPerRow;
    const uint32_t kv_head = head / kHeadsPerKv;
    const uint32_t lane = threadIdx.x;
    const size_t out_base = size_t(r) * kRowWords + head * kHeadWidth;
    const Row row = rows[r];
    if (!valid_row(row, e)) {
        finish(status, kInvalidDescriptor);
        return;
    }
    const Cell* const list = cells + row.cell_offset;
    float* const local_scores = scores + size_t(blockIdx.x) * kMaxSelected;
    float q[kLaneWords];
    if (__syncthreads_or(!load_q(query + out_base, lane, e.q_limit, q))) {
        finish(status, kNumericError);
        return;
    }

    // Pass 1: require every listed binding, then store scaled logits in order.
    float peak = 0.0f;
    for (uint32_t t = 0; t < row.cell_count; ++t) {
        const Cell cell = list[t];
        if (__syncthreads_or(!valid_cell(list, t, row, e, cell))) {
            finish(status, kInvalidRequiredCell);
            return;
        }
        const size_t off = kv_head_offset(cell.physical_slot, kv_head);
        bool bad = false;
        float dot = 0.0f;
        for (uint32_t i = 0; i < kLaneWords; ++i) {
            const float k = key[off + i * kWarp + lane];
            bad |= !within(k, e.k_limit);
            dot = __fadd_rn(dot, __fmul_rn(q[i], k));
        }
        const float score = warp_score(dot);
        if (__syncthreads_or(bad || !within(score, score_limit(e)))) {
            finish(status, kNumericError);
            return;
        }
        if (t == 0 || score > peak) peak = score;
        if (lane == 0) local_scores[t] = score;
    }
    __syncthreads();

    // Pass 2: a single owner overwrites its scores with weights and sums them.
    bool bad = false;
    float mass = 0.0f;
    if (lane == 0) {
        for (uint32_t t = 0; t < row.cell_count; ++t) {
            const float p = shifted_exp(__fsub_rn(local_scores[t], peak));
            bad |= !unit(p);
            mass = __fadd_rn(mass, p);
            local_scores[t] = p;
        }
        bad |= !mass_ok(mass, row.cell_count);
    }
    // Publishes the overwritten weights; the shuffle broadcasts lane 0's mass.
    if (__syncthreads_or(bad)) {
        finish(status, kNumericError);
        return;
    }
    mass = __shfl_sync(kFullWarp, mass, 0);

    // Pass 3: the sealed list is the one validated in pass 1.
    float acc[kLaneWords] = {};
    for (uint32_t t = 0; t < row.cell_count; ++t) {
        const float p = __fdiv_rn(local_scores[t], mass);
        bad |= !unit(p);
        const size_t off = kv_head_offset(list[t].physical_slot, kv_head);
        for (uint32_t i = 0; i < kLaneWords; ++i) {
            const float v = value[off + i * kWarp + lane];
            bad |= !within(v, e.v_limit);
            acc[i] = __fadd_rn(acc[i], __fmul_rn(p, v));
        }
    }
    const float limit = e.v_limit * static_cast<float>(row.cell_count) * kAccumSlack;
    for (uint32_t i = 0; i < kLaneWords; ++i) bad |= !within(acc[i], limit);
    if (__syncthreads_or(bad)) {
        finish(status, kNumericError);
        return;
    }
    for (uint32_t i = 0; i < kLaneWords; ++i) {
        context_pregate[out_base + i * kWarp + lane] = acc[i];
    }
    finish(status, kOk);
}
