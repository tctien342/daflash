// R19 private prefill cut; standalone source. See qsa_prefill_tiled.cuh for the
// span decision, geometry, status span and the numeric contract.
//
// Build (no GPU, no driver): it is a second translation unit beside the image,
//   nvcc --cubin --gpu-architecture=sm_120 --fmad=false --ftz=false
//        src/backends/cuda/qsa_full.cu src/backends/cuda/qsa_prefill_tiled.cu
// which keeps every `daflash_qsa_*` symbol of the image and adds this one. A
// host that armed the tiled path against an image without it fails closed at
// binding time instead of after a chunk's first positions are on the card.
#include "qsa_prefill_tiled.cuh"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This private source cut targets sm_120 only"
#endif

// Everything below lives in a named namespace, not an anonymous one: this file is
// the last include of the image source `qsa_prefill_image.cu`, and the selected
// cut it follows injects its own anonymous-namespace names (`Tile`, `within`,
// `warp_score`, ...) at file scope. A named namespace keeps this cut's helpers
// out of that lookup and lets the body keep the per-position cuts' vocabulary.
namespace daflash::qsa_prefill_tiled {
namespace device {

constexpr uint32_t kFullWarp = 0xffffffffu;
// The selected cut's rounding allowance for `kMaxSelected` ordered f32 additions;
// this entry walks the same counts and keeps the same bounds.
constexpr float kAccumSlack = 1.01f;

struct Tile {
    float keys[kTileCells][kHeadWidth];
    float values[kTileCells][kHeadWidth];
};
static_assert(sizeof(Tile) == 2 * kTileCells * kHeadWidth * sizeof(float));
static_assert(sizeof(Tile) == 16384 && sizeof(Tile) <= 17 * 1024);

// The scalar parameters of one launch, gathered so the helpers read like the
// per-position cuts that carry a descriptor record.
struct Record {
    uint32_t first;
    uint32_t positions;
    uint32_t page_first;
    uint32_t page_count;
    uint32_t arena_pages;
    uint32_t status_stride;
    uint32_t status_words;
    float q_limit;
    float k_limit;
    float v_limit;
};

__device__ __forceinline__ bool aligned(const void* ptr, uintptr_t alignment) {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

// A limit is usable only if it is a positive finite magnitude inside this
// pipeline's structural bound; the owner derives each call's tighter limit from
// the data it staged, so a finite ordered comparison rejects NaN and infinity.
__device__ __forceinline__ bool valid_limit(float limit) {
    return limit > 0.0f && limit <= kLimitCeiling;
}

// Every extent this launch's grid or block encodes. A launch that does not match
// the pinned geometry leaves every status word at the owner's zero, so a refused
// launch reads as `kStatusNotRun` instead of a plausible success.
//
// The three checks that keep a corrupt request from addressing anything it does
// not own: the span decision itself (so the entry refuses a chunk whose selector
// would have dropped pools instead of attending the wrong cells), the arena
// covering every covered page (so `physical_slot` cannot wrap), and the chunk
// bound making `first + positions - 1` unoverflowed for the checks after it. The
// status stride check is what keeps a 16-word write inside the owner's
// per-position slot: a narrower slot refuses the launch rather than overwriting
// its neighbour or its encode word.
__device__ __forceinline__ bool pinned_geometry(Record e) {
    return gridDim.y == 1 && gridDim.z == 1 && blockDim.x == kThreads && blockDim.y == 1 &&
           blockDim.z == 1 && gridDim.x == e.page_count * kCtasPerPage &&
           tiled_supported(e.first, e.positions) && e.status_stride >= kCtasPerPage &&
           e.status_words == e.positions * e.status_stride &&
           e.arena_pages >= 1 && e.arena_pages <= kMaxPages &&
           page_of(e.first + e.positions - 1u) < e.arena_pages && e.page_count >= 1 &&
           e.page_count <= kMaxRows && e.page_first + e.page_count <= e.arena_pages &&
           pages_inside(e.first, e.positions, e.page_first, e.page_count) &&
           valid_limit(e.q_limit) && valid_limit(e.k_limit) && valid_limit(e.v_limit);
}

// Every span but `status`: a launch whose status pointer is unusable has nowhere
// to publish, so it returns before this and leaves the owner's zero word as the
// failure signal rather than dereferencing null.
__device__ __forceinline__ bool spans(const float* q, const float* k, const float* v,
                                      const float* out) {
    return aligned(q, 16) && aligned(k, 16) && aligned(v, 16) && aligned(out, 16);
}

// The largest |score| the ordered dot can produce for this launch's operands.
__device__ __forceinline__ float score_limit(Record e) {
    return kScale * (static_cast<float>(kHeadWidth) * e.q_limit * e.k_limit) * kAccumSlack;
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

__device__ __forceinline__ bool unit(float x) { return x >= 0.0f && x <= 1.0f; }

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

// The running state one warp keeps for one row and its two query heads. The peak
// and the mass are per head: two heads of one row are independent softmaxes, so a
// shared peak or mass would feed the second head the first head's state.
struct Running {
    uint32_t visible;
    float peak[kHeadsPerWarp];
    float mass[kHeadsPerWarp];
    float acc[kHeadsPerWarp][kLaneWords];
    float q[kHeadsPerWarp][kLaneWords];
};

__device__ __forceinline__ void reset(Running& row, uint32_t visible) {
    row.visible = visible;
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
        row.peak[h] = 0.0f;  // Unused until the first nonempty tile has a peak.
        row.mass[h] = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kLaneWords; ++i) {
            row.acc[h][i] = 0.0f;
            row.q[h][i] = 0.0f;
        }
    }
}

// One row's pass over a loaded tile, in `daflash_qsa_selected_f32_online_v2`'s
// order: ascending cell logits, one running peak per tile, the same rescale, the
// same `__fadd_rn`/`__fmul_rn` chain into the accumulator. No barrier and no
// early exit: the CTA's barriers stay outside this call.
//
// Both loops are fully unrolled over their compile-time bounds and the tile's
// dynamic length is a per-cell predicate, so every operand of this warp's two
// rows stays in registers: a `t < count` loop bound would put `logits`, `q` and
// the accumulator in local memory and turn every cell into a local load/store.
// The predicate is CTA-uniform (`count` depends only on the tile and the row
// count), so no lane of a warp diverges.
__device__ __forceinline__ bool accumulate(Running& row, const Tile& tile, uint32_t base,
                                           uint32_t count, uint32_t lane, float limit) {
    bool bad = false;
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
        float logits[kTileCells];
        float next_peak = row.peak[h];
#pragma unroll
        for (uint32_t t = 0; t < kTileCells; ++t) {
            if (t >= count) break;
            float dot = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLaneWords; ++i) {
                dot = __fadd_rn(dot, __fmul_rn(row.q[h][i], tile.keys[t][i * kWarp + lane]));
            }
            const float score = warp_score(dot);
            bad |= !within(score, limit);
            logits[t] = score;
            if ((base == 0 && t == 0) || score > next_peak) next_peak = score;
        }
        const float alpha = base == 0 ? 0.0f : shifted_exp(__fsub_rn(row.peak[h], next_peak));
        bad |= !unit(alpha);
        row.mass[h] = __fmul_rn(alpha, row.mass[h]);
#pragma unroll
        for (uint32_t i = 0; i < kLaneWords; ++i) row.acc[h][i] = __fmul_rn(alpha, row.acc[h][i]);
#pragma unroll
        for (uint32_t t = 0; t < kTileCells; ++t) {
            if (t >= count) break;
            const float p = shifted_exp(__fsub_rn(logits[t], next_peak));
            bad |= !unit(p);
            row.mass[h] = __fadd_rn(row.mass[h], p);
#pragma unroll
            for (uint32_t i = 0; i < kLaneWords; ++i) {
                row.acc[h][i] =
                    __fadd_rn(row.acc[h][i], __fmul_rn(p, tile.values[t][i * kWarp + lane]));
            }
        }
        row.peak[h] = next_peak;
        bad |= !mass_ok(row.mass[h], base + count);
    }
    return bad;
}

// Divides by the running mass and writes one row's pre-gate coordinates; the
// bounds are the selected cut's, over the same cell count.
__device__ __forceinline__ bool store(const Running& row, uint32_t lane, float v_limit,
                                      uint32_t out_base, float* context_pregate) {
    const float limit = v_limit * static_cast<float>(row.visible) * kAccumSlack;
    float value[kHeadsPerWarp][kLaneWords];
    bool bad = false;
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
        for (uint32_t i = 0; i < kLaneWords; ++i) {
            bad |= !within(row.acc[h][i], limit);
            value[h][i] = __fdiv_rn(row.acc[h][i], row.mass[h]);
            bad |= !within(value[h][i], limit);
        }
    }
    if (bad) return true;
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
        for (uint32_t i = 0; i < kLaneWords; ++i) {
            context_pregate[out_base + h * kHeadWidth + i * kWarp + lane] = value[h][i];
        }
    }
    return false;
}

// The whole body, as one device function: inside this namespace every helper
// above resolves to this cut's, so nothing in the body is qualified and the
// per-position cuts' names in the image's other namespaces cannot interfere. The
// entry forces it inline, and the caller owns the shared tile, so no static shared
// state sits in a function that could be emitted out of line.
__device__ __forceinline__ void run(const float* query, const float* key, const float* value,
                                    float* context_pregate, uint32_t* status, Record e, Tile& tile) {
    if (!pinned_geometry(e)) return;

    const uint32_t page = e.page_first + blockIdx.x / kCtasPerPage;
    const uint32_t kv_head = (blockIdx.x % kCtasPerPage) / kRowGroups;
    const uint32_t row_group = blockIdx.x % kRowGroups;
    uint32_t lo = 0;
    uint32_t hi = 0;
    page_rows(page, e.first, e.positions, &lo, &hi);
    uint32_t group_lo = 0;
    uint32_t group_hi = 0;
    group_rows(lo, hi, row_group, &group_lo, &group_hi);

    // The owner prezeroes the span, so an unusable status pointer is already a
    // failure it can read; publishing into it is what must not happen.
    if (!aligned(status, alignof(uint32_t))) return;
    if (!spans(query, key, value, context_pregate)) {
        // Every thread of every CTA takes this branch: no barrier follows.
        if (threadIdx.x < kRowsPerGroup) {
            const uint32_t pos = group_lo + threadIdx.x;
            if (pos < group_hi) {
                status[status_index(e.first, pos, kv_head, row_group, e.status_stride)] =
                    kStatusInvalidDescriptor;
            }
        }
        return;
    }
    if (group_hi == group_lo) return;

    const uint32_t warp = threadIdx.x / kWarp;
    const uint32_t lane = threadIdx.x % kWarp;
    // Warp `w` carries row slot `w % 2` and the head pair `w / 2` of this KV
    // head's twelve query heads.
    const uint32_t slot = warp % kRowsPerGroup;
    const uint32_t head_pair = warp / kRowsPerGroup;
    const uint32_t head_first = kv_head * kHeadsPerKv + head_pair * kHeadsPerWarp;
    const uint32_t held = group_hi - group_lo;
    const bool active = slot < held;
    const uint32_t pos = group_lo + (active ? slot : held - 1u);
    // CTA-uniform bounds: every warp walks the group's longest row and skips the
    // tiles past its own row's end, so all of them reach every barrier.
    const uint32_t visible_last = visible_cells(group_hi - 1u);
    const uint32_t tiles = tile_count(visible_last);
    const uint32_t out_base = (pos - e.first) * kRowWords + head_first * kHeadWidth;

    // One status writer per word: the group's rows are published together below.
    bool cta_bad = false;
    Running row;
    reset(row, active ? visible_cells(pos) : 0u);
    bool q_bad = false;
    if (active) {
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
            q_bad |= !load_q(query + out_base + h * kHeadWidth, lane, e.q_limit, row.q[h]);
        }
    }
    // Also orders the shared-tile writes below and publishes `q_bad` to the CTA,
    // so the verdict is uniform and the loop is entered by every warp or none.
    cta_bad = __syncthreads_or(q_bad);
    const float limit = score_limit(e);

    if (!cta_bad) {
        for (uint32_t base = 0; base < tiles * kTileCells; base += kTileCells) {
            const uint32_t count = tile_cells(visible_last, base);
            // One tile's eight slots are contiguous in the arena, so this is a
            // whole-tile sweep of this KV head's K and V rows. Both amplitude
            // guards are here, once per (CTA, cell) rather than once per (row,
            // cell): a failing cell refuses the row group that loaded it.
            bool load_bad = false;
            const uint32_t slot_base = physical_slot(e.arena_pages, base);
            for (uint32_t i = threadIdx.x; i < count * kHeadWidth; i += kThreads) {
                const uint32_t t = i / kHeadWidth;
                const uint32_t d = i % kHeadWidth;
                const size_t off = size_t(slot_base + t) * kKvCellWords + kv_head * kHeadWidth + d;
                const float k = key[off];
                const float v = value[off];
                load_bad |= !within(k, e.k_limit) || !within(v, e.v_limit);
                tile.keys[t][d] = k;
                tile.values[t][d] = v;
            }
            // Also keeps the next tile's load out of the one warps still read.
            if (__syncthreads_or(load_bad)) {
                cta_bad = true;
                break;
            }
            bool row_bad = false;
            if (active && base < row.visible) {
                row_bad = accumulate(row, tile, base, tile_cells(row.visible, base), lane, limit);
            }
            if (__syncthreads_or(row_bad)) {
                cta_bad = true;
                break;
            }
        }
    }
    // A store guard is per warp, but the verdict below is one word per row: the
    // barrier is what makes the published verdict cover every head of the group.
    // Every warp reaches it, including after a uniform break out of the tile loop.
    const bool store_bad =
        !cta_bad && active && store(row, lane, e.v_limit, out_base, context_pregate);
    if (__syncthreads_or(store_bad)) cta_bad = true;
    if (threadIdx.x < kRowsPerGroup) {
        const uint32_t at = group_lo + threadIdx.x;
        if (at < group_hi) {
            status[status_index(e.first, at, kv_head, row_group, e.status_stride)] =
                cta_bad ? kStatusNumericError : kStatusOk;
        }
    }
}

}  // namespace device
}  // namespace daflash::qsa_prefill_tiled

// The image's one added symbol: scalars rather than a descriptor record, so the
// owner's existing parameter-buffer launcher carries them unchanged, and the shared
// tile belongs to the launch rather than to an inline function's static state.
extern "C" __global__ void daflash_qsa_prefill_tiled_v1(
    const float* query, const float* key, const float* value, float* context_pregate,
    uint32_t* status, uint32_t first, uint32_t positions, uint32_t page_first,
    uint32_t page_count, uint32_t arena_pages, uint32_t status_stride, uint32_t status_words,
    float q_limit, float k_limit, float v_limit) {
    namespace cut = daflash::qsa_prefill_tiled;
    __shared__ cut::device::Tile tile;
    const cut::device::Record e{first,        positions,     page_first,   page_count,
                                arena_pages,  status_stride, status_words, q_limit,
                                k_limit,      v_limit};
    cut::device::run(query, key, value, context_pregate, status, e, tile);
}
