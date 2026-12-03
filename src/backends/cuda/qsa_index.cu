// KER-04 M11 QSA index worker: per-token indexer preparation, pooled scoring and
// cell selection for the full-QSA hybrid.
//
// Source-only asset: the owner links this text into one CUDA translation unit
// with qsa_full_projection.cu and qsa_selected_f32.cu (and the reused GDN
// entries), so every helper lives in namespace qsa_idx and only the three ABI
// entries at the end have external linkage. Nothing here allocates, uploads,
// launches or sequences: the owner stages every span, pins the launches below and
// reads `check` only after the stream settles. No entry issues an H2D and none
// addresses a committed cell: preprocess writes the one uncommitted cell of `pos`
// at the pointers the owner derived from its frozen page map, and select only
// describes logical positions.
//
// Launches, all with the legacy default stream:
//   * daflash_qsa_preprocess_v1: grid 31 x block 256. CTA 0..23 one query head,
//     24..25 one KV head, 26..29 one index query head, 30 the index key.
//   * daflash_qsa_score_v1: block 128, grid ceil(blocks / 128). Every CTA covers
//     the same grid-stride loop, so a longer or a shorter grid than the exact
//     ceil still scores each pool once.
//   * daflash_qsa_select_v1: grid 1 x block 32; one thread owns the ranking, so
//     the block shape is advisory and no CTA but the first writes anything.
//
// Reference: src/cpu/qsa.rs, the documented qwen4exp port. Operation order is
// rounding order, so each entry follows it:
//   * RMS norm: each f32 square widened to f64, accumulated in coordinate order,
//     the quotient by the width rounded to f32 BEFORE epsilon is added, then
//     `x * scale * w` as two separate f32 multiplies, one weight row broadcast
//     over the heads;
//   * split-half RoPE over the first `rotate` coordinates of a row: pair
//     `(i, i + rotate/2)` turns by `position * theta_scale^i`, the power built by
//     the reference's f32 recurrence from the host-computed `theta_scale`, and
//     the two outputs keep the reference's separate multiply and add. Below
//     `rotate` the row is untouched;
//   * pooled index key: its four raw members summed in ascending position order,
//     scaled by `1/pool` (an exact power of two), then normed and rotated at the
//     block's FIRST member;
//   * index score: one ordered f32 dot per index head with a separate multiply
//     and add, a positive clamp per head, the head sums added in head order, then
//     the f32 `1/sqrt(index_width)` scale;
//   * selection: score descending with the lower pool ID breaking a tie, the best
//     512 complete pools, ascending logical cell order, and the incomplete causal
//     tail after them, which no complete pool speaks for.
//
// Two deliberate differences from the CPU path:
//   * a non-finite operand fails its CTA instead of being clamped: `f32::max`
//     would silently turn a NaN head dot into zero, and the owner must refuse a
//     token the indexer cannot represent;
//   * the rotation's sine and cosine are the device implementations (CUDA's 2-ulp
//     bound), not the host libm, so a rotated element matches the CPU reference
//     within that bound rather than bit for bit. The f64 norm reduction is
//     bit-identical because its order is the reference's.
//
// Status. `check` is 32 words the owner prezeros: preprocess reports on
// `check[0..31)` from its own CTA, select on `check[31]`. `kOk` is the only
// accepted value, so a refused, incomplete or numerically failed launch reads as
// a failure without a second channel.

#include "qsa_selected_f32.cuh"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This source cut targets sm_120 only"
#endif

namespace qsa_idx {

namespace abi = daflash::qsa_selected_f32;

// Pinned geometry (src/model/config.rs, src/model/tensors.rs): the fused query
// projection is 24 heads of [query 256 | gate 256], the K/V rows are two heads of
// 256, the index rows are four heads of 128 and one raw key of 128, `rotate` is
// 64 and one pooled key covers 4 cells.
constexpr uint32_t kQueryHeads = abi::kQHeads;
constexpr uint32_t kKvHeads = abi::kKvHeads;
constexpr uint32_t kWidth = abi::kHeadWidth;
constexpr uint32_t kIndexHeads = 4;
constexpr uint32_t kIndexWidth = 128;
constexpr uint32_t kRotate = 64;
constexpr uint32_t kHalf = kRotate / 2;
constexpr uint32_t kPool = abi::kPool;
constexpr uint32_t kMaxPools = abi::kMaxPools;
constexpr uint32_t kMaxSelected = abi::kMaxSelected;
constexpr uint32_t kMaxArenaCells = abi::kMaxArenaCells;
constexpr uint32_t kSelection = kMaxPools * kPool;
constexpr uint32_t kFusedWidth = 2 * kWidth;
// The four norm rows of the contiguous `norms` span, widest first.
constexpr uint32_t kQNorm = 0;
constexpr uint32_t kKNorm = kQNorm + kWidth;
constexpr uint32_t kIqNorm = kKNorm + kWidth;
constexpr uint32_t kIkNorm = kIqNorm + kIndexWidth;
constexpr uint32_t kNormWords = kIkNorm + kIndexWidth;

constexpr uint32_t kThreads = 256;
constexpr uint32_t kQueryCta = 0;
constexpr uint32_t kKvCta = kQueryCta + kQueryHeads;
constexpr uint32_t kIqCta = kKvCta + kKvHeads;
constexpr uint32_t kIkCta = kIqCta + kIndexHeads;
constexpr uint32_t kCtas = kIkCta + 1;
constexpr uint32_t kCheckWords = 32;
constexpr uint32_t kSelectSlot = 31;

constexpr uint32_t kScoreThreads = 128;
constexpr uint32_t kMaxBlocks = kMaxArenaCells / kPool;
constexpr uint32_t kPageCells = 16;
constexpr uint32_t kMaxPages = kMaxArenaCells / kPageCells;

constexpr float kPoolInverse = 1.0f / static_cast<float>(kPool);

constexpr uint32_t kOk = 1;
constexpr uint32_t kNotFinite = 2;

static_assert(kQueryHeads * kFusedWidth == 12288 && kQueryHeads * kWidth == 6144,
              "the fused query row is the pinned 12288-wide projection");
static_assert(kKvHeads * kWidth == 512 && kIndexHeads * kIndexWidth == 512,
              "K/V and index queries are the pinned 512-wide projections");
static_assert(kMaxBlocks == 65536 && kMaxPages == 16384);
static_assert(kSelection + kPool - 1 == kMaxSelected && kNormWords == 768);
static_assert(kIkCta == 30 && kCtas == kSelectSlot && kCheckWords > kSelectSlot);

__device__ __forceinline__ bool finite(float x) { return x >= -FLT_MAX && x <= FLT_MAX; }

__device__ __forceinline__ bool aligned4(const void* span) {
    return span != nullptr && (reinterpret_cast<uintptr_t>(span) & 3u) == 0;
}

// A quiet NaN is the score span's only error signal: select refuses it, and the
// owner never reads a score in production.
__device__ __forceinline__ float quiet_nan() { return __uint_as_float(0x7fc00000u); }

// One CTA per role, so a launch that does not match leaves every `check` word at
// the owner's zero and the layer is refused rather than half-written.
__device__ __forceinline__ bool pinned_preprocess() {
    return gridDim.x == kCtas && gridDim.y == 1 && gridDim.z == 1 && blockDim.x == kThreads &&
           blockDim.y == 1 && blockDim.z == 1;
}

// `x / sqrt(mean(x^2) + epsilon)`, with the mean rounded to f32 before epsilon is
// added. `scratch` is the CTA's own kThreads-wide f64 row; `scale` receives the
// one value every thread of the CTA multiplies with. Uniform: every thread
// reaches both barriers, threads past `width` contributing a zero square.
__device__ __forceinline__ void rms_scale(const float* row, uint32_t width, float epsilon,
                                          double* scratch, float* scale) {
    const float value = threadIdx.x < width ? row[threadIdx.x] : 0.0f;
    scratch[threadIdx.x] = static_cast<double>(__fmul_rn(value, value));
    __syncthreads();
    if (threadIdx.x == 0) {
        // The reference's iterator order, so the f64 total is identical to the
        // CPU's before it is divided and rounded to f32.
        double total = 0.0;
        for (uint32_t i = 0; i < width; ++i) total += scratch[i];
        const float mean = static_cast<float>(total / static_cast<double>(width));
        *scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, epsilon)));
    }
    __syncthreads();
}

// Rotates the first `rotate` coordinates of a row the CTA has already written and
// synchronized. One lane per split-half pair; every other thread is idle and
// reports success. Returns whether the two written elements are finite.
__device__ __forceinline__ bool rotate(float* row, float theta_scale, uint32_t position) {
    if (threadIdx.x >= kHalf) return true;
    // `position * theta_scale^pair` by the reference's f32 recurrence: the same
    // multipliers in the same order, so the angled pair matches the host.
    float theta = static_cast<float>(position);
    for (uint32_t step = 0; step < threadIdx.x; ++step) theta = __fmul_rn(theta, theta_scale);
    float sine;
    float cosine;
    sincosf(theta, &sine, &cosine);
    const uint32_t low = threadIdx.x;
    const uint32_t high = low + kHalf;
    const float a = row[low];
    const float b = row[high];
    const float turned_low = __fsub_rn(__fmul_rn(a, cosine), __fmul_rn(b, sine));
    const float turned_high = __fadd_rn(__fmul_rn(a, sine), __fmul_rn(b, cosine));
    row[low] = turned_low;
    row[high] = turned_high;
    return finite(sine) && finite(cosine) && finite(turned_low) && finite(turned_high);
}

// `pool a` ranks after `pool b`: score descending, then the lower pool ID first.
// The comparison is total for finite scores, so the kept set does not depend on
// the order the heap happened to hold it in.
__device__ __forceinline__ bool worse(const float* scores, uint32_t a, uint32_t b) {
    const float score_a = scores[a];
    const float score_b = scores[b];
    return score_a < score_b || (score_a == score_b && a > b);
}

// The root of this heap is its worst kept pool, so admitting a candidate only has
// to displace that root.
__device__ __forceinline__ void sift_up(uint32_t* heap, uint32_t index, const float* scores) {
    while (index != 0) {
        const uint32_t parent = (index - 1) / 2;
        if (!worse(scores, heap[index], heap[parent])) return;
        const uint32_t held = heap[index];
        heap[index] = heap[parent];
        heap[parent] = held;
        index = parent;
    }
}

__device__ __forceinline__ void sift_down(uint32_t* heap, uint32_t size, const float* scores) {
    uint32_t index = 0;
    for (;;) {
        const uint32_t left = 2 * index + 1;
        if (left >= size) return;
        const uint32_t right = left + 1;
        const uint32_t child = right < size && worse(scores, heap[right], heap[left]) ? right
                                                                                       : left;
        if (!worse(scores, heap[child], heap[index])) return;
        const uint32_t held = heap[index];
        heap[index] = heap[child];
        heap[child] = held;
        index = child;
    }
}

// Logical cell `pos` lives in physical page `pages - 1 - pos/16` at offset
// `pos % 16`; the owner freezes that reversal when it opens the arena, so this is
// the only page map the descriptors carry.
__device__ __forceinline__ uint32_t physical_slot(uint32_t pages, uint32_t pos) {
    return (pages - 1u - pos / kPageCells) * kPageCells + pos % kPageCells;
}

}  // namespace qsa_idx

// Indexer inputs for one token, and the cell it completes.
//
// CTA ownership: 24 query heads norm and rotate the query half of the fused row
// and validate its gate half, 2 KV heads copy V and norm and rotate K into this
// token's cell, 4 index query heads norm and rotate their row in place, and the
// last CTA publishes the raw index key and pools the block this token completes.
// `iq` is an in/out span; every other output is written once.
extern "C" __global__ void daflash_qsa_preprocess_v1(
    const float* q_gate, const float* k, const float* v, float* iq, const float* ik,
    const float* norms, float* query, float* key_at_slot, float* value_at_slot,
    float* raw_index, float* pooled, uint32_t* check, uint32_t pos, float theta_scale,
    float epsilon) {
    using namespace qsa_idx;
    if (!pinned_preprocess()) return;
    if (!aligned4(q_gate) || !aligned4(k) || !aligned4(v) || !aligned4(iq) || !aligned4(ik) ||
        !aligned4(norms) || !aligned4(query) || !aligned4(key_at_slot) ||
        !aligned4(value_at_slot) || !aligned4(raw_index) || !aligned4(pooled) ||
        !aligned4(check) || pos >= kMaxArenaCells || !(theta_scale > 0.0f) ||
        !finite(theta_scale) || !(epsilon > 0.0f) || !finite(epsilon)) {
        return;
    }

    __shared__ double scratch[kThreads];
    __shared__ float scale;
    __shared__ uint32_t failed;
    if (threadIdx.x == 0) failed = 0;
    // Before any role can flag, and reached by every thread of every role.
    __syncthreads();

    const uint32_t thread = threadIdx.x;
    bool ok = true;

    if (blockIdx.x < kKvCta) {
        const uint32_t head = blockIdx.x;
        const float* const fused = q_gate + static_cast<size_t>(head) * kFusedWidth;
        const float raw = fused[thread];
        // The gate half has no status channel of its own: the gate entry reads it
        // straight from this fused row, so this CTA is where a bad gate is caught.
        const float gate = fused[kWidth + thread];
        const float weight = norms[kQNorm + thread];
        rms_scale(fused, kWidth, epsilon, scratch, &scale);
        float* const row = query + static_cast<size_t>(head) * kWidth;
        const float normed = __fmul_rn(__fmul_rn(raw, scale), weight);
        row[thread] = normed;
        ok = finite(raw) && finite(gate) && finite(weight) && finite(scale) && finite(normed);
        __syncthreads();
        ok = rotate(row, theta_scale, pos) && ok;
    } else if (blockIdx.x < kIqCta) {
        const uint32_t head = blockIdx.x - kKvCta;
        const size_t base = static_cast<size_t>(head) * kWidth;
        const float raw = k[base + thread];
        const float copied = v[base + thread];
        const float weight = norms[kKNorm + thread];
        // V is copied as projected; K is normed and rotated into this token's
        // cell, which is the only arena cell this entry writes.
        value_at_slot[base + thread] = copied;
        rms_scale(k + base, kWidth, epsilon, scratch, &scale);
        const float normed = __fmul_rn(__fmul_rn(raw, scale), weight);
        float* const cell = key_at_slot + base;
        cell[thread] = normed;
        ok = finite(raw) && finite(copied) && finite(weight) && finite(scale) && finite(normed);
        __syncthreads();
        ok = rotate(cell, theta_scale, pos) && ok;
    } else if (blockIdx.x < kIkCta) {
        const uint32_t head = blockIdx.x - kIqCta;
        const bool owning = thread < kIndexWidth;
        float* const row = iq + static_cast<size_t>(head) * kIndexWidth;
        const float raw = owning ? row[thread] : 0.0f;
        const float weight = owning ? norms[kIqNorm + thread] : 0.0f;
        rms_scale(row, kIndexWidth, epsilon, scratch, &scale);
        if (owning) {
            const float normed = __fmul_rn(__fmul_rn(raw, scale), weight);
            row[thread] = normed;
            ok = finite(raw) && finite(weight) && finite(scale) && finite(normed);
        }
        __syncthreads();
        ok = rotate(row, theta_scale, pos) && ok;
    } else {
        const bool owning = thread < kIndexWidth;
        const bool completes = pos % kPool == kPool - 1;
        const float raw = owning ? ik[thread] : 0.0f;
        float* const raw_row = raw_index + static_cast<size_t>(pos) * kIndexWidth;
        // The incomplete block's row; only the completing token writes it.
        float* const block = pooled + static_cast<size_t>(pos / kPool) * kIndexWidth;
        if (owning) raw_row[thread] = raw;
        ok = !owning || finite(raw);
        if (completes) {
            // The three earlier raw members are this block's own rows, written by
            // the tokens that opened it, so the sum needs no history upload. Each
            // thread sums only its own coordinate, so no tile or barrier is needed
            // between the members.
            float mean = 0.0f;
            if (owning) {
                const float* const previous =
                    raw_index + static_cast<size_t>(pos - (kPool - 1)) * kIndexWidth;
                float sum = __fadd_rn(previous[thread], previous[kIndexWidth + thread]);
                sum = __fadd_rn(sum, previous[2 * kIndexWidth + thread]);
                sum = __fadd_rn(sum, raw);
                mean = __fmul_rn(sum, kPoolInverse);
                block[thread] = mean;
                ok = ok && finite(mean);
            }
            rms_scale(block, kIndexWidth, epsilon, scratch, &scale);
            if (owning) {
                const float normed = __fmul_rn(__fmul_rn(mean, scale), norms[kIkNorm + thread]);
                block[thread] = normed;
                ok = ok && finite(scale) && finite(normed);
            }
            // Normed, then rotated at the block's first member.
            __syncthreads();
            ok = rotate(block, theta_scale, pos - (kPool - 1)) && ok;
        }
    }

    if (!ok) atomicOr(&failed, 1u);
    __syncthreads();
    if (thread == 0) check[blockIdx.x] = failed == 0 ? kOk : kNotFinite;
}

// One score per completed pool: `sum over index heads of relu(iq . pooled)` scaled
// by `1/sqrt(index_width)`, with every dot accumulated in coordinate order.
//
// The span is only launched above 512 pools, and each surviving score ranks one
// pool exactly; throughput at long context is secondary to that exact order.
extern "C" __global__ void daflash_qsa_score_v1(const float* iq, const float* pooled,
                                                float* scores, uint32_t blocks) {
    using namespace qsa_idx;
    if (blockDim.x != kScoreThreads || blockDim.y != 1 || blockDim.z != 1) return;
    if (!aligned4(iq) || !aligned4(pooled) || !aligned4(scores)) return;
    if (blocks == 0 || blocks > kMaxBlocks) return;
    const float inv_dim = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(kIndexWidth)));
    const uint32_t stride = gridDim.x * kScoreThreads;
    for (uint32_t block = blockIdx.x * kScoreThreads + threadIdx.x; block < blocks;
         block += stride) {
        const float* const key = pooled + static_cast<size_t>(block) * kIndexWidth;
        bool ok = true;
        float score = 0.0f;
        for (uint32_t head = 0; head < kIndexHeads; ++head) {
            const float* const row = iq + head * kIndexWidth;
            float dot = 0.0f;
            for (uint32_t i = 0; i < kIndexWidth; ++i) {
                const float query = row[i];
                const float value = key[i];
                ok = ok && finite(query) && finite(value);
                dot = __fadd_rn(dot, __fmul_rn(query, value));
            }
            ok = ok && finite(dot);
            score = __fadd_rn(score, dot > 0.0f ? dot : 0.0f);
        }
        score = __fmul_rn(score, inv_dim);
        scores[block] = ok && finite(score) ? score : quiet_nan();
    }
}

// The cells this token attends: the best 512 complete pools by score, ascending by
// logical position, then the incomplete causal tail that no complete pool speaks
// for. Writes one Row and its Cells at `descriptors` and publishes `check[31]`
// last; every failure path leaves the zero Row the entry publishes first, so a
// refused call cannot expose a stale selection.
extern "C" __global__ void daflash_qsa_select_v1(const float* scores, void* descriptors,
                                                 uint32_t* heap, uint32_t* check, uint32_t pos,
                                                 uint32_t pages) {
    using namespace qsa_idx;
    // One writer makes the launch shape immaterial: a stray CTA or thread cannot
    // produce a second, differently ordered cell list.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (!aligned4(descriptors) || !aligned4(check)) return;
    abi::Row* const row = static_cast<abi::Row*>(descriptors);
    abi::Cell* const cells = reinterpret_cast<abi::Cell*>(static_cast<unsigned char*>(descriptors) +
                                                         sizeof(abi::Row));
    *row = abi::Row{0, 0, 0, 0};
    // `pos` must be an in-arena cell: the page map is only defined inside it.
    if (pages < 1 || pages > kMaxPages || pos >= kMaxArenaCells || pos / kPageCells >= pages) {
        return;
    }

    const uint32_t visible = pos + 1;
    const uint32_t blocks = visible / kPool;
    const uint32_t tail = visible % kPool;
    const uint32_t keep = blocks < kMaxPools ? blocks : kMaxPools;
    if (blocks > kMaxPools) {
        // Ranking needs both spans; at or below 512 pools every complete pool is
        // kept, so the selector never reads a score it did not need.
        if (!aligned4(scores) || !aligned4(heap)) return;
        uint32_t held = 0;
        for (uint32_t id = 0; id < blocks; ++id) {
            if (!finite(scores[id])) return;
            if (held < kMaxPools) {
                heap[held] = id;
                sift_up(heap, held, scores);
                ++held;
            } else if (worse(scores, heap[0], id)) {
                heap[0] = id;
                sift_down(heap, kMaxPools, scores);
            }
        }
        // The heap is the kept set; its order is not. Ascending IDs are what the
        // cell list and its consumer require.
        for (uint32_t i = 1; i < held; ++i) {
            const uint32_t id = heap[i];
            uint32_t at = i;
            while (at != 0 && heap[at - 1] > id) {
                heap[at] = heap[at - 1];
                --at;
            }
            heap[at] = id;
        }
    }

    uint32_t used = 0;
    for (uint32_t rank = 0; rank < keep; ++rank) {
        const uint32_t pool = blocks > kMaxPools ? heap[rank] : rank;
        for (uint32_t member = 0; member < kPool; ++member) {
            const uint32_t key_pos = pool * kPool + member;
            cells[used].key_pos = key_pos;
            // The slot comes from the CELL's logical position, not the query's.
            cells[used].physical_slot = physical_slot(pages, key_pos);
            ++used;
        }
    }
    // Only the incomplete block is a tail: the complete pools this call dropped
    // speak for their own cells, so their positions are not kept.
    for (uint32_t key_pos = blocks * kPool; key_pos < visible; ++key_pos) {
        cells[used].key_pos = key_pos;
        cells[used].physical_slot = physical_slot(pages, key_pos);
        ++used;
    }

    *row = abi::Row{0, keep * kPool + tail, pos, visible};
    check[kSelectSlot] = kOk;
}
