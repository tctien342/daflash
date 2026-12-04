// KER-01 / MOD-05 Qwen4 packed matvec: stored packed weights against F32
// activations, one warp per output feature, up to four activation slots folded
// per decoded weight.
//
// Ported from llama.cpp 918fe468dbaae80bcdaf975c1b368023f2578ead (MIT, ggml
// authors; license text in `expert_mmvq/LICENSE.ggml`): the Q4_K/Q5_K
// scale-and-minimum extraction of `ggml/src/ggml-cuda/common.cuh`, the
// Q4_K/Q5_K/Q8_0 block decode and byte offsets of
// `ggml/src/ggml-cuda/dequantize.cuh`, and the warp-per-output reduction shape of
// `ggml/src/ggml-cuda/mmvq.cu`. The Q6_K block leaf is this tree's own
// `daflash_cuda_row::decode_q6_k` (q2_q6.cuh), reused unchanged. The
// quantized-activation vec-dot paths (llama.cpp `vecdotq.cuh`, Basalt
// `native_mmvq.cu`) have no F32-activation equivalent, so only the stored-block
// decoding and the reduction shape are ported.
//
// Numerics (--fmad=false --ftz=false): every weight decodes to the value
// `src/kernels.rs` produces, in the same operation order, and each `weight * x`
// is a separate multiply and add, so `kernels::dot_row` stays an independent
// oracle (T1). Only the summation order differs: a warp tree per output feature
// instead of a row walk.
//
// Launch geometry, fixed for every entry below: block (128,1,1) = four warps, one
// output feature per warp; grid.y picks the group of four slots that share the
// decoded weights, so grid is (ceil(M/4), ceil(n/4), 1) dense and
// (ceil(M/4), groups_count, 1) routed.
//
// Spans are caller-owned: `weight` holds M complete packed rows of K values
// (dense) or 256 * M in expert-major order (routed), `x` is n (or n * 8) F32 rows
// of K, `y` is n (or n * 8) F32 rows of M, `groups` is 5 u32 per group. Packed
// weight bytes are assembled byte-wise, so a weight span needs no alignment
// beyond `uint8_t`; F32 spans must be aligned. No spans may overlap, and all stay
// live and unchanged until the launch stream completes. Weight addressing is
// 64-bit.

#include <cuda_runtime.h>
#include <stdint.h>

#include "q2_q6.cuh"

namespace {

using daflash_cuda_row::decode_q6_k;
using daflash_cuda_row::f16_to_f32;
using daflash_cuda_row::f32_from_bits;
using daflash_cuda_row::load_le16;

constexpr uint32_t kWarp = 32;
constexpr uint32_t kWarps = 4;              // one warp per output feature
constexpr uint32_t kThreads = kWarp * kWarps;
constexpr uint32_t kSlots = 4;              // activation slots per decoded weight
constexpr uint32_t kExpertCount = 256;      // routed rows are indexed by this fixed count
constexpr uint32_t kPaddingSlot = 0xffffffffu;  // UINT32_MAX slot sentinel
constexpr uint32_t kWarpMask = 0xffffffffu;

// GGML block geometry of the five stored formats this file reads. Type numbers
// are not dispatched on; the entry point names the format, as `manifest::DType`
// does on the CPU side.
constexpr uint32_t kQ4kValues = 256, kQ4kBytes = 144;
constexpr uint32_t kQ5kValues = 256, kQ5kBytes = 176;
constexpr uint32_t kQ6kValues = 256, kQ6kBytes = 210;
constexpr uint32_t kQ8_0Values = 32, kQ8_0Bytes = 34;
constexpr uint32_t kBf16Values = 1, kBf16Bytes = 2;

static_assert(2 + 2 + 12 + 128 == kQ4kBytes, "Q4_K stride must cover scales and quants");
static_assert(2 + 2 + 12 + 32 + 128 == kQ5kBytes,
              "Q5_K stride must cover scales, high bits and quants");
static_assert(128 + 64 + 16 + 2 == kQ6kBytes,
              "Q6_K stride must cover planes, group scales and the fp16 scale");
static_assert(2 + 32 == kQ8_0Bytes, "Q8_0 stride must cover its quants");

// ---------------------------------------------------------------------------
// Stored-block decoders. `lane` is the value index inside the block.
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t signed_byte(uint32_t byte) {
    return static_cast<int32_t>(byte & 0xffu) - ((byte & 0x80u) != 0u ? 256 : 0);
}

// llama.cpp `get_scale_min_k4`: the first four groups keep the low six bits of
// their own scale and minimum byte; groups four to seven pack the high two bits
// into bits 6..7 of the corresponding first-half byte.
__device__ __forceinline__ void q45k_scale_min(const uint8_t* scales, uint32_t group,
                                               int32_t* scale, int32_t* min) {
    if (group < 4u) {
        *scale = scales[group] & 63u;
        *min = scales[group + 4u] & 63u;
    } else {
        *scale = (scales[group + 4u] & 15u) | ((scales[group - 4u] >> 6u) << 4u);
        *min = (scales[group + 4u] >> 4u) | ((scales[group] >> 6u) << 4u);
    }
}

// Q4_K and Q5_K share the scale/minimum layout and differ in the quant payload
// offset (16 for Q4_K, past the 32 high-bit bytes for Q5_K) and in one extra
// high bit per value.
template <uint32_t Payload, bool HighBits>
__device__ __forceinline__ float decode_q45_k(const uint8_t* block, uint32_t lane) {
    const uint32_t group = lane / 32u;
    int32_t scale = 0;
    int32_t min = 0;
    q45k_scale_min(block + 4u, group, &scale, &min);
    const float d = f16_to_f32(load_le16(block)) * static_cast<float>(scale);
    const float m = f16_to_f32(load_le16(block + 2u)) * static_cast<float>(min);
    const uint32_t nibble =
        (block[Payload + 32u * (group / 2u) + lane % 32u] >> (4u * (group % 2u))) & 15u;
    const uint32_t high = HighBits ? ((block[16u + lane % 32u] >> group) & 1u) << 4u : 0u;
    return d * static_cast<float>(nibble | high) - m;
}

// Q8_0: fp16 scale and 32 signed quants.
__device__ __forceinline__ float decode_q8_0(const uint8_t* block, uint32_t lane) {
    const float d = f16_to_f32(load_le16(block));
    return d * static_cast<float>(signed_byte(block[2u + lane]));
}

// BF16: one value per block, widened exactly (the low 16 bits are zero).
__device__ __forceinline__ float decode_bf16(const uint8_t* block, uint32_t) {
    return f32_from_bits(static_cast<uint32_t>(load_le16(block)) << 16u);
}

// ---------------------------------------------------------------------------
// Row dot. Rows are a whole number of blocks; the caller's K guarantees that.
// ---------------------------------------------------------------------------

template <uint32_t BlockValues, uint32_t BlockBytes>
__device__ __forceinline__ uint64_t packed_row_bytes(uint32_t k) {
    return static_cast<uint64_t>(k / BlockValues) * BlockBytes;
}

// One slot group: an activation row per slot and the output row each live slot
// owns. A dead slot keeps a zero pointer and its bit clear in `mask`. The slot
// loops that fill and read this struct are unrolled, so `row[s]`/`output[s]` stay
// constant indices and the group lives in registers.
struct SlotGroup {
    const float* input[kSlots];
    float* output[kSlots];
    uint32_t mask;
};

// One packed weight row against a slot group: every lane walks each 32nd
// position, decodes the weight once and folds it into each live slot.
template <uint32_t BlockValues, uint32_t BlockBytes, float (*Decode)(const uint8_t*, uint32_t)>
__device__ __forceinline__ void dot_row_slots(const uint8_t* packed_row, uint32_t k,
                                              const SlotGroup& group, uint32_t lane,
                                              float acc[kSlots]) {
    for (uint32_t p = lane; p < k; p += kWarp) {
        const uint8_t* block = packed_row + static_cast<uint64_t>(p / BlockValues) * BlockBytes;
        const float weight = Decode(block, p % BlockValues);
#pragma unroll
        for (uint32_t s = 0; s < kSlots; ++s) {
            if ((group.mask & (1u << s)) != 0u) {
                acc[s] += weight * group.input[s][p];
            }
        }
    }
}

// Warp tree reduction of one lane accumulator. Every lane of the warp must call
// it; only lane 0 holds the complete sum afterwards.
__device__ __forceinline__ float warp_tree_sum(float value) {
#pragma unroll
    for (uint32_t offset = kWarp / 2u; offset > 0u; offset >>= 1u) {
        value += __shfl_down_sync(kWarpMask, value, offset);
    }
    return value;
}

// One warp's share of a slot group: feature `blockIdx.x * kWarps + warp` of the
// packed row `feature_base + feature`, against the group's live slots.
template <uint32_t BlockValues, uint32_t BlockBytes, float (*Decode)(const uint8_t*, uint32_t)>
__device__ __forceinline__ void project_group(const uint8_t* weight, uint32_t k, uint32_t m,
                                              uint64_t feature_base, const SlotGroup& group) {
    const uint32_t lane = threadIdx.x % kWarp;
    const uint32_t feature = blockIdx.x * kWarps + threadIdx.x / kWarp;
    // A tail feature has no row and no destination. The whole warp leaves
    // together, so the tree below still runs with every lane active.
    if (feature >= m) return;
    const uint8_t* packed_row =
        weight + (feature_base + static_cast<uint64_t>(feature)) *
                     packed_row_bytes<BlockValues, BlockBytes>(k);

    float acc[kSlots] = {};
    dot_row_slots<BlockValues, BlockBytes, Decode>(packed_row, k, group, lane, acc);
    float total[kSlots];
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
        total[s] = warp_tree_sum(acc[s]);
    }
    if (lane != 0u) return;
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
        if ((group.mask & (1u << s)) != 0u) {
            group.output[s][feature] = total[s];
        }
    }
}

// ---------------------------------------------------------------------------
// Entry bodies.
// ---------------------------------------------------------------------------

// Dense: row-major weight [M, K packed], x [n, K], y [n, M]. Slot s of a group is
// token blockIdx.y * 4 + s; a slot at or past n is masked out.
template <uint32_t BlockValues, uint32_t BlockBytes, float (*Decode)(const uint8_t*, uint32_t)>
__device__ __forceinline__ void dense_mmvq(const uint8_t* weight, const float* x, float* y,
                                           uint32_t k, uint32_t m, uint32_t n) {
    if (m == 0u || n == 0u || k == 0u || (k % BlockValues) != 0u) return;
    const uint32_t first = blockIdx.y * kSlots;
    SlotGroup group;
    group.mask = 0u;
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
        const uint32_t slot = first + s;
        const bool live = slot < n;
        group.input[s] = x + (live ? static_cast<uint64_t>(slot) * k : 0u);
        group.output[s] = y + (live ? static_cast<uint64_t>(slot) * m : 0u);
        if (live) group.mask |= 1u << s;
    }
    project_group<BlockValues, BlockBytes, Decode>(weight, k, m, 0u, group);
}

// Routed: one pre-grouped top-k group per blockIdx.y. `groups` is flat, five u32
// per group: (expert_id, slot0..slot3). Slot = token * 8 + rank, in [0, n * 8) or
// UINT32_MAX for padding. Weights are indexed by the fixed 256-expert layout, then
// M rows, then the packed K row. Gate/up read x[slot / 8] (one row per token);
// the down projection reads x[slot] (one row per rank, `input_per_rank` = 1).
template <uint32_t BlockValues, uint32_t BlockBytes, float (*Decode)(const uint8_t*, uint32_t)>
__device__ __forceinline__ void routed_mmvq(const uint8_t* weight, const float* x, float* y,
                                            const uint32_t* groups, uint32_t k, uint32_t m,
                                            uint32_t n, uint32_t input_per_rank) {
    if (m == 0u || n == 0u || k == 0u || (k % BlockValues) != 0u || input_per_rank > 1u) return;
    const uint32_t* entry = groups + static_cast<uint64_t>(blockIdx.y) * 5u;
    const uint32_t expert = entry[0];
    if (expert >= kExpertCount) return;
    const uint32_t slots = n * 8u;
    SlotGroup group;
    group.mask = 0u;
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
        const uint32_t slot = entry[1u + s];
        const bool live = slot != kPaddingSlot && slot < slots;
        const uint32_t input_row = input_per_rank == 0u ? slot / 8u : slot;
        group.input[s] = x + (live ? static_cast<uint64_t>(input_row) * k : 0u);
        group.output[s] = y + (live ? static_cast<uint64_t>(slot) * m : 0u);
        if (live) group.mask |= 1u << s;
    }
    project_group<BlockValues, BlockBytes, Decode>(weight, k, m,
                                                   static_cast<uint64_t>(expert) * m, group);
}

}  // namespace

// ---------------------------------------------------------------------------
// Dense ABI: (weight, x, y, K, M, n), grid (ceil(M/4), ceil(n/4), 1),
// block (128, 1, 1). Supported K is a positive multiple of the format's block
// width (256 for Q4_K/Q5_K/Q6_K, 32 for Q8_0, any K for BF16); M may have tails.
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q4_k_mmvq_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    uint32_t k, uint32_t m, uint32_t n) {
    dense_mmvq<kQ4kValues, kQ4kBytes, decode_q45_k<16u, false>>(weight, x, y, k, m, n);
}

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q5_k_mmvq_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    uint32_t k, uint32_t m, uint32_t n) {
    dense_mmvq<kQ5kValues, kQ5kBytes, decode_q45_k<48u, true>>(weight, x, y, k, m, n);
}

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q6_k_mmvq_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    uint32_t k, uint32_t m, uint32_t n) {
    dense_mmvq<kQ6kValues, kQ6kBytes, decode_q6_k>(weight, x, y, k, m, n);
}

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q8_0_mmvq_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    uint32_t k, uint32_t m, uint32_t n) {
    dense_mmvq<kQ8_0Values, kQ8_0Bytes, decode_q8_0>(weight, x, y, k, m, n);
}

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_bf16_mmvq_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    uint32_t k, uint32_t m, uint32_t n) {
    dense_mmvq<kBf16Values, kBf16Bytes, decode_bf16>(weight, x, y, k, m, n);
}

// ---------------------------------------------------------------------------
// Routed ABI: (weight, x, y, groups, K, M, n, input_per_rank), grid
// (ceil(M/4), groups_count, 1), block (128, 1, 1). n is 1..16 tokens. Qwen4
// expert shapes are K = 2048, M = 512 for gate/up and K = 512, M = 2048 for down.
// Gate and up run as separate launches; no SiLU is fused here.
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q4_k_routed_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    const uint32_t* __restrict__ groups, uint32_t k, uint32_t m, uint32_t n,
    uint32_t input_per_rank) {
    routed_mmvq<kQ4kValues, kQ4kBytes, decode_q45_k<16u, false>>(weight, x, y, groups, k, m, n,
                                                    input_per_rank);
}

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q5_k_routed_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    const uint32_t* __restrict__ groups, uint32_t k, uint32_t m, uint32_t n,
    uint32_t input_per_rank) {
    routed_mmvq<kQ5kValues, kQ5kBytes, decode_q45_k<48u, true>>(weight, x, y, groups, k, m, n,
                                                    input_per_rank);
}

extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_q6_k_routed_v1(
    const uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    const uint32_t* __restrict__ groups, uint32_t k, uint32_t m, uint32_t n,
    uint32_t input_per_rank) {
    routed_mmvq<kQ6kValues, kQ6kBytes, decode_q6_k>(weight, x, y, groups, k, m, n,
                                                    input_per_rank);
}
