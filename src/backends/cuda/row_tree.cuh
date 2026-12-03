// Shared tree-reduction helpers for the packed Q6_K and Q8_0 row kernels.
//
// Two consumers fold the same stored blocks: the GDN projections
// (`gdn_projection.cu`, which stages an activation tile and takes runtime
// width/rows) and the prepared-operand expert entries (`expert_prepared.cu`,
// which reads the prepared activation bytes straight from the caller's span and
// has compile-time geometry). The arithmetic is the pinned x86 Broadwell
// `ggml_vec_dot_q6_K_q8_K` / `ggml_vec_dot_q8_0_q8_0` lane structure, which is
// `src/kernels/activation.rs::dot_q6k_q8k` / `q8_0_lane_dot`; the ordered scalar
// chain cannot reproduce it (that is the measured M12 gap). It stays in one
// definition here, so a change to the tree cannot reach one consumer only.
//
// A leaf folds exactly one stored weight block against one stored activation
// block into that lane's accumulator. Everything else -- row stride, block
// traversal order, activation staging, warp participation, the guard and the
// final reduction -- stays with the caller, because that is where the two
// consumers legitimately differ.
//
// Numerics fixed here: eight i32 lane partials per 256-value Q6_K block (each
// covering four lanes of a 32-lane plane), the -32 code offset subtracted as one
// shift of the paired 16-value activation sums on a different lane than the one
// that carried the products, one `__fmaf_rn` per block into the lane's f32
// accumulator, and the `hsum_float_8` grouping in `hsum_ordered`. The fp16 scale
// product and the block product are separate operations, so the image must still
// be built with `--fmad=false --ftz=false`.
//
// Layouts are the GGML GGUF block definitions (Q6_K type 14, Q8_0 type 8, Q8_K
// the prepared activation block). They are stated once, here, with the byte
// arithmetic asserted, so a consumer cannot restate a stride that has drifted.
#ifndef DAFLASH_CUDA_ROW_TREE_CUH
#define DAFLASH_CUDA_ROW_TREE_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace daflash_row_tree {

// Q8_K prepared activation: f32 d, 256 signed quants, 16 i16 group sums.
constexpr uint32_t kQ8kLanes = 256;
constexpr uint32_t kQ8kQuants = 4;
constexpr uint32_t kQ8kSums = kQ8kQuants + kQ8kLanes;
constexpr uint32_t kQ8kBytes = 292;
// Q8_0: fp16 d, 32 signed quants.
constexpr uint32_t kQ8_0Lanes = 32;
constexpr uint32_t kQ8_0Quants = 2;
constexpr uint32_t kQ8_0Bytes = 34;
// Q6_K: 128 low-nibble bytes, 64 high-bit-pair bytes, 16 group scales, fp16 d.
constexpr uint32_t kQ6kBytes = 210;
constexpr uint32_t kQ6kScales = 192;
constexpr uint32_t kQ6kScale = 208;

static_assert(kQ8kSums + 2u * (kQ8kLanes / 16u) == kQ8kBytes,
              "Q8_K stride must cover quants and group sums");
static_assert(kQ8_0Quants + kQ8_0Lanes == kQ8_0Bytes, "Q8_0 stride must cover its quants");
static_assert(kQ6kScales + 16u == kQ6kScale && kQ6kScale + 2u == kQ6kBytes,
              "Q6_K stride must cover scales and the fp16 scale");

// Lane partials of the pinned x86 kernels: one i32 vector per block.
constexpr uint32_t kPartials = 8;
constexpr uint32_t kFullWarp = 0xffffffffu;

// ---------------------------------------------------------------------------
// Little-endian field readers and the reference's binary16 expansion. Bytes may
// be unaligned: Q8_0 advances 34 bytes at a time, so blocks alternate parity.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t le16(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// Reference `half`, expanded bit for bit: denormals become normal binary32
// values, 31 exponent becomes infinity or a NaN with the payload shifted, and
// the sign is preserved including -0.
__device__ __forceinline__ float f16_to_f32(uint32_t half_bits) {
    const uint32_t sign = (half_bits & 0x8000u) << 16;
    const uint32_t exponent = (half_bits >> 10) & 31u;
    const uint32_t fraction = half_bits & 1023u;
    uint32_t magnitude;
    if (exponent == 0u) {
        if (fraction == 0u) {
            magnitude = 0u;
        } else {
            const uint32_t shift = __clz(fraction) - 21u;
            magnitude = ((113u - shift) << 23) | (((fraction << shift) & 1023u) << 13);
        }
    } else if (exponent == 31u) {
        magnitude = 0x7f800000u | (fraction << 13);
    } else {
        magnitude = ((exponent + 112u) << 23) | (fraction << 13);
    }
    return __uint_as_float(sign | magnitude);
}

// Reference `signed_byte`/`i16::from_le_bytes`: two's-complement
// reinterpretation without relying on the pre-C++20 implementation-defined
// narrowing conversions.
__device__ __forceinline__ int32_t signed_byte(uint32_t byte) {
    return static_cast<int32_t>(byte & 0xffu) - ((byte & 0x80u) != 0u ? 256 : 0);
}

__device__ __forceinline__ int32_t signed_half(uint32_t bits) {
    return static_cast<int32_t>(bits & 0xffffu) - ((bits & 0x8000u) != 0u ? 65536 : 0);
}

// ---------------------------------------------------------------------------
// Horizontal sum of the eight block partials. The reference tree needs the
// partials in a fixed order, so gather lane 4 * m's partial instead of
// rearranging the sum: ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)).
// Callers must invoke it with the full warp active, after every block is folded.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float hsum_ordered(float partial) {
    float lane_partial[kPartials];
#pragma unroll
    for (uint32_t i = 0; i < kPartials; ++i) {
        lane_partial[i] = __shfl_sync(kFullWarp, partial, 4u * i);
    }
    return ((lane_partial[0] + lane_partial[4]) + (lane_partial[2] + lane_partial[6])) +
           ((lane_partial[1] + lane_partial[5]) + (lane_partial[3] + lane_partial[7]));
}

// ---------------------------------------------------------------------------
// Block leaves.
// ---------------------------------------------------------------------------

// One Q6_K lane code, as the reference `q6k_code`: the low nibble plane and the
// high bit pair of `lane` in 32-lane plane `plane` of 128-value half `half`.
__device__ __forceinline__ int32_t q6k_code(const uint8_t* block, uint32_t half, uint32_t plane,
                                            uint32_t lane) {
    const uint32_t low =
        (block[64u * half + 32u * (plane & 1u) + lane] >> (4u * (plane >> 1))) & 0x0fu;
    const uint32_t high = (block[128u + 32u * half + lane] >> (2u * plane)) & 3u;
    return static_cast<int32_t>(low | (high << 4));
}

// Fold one Q6_K weight block (`w`, 210 B) against one Q8_K activation block
// (`a`, 292 B) into this lane's accumulator. `lane` is the calling thread's
// position in the warp; `acc` is lane 0's running sum for partial 0 and lane m's
// for partial m. Every lane must call with the same two block pointers and the
// full warp active: the leaves exchange i32 products across four-lane groups.
__device__ __forceinline__ float q6k_step(const uint8_t* w, const uint8_t* a, uint32_t lane,
                                          float acc) {
    const uint32_t partial = lane >> 2;      // this lane's i32 partial index
    const uint32_t scale_half = lane >> 4;   // reference `m / 4`
    int32_t lane_partial = 0;
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
#pragma unroll
        for (uint32_t plane = 0; plane < 4u; ++plane) {
            const int32_t code = q6k_code(w, half, plane, lane);
            const int32_t quant =
                signed_byte(a[kQ8kQuants + kQ8kLanes / 2u * half + 32u * plane + lane]);
            int32_t product = code * quant;
            product += __shfl_xor_sync(kFullWarp, product, 1u);
            product += __shfl_xor_sync(kFullWarp, product, 2u);
            lane_partial += product *
                            signed_byte(w[kQ6kScales + 8u * half + 2u * plane + scale_half]);
        }
    }
    const int32_t sums_lo = signed_half(le16(a + kQ8kSums + 4u * partial));
    const int32_t sums_hi = signed_half(le16(a + kQ8kSums + 4u * partial + 2u));
    lane_partial -= 32 * (sums_lo * signed_byte(w[kQ6kScales + 2u * partial]) +
                          sums_hi * signed_byte(w[kQ6kScales + 2u * partial + 1u]));
    const float d = __uint_as_float(le32(a)) * f16_to_f32(le16(w + kQ6kScale));
    return __fmaf_rn(d, static_cast<float>(lane_partial), acc);
}

// Fold one Q8_0 weight block (`w`, 34 B) against one Q8_0 activation block
// (`a`, 34 B) into this lane's accumulator: the fp16 scale product, one exact
// four-lane integer sum per group, then a fused multiply-add. Prepared quants
// stay within -127..=127, so the pinned integer path's sign and saturation
// tricks cannot change an exact i32 product. Same warp requirement as
// `q6k_step`.
__device__ __forceinline__ float q8_0_step(const uint8_t* w, const uint8_t* a, uint32_t lane,
                                           float acc) {
    int32_t product = signed_byte(w[kQ8_0Quants + lane]) * signed_byte(a[kQ8_0Quants + lane]);
    product += __shfl_xor_sync(kFullWarp, product, 1u);
    product += __shfl_xor_sync(kFullWarp, product, 2u);
    const float d = f16_to_f32(le16(w)) * f16_to_f32(le16(a));
    return __fmaf_rn(d, static_cast<float>(product), acc);
}

}  // namespace daflash_row_tree

#endif  // DAFLASH_CUDA_ROW_TREE_CUH
