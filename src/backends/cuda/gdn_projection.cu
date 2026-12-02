// KER-04 GDN activation encoders and packed projections for the M9 shape.
//
// Source-only asset: the owner links this text into one CUDA translation unit
// with the other GDN units, so every file-private helper lives in namespace
// gdn_proj and only the ABI entries at the end have external linkage. Nothing
// here allocates, validates, launches or sequences; Rust owns the committed
// buffers, the launch order, the settle and the host-side check.
//
// Numerical contract: each entry reproduces src/kernels/activation.rs, which is
// the pinned x86 Broadwell vec_dot lane order - not merely the same integer
// block sums. The reference fuses only the multiply-adds named per kernel below;
// this file writes __fmaf_rn for exactly those and a separate multiply and add
// everywhere else, and is built with --fmad=false --ftz=false --prec-div=true,
// so no other contraction or flush can occur.
//
// Launch geometry, chosen before implementation and reported to the owner:
//   * daflash_gdn_encode_q8k_v1: grid 10 x block 32 over 2560 values, one
//     256-value Q8_K block per CTA. Lane L owns values 8L..8L+7, so one lane
//     pair covers one 16-value bsum group and sums it with a single exact
//     integer exchange.
//   * daflash_gdn_encode_q8_v1: grid (width / 32) x block 32, one value per lane.
//   * the three projections: block of 8 warps (256 threads), one row per warp,
//     grid ceil(rows / 8). All warps of a block dot the same activation, so a
//     block stages it in shared tiles of at most kTileBytes and each warp reads
//     its own weight row straight from the packed span, 32 lanes covering 32
//     adjacent bytes.
//
// `bad` is the layer-shared status word: zero before the layer, read only after
// the layer settles, non-zero fails it. This unit contributes
//   bit 0  a non-finite activation value (sanitized to zero, then encoded)
//   bit 1  an activation scale the reference cannot represent
// A flagged encoder still writes a complete, deterministic block so a later
// stage never reads uninitialized bytes; the host decision discards the layer.
//
// Span requirements, all caller-checked: `x` is width f32 values, `encoded` is
// width/256 Q8_K bytes or width/32 Q8_0 bytes, a weight span is one packed row
// of width values in the stored layout (little-endian bytes, so an F32 row is
// little-endian binary32), `output` is rows f32 values, and no two spans
// overlap. All launches use the legacy default stream; every span must stay
// live and unchanged until the stream completes.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This source cut targets sm_120 only"
#endif

namespace gdn_proj {

// Stored GGML block layouts. Q6_K and Q8_K hold 256 values, Q8_0 holds 32.
constexpr uint32_t kQ8kLanes = 256;
constexpr uint32_t kQ8kBytes = 292;      // f32 d, 256 quants, 16 i16 bsums
constexpr uint32_t kQ8kGroup = 16;       // values per bsum
constexpr uint32_t kQ8kQuants = 4;       // byte offset of the first quant
constexpr uint32_t kQ8kSums = kQ8kQuants + kQ8kLanes;
constexpr uint32_t kQ8kPerLane = kQ8kLanes / 32;
// The encoder's lane pair covers exactly one bsum group, so one exchange sums it.
static_assert(2u * kQ8kPerLane == kQ8kGroup, "Q8_K lane pair must cover one sum group");
constexpr uint32_t kQ8_0Lanes = 32;
constexpr uint32_t kQ8_0Bytes = 34;      // fp16 d, 32 quants
constexpr uint32_t kQ8_0Quants = 2;
constexpr uint32_t kQ6kBytes = 210;      // 128 ql, 64 qh, 16 scales, fp16 d
constexpr uint32_t kQ6kScales = 192;
constexpr uint32_t kQ6kScale = 208;

// Pinned x86 lane structure: eight i32 partials per block, and four eight-lane
// fused f32 accumulators per 32-lane step of an F32 row.
constexpr uint32_t kPartials = 8;
constexpr uint32_t kF32Lanes = 8;
constexpr uint32_t kF32Accumulators = 4;
constexpr uint32_t kF32Step = kF32Lanes * kF32Accumulators;

constexpr uint32_t kWarp = 32;
constexpr uint32_t kWarpsPerBlock = 8;
constexpr uint32_t kThreads = kWarp * kWarpsPerBlock;
constexpr uint32_t kFullWarp = 0xffffffffu;
constexpr uint32_t kTileBytes = 6912;

constexpr uint32_t kBadNonFinite = 1u;
constexpr uint32_t kBadScale = 2u;

// ---------------------------------------------------------------------------
// Little-endian field readers and the reference's binary16 expansion.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t le16(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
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

// Round a nonnegative f32 scale to binary16 with round-to-nearest-even,
// including subnormals. The reference refuses anything at or above the midpoint
// from the largest finite binary16 to the next exponent instead of saturating.
__device__ __forceinline__ uint32_t round_shift(uint32_t bits, uint32_t shift) {
    const uint32_t bias = (1u << (shift - 1u)) - 1u;
    return (bits + bias + ((bits >> shift) & 1u)) >> shift;
}

__device__ __forceinline__ bool positive_fp16(float value, uint32_t* bits) {
    // Also rejects NaN, which the reference only excludes by construction.
    if (!(value < 65520.0f)) return false;
    const uint32_t raw = __float_as_uint(value);
    const uint32_t exponent = raw >> 23;
    uint32_t rounded;
    if (exponent < 102u) {
        rounded = 0u;
    } else if (exponent < 113u) {
        rounded = round_shift((raw & 0x007fffffu) | 0x00800000u, 126u - exponent);
    } else {
        rounded = round_shift(raw - (112u << 23), 13u);
    }
    *bits = rounded;
    return true;
}

// ---------------------------------------------------------------------------
// Encoders. Both reproduce the reference's conversion, not a faster variant:
// the signed first maximum-magnitude lane, the exact reciprocal scale, and
// round-to-nearest-even of the scaled value.
// ---------------------------------------------------------------------------

// One Q8_K quant. The magnitude bound |id * value| <= 127 holds for any finite
// input, so the clamp only bounds an input the flag already rejected.
__device__ __forceinline__ uint8_t q8k_quant(float value, float id) {
    float quant = rintf(id * value);
    quant = fminf(quant, 127.0f);
    quant = fmaxf(quant, -127.0f);
    return static_cast<uint8_t>(static_cast<uint32_t>(static_cast<int32_t>(quant)));
}

// One Q8_0 quant, rounded from the reference's 127/max reciprocal.
__device__ __forceinline__ uint8_t q8_0_quant(float value, float id) {
    float quant = rintf(value * id);
    quant = fminf(quant, 127.0f);
    quant = fmaxf(quant, -127.0f);
    return static_cast<uint8_t>(static_cast<uint32_t>(static_cast<int32_t>(quant)));
}

// Fold one lane's signed first maximum-magnitude candidate against partner
// `delta` lanes away. Comparing (magnitude, row order) reproduces the
// reference scan's strict `>`: equal magnitudes keep the earlier lane, and the
// sign of the winner is what the scale is derived from.
__device__ __forceinline__ void q8k_max_step(uint32_t delta, float* value, uint32_t* index) {
    const float other = __shfl_xor_sync(kFullWarp, *value, delta);
    const uint32_t other_index = __shfl_xor_sync(kFullWarp, *index, delta);
    const float magnitude = fabsf(*value);
    const float other_magnitude = fabsf(other);
    if (other_magnitude > magnitude || (other_magnitude == magnitude && other_index < *index)) {
        *value = other;
        *index = other_index;
    }
}

__device__ __forceinline__ void store_le32(uint8_t* p, uint32_t value) {
    p[0] = static_cast<uint8_t>(value);
    p[1] = static_cast<uint8_t>(value >> 8);
    p[2] = static_cast<uint8_t>(value >> 16);
    p[3] = static_cast<uint8_t>(value >> 24);
}

__device__ __forceinline__ void store_le16(uint8_t* p, uint32_t value) {
    p[0] = static_cast<uint8_t>(value);
    p[1] = static_cast<uint8_t>(value >> 8);
}

// ---------------------------------------------------------------------------
// Shared activation stage. Every warp of a block dots the same encoded bytes,
// so the block copies them once; the tile bounds the span, not the width.
// ---------------------------------------------------------------------------

template <uint32_t kBlockBytes>
struct ActivationTile {
    static constexpr uint32_t kBlocks = kTileBytes / kBlockBytes;
    uint8_t bytes[kBlocks * kBlockBytes];
};

template <uint32_t kBlockBytes>
__device__ __forceinline__ uint32_t stage_tile(ActivationTile<kBlockBytes>& tile,
                                               const uint8_t* source, uint32_t base,
                                               uint32_t blocks) {
    const uint32_t limit = ActivationTile<kBlockBytes>::kBlocks;
    const uint32_t take = blocks - base < limit ? blocks - base : limit;
    const uint32_t bytes = take * kBlockBytes;
    const uint8_t* from = source + static_cast<unsigned long long>(base) * kBlockBytes;
    for (uint32_t i = threadIdx.x; i < bytes; i += kThreads) tile.bytes[i] = from[i];
    return take;
}

// ---------------------------------------------------------------------------
// Horizontal sum of the eight block partials. The reference tree needs the
// partials in a fixed order, so gather lane 4 * m's partial instead of
// rearranging the sum: ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)).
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
// ABI entries.
// ---------------------------------------------------------------------------

extern "C" __global__ void daflash_gdn_encode_q8k_v1(const float* x, uint8_t* encoded,
                                                     uint32_t* bad) {
    const uint32_t lane = threadIdx.x;
    const uint32_t block = blockIdx.x;
    const float* values = x + block * kQ8kLanes;
    uint8_t* out = encoded + block * kQ8kBytes;

    float lane_values[kQ8kPerLane];
    float max = 0.0f;
    uint32_t index = kQ8kLanes;
    uint32_t non_finite = 0u;
    int32_t group_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < kQ8kPerLane; ++i) {
        const uint32_t at = lane * kQ8kPerLane + i;
        float value = values[at];
        if (!isfinite(value)) {
            non_finite = kBadNonFinite;
            value = 0.0f;
        }
        lane_values[i] = value;
        if (fabsf(value) > fabsf(max)) {
            max = value;
            index = at;
        }
    }
    if (non_finite != 0u) atomicOr(bad, kBadNonFinite);

#pragma unroll
    for (uint32_t delta = 1; delta < kWarp; delta <<= 1) q8k_max_step(delta, &max, &index);

    float id = 0.0f;
    float d = 0.0f;
    if (max != 0.0f) {
        // The reference refuses a block whose reciprocal scale or its
        // re-derived scale is not finite; flag it and leave the block zeroed
        // so a later stage still reads defined bytes.
        const float candidate_id = -127.0f / max;
        const float candidate_d = 1.0f / candidate_id;
        if (isfinite(candidate_id) && isfinite(candidate_d * 127.0f)) {
            id = candidate_id;
            d = candidate_d;
        } else {
            atomicOr(bad, kBadScale);
        }
    }

    if (lane == 0u) store_le32(out, __float_as_uint(d));
#pragma unroll
    for (uint32_t i = 0; i < kQ8kPerLane; ++i) {
        const uint8_t quant = q8k_quant(lane_values[i], id);
        out[kQ8kQuants + lane * kQ8kPerLane + i] = quant;
        group_sum += signed_byte(quant);
    }
    // One 16-value group per lane pair: the earlier lane of the pair publishes.
    group_sum += __shfl_xor_sync(kFullWarp, group_sum, 1u);
    if ((lane & 1u) == 0u) {
        store_le16(out + kQ8kSums + (lane / 2u) * 2u,
                   static_cast<uint32_t>(group_sum) & 0xffffu);
    }
}

extern "C" __global__ void daflash_gdn_encode_q8_v1(const float* x, uint8_t* encoded,
                                                    uint32_t width, uint32_t* bad) {
    const uint32_t lane = threadIdx.x;
    const uint32_t block = blockIdx.x;
    if (block >= width / kQ8_0Lanes) return;  // grid is width / 32 blocks
    const float value = x[block * kQ8_0Lanes + lane];
    uint8_t* out = encoded + block * kQ8_0Bytes;

    float sanitized = value;
    uint32_t non_finite = 0u;
    if (!isfinite(value)) {
        sanitized = 0.0f;
        non_finite = kBadNonFinite;
    }

    // The reference folds |x| with f32::max, so any reduction order gives the
    // same maximum; the scale and reciprocal then follow its exact order.
    float max = fabsf(sanitized);
#pragma unroll
    for (uint32_t delta = kWarp / 2; delta > 0u; delta >>= 1) {
        max = fmaxf(max, __shfl_xor_sync(kFullWarp, max, delta));
    }

    uint32_t half_bits = 0u;
    bool representable = positive_fp16(max / 127.0f, &half_bits);
    float id = 0.0f;
    if (representable) {
        id = max == 0.0f ? 0.0f : 127.0f / max;
        representable = isfinite(id);
    }
    if (!representable) {
        atomicOr(bad, kBadScale);
        id = 0.0f;
    }
    if (non_finite != 0u) atomicOr(bad, kBadNonFinite);

    if (lane < 2u) out[lane] = static_cast<uint8_t>(half_bits >> (8u * lane));
    out[kQ8_0Quants + lane] = q8_0_quant(sanitized, id);
}

// One Q6_K lane code, as the reference `q6k_code`: the low nibble plane and the
// high bit pair of `lane` in 32-lane plane `plane` of 128-value half `half`.
__device__ __forceinline__ int32_t q6k_code(const uint8_t* block, uint32_t half, uint32_t plane,
                                           uint32_t lane) {
    const uint32_t low =
        (block[64u * half + 32u * (plane & 1u) + lane] >> (4u * (plane >> 1))) & 0x0fu;
    const uint32_t high = (block[128u + 32u * half + lane] >> (2u * plane)) & 3u;
    return static_cast<int32_t>(low | (high << 4));
}

// Q6_K row dot, pinned `ggml_vec_dot_q6_K_q8_K` lane order: per 256-value block,
// eight i32 partials. Partial m covers bytes 4m..4m+3 of each 32-lane plane,
// scaled by the group scale of its half-plane; the -32 code offset is not folded
// into those lanes but subtracted as one shift of the paired 16-lane activation
// sums, and each block ends with one fused scale multiply-add per partial.
extern "C" __global__ void daflash_gdn_proj_q6k_v1(const uint8_t* weight, const uint8_t* encoded,
                                                   float* output, uint32_t width, uint32_t rows) {
    // Shared memory stages the activation, not the packed weight. The
    // two GGML formats have distinct block byte strides.
    __shared__ ActivationTile<kQ8kBytes> tile;
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
    const uint32_t row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
    const uint32_t blocks = width / kQ8kLanes;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ6kBytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);

    const uint32_t partial = lane >> 2;      // this lane's i32 partial index
    const uint32_t scale_half = lane >> 4;   // reference `m / 4`
    const uint32_t code_low = lane;          // byte of the 64-byte nibble plane
    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += ActivationTile<kQ8kBytes>::kBlocks) {
        const uint32_t take = stage_tile(tile, encoded, base, blocks);
        __syncthreads();
        if (row < rows) {
            for (uint32_t k = 0; k < take; ++k) {
                const uint8_t* w = packed_row + static_cast<unsigned long long>(base + k) * kQ6kBytes;
                const uint8_t* a = tile.bytes + k * kQ8kBytes;
                int32_t lane_partial = 0;
#pragma unroll
                for (uint32_t half = 0; half < 2u; ++half) {
#pragma unroll
                    for (uint32_t plane = 0; plane < 4u; ++plane) {
                        const int32_t code = q6k_code(w, half, plane, code_low);
                        const int32_t quant = signed_byte(
                            a[kQ8kQuants + kQ8kLanes / 2u * half + 32u * plane + code_low]);
                        int32_t product = code * quant;
                        product += __shfl_xor_sync(kFullWarp, product, 1u);
                        product += __shfl_xor_sync(kFullWarp, product, 2u);
                        lane_partial += product * signed_byte(w[kQ6kScales + 8u * half + 2u * plane +
                                                               scale_half]);
                    }
                }
                const int32_t sums_lo = signed_half(le16(a + kQ8kSums + 4u * partial));
                const int32_t sums_hi = signed_half(le16(a + kQ8kSums + 4u * partial + 2u));
                lane_partial -= 32 * (sums_lo * signed_byte(w[kQ6kScales + 2u * partial]) +
                                      sums_hi * signed_byte(w[kQ6kScales + 2u * partial + 1u]));
                const float d = __uint_as_float(le32(a)) * f16_to_f32(le16(w + kQ6kScale));
                acc = __fmaf_rn(d, static_cast<float>(lane_partial), acc);
            }
        }
        __syncthreads();
    }

    const float total = hsum_ordered(acc);
    if (row < rows && lane == 0u) output[row] = total;
}

// Q8_0 row dot, pinned `ggml_vec_dot_q8_0_q8_0`: the fp16 scale product, one
// exact four-lane integer sum per group, a fused multiply-add into that group's
// f32 accumulator in block order, then `hsum_float_8`. Prepared quants stay
// within -127..=127, so the pinned integer path's sign and saturation tricks
// cannot change an exact i32 product.
extern "C" __global__ void daflash_gdn_proj_q8_v1(const uint8_t* weight, const uint8_t* encoded,
                                                  float* output, uint32_t width, uint32_t rows) {
    __shared__ ActivationTile<kQ8_0Bytes> tile;
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
    const uint32_t row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
    const uint32_t blocks = width / kQ8_0Lanes;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ8_0Bytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);

    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += ActivationTile<kQ8_0Bytes>::kBlocks) {
        const uint32_t take = stage_tile(tile, encoded, base, blocks);
        __syncthreads();
        if (row < rows) {
            for (uint32_t k = 0; k < take; ++k) {
                const uint8_t* w = packed_row + static_cast<unsigned long long>(base + k) * kQ8_0Bytes;
                const uint8_t* a = tile.bytes + k * kQ8_0Bytes;
                int32_t product = signed_byte(w[kQ8_0Quants + lane]) *
                                  signed_byte(a[kQ8_0Quants + lane]);
                product += __shfl_xor_sync(kFullWarp, product, 1u);
                product += __shfl_xor_sync(kFullWarp, product, 2u);
                const float d = f16_to_f32(le16(w)) * f16_to_f32(le16(a));
                acc = __fmaf_rn(d, static_cast<float>(product), acc);
            }
        }
        __syncthreads();
    }

    const float total = hsum_ordered(acc);
    if (row < rows && lane == 0u) output[row] = total;
}

// F32 row dot, pinned Broadwell `ggml_vec_dot_f32`: four eight-lane fused
// accumulators over a 32-lane step in row order, the macro's tree reduction,
// then the scalar remainder in row order with each product rounded before it is
// added. Lane L holds accumulator L/8 for step lane L%8; the reference tree is
// ((f0 + f1) + (f2 + f3)) over the folded lanes, so lane 0 takes lane 1's fold,
// lane 2 takes lane 3's, and lane 0 then takes lane 2's pair. Every projection
// width of this model is a multiple of the 32-lane step.
extern "C" __global__ void daflash_gdn_proj_f32_v1(const uint8_t* weight, const float* x,
                                                   float* output, uint32_t width, uint32_t rows) {
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
    const uint32_t row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
    const unsigned long long row_bytes = static_cast<unsigned long long>(width) * 4u;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t body = width - width % kF32Step;

    float acc = 0.0f;
    if (row < rows) {
        for (uint32_t base = 0; base < body; base += kF32Step) {
            const uint32_t at = base + lane;
            acc = __fmaf_rn(__uint_as_float(le32(packed_row + 4ull * at)), x[at], acc);
        }
    }

    // Lane 0 holds (a0 + a2) + (a1 + a3) for step lane 0 after these three.
    const float second = __shfl_down_sync(kFullWarp, acc, 8u);
    const float third = __shfl_down_sync(kFullWarp, acc, 16u);
    const float fourth = __shfl_down_sync(kFullWarp, acc, 24u);
    const float lane_sum = (acc + third) + (second + fourth);
    const float folded = lane_sum + __shfl_down_sync(kFullWarp, lane_sum, 4u);
    const float pair = folded + __shfl_down_sync(kFullWarp, folded, 1u);
    float total = pair + __shfl_down_sync(kFullWarp, pair, 2u);

    if (row < rows && lane == 0u) {
        for (uint32_t i = body; i < width; ++i) {
            total += __uint_as_float(le32(packed_row + 4ull * i)) * x[i];
        }
        output[row] = total;
    }
}

}  // namespace gdn_proj
