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
// this cut writes __fmaf_rn for exactly those and a separate multiply and add
// everywhere else, and is built with --fmad=false --ftz=false --prec-div=true,
// so no other contraction or flush can occur. The two packed-block leaves those
// multiply-adds live in, and the stored block layouts they read, are the shared
// definitions of row_tree.cuh.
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
//   * the optional v2 packed projections keep that cell shape but give each of
//     eight adjacent threads one whole reference partial, so a 256-thread CTA
//     covers 32 rows (grid ceil(rows / 32)) and one `__dp4a` folds the four
//     adjacent codes that thread owns. They are staged for a measured
//     comparison; v1 stays the entry the host calls.
//   * the optional v3 pair keeps those cells and changes only how a block's
//     fields are read and how far ahead the next ones are fetched, as its own
//     section states. The host prefers the newest pair an image provides, so an
//     image without them still runs v2 or v1.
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
// overlap. The optional v2 Q6_K entry stages the prepared blocks as 32-bit
// words, so `encoded` must also be four-byte aligned there. All launches use
// the legacy default stream; every span must stay live and unchanged until the
// stream completes.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "row_tree.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This source cut targets sm_120 only"
#endif

namespace gdn_proj {

// The stored block layouts, the packed field readers and the two tree leaves are
// the shared numerical contract in row_tree.cuh: the prepared-operand expert
// entries in expert_prepared.cu fold the same blocks, so this cut must not
// restate a stride, a code or a reduction step of its own.
using namespace daflash_row_tree;

// Q8_K values per encoder lane. The pair covers exactly one bsum group, so one
// exchange sums it.
constexpr uint32_t kQ8kGroup = 16;
constexpr uint32_t kQ8kPerLane = kQ8kLanes / 32;
static_assert(2u * kQ8kPerLane == kQ8kGroup, "Q8_K lane pair must cover one sum group");

// Pinned x86 lane structure of an F32 row: four eight-lane fused f32
// accumulators per 32-lane step.
constexpr uint32_t kF32Lanes = 8;
constexpr uint32_t kF32Accumulators = 4;
constexpr uint32_t kF32Step = kF32Lanes * kF32Accumulators;

constexpr uint32_t kWarp = 32;
constexpr uint32_t kWarpsPerBlock = 8;
constexpr uint32_t kThreads = kWarp * kWarpsPerBlock;
constexpr uint32_t kTileBytes = 6912;

constexpr uint32_t kBadNonFinite = 1u;
constexpr uint32_t kBadScale = 2u;

// ---------------------------------------------------------------------------
// The reference's binary16 rounding for the encoders. The expansion the dot
// leaves use lives in row_tree.cuh.
// ---------------------------------------------------------------------------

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
// ABI entries.
// ---------------------------------------------------------------------------

// One 256-value Q8_K block: values `block` of the caller's row, written as the
// prepared block at `out`. Lane `lane` owns values 8*lane..8*lane+7 and
// publishes the group sum of its lane pair. The single-row entry below and the
// chunk encoder in gdn_prefill.cuh both encode through this body, so a position
// encoded by either path writes the same bytes and raises the same status bits.
__device__ __forceinline__ void encode_q8k_block(const float* values, uint8_t* out, uint32_t lane,
                                                uint32_t* bad) {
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

// One 32-value Q8_0 block: `value` is this lane's activation, written as the
// prepared block at `out`. Shared with the chunk encoder for the reason above.
__device__ __forceinline__ void encode_q8_block(float value, uint8_t* out, uint32_t lane,
                                               uint32_t* bad) {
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

extern "C" __global__ void daflash_gdn_encode_q8k_v1(const float* x, uint8_t* encoded,
                                                     uint32_t* bad) {
    encode_q8k_block(x + blockIdx.x * kQ8kLanes, encoded + blockIdx.x * kQ8kBytes, threadIdx.x,
                     bad);
}

extern "C" __global__ void daflash_gdn_encode_q8_v1(const float* x, uint8_t* encoded,
                                                    uint32_t width, uint32_t* bad) {
    const uint32_t block = blockIdx.x;
    if (block >= width / kQ8_0Lanes) return;  // grid is width / 32 blocks
    encode_q8_block(x[block * kQ8_0Lanes + threadIdx.x], encoded + block * kQ8_0Bytes,
                    threadIdx.x, bad);
}

// Q6_K row dot, pinned `ggml_vec_dot_q6_K_q8_K` lane order: per 256-value block,
// eight i32 partials. Partial m covers bytes 4m..4m+3 of each 32-lane plane,
// scaled by the group scale of its half-plane; the -32 code offset is not folded
// into those lanes but subtracted as one shift of the paired 16-lane activation
// sums, and each block ends with one fused scale multiply-add per partial. That
// block leaf is `row_tree::q6k_step`, shared with the prepared expert entries;
// this entry owns the staged activation and the tile walk only.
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

    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += ActivationTile<kQ8kBytes>::kBlocks) {
        const uint32_t take = stage_tile(tile, encoded, base, blocks);
        __syncthreads();
        if (row < rows) {
            for (uint32_t k = 0; k < take; ++k) {
                const uint8_t* w = packed_row + static_cast<unsigned long long>(base + k) * kQ6kBytes;
                acc = q6k_step(w, tile.bytes + k * kQ8kBytes, lane, acc);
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
// cannot change an exact i32 product. The block leaf is
// `row_tree::q8_0_step`, shared with the prepared expert entries.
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
                acc = q8_0_step(w, tile.bytes + k * kQ8_0Bytes, lane, acc);
            }
        }
        __syncthreads();
    }

    const float total = hsum_ordered(acc);
    if (row < rows && lane == 0u) output[row] = total;
}

// The pinned lane tree over the 32 per-lane chains, folded to one value on lane
// 0: ((a_L + a_L+16) + (a_L+8 + a_L+24)), then the 4-, 1- and 2-lane folds. Every
// lane must reach it; only lane 0's value is the row sum. Shared with the chunk
// projection in gdn_prefill.cuh so a row has one tree, not two.
__device__ __forceinline__ float f32_tree(float acc) {
    const float second = __shfl_down_sync(kFullWarp, acc, 8u);
    const float third = __shfl_down_sync(kFullWarp, acc, 16u);
    const float fourth = __shfl_down_sync(kFullWarp, acc, 24u);
    const float lane_sum = (acc + third) + (second + fourth);
    const float folded = lane_sum + __shfl_down_sync(kFullWarp, lane_sum, 4u);
    const float pair = folded + __shfl_down_sync(kFullWarp, folded, 1u);
    return pair + __shfl_down_sync(kFullWarp, pair, 2u);
}

// F32 row dot, pinned Broadwell `ggml_vec_dot_f32`: four eight-lane fused
// accumulators over a 32-lane step in row order, the macro's tree reduction,
// then the scalar remainder in row order with each product rounded before it is
// added. Lane L holds accumulator L/8 for step lane L%8; the reference tree is
// ((f0 + f1) + (f2 + f3)) over the folded lanes, so lane 0 takes lane 1's fold,
// lane 2 takes lane 3's, and lane 0 then takes lane 2's pair. Every projection
// width of this model is a multiple of the 32-lane step.
static __device__ __forceinline__ void f32_project_row(const uint8_t* weight, const float* x,
                                                         float* output, uint32_t width,
                                                         uint32_t rows, uint32_t row) {
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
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

    // The pinned lane tree folds the 32 chains onto lane 0, then lane 0 finishes
    // the row with the scalar remainder below.
    float total = f32_tree(acc);

    if (row < rows && lane == 0u) {
        for (uint32_t i = body; i < width; ++i) {
            total += __uint_as_float(le32(packed_row + 4ull * i)) * x[i];
        }
        output[row] = total;
    }
}

extern "C" __global__ void daflash_gdn_proj_f32_v1(const uint8_t* weight, const float* x,
                                                   float* output, uint32_t width, uint32_t rows) {
    f32_project_row(weight, x, output, width, rows,
                    blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp);
}

// Each CTA covers one alpha or beta row with its original 32 ordered chains.
extern "C" __global__ void daflash_gdn_proj_f32_pair_v1(const uint8_t* alpha, const uint8_t* beta,
                                                        const float* x, float* alpha_out,
                                                        float* beta_out, uint32_t width,
                                                        uint32_t rows) {
    const bool second = blockIdx.x >= rows;
    f32_project_row(second ? beta : alpha, x, second ? beta_out : alpha_out,
                    width, rows, blockIdx.x - (second ? rows : 0u));
}

// ---------------------------------------------------------------------------
// Optional v2 packed projections. Same ABI, same arithmetic and same tree as
// `daflash_gdn_proj_q6k_v1` / `daflash_gdn_proj_q8_v1`; only the thread that
// owns each reference partial changes. Eight adjacent threads share a row and
// keep one partial chain each, which lets a thread fold the four adjacent codes
// of its partial with one `__dp4a` instead of exchanging four products across
// the warp. That integer sum is exact: `__dp4a` adds four signed byte products
// in i32, a Q6_K code is 0..63 and a prepared quant stays within -127..=127, so
// no product or partial can overflow or round. The per-block partials, their
// group scales, the -32 correction, the ascending chain per partial and the
// closing `hsum_ordered` tree stay exactly as `row_tree.cuh` defines them; the
// two packers below only regroup four codes or four prepared quants into one
// DP4A operand, and `row_total` only moves that tree onto the eight threads
// that now hold its inputs.
// ---------------------------------------------------------------------------

constexpr uint32_t kPartialThreads = kPartials;                    // one partial per thread
constexpr uint32_t kRowsPerBlockV2 = kThreads / kPartialThreads;   // 32 rows per CTA
// One activation tile covers the widest GDN projection width in a single pass:
// 24 Q8_K blocks (7008 B) or 192 Q8_0 blocks (6528 B).
constexpr uint32_t kWideWidth = 6144;
constexpr uint32_t kQ6kTileBlocks = kWideWidth / kQ8kLanes;
constexpr uint32_t kQ8TileBlocks = kWideWidth / kQ8_0Lanes;
static_assert(kPartials == 8u, "the v2 geometry needs one thread per reference partial");
static_assert(kQ6kTileBlocks * kQ8kBytes <= 8192u && kQ8TileBlocks * kQ8_0Bytes <= 8192u,
              "a v2 activation tile stays in static shared memory");

// Four adjacent Q6_K codes of one plane as a DP4A operand, still carrying the
// -32 code offset that the block's correction subtracts. Planes 0 and 1 take
// the low nibbles of the two nibble-byte groups, planes 2 and 3 their high
// nibbles, exactly as `q6k_code` reads them, so the four code bytes stay in lane
// order.
template <uint32_t kPlane>
__device__ __forceinline__ int32_t q6k_quad(uint32_t low, uint32_t high) {
    const uint32_t codes = ((low >> (4u * (kPlane >> 1))) & 0x0f0f0f0fu) |
                           (((high >> (2u * kPlane)) & 0x03030303u) << 4);
    return static_cast<int32_t>(codes);
}

// Four prepared Q8_0 quants as a DP4A operand. A 34-byte block stride keeps its
// quads at even offsets only, so assemble the word from two aligned halves
// rather than issue a misaligned 32-bit read.
__device__ __forceinline__ int32_t q8_quad(const uint8_t* p) {
    const uint32_t low = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t high = *reinterpret_cast<const uint16_t*>(p + 2);
    return static_cast<int32_t>(low | (high << 16));
}

// `hsum_ordered` over the eight threads that now hold its inputs:
// ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)). Every thread of the warp
// must reach this call, so callers keep it outside their row guard.
__device__ __forceinline__ float row_total(float acc) {
    acc = __fadd_rn(acc, __shfl_xor_sync(kFullWarp, acc, 4u, kPartialThreads));
    acc = __fadd_rn(acc, __shfl_xor_sync(kFullWarp, acc, 2u, kPartialThreads));
    return __fadd_rn(acc, __shfl_xor_sync(kFullWarp, acc, 1u, kPartialThreads));
}

// One Q6_K block folded into this thread's partial chain: the same eight
// partials `q6k_step` produces per block, with thread `partial` carrying partial
// `partial`. `w` is the packed weight block; `a` its prepared activation block
// inside the staged tile, one word per four quants.
__device__ __forceinline__ float q6k_block(const uint8_t* w, const uint32_t* a,
                                           uint32_t partial, float acc) {
    const uint32_t pair = partial / 4u;   // reference `m / 4`
    const uint32_t byte = 4u * partial;   // lanes 4m..4m+3 of a plane
    const uint8_t* scale = w + kQ6kScales;
    int32_t lane_partial = 0;
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t low = le32(w + 64u * half + byte);
        const uint32_t next = le32(w + 64u * half + 32u + byte);
        const uint32_t high = le32(w + 128u + 32u * half + byte);
        const uint32_t* quads = a + 1u + 32u * half + partial;
        lane_partial += __dp4a(q6k_quad<0>(low, high), static_cast<int32_t>(quads[0]), 0) *
                        signed_byte(scale[8u * half + pair]);
        lane_partial += __dp4a(q6k_quad<1>(next, high), static_cast<int32_t>(quads[8]), 0) *
                        signed_byte(scale[8u * half + 2u + pair]);
        lane_partial += __dp4a(q6k_quad<2>(low, high), static_cast<int32_t>(quads[16]), 0) *
                        signed_byte(scale[8u * half + 4u + pair]);
        lane_partial += __dp4a(q6k_quad<3>(next, high), static_cast<int32_t>(quads[24]), 0) *
                        signed_byte(scale[8u * half + 6u + pair]);
    }
    const uint32_t sums = a[65u + partial];
    lane_partial -= 32 * (signed_half(sums & 0xffffu) * signed_byte(scale[2u * partial]) +
                          signed_half(sums >> 16) * signed_byte(scale[2u * partial + 1u]));
    const float d = __uint_as_float(a[0]) * f16_to_f32(le16(w + kQ6kScale));
    return __fmaf_rn(d, static_cast<float>(lane_partial), acc);
}

// One Q8_0 block folded into this thread's group chain: the fp16 scale product,
// one exact quad sum for this thread's group, then one fused multiply-add.
__device__ __forceinline__ float q8_block(const uint8_t* w, const uint8_t* a, uint32_t group,
                                          float acc) {
    const uint32_t at = kQ8_0Quants + 4u * group;
    const int32_t sum = __dp4a(q8_quad(w + at), q8_quad(a + at), 0);
    const float d = f16_to_f32(le16(w)) * f16_to_f32(le16(a));
    return __fmaf_rn(d, static_cast<float>(sum), acc);
}

// Q6_K row dot, v2 geometry. Shared memory stages the row's prepared activation
// once for all 32 rows: a Q8_K block is 292 bytes, so every quad of every block
// is four-byte aligned in the tile and in the caller's span.
extern "C" __global__ void daflash_gdn_proj_q6k_v2(const uint8_t* weight, const uint8_t* encoded,
                                                   float* output, uint32_t width, uint32_t rows) {
    constexpr uint32_t kBlockWords = kQ8kBytes / 4u;
    __shared__ uint32_t tile[kQ6kTileBlocks * kBlockWords];
    const uint32_t partial = threadIdx.x % kPartialThreads;
    const uint32_t row = blockIdx.x * kRowsPerBlockV2 + threadIdx.x / kPartialThreads;
    const uint32_t blocks = width / kQ8kLanes;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ6kBytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t* source = reinterpret_cast<const uint32_t*>(encoded);

    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += kQ6kTileBlocks) {
        const uint32_t take = blocks - base < kQ6kTileBlocks ? blocks - base : kQ6kTileBlocks;
        const uint32_t words = take * kBlockWords;
        const uint32_t* from = source + base * kBlockWords;
        for (uint32_t i = threadIdx.x; i < words; i += kThreads) tile[i] = from[i];
        __syncthreads();
        if (row < rows) {
            for (uint32_t k = 0; k < take; ++k) {
                const uint8_t* w =
                    packed_row + static_cast<unsigned long long>(base + k) * kQ6kBytes;
                acc = q6k_block(w, tile + k * kBlockWords, partial, acc);
            }
        }
        __syncthreads();
    }

    const float total = row_total(acc);
    if (row < rows && partial == 0u) output[row] = total;
}

// Q8_0 row dot, v2 geometry. The staged tile keeps the prepared bytes as they
// are copied, scale and quants interleaved per block, and every quad is read
// with the two-byte-safe loads of `q8_quad`.
extern "C" __global__ void daflash_gdn_proj_q8_v2(const uint8_t* weight, const uint8_t* encoded,
                                                  float* output, uint32_t width, uint32_t rows) {
    __shared__ __align__(4) uint8_t tile[kQ8TileBlocks * kQ8_0Bytes];
    const uint32_t group = threadIdx.x % kPartialThreads;
    const uint32_t row = blockIdx.x * kRowsPerBlockV2 + threadIdx.x / kPartialThreads;
    const uint32_t blocks = width / kQ8_0Lanes;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ8_0Bytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);

    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += kQ8TileBlocks) {
        const uint32_t take = blocks - base < kQ8TileBlocks ? blocks - base : kQ8TileBlocks;
        const uint32_t bytes = take * kQ8_0Bytes;
        const uint8_t* from = encoded + static_cast<unsigned long long>(base) * kQ8_0Bytes;
        for (uint32_t i = threadIdx.x; i < bytes; i += kThreads) tile[i] = from[i];
        __syncthreads();
        if (row < rows) {
            for (uint32_t k = 0; k < take; ++k) {
                const uint8_t* w =
                    packed_row + static_cast<unsigned long long>(base + k) * kQ8_0Bytes;
                acc = q8_block(w, tile + k * kQ8_0Bytes, group, acc);
            }
        }
        __syncthreads();
    }

    const float total = row_total(acc);
    if (row < rows && group == 0u) output[row] = total;
}

// ---------------------------------------------------------------------------
// Optional v3 packed projections. Same ABI, same cells, same leaf arithmetic,
// same ascending chain per partial and same closing tree as the v2 entries.
// Three changes, none of which touches a stored byte, an integer partial or the
// order of a fused multiply-add:
//   * the staged Q8_0 activation tile also holds each block's expanded f32
//     scale, so the same `row_tree::f16_to_f32` expansion is done once per block
//     for the whole CTA instead of once per row group, and the block product
//     stays one separate multiply;
//   * every block field is read at its own width from an even offset, which both
//     strides guarantee, instead of being rebuilt from bytes, and the traversal
//     advances a row pointer instead of rebuilding a 64-bit row offset from the
//     loop counter;
//   * a thread keeps the next window of weight fields in flight, so consecutive
//     segments of a row overlap the load latency instead of serialising on it --
//     the v2 loops issue a segment's loads only when its fold is due. A Q8_0
//     block is 34 bytes, so its window is four blocks; a Q6_K block is 210 bytes
//     and its fields fill a window of two. The prefetch never leaves the row and
//     never reorders a fold.
// ---------------------------------------------------------------------------

constexpr uint32_t kPrefetchBlocks = 4;
constexpr uint32_t kQ6kPrefetchBlocks = 2;

// A stored field of either packed format sits at an even offset -- both block
// strides are even and so are their scale and quant fields -- so a 32-bit field
// is one aligned pair of little-endian words. This is the same value the
// byte-wise `le32` rebuilds, at half the loads and a third of the arithmetic.
__device__ __forceinline__ uint32_t le32_at(const uint8_t* p) {
    const uint32_t low = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t high = *reinterpret_cast<const uint16_t*>(p + 2u);
    return low | (high << 16);
}

// A stored signed scale byte is `row_tree::signed_byte` of itself: a
// sign-extending byte load already carries the two's-complement value.
__device__ __forceinline__ int32_t scale_byte(const uint8_t* p) {
    return static_cast<int32_t>(*reinterpret_cast<const int8_t*>(p));
}

// The one packed weight block's fields this thread folds: its four prepared
// quants and its unexpanded binary16 scale.
struct Q8Weight {
    uint32_t quads;
    uint32_t scale;
};

// A Q8_0 block is 34 bytes, so its two-byte scale field and the four-byte quant
// group of every one of its eight groups start at an even offset: each field is
// one aligned little-endian load, byte-identical to the `le16`/`q8_quad` reads
// the v2 leaf rebuilds from bytes.
__device__ __forceinline__ void read_q8_weight(const uint8_t* w, uint32_t at, Q8Weight* out) {
    out->quads = le32_at(w + at);
    out->scale = *reinterpret_cast<const uint16_t*>(w);
}

// One Q8_0 block folded into this thread's group chain. Same operations in the
// same order as `q8_block`: the fp16 scale product, this group's exact four-lane
// integer sum, then one fused multiply-add into the chain.
__device__ __forceinline__ float q8_fold(const Q8Weight& w, const uint8_t* a, uint32_t at,
                                         float activation_scale, float acc) {
    const int32_t sum =
        __dp4a(static_cast<int32_t>(w.quads), static_cast<int32_t>(le32_at(a + at)), 0);
    const float d = f16_to_f32(w.scale) * activation_scale;
    return __fmaf_rn(d, static_cast<float>(sum), acc);
}

// Fold this thread's blocks of one staged row pass into its chain in ascending
// order, four blocks of weight words in flight.
__device__ __forceinline__ float q8_chain(const uint8_t* blocks_begin, const uint8_t* tile,
                                          const float* scale, uint32_t at, uint32_t take,
                                          float acc) {
    const uint8_t* w = blocks_begin;
    const uint8_t* a = tile;
    uint32_t k = 0;
    if (take >= kPrefetchBlocks) {
        Q8Weight w0, w1, w2, w3;
        read_q8_weight(w, at, &w0);
        read_q8_weight(w + kQ8_0Bytes, at, &w1);
        read_q8_weight(w + 2u * kQ8_0Bytes, at, &w2);
        read_q8_weight(w + 3u * kQ8_0Bytes, at, &w3);
        // The prefetch below reaches block k + 7, so the loop admits only those
        // k whose whole next window stays inside the row.
        for (; k + 2u * kPrefetchBlocks <= take; k += kPrefetchBlocks) {
            Q8Weight n0, n1, n2, n3;
            read_q8_weight(w + 4u * kQ8_0Bytes, at, &n0);
            read_q8_weight(w + 5u * kQ8_0Bytes, at, &n1);
            read_q8_weight(w + 6u * kQ8_0Bytes, at, &n2);
            read_q8_weight(w + 7u * kQ8_0Bytes, at, &n3);
            acc = q8_fold(w0, a, at, scale[k], acc);
            acc = q8_fold(w1, a + kQ8_0Bytes, at, scale[k + 1u], acc);
            acc = q8_fold(w2, a + 2u * kQ8_0Bytes, at, scale[k + 2u], acc);
            acc = q8_fold(w3, a + 3u * kQ8_0Bytes, at, scale[k + 3u], acc);
            w0 = n0;
            w1 = n1;
            w2 = n2;
            w3 = n3;
            w += kPrefetchBlocks * kQ8_0Bytes;
            a += kPrefetchBlocks * kQ8_0Bytes;
        }
    }
    // Fewer than four blocks left, or a row narrower than one window: fold them
    // straight from the row in the same ascending order.
    for (; k < take; ++k) {
        Q8Weight tail;
        read_q8_weight(w, at, &tail);
        acc = q8_fold(tail, a, at, scale[k], acc);
        w += kQ8_0Bytes;
        a += kQ8_0Bytes;
    }
    return acc;
}

// The staged Q8_0 activation: the prepared bytes and, per block, their expanded
// f32 scale. A pass is 192 blocks, so the tile is 6528 bytes plus 768 bytes of
// scales and stays in static shared memory.
struct Q8Tile {
    __align__(4) uint8_t bytes[kQ8TileBlocks * kQ8_0Bytes];
    float scale[kQ8TileBlocks];
};
static_assert(kQ8TileBlocks * kQ8_0Bytes % 4u == 0u, "the expanded scales stay word aligned");

template <uint32_t Threads>
__device__ __forceinline__ uint32_t stage_q8_tile(Q8Tile& tile, const uint8_t* source,
                                                 uint32_t base, uint32_t blocks) {
    const uint32_t take = blocks - base < kQ8TileBlocks ? blocks - base : kQ8TileBlocks;
    const uint32_t bytes = take * kQ8_0Bytes;
    const uint8_t* from = source + static_cast<unsigned long long>(base) * kQ8_0Bytes;
    for (uint32_t i = threadIdx.x; i < bytes; i += Threads) tile.bytes[i] = from[i];
    for (uint32_t i = threadIdx.x; i < take; i += Threads) {
        tile.scale[i] = f16_to_f32(*reinterpret_cast<const uint16_t*>(from + i * kQ8_0Bytes));
    }
    return take;
}

// Q8_0 row dot, v3 geometry: the v2 cells with the staged scales and the four
// block prefetch window.
template <uint32_t Threads>
__device__ __forceinline__ void q8_prefetch(const uint8_t* weight, const uint8_t* encoded,
                                           float* output, uint32_t width, uint32_t rows) {
    __shared__ Q8Tile tile;
    const uint32_t group = threadIdx.x % kPartialThreads;
    const uint32_t row = blockIdx.x * (Threads / kPartialThreads) + threadIdx.x / kPartialThreads;
    const uint32_t blocks = width / kQ8_0Lanes;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ8_0Bytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t at = kQ8_0Quants + 4u * group;

    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += kQ8TileBlocks) {
        const uint32_t take = stage_q8_tile<Threads>(tile, encoded, base, blocks);
        __syncthreads();
        if (row < rows) {
            const uint8_t* row_blocks =
                packed_row + static_cast<unsigned long long>(base) * kQ8_0Bytes;
            acc = q8_chain(row_blocks, tile.bytes, tile.scale, at, take, acc);
        }
        __syncthreads();
    }

    const float total = row_total(acc);
    if (row < rows && group == 0u) output[row] = total;
}

// This thread's fields of one Q6_K weight block: the three plane words of each
// 128-value half, the eight group scales, the two the -32 correction uses and
// the block's unexpanded binary16 scale.
struct Q6Weight {
    uint32_t low0, low1;
    uint32_t next0, next1;
    uint32_t high0, high1;
    int32_t scale[8];
    int32_t fix[2];
    uint32_t d;
};

// Read every field this thread folds out of one packed Q6_K block. A 210-byte
// block stride keeps every field at an even offset, so a 32-bit plane word is a
// pair of aligned words instead of the four byte loads `le32` issues, and a
// group scale is one sign-extending byte load.
__device__ __forceinline__ void read_q6_weight(const uint8_t* w, uint32_t partial,
                                               Q6Weight* out) {
    const uint32_t byte = 4u * partial;   // lanes 4m..4m+3 of a plane
    const uint32_t pair = partial / 4u;   // reference `m / 4`
    const uint8_t* scale = w + kQ6kScales;
    out->low0 = le32_at(w + byte);
    out->next0 = le32_at(w + 32u + byte);
    out->high0 = le32_at(w + 128u + byte);
    out->low1 = le32_at(w + 64u + byte);
    out->next1 = le32_at(w + 96u + byte);
    out->high1 = le32_at(w + 160u + byte);
    out->d = *reinterpret_cast<const uint16_t*>(w + kQ6kScale);
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
        out->scale[4u * half + 0u] = scale_byte(scale + 8u * half + pair);
        out->scale[4u * half + 1u] = scale_byte(scale + 8u * half + 2u + pair);
        out->scale[4u * half + 2u] = scale_byte(scale + 8u * half + 4u + pair);
        out->scale[4u * half + 3u] = scale_byte(scale + 8u * half + 6u + pair);
    }
    out->fix[0] = scale_byte(scale + 2u * partial);
    out->fix[1] = scale_byte(scale + 2u * partial + 1u);
}

// One Q6_K block folded into this thread's partial chain: the same eight
// partials, group scales, -32 correction and fused multiply-add as `q6k_block`,
// with the weight fields already loaded.
__device__ __forceinline__ float q6_fold(const Q6Weight& w, const uint32_t* a, uint32_t partial,
                                         float acc) {
    int32_t lane_partial = 0;
    lane_partial += __dp4a(q6k_quad<0>(w.low0, w.high0), static_cast<int32_t>(a[1u + partial]), 0) *
                    w.scale[0];
    lane_partial += __dp4a(q6k_quad<1>(w.next0, w.high0), static_cast<int32_t>(a[9u + partial]), 0) *
                    w.scale[1];
    lane_partial += __dp4a(q6k_quad<2>(w.low0, w.high0), static_cast<int32_t>(a[17u + partial]), 0) *
                    w.scale[2];
    lane_partial += __dp4a(q6k_quad<3>(w.next0, w.high0), static_cast<int32_t>(a[25u + partial]), 0) *
                    w.scale[3];
    lane_partial += __dp4a(q6k_quad<0>(w.low1, w.high1), static_cast<int32_t>(a[33u + partial]), 0) *
                    w.scale[4];
    lane_partial += __dp4a(q6k_quad<1>(w.next1, w.high1), static_cast<int32_t>(a[41u + partial]), 0) *
                    w.scale[5];
    lane_partial += __dp4a(q6k_quad<2>(w.low1, w.high1), static_cast<int32_t>(a[49u + partial]), 0) *
                    w.scale[6];
    lane_partial += __dp4a(q6k_quad<3>(w.next1, w.high1), static_cast<int32_t>(a[57u + partial]), 0) *
                    w.scale[7];
    const uint32_t sums = a[65u + partial];
    lane_partial -= 32 * (signed_half(sums & 0xffffu) * w.fix[0] +
                          signed_half(sums >> 16) * w.fix[1]);
    const float d = __uint_as_float(a[0]) * f16_to_f32(w.d);
    return __fmaf_rn(d, static_cast<float>(lane_partial), acc);
}

// Fold this thread's blocks of one staged row pass into its chain in ascending
// order, two blocks of weight fields in flight.
__device__ __forceinline__ float q6_chain(const uint8_t* blocks_begin, const uint32_t* tile,
                                          uint32_t partial, uint32_t take, float acc) {
    constexpr uint32_t kBlockWords = kQ8kBytes / 4u;
    const uint8_t* w = blocks_begin;
    const uint32_t* a = tile;
    uint32_t k = 0;
    if (take >= kQ6kPrefetchBlocks) {
        Q6Weight w0, w1;
        read_q6_weight(w, partial, &w0);
        read_q6_weight(w + kQ6kBytes, partial, &w1);
        // The prefetch below reaches block k + 3, so the loop admits only those k
        // whose whole next window stays inside the row.
        for (; k + 2u * kQ6kPrefetchBlocks <= take; k += kQ6kPrefetchBlocks) {
            Q6Weight n0, n1;
            read_q6_weight(w + 2u * kQ6kBytes, partial, &n0);
            read_q6_weight(w + 3u * kQ6kBytes, partial, &n1);
            acc = q6_fold(w0, a, partial, acc);
            acc = q6_fold(w1, a + kBlockWords, partial, acc);
            w0 = n0;
            w1 = n1;
            w += 2u * kQ6kBytes;
            a += 2u * kBlockWords;
        }
    }
    // Fewer than two blocks left, or a row narrower than one window: fold them
    // straight from the row in the same ascending order.
    for (; k < take; ++k) {
        Q6Weight tail;
        read_q6_weight(w, partial, &tail);
        acc = q6_fold(tail, a, partial, acc);
        w += kQ6kBytes;
        a += kBlockWords;
    }
    return acc;
}

// Q6_K row dot, v3 geometry: the v2 cells over the staged prepared words with the
// aligned field reads and the two block prefetch window.
template <uint32_t Threads>
__device__ __forceinline__ void q6_prefetch(const uint8_t* weight, const uint8_t* encoded,
                                           float* output, uint32_t width, uint32_t rows) {
    constexpr uint32_t kBlockWords = kQ8kBytes / 4u;
    __shared__ uint32_t tile[kQ6kTileBlocks * kBlockWords];
    const uint32_t partial = threadIdx.x % kPartialThreads;
    const uint32_t row = blockIdx.x * (Threads / kPartialThreads) + threadIdx.x / kPartialThreads;
    const uint32_t blocks = width / kQ8kLanes;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ6kBytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t* source = reinterpret_cast<const uint32_t*>(encoded);

    float acc = 0.0f;
    for (uint32_t base = 0; base < blocks; base += kQ6kTileBlocks) {
        const uint32_t take = blocks - base < kQ6kTileBlocks ? blocks - base : kQ6kTileBlocks;
        const uint32_t words = take * kBlockWords;
        const uint32_t* from = source + base * kBlockWords;
        for (uint32_t i = threadIdx.x; i < words; i += Threads) tile[i] = from[i];
        __syncthreads();
        if (row < rows) {
            const uint8_t* row_blocks =
                packed_row + static_cast<unsigned long long>(base) * kQ6kBytes;
            acc = q6_chain(row_blocks, tile, partial, take, acc);
        }
        __syncthreads();
    }

    const float total = row_total(acc);
    if (row < rows && partial == 0u) output[row] = total;
}

extern "C" __global__ void daflash_gdn_proj_q8_v3(const uint8_t* weight, const uint8_t* encoded,
                                                  float* output, uint32_t width, uint32_t rows) {
    q8_prefetch<256>(weight, encoded, output, width, rows);
}
extern "C" __global__ void daflash_gdn_proj_q6k_v3(const uint8_t* weight, const uint8_t* encoded,
                                                   float* output, uint32_t width, uint32_t rows) {
    q6_prefetch<256>(weight, encoded, output, width, rows);
}
// v4 doubles CTA count at the same eight lanes per output row.
extern "C" __global__ void daflash_gdn_proj_q8_v4(const uint8_t* weight, const uint8_t* encoded,
                                                  float* output, uint32_t width, uint32_t rows) {
    q8_prefetch<128>(weight, encoded, output, width, rows);
}
extern "C" __global__ void daflash_gdn_proj_q6k_v4(const uint8_t* weight, const uint8_t* encoded,
                                                   float* output, uint32_t width, uint32_t rows) {
    q6_prefetch<128>(weight, encoded, output, width, rows);
}

}  // namespace gdn_proj

// The chunk entries land in every image that includes this cut; they reopen
// `gdn_proj` to fold the same leaves rather than restate them.
#include "gdn_prefill.cuh"
