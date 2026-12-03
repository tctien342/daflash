// M11 HC ingress: the three entries one layer-HC stage needs on the device,
// plus the unchanged Q8_0 activation encoder and packed projections they run
// between.
//
// Source-only asset: `hc_device.rs` owns the context, the immutable weight
// spans, the synchronous scratch, the launch order, the settle and every
// host-side decision. Nothing here allocates, validates, launches or
// sequences, and no two spans may overlap or change before the stream
// completes. Every caller launch uses the legacy default stream.
//
// `gdn_projection.cu` is included unchanged: its Q8_0 encoder and its Q8_0 and
// F32 packed projections are the same entries the GDN module consumes, so the
// stage needs no second encoder and no second dot product. Everything private
// stays in a namespace, and only the ABI entries have external linkage.
//
// Numerical contract: the three entries below reproduce the CPU mixer of
// src/cpu/hc.rs and the `rms`, `sigmoid` and `silu` helpers of src/cpu/mod.rs
// in that program's own order. This unit is built with --fmad=false --ftz=false
// --prec-div=true --prec-sqrt=true, so each multiply, add, divide and square
// root is separately rounded, no product contracts into an add, and no
// denormal flushes. Where the reference does fuse - the four stream
// accumulations of the mix, and only those - the entry writes __fmaf_rn.
//
// Launch geometry, the shapes this stage fixes at 2,560 x 4 streams and rank
// 320:
//   * daflash_hc_rms_v1: grid 4 x block 256, one CTA per stream. The CTA stages
//     its 2,560 values coalesced and lane 0 sums them in row order in f64.
//   * daflash_hc_silu_v1: grid 2 x block 256, one value per lane, first 320
//     lanes active.
//   * daflash_hc_reduce_v1: grid 10 x block 256, one gated mix element per lane.
//   * daflash_hc_up_reduce_v1: grid 1,280 x block 256, one rank row per warp and
//     the four warps of one mixed element adjacent. It is the optional entry
//     that replaces the output projection and `daflash_hc_reduce_v1`; an image
//     without it keeps both.
//
// Status: these entries carry no `bad` word, because the reference has no
// rejection to report at them. A non-finite normalization, gate or injection is
// never hidden here - it propagates through the arithmetic into the encoder's
// own status bit 0 and the caller's output guard, so the layer is discarded
// rather than silently repaired.

#include "gdn_projection.cu"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This source cut targets sm_120 only"
#endif

namespace hc_mix {

// The stage's fixed shape: four 2,560-wide streams normalized against their own
// gamma span, mixed through one rank-320 bottleneck.
constexpr uint32_t kWidth = 2560;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kMixed = kWidth * kStreams;  // 10240 normalized values
constexpr uint32_t kRank = 320;
constexpr uint32_t kWarp = 32;
constexpr uint32_t kThreads = 256;
static_assert(kWidth % kThreads == 0u, "one CTA must cover a stream in whole steps");
static_assert(kThreads % kWarp == 0u, "a block must hold whole warps");
static_assert(kMixed == kWidth * kStreams, "the normalized span is one width per stream");

// `inv` in the reference: 1 / count as f32. Four is a power of two, so both the
// SiLU and injection scalings below are exact.
constexpr float kScale = 1.0f / static_cast<float>(kStreams);

// The reference's sigmoid in its own order: negate, exponentiate, add one,
// divide, each rounded separately. The exponential is the CUDA `expf` of f32,
// as in the GDN and QSA modules that share this same reference helper.
__device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

}  // namespace hc_mix

// One stream's RMS normalization. Grid kStreams x block kThreads: one CTA per
// row, so the ordered sum is inside a block and nothing needs a cross-block
// reduction order. `gamma` is that stream's own 2,560-value span, matching the
// reference's per-stream `norm` chunks. `norm` may alias `x`: the row is staged
// in shared memory before the first write.
//
// Numerical contract (`rms` in src/cpu/mod.rs): every product squares in f32
// and only then widens to f64, the f64 total is the ascending row sum, one
// division forms the mean and one narrowing forms the f32 mean, epsilon is then
// added in f32, and the reciprocal square root and the gamma multiply are f32.
// A parallel positive f64 sum supplies a conservative interval for the
// sequential mean. Use it only when both endpoints round to the same f32;
// otherwise lane zero executes the original ordered sum.
static __device__ __forceinline__ void hc_rms(const float* values, const float* weights,
                                               float* dest, float eps) {
    using namespace hc_mix;
    __shared__ float staged[kWidth];
    __shared__ double sums[kThreads];
    __shared__ float scale;
    const uint32_t lane = threadIdx.x;
    double sum = 0.0;
    for (uint32_t i = lane; i < kWidth; i += kThreads) {
        const float value = values[i];
        staged[i] = value;
        sum += static_cast<double>(__fmul_rn(value, value));
    }
    #pragma unroll
    for (uint32_t delta = 16; delta != 0; delta >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    }
    if ((lane & 31) == 0) sums[lane / 32] = sum;
    __syncthreads();

    if (lane == 0u) {
        sum = 0.0;
        for (uint32_t i = 0; i < kThreads / 32; ++i) sum += sums[i];
        // At most 2560 additions and a division per path, all terms
        // nonnegative, with binary32 squares exactly widened. For finite
        // nonzero sums the relative error between the two binary64 means is
        // < 2^-39 (each path < 2562 * 2^-53 plus higher-order terms).
        // 2^-38 also leaves room for rounding these endpoints in binary64.
        const double approx = __ddiv_rn(sum, double(kWidth));
        constexpr double slack = 0x1p-38;
        float lo = __double2float_rn(approx * (1.0 - slack));
        const float hi = __double2float_rn(approx * (1.0 + slack));
        if (__float_as_uint(lo) != __float_as_uint(hi) || !isfinite(approx)) {
            sum = 0.0;
            for (uint32_t i = 0; i < kWidth; ++i) {
                const float value = staged[i];
                sum += static_cast<double>(__fmul_rn(value, value));
            }
            lo = __double2float_rn(__ddiv_rn(sum, double(kWidth)));
        }
        scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(lo, eps)));
    }
    __syncthreads();

    // `(*v * r) * w`: two separately rounded multiplies, left-associative.
    const float r = scale;
    for (uint32_t i = lane; i < kWidth; i += kThreads) {
        dest[i] = __fmul_rn(__fmul_rn(staged[i], r), weights[i]);
    }
}

extern "C" __global__ void daflash_hc_rms_v1(const float* x, const float* gamma, float* norm,
                                             float eps) {
    const uint32_t base = blockIdx.x * hc_mix::kWidth;
    hc_rms(x + base, gamma + base, norm + base, eps);
}

// Grid (streams, tokens); each CTA still owns exactly one ordered RMS.
extern "C" __global__ void daflash_hc_prefill_rms_v1(const float* x, const float* gamma,
                                                     float* norm, float eps) {
    const uint32_t stream = blockIdx.x * hc_mix::kWidth;
    const uint32_t row = blockIdx.y * hc_mix::kMixed + stream;
    hc_rms(x + row, gamma + stream, norm + row, eps);
}

// The rank bottleneck's activation, in place. Grid 2 x block 256, first kRank
// lanes active: `silu(lo * inv)` with the reference's `x * (1 / (1 + exp(-x)))`,
// so the divide and the multiply are separate and neither is fused into the
// exponential's argument.
static __device__ __forceinline__ void hc_silu(float* lo) {
    using namespace hc_mix;
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;
    if (at >= kRank) return;
    const float x = __fmul_rn(lo[at], kScale);
    lo[at] = __fmul_rn(x, sigmoid(x));
}

extern "C" __global__ void daflash_hc_silu_v1(float* lo) {
    hc_silu(lo);
}

extern "C" __global__ void daflash_hc_prefill_silu_v1(float* lo) {
    hc_silu(lo + blockIdx.y * hc_mix::kRank);
}

// The gated stream mix, one element of the 2,560-wide result per lane. Grid 10 x
// block 256 covers the width exactly.
//
// Numerical contract (`reduce` with `fused` set, which is every layer mixer):
// the four streams accumulate into one f32 in stream order starting from +0,
// each as `fma(normalized, sigmoid(gate), acc)`, and the mean is one separate
// multiply by 1/4. The injection vector is rewritten in place by the first four
// lanes of the grid, each as `2 * sigmoid(injection * inv)`, which is the same
// f32 multiply the reference applies to the projected rank columns.
static __device__ __forceinline__ void hc_reduce(const float* norm, const float* gate,
                                                  float* mixed, float* injection) {
    using namespace hc_mix;
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;

    float acc = 0.0f;
#pragma unroll
    for (uint32_t stream = 0; stream < kStreams; ++stream) {
        const unsigned long long offset = static_cast<unsigned long long>(stream) * kWidth + at;
        acc = __fmaf_rn(norm[offset], sigmoid(gate[offset]), acc);
    }
    mixed[at] = __fmul_rn(acc, kScale);

    if (at < kStreams) {
        injection[at] = __fmul_rn(2.0f, sigmoid(__fmul_rn(injection[at], kScale)));
    }
}

extern "C" __global__ void daflash_hc_reduce_v1(const float* norm, const float* gate, float* mixed,
                                                float* injection) {
    hc_reduce(norm, gate, mixed, injection);
}

// Write one contiguous [mixed, inject] packet per token.
extern "C" __global__ void daflash_hc_prefill_reduce_v1(const float* norm, const float* gate,
                                                        float* result) {
    using namespace hc_mix;
    const uint32_t row = blockIdx.y;
    float* out = result + row * (kWidth + kStreams);
    // Injection projection is staged in the output packet's trailing cells.
    hc_reduce(norm + row * kMixed, gate + row * kMixed, out, out + kWidth);
}

// The rank bottleneck's output projection folded into the gated mix. One warp
// folds one of the 10,240 rows exactly as `daflash_gdn_proj_q8_v1` does - the
// same ascending block walk through the shared `q8_0_step` leaf and the same
// `hsum_ordered` tree - and the four adjacent warps that own one mixed
// element's four rows close that element's ordered chain on its own lanes. The
// 10,240-value `gate` span is therefore never written or re-read.
//
// Numerical contract: the `mixed` and `injection` bits this entry leaves are the
// ones the rank projection followed by `daflash_hc_reduce_v1` leaves, because it
// repeats both exactly. The mix chain is `fma(normalized, sigmoid(gate), acc)`
// over the streams from +0, then one multiply by 1/4; the four injection scales
// it rewrites in place are `2 * sigmoid(injection * inv)`. Only where a gate
// value lives changes.
//
// Eight warps per CTA cover two mixed elements, so the launch is one block per
// eight rank rows. Every warp reads the 340-byte encoded activation span
// directly; no tile is staged, since each lane needs only its own byte of each
// of the ten blocks.
extern "C" __global__ void daflash_hc_up_reduce_v1(const uint8_t* weights, const uint8_t* encoded,
                                                  const float* norm, float* mixed,
                                                  float* injection) {
    using namespace hc_mix;
    using namespace daflash_row_tree;
    constexpr uint32_t kBlocks = kRank / kQ8_0Lanes;
    constexpr uint32_t kWarps = kThreads / kWarp;
    constexpr uint32_t kItems = kWarps / kStreams;
    static_assert(kThreads % kWarp == 0u && kWarps % kStreams == 0u,
                  "one CTA must cover whole mixed elements");

    const uint32_t warp = threadIdx.x / kWarp;
    const uint32_t lane = threadIdx.x % kWarp;
    const uint32_t item = blockIdx.x * kItems + warp / kStreams;
    const uint32_t stream = warp % kStreams;
    __shared__ float totals[kWarps];

    const unsigned long long row = static_cast<unsigned long long>(stream) * kWidth + item;
    const uint8_t* w = weights + row * kBlocks * kQ8_0Bytes;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < kBlocks; ++b) {
        acc = q8_0_step(w + b * kQ8_0Bytes, encoded + b * kQ8_0Bytes, lane, acc);
    }
    const float total = hsum_ordered(acc);
    if (lane == 0u) totals[warp] = total;
    __syncthreads();

    if (lane == 0u && stream == 0u) {
        float chain = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < kStreams; ++s) {
            const unsigned long long offset = static_cast<unsigned long long>(s) * kWidth + item;
            chain = __fmaf_rn(norm[offset], sigmoid(totals[warp + s]), chain);
        }
        mixed[item] = __fmul_rn(chain, kScale);
        if (item < kStreams) {
            injection[item] = __fmul_rn(2.0f, sigmoid(__fmul_rn(injection[item], kScale)));
        }
    }
}

// One warp per mixed value, one eight-lane group per stream. All eight
// activation partials follow the original ascending Q8_0 block order.
static __device__ __forceinline__ void hc_up_mix(const uint8_t* weights, const uint8_t* encoded,
                                                  const float* norm, float* mixed, float* injection,
                                                  uint32_t block) {
    using namespace hc_mix;
    constexpr uint32_t blocks = kRank / 32u;
    constexpr uint32_t warps_per_block = kThreads / kWarp;
    const uint32_t lane = threadIdx.x % kWarp;
    const uint32_t stream = lane / 8u;
    const uint32_t partial = lane % 8u;
    const uint32_t item = block * warps_per_block + threadIdx.x / kWarp;
    const uint8_t* w = weights + (stream * kWidth + item) * blocks * 34u;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < blocks; ++b) {
        acc = gdn_proj::q8_block(w + b * 34u, encoded + b * 34u, partial, acc);
    }
    const float total = gdn_proj::row_total(acc);
    float gates[kStreams];
#pragma unroll
    for (uint32_t s = 0; s < kStreams; ++s) {
        gates[s] = __shfl_sync(0xffffffffu, total, s * 8u);
    }
    if (lane != 0u) return;
    float chain = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < kStreams; ++s) {
        chain = __fmaf_rn(norm[s * kWidth + item], sigmoid(gates[s]), chain);
    }
    mixed[item] = __fmul_rn(chain, kScale);
    if (injection != nullptr && item < kStreams) {
        injection[item] = __fmul_rn(2.0f, sigmoid(__fmul_rn(injection[item], kScale)));
    }
}

extern "C" __global__ void daflash_hc_up_reduce_v2(const uint8_t* weights, const uint8_t* encoded,
                                                     const float* norm, float* mixed, float* injection) {
    hc_up_mix(weights, encoded, norm, mixed, injection, blockIdx.x);
}

// The two outputs depend on the same settled norm, not on each other.
// Give inject four leading CTAs and avoid shared allocation in all other CTAs.
extern "C" __global__ void daflash_hc_up_inject_v1(const uint8_t* weights, const uint8_t* encoded,
                                                     const float* norm, float* mixed, float* injection,
                                                     const float* inject_weights) {
    using namespace hc_mix;
    if (blockIdx.x >= kStreams) {
        hc_up_mix(weights, encoded, norm, mixed, nullptr, blockIdx.x - kStreams);
        return;
    }
    const uint32_t lane = threadIdx.x;
    if (lane >= kWarp) return;
    const float* row = inject_weights + blockIdx.x * kMixed;
    float acc = 0.0f;
#pragma unroll 16
    for (uint32_t i = lane; i < kMixed; i += kWarp) {
        acc = __fmaf_rn(row[i], norm[i], acc);
    }
    constexpr unsigned mask = 0xffffffffu;
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 1));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 2));
    if (lane == 0u) injection[blockIdx.x] = __fmul_rn(2.0f, sigmoid(__fmul_rn(acc, kScale)));
}

#include <cuda_fp16.h>

// Each CTA computes the Q8_0 block terms of one bottleneck row in parallel.
// Eight lanes then consume those exact terms in ascending block order.
extern "C" __global__ void daflash_hc_down_v2(const uint8_t* weights, const uint8_t* encoded,
                                              float* output) {
    using namespace hc_mix;
    constexpr unsigned blocks = kMixed / 32;
    __shared__ float scales[blocks];
    __shared__ int dots[blocks * 8];
    const unsigned m = threadIdx.x % 8;
    const auto* row = weights + blockIdx.x * blocks * 34;
    for (unsigned b = threadIdx.x / 8; b < blocks; b += kThreads / 8) {
        const auto* w = row + b * 34;
        const auto* a = encoded + b * 34;
        const auto four = [](const uint8_t* p) -> int {
            return int(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24));
        };
        dots[b * 8 + m] = __dp4a(four(w + 2 + 4*m), four(a + 2 + 4*m), 0);
        if (m == 0) {
            const auto half = [](const uint8_t* p) { return __half2float(__ushort_as_half(p[0] | (p[1] << 8))); };
            scales[b] = __fmul_rn(half(w), half(a));
        }
    }
    __syncthreads();
    if (threadIdx.x >= 8) return;
    float acc = 0.0f;
#pragma unroll 8
    for (unsigned b = 0; b < blocks; ++b) {
        acc = __fmaf_rn(scales[b], __int2float_rn(dots[b * 8 + m]), acc);
    }
    const unsigned mask = 0xffu;
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 1, 8));
    if (m == 0) {
        const float lo = __fmul_rn(acc, kScale);
        output[blockIdx.x] = __fmul_rn(lo, sigmoid(lo));
    }
}

// The four inject rows use one CTA each. Stage each F32 weight row with
// full-CTA coalesced loads, then run the original 32 ordered chains.
extern "C" __global__ void daflash_hc_inject_v2(const float* weights, const float* x,
                                                  float* output) {
    using namespace hc_mix;
    __shared__ float w[kMixed];
    const unsigned lane = threadIdx.x;
    const float* row = weights + blockIdx.x * kMixed;
    for (unsigned i = lane; i < kMixed; i += kThreads) {
        w[i] = row[i];
    }
    __syncthreads();
    if (lane >= 32) return;
    float acc = 0.0f;
#pragma unroll 8
    for (unsigned i = lane; i < kMixed; i += 32) {
        acc = __fmaf_rn(w[i], x[i], acc);
    }
    constexpr unsigned mask = 0xffffffffu;
    float joined = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 16));
    joined = __fadd_rn(joined, __shfl_xor_sync(mask, joined, 8));
    joined = __fadd_rn(joined, __shfl_xor_sync(mask, joined, 4));
    joined = __fadd_rn(joined, __shfl_xor_sync(mask, joined, 1));
    joined = __fadd_rn(joined, __shfl_xor_sync(mask, joined, 2));
    if (lane == 0) output[blockIdx.x] = joined;
}
