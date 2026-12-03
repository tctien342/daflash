// Exact routed-gate projection for the pinned 512 × 2560 F32 matrix.
// Host admission proves every F32 weight's low word is zero before packing.
// The upper word is storage only; reconstruct the original F32 bits here.
#include <stdint.h>

namespace {
constexpr int kWidth = 2560;
constexpr int kRows = 512;
constexpr int kWarp = 32;
constexpr int kBlock = 128;
static_assert(kWidth % kWarp == 0 && kRows % (kBlock / kWarp) == 0);
}

extern "C" __global__ __launch_bounds__(kBlock)
void daflash_router_f32_v1(const uint16_t* __restrict__ weights_hi,
                           const float* __restrict__ input,
                           float* __restrict__ scores) {
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned row = blockIdx.x * (kBlock / kWarp) + threadIdx.x / kWarp;
    const uint16_t* weights = weights_hi + row * kWidth;
    float acc = 0.0f;
    // One warp lane per CPU chain. Each chain sees increasing column order.
    #pragma unroll 4
    for (unsigned col = lane; col < kWidth; col += kWarp) {
        const float w = __uint_as_float(static_cast<uint32_t>(weights[col]) << 16);
        acc = __fmaf_rn(w, input[col], acc);
    }
    // Only lanes 0..7 consume the first-stage sum, and then 0..3 fold
    // adjacent 128-bit halves. The final two adds follow the CPU hadd tree.
    constexpr unsigned mask = 0xffffffffu;
    const float g1 = __shfl_down_sync(mask, acc, 8);
    const float g2 = __shfl_down_sync(mask, acc, 16);
    const float g3 = __shfl_down_sync(mask, acc, 24);
    const float groups = __fadd_rn(__fadd_rn(acc, g2), __fadd_rn(g1, g3));
    const float high = __shfl_down_sync(mask, groups, 4);
    const float folded = __fadd_rn(groups, high);
    const float next = __shfl_down_sync(mask, folded, 1);
    const float pair = __fadd_rn(folded, next);
    const float rhs = __shfl_down_sync(mask, pair, 2);
    // Gather this CTA's four adjacent scores before a single contiguous
    // store, including when the destination is mapped pinned host memory.
    __shared__ float cta_scores[kBlock / kWarp];
    if (lane == 0) cta_scores[threadIdx.x / kWarp] = __fadd_rn(pair, rhs);
    __syncthreads();
    if (threadIdx.x < kBlock / kWarp) {
        scores[blockIdx.x * (kBlock / kWarp) + threadIdx.x] = cta_scores[threadIdx.x];
    }
}
