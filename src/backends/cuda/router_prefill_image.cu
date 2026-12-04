#include "router_f32.cu"

namespace {
constexpr unsigned kTokenTile = 4;
constexpr unsigned kRowsPerBlock = kBlock / kWarp;

template<unsigned Live>
__device__ __forceinline__ void router_prefill_tile(const uint16_t* __restrict__ weights_hi,
                                                    const float* __restrict__ input,
                                                    float* __restrict__ scores) {
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned warp = threadIdx.x / kWarp;
    const unsigned row = blockIdx.x * kRowsPerBlock + warp;
    const uint16_t* weights = weights_hi + row * kWidth;
    float acc[Live] = {};
    // Reuse each reconstructed weight across live tokens. Each token retains
    // its own 32 F32 chains in increasing column order, as in decode.
    #pragma unroll 4
    for (unsigned col = lane; col < kWidth; col += kWarp) {
        const float w = __uint_as_float(static_cast<uint32_t>(weights[col]) << 16);
        #pragma unroll
        for (unsigned t = 0; t < Live; ++t) {
            acc[t] = __fmaf_rn(w, input[t * kWidth + col], acc[t]);
        }
    }
    __shared__ float cta_scores[Live][kRowsPerBlock];
    #pragma unroll
    for (unsigned t = 0; t < Live; ++t) {
        constexpr unsigned mask = 0xffffffffu;
        const float g1 = __shfl_down_sync(mask, acc[t], 8);
        const float g2 = __shfl_down_sync(mask, acc[t], 16);
        const float g3 = __shfl_down_sync(mask, acc[t], 24);
        const float groups = __fadd_rn(__fadd_rn(acc[t], g2), __fadd_rn(g1, g3));
        const float high = __shfl_down_sync(mask, groups, 4);
        const float folded = __fadd_rn(groups, high);
        const float next = __shfl_down_sync(mask, folded, 1);
        const float pair = __fadd_rn(folded, next);
        const float rhs = __shfl_down_sync(mask, pair, 2);
        if (lane == 0) cta_scores[t][warp] = __fadd_rn(pair, rhs);
    }
    __syncthreads();
    if (threadIdx.x < Live * kRowsPerBlock) {
        const unsigned t = threadIdx.x / kRowsPerBlock;
        const unsigned r = threadIdx.x % kRowsPerBlock;
        scores[t * kRows + blockIdx.x * kRowsPerBlock + r] = cta_scores[t][r];
    }
}
}

// Launch block=(128,1,1), grid=(128,ceil(tokens/4),1), zero dynamic shared.
// Skip empty batches; chunk at 4 * 65535 tokens (grid.y limit). Weights are
// unchanged row-major [512][2560] high words, input/scores are contiguous
// token-major [tokens][2560]/[tokens][512]. Use disjoint device-accessible
// spans until stream completion. CPU route_projected consumes each score row.
extern "C" __global__ __launch_bounds__(kBlock)
void daflash_router_f32_prefill_v1(const uint16_t* __restrict__ weights_hi,
                                   const float* __restrict__ input,
                                   float* __restrict__ scores,
                                   unsigned tokens) {
    const unsigned first = blockIdx.y * kTokenTile;
    if (first >= tokens) return;
    input += first * kWidth;
    scores += first * kRows;
    // Uniform across the CTA, including the barrier in each specialization.
    switch (tokens - first) {
        case 1: router_prefill_tile<1>(weights_hi, input, scores); break;
        case 2: router_prefill_tile<2>(weights_hi, input, scores); break;
        case 3: router_prefill_tile<3>(weights_hi, input, scores); break;
        default: router_prefill_tile<kTokenTile>(weights_hi, input, scores); break;
    }
}
