#pragma once

// Private KER-01 SM120 gate/up tile; validated packed IQ4_XS x prepared Q8_K.
// IQ4 codebook: existing DaFlash iq4.cuh (GGML 918fe468, MIT; see NOTICE).
// Fragment mapping: NVIDIA PTX ISA, warp-level matrix fragment mma.m16n8k32.
#include <cuda_runtime.h>
#include <cstdint>
#include "iq4.cuh"

namespace daflash_prefill_imma {
constexpr unsigned kRows = 640, kSlots = 32, kBlocks = 10;
constexpr unsigned kWeightWords = 34, kActWords = 65;
constexpr unsigned kActStride = 3072 / 4, kOutputStride = 1280;
struct Stage {
    uint32_t weights[16][kWeightWords];
    uint32_t activations[kSlots][kActWords]; // scale + codes, not bsums
};

// Both source strides and every word index preserve 4-byte alignment.
template<bool Async>
__device__ __forceinline__ void stage_word(uint32_t* dst, const uint32_t* src) {
    if constexpr (Async) {
        const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(address), "l"(src) : "memory");
    } else {
        *dst = *src;
    }
}

template<bool Async>
__device__ __forceinline__ void issue(Stage& s, const uint32_t* w, const uint32_t* a,
                                     unsigned first_row, unsigned slots, unsigned block) {
    for (unsigned i = threadIdx.x; i < 16 * kWeightWords; i += blockDim.x) {
        const unsigned row = i / kWeightWords, word = i % kWeightWords;
        stage_word<Async>(&s.weights[row][word], w + ((first_row + row) * kBlocks + block) * kWeightWords + word);
    }
    for (unsigned i = threadIdx.x; i < slots * kActWords; i += blockDim.x) {
        const unsigned token = i / kActWords, word = i % kActWords;
        stage_word<Async>(&s.activations[token][word], a + token * kActStride + block * 73 + word);
    }
    if constexpr (Async) asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool Async>
__device__ __forceinline__ void settle() {
    if constexpr (Async) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ uint32_t unpack(uint32_t nibble, unsigned shift) {
    uint32_t packed = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (nibble >> (8 * i + shift)) & 15;
        const auto q = static_cast<unsigned char>(daflash_cuda_row::kIq4Codebook[code]);
        packed |= static_cast<uint32_t>(q) << (8 * i);
    }
    return packed;
}

__device__ __forceinline__ float scaled(float sum, const uint32_t* w, float act_scale,
                                        unsigned g, int dot) {
    const int scale = static_cast<int>(((w[1] >> (4 * g)) & 15) |
                                      (((w[0] >> (16 + 2 * g)) & 3) << 4)) - 32;
    const float d = daflash_cuda_row::f16_to_f32(static_cast<uint16_t>(w[0]));
    // Match pinned generic ggml's FP32 grouping, not the legacy lane-wise sum.
    const float ds = __fmul_rn(__fmul_rn(d, act_scale), static_cast<float>(scale));
    return __fadd_rn(sum, __fmul_rn(ds, static_cast<float>(dot)));
}

__device__ __forceinline__ void dots(const Stage& s, unsigned slots, unsigned token_base,
                                     unsigned group, unsigned tid, float (&totals)[4]) {
    const unsigned r = tid / 4, k = tid % 4;
    const auto* w0 = s.weights[r];
    const auto* w1 = s.weights[r + 8];
    const uint32_t q0 = w0[2 + group * 4 + k], q1 = w1[2 + group * 4 + k];
    const uint32_t a0 = unpack(q0, 0), a1 = unpack(q1, 0);
    const uint32_t a2 = unpack(q0, 4), a3 = unpack(q1, 4);
    const unsigned btoken = token_base + r;
    const uint32_t b0 = btoken < slots ? s.activations[btoken][1 + group * 8 + k] : 0;
    const uint32_t b1 = btoken < slots ? s.activations[btoken][5 + group * 8 + k] : 0;
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    const unsigned col = token_base + 2 * k;
    const float s0 = col < slots ? __uint_as_float(s.activations[col][0]) : 0.0f;
    const float s1 = col + 1 < slots ? __uint_as_float(s.activations[col + 1][0]) : 0.0f;
    totals[0] = scaled(totals[0], w0, s0, group, d0);
    totals[1] = scaled(totals[1], w0, s1, group, d1);
    totals[2] = scaled(totals[2], w1, s0, group, d2);
    totals[3] = scaled(totals[3], w1, s1, group, d3);
}

template<bool Async>
__device__ __forceinline__ void gate(const uint32_t* w, const uint32_t* a, float* out,
                                     unsigned slots, Stage (&buffered)[2]) {
    // The caller has selected this storage for the entire CTA. Both buffers
    // remain ours until the last dot; the branch returns without reusing them.
    const unsigned first_row = 16 * blockIdx.x;
    const unsigned token_base = 8 * (threadIdx.x / 32), lane = threadIdx.x % 32;
    float totals[4] = {};
    issue<Async>(buffered[0], w, a, first_row, slots, 0);
    settle<Async>();
    for (unsigned b = 0; b < kBlocks; ++b) {
        if (b + 1 < kBlocks) issue<Async>(buffered[(b + 1) % 2], w, a, first_row, slots, b + 1);
        if (token_base < slots) { // warp-uniform, every active warp calls every MMA
#pragma unroll 1
            for (unsigned g = 0; g < 8; ++g) dots(buffered[b % 2], slots, token_base, g, lane, totals);
        }
        // Settles next tile and keeps the current buffer live until every warp leaves it.
        if (b + 1 < kBlocks) settle<Async>();
    }
    const unsigned row = first_row + lane / 4, col = token_base + 2 * (lane % 4);
    if (col < slots) {
        out[col * kOutputStride + row] = totals[0];
        out[col * kOutputStride + row + 8] = totals[2];
    }
    if (col + 1 < slots) {
        out[(col + 1) * kOutputStride + row] = totals[1];
        out[(col + 1) * kOutputStride + row + 8] = totals[3];
    }
}
} // namespace daflash_prefill_imma
