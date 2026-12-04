#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define DAFLASH_Q2_INLINE __device__ __forceinline__
#else
#define DAFLASH_Q2_INLINE inline
#endif

namespace daflash_q2_mmvq {
constexpr unsigned width = 640, rows = 2560;
constexpr unsigned w_blocks = width / 64, w_bytes = 18;
constexpr unsigned x_blocks = width / 32, x_bytes = 36;

// Expand one byte's consecutive two-bit pairs into four signed byte lanes.
// Subtract in each lane separately: a packed subtract would propagate borrows.
DAFLASH_Q2_INLINE uint32_t unpack(uint32_t byte) {
    return (((byte & 3u) - 1u) & 255u)
         | ((((byte >> 2 & 3u) - 1u) & 255u) << 8)
         | ((((byte >> 4 & 3u) - 1u) & 255u) << 16)
         | ((((byte >> 6 & 3u) - 1u) & 255u) << 24);
}

DAFLASH_Q2_INLINE int half_dot(const uint8_t *packed, const uint8_t *qs) {
    int sum = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (unsigned j = 0; j < 8; ++j) {
        const uint32_t w = unpack(packed[j]);
        const uint32_t q = uint32_t(qs[4*j]) | uint32_t(qs[4*j+1]) << 8
                         | uint32_t(qs[4*j+2]) << 16 | uint32_t(qs[4*j+3]) << 24;
#ifdef __CUDA_ARCH__
        // Both packed operands are signed int8 lanes.
        sum = __dp4a(int(w), int(q), sum);
#else
        // Host implementation of signed DP4A for the same packed words.
        for (unsigned i = 0; i < 32; i += 8) {
            const int a = int(w >> i & 255u), b = int(q >> i & 255u);
            sum += (a < 128 ? a : a - 256) * (b < 128 ? b : b - 256);
        }
#endif
    }
    return sum;
}
} // namespace daflash_q2_mmvq

#undef DAFLASH_Q2_INLINE
