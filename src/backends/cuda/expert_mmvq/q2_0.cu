// QFN expert down, DaFlash GGUF Q2_0 (64 values / 18 bytes).
// This is a separate kernel/ABI; never dispatch through a ggml type ordinal.
#include <cuda_fp16.h>
#include "q2_0_dot.cuh"

namespace {
__device__ __forceinline__ float scale(const uint8_t *bytes) {
    return __half2float(__ushort_as_half(uint16_t(bytes[0]) | uint16_t(bytes[1]) << 8));
}
}

extern "C" __global__ __launch_bounds__(128) void daflash_expert_q2_0_mmvq_v1(
    const uint8_t *__restrict__ plane, const uint8_t *__restrict__ prepared,
    float *__restrict__ dst, uint32_t ncols, uint32_t q8_col_stride_blocks,
    uint32_t dst_col_stride_floats) {
    using namespace daflash_q2_mmvq;
    const unsigned col = blockIdx.y;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    // Host must validate span extents, alignment, non-overlap and geometry.
    if (ncols == 0 || ncols > 8 || col >= ncols || row >= rows ||
        q8_col_stride_blocks < x_blocks || dst_col_stride_floats < rows) {
        return;
    }
    float partial = 0.0f;
    if (lane < x_blocks) {
        const uint8_t *w = plane + row * w_blocks * w_bytes + (lane / 2) * w_bytes;
        const uint8_t *x = prepared + (uint64_t(col) * q8_col_stride_blocks + lane) * x_bytes;
        // Each 64-value weight block uses two independent Q8_1 scales. The
        // signed weight codes already include the zero-point subtraction;
        // Q8_1's stored sum at x[2:4] does not enter the calculation.
        partial = scale(w) * scale(x) * float(half_dot(w + 2 + (lane % 2) * 8, x + 4));
    }
    for (unsigned step = 16; step > 0; step /= 2) {
        partial += __shfl_down_sync(0xffffffffu, partial, step);
    }
    if (lane == 0) {
        dst[uint64_t(col) * dst_col_stride_floats + row] = partial;
    }
}
