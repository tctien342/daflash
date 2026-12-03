// DEV-01 / KER-04: pinned Q6_K head against the host's prepared Q8_K row.
// sm_120, --fmad=false --ftz=false. Three pointers, original packed weights
// (248320 x 2100 B), prepared input (2920 B), f32 output (248320 values).
// v2 ABI: grid 7760 blocks x 256 threads. Eight lanes per row, four rows per
// warp. Each lane retains one of the CPU's eight ordered FMA accumulators.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "The head image targets sm_120"
#endif

namespace {
constexpr unsigned kRows = 248320;
constexpr unsigned kThreads = 256;
constexpr unsigned kLanes = 8;
constexpr unsigned kRowsPerBlock = kThreads / kLanes;
constexpr unsigned kBlocksPerRow = 10;
constexpr unsigned kWeightBlock = 210;
constexpr unsigned kActivationBlock = 292;
constexpr unsigned kActivationBytes = kBlocksPerRow * kActivationBlock;
static_assert(kRows / kRowsPerBlock == 7760 && kRows % kRowsPerBlock == 0);

// Block offsets alternate between 0 and 2 modulo 4. Keep the two-byte weight
// access aligned, using byte assembly rather than an unaligned 32-bit read.
__device__ __forceinline__ unsigned le16(const unsigned char* p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

__device__ __forceinline__ unsigned le32(const unsigned char* p) {
    return le16(p) | (le16(p + 2) << 16);
}

__device__ __forceinline__ int signed_byte(unsigned v) {
    return int(v ^ 128u) - 128;
}

__device__ __forceinline__ int signed_half(unsigned v) {
    return int(v ^ 32768u) - 32768;
}

// Four Q6_K codes in the four bytes of a DP4A operand, without the -32
// correction. The codes are in [0,63] so signed DP4A works for both inputs.
template<unsigned Plane>
__device__ __forceinline__ int dot_plane(unsigned nib, unsigned hi, int q8) {
    const unsigned codes = ((nib >> ((Plane / 2) * 4)) & 0x0f0f0f0fu)
                         | (((hi >> (Plane * 2)) & 0x03030303u) << 4);
    return __dp4a(int(codes), q8, 0);
}
} // namespace

extern "C" __global__ void daflash_head_q6k_v2(const unsigned char* weight,
                                               const unsigned char* q8k, float* out) {
    // Q8_K block and quant bases are multiples of four. Read them as aligned
    // words from shared storage. The source device allocation is aligned.
    __shared__ unsigned activation[kActivationBytes / 4];
    const auto* input = reinterpret_cast<const unsigned*>(q8k);
    for (unsigned i = threadIdx.x; i < kActivationBytes / 4; i += kThreads) {
        activation[i] = input[i];
    }
    __syncthreads();

    const unsigned row = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanes;
    if (row >= kRows) return;
    const unsigned m = threadIdx.x % kLanes;
    const unsigned byte = m * 4;
    const unsigned scale_half = m / 4;
    const auto* packed = weight + row * (kBlocksPerRow * kWeightBlock);
    float acc = 0.0f;
#pragma unroll
    for (unsigned block = 0; block < kBlocksPerRow; ++block) {
        const auto* w = packed + block * kWeightBlock;
        const auto* a = activation + block * (kActivationBlock / 4);
        int partial = 0;
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned lo0 = le32(w + 64 * half + byte);
            const unsigned lo1 = le32(w + 64 * half + 32 + byte);
            const unsigned hi = le32(w + 128 + 32 * half + byte);
            const auto* q = a + 1 + 32 * half + m;
            const auto* s = w + 192 + 8 * half + scale_half;
            partial += dot_plane<0>(lo0, hi, int(q[0])) * signed_byte(s[0]);
            partial += dot_plane<1>(lo1, hi, int(q[8])) * signed_byte(s[2]);
            partial += dot_plane<2>(lo0, hi, int(q[16])) * signed_byte(s[4]);
            partial += dot_plane<3>(lo1, hi, int(q[24])) * signed_byte(s[6]);
        }
        const unsigned sums = a[65 + m];
        partial -= 32 * (signed_half(sums & 0xffffu) * signed_byte(w[192 + 2 * m])
                      + signed_half(sums >> 16) * signed_byte(w[193 + 2 * m]));
        const float d = __fmul_rn(__uint_as_float(a[0]),
                                 __half2float(__ushort_as_half(le16(w + 208))));
        acc = __fmaf_rn(d, __int2float_rn(partial), acc);
    }

    // Lane 0 evaluates ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)).
    const unsigned mask = __activemask();
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 4, kLanes));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 2, kLanes));
    acc = __fadd_rn(acc, __shfl_xor_sync(mask, acc, 1, kLanes));
    if (m == 0) out[row] = acc;
}
