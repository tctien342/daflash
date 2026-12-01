// KER-01 compile-only candidate. Launch geometry for this scalar entry is
// exactly one block with one thread. This source is not linked into DaFlash.

#if defined(__clang__)
#define DAFLASH_GLOBAL __attribute__((global))
#else
#define DAFLASH_GLOBAL __global__
#endif

// One contiguous GGUF Q8_0 row: each 34-byte block stores an unaligned,
// little-endian binary16 scale and 32 signed quants. The caller must validate
// all spans (34 * blocks bytes, 32 * blocks floats, one output float) and keep
// them nonoverlapping and live until completion. No decoded row is allocated.
extern "C" DAFLASH_GLOBAL void daflash_q8_0_dot_v1(
    const unsigned char* packed, const float* input, unsigned int blocks, float* output) {
    float sum = 0.0f;
    for (unsigned int b = 0; b < blocks; ++b) {
        const auto block = static_cast<unsigned long long>(b);
        const unsigned char* q = packed + block * 34 + 2;
        const auto scale_bits = static_cast<unsigned short>(
            packed[block * 34] | (static_cast<unsigned int>(packed[block * 34 + 1]) << 8));
        float scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(scale_bits));
        for (unsigned int lane = 0; lane < 32; ++lane) {
            const int quant = static_cast<int>(q[lane]) - (q[lane] >= 128 ? 256 : 0);
            const float weight = scale * static_cast<float>(quant);
            sum += weight * input[block * 32 + lane];
        }
    }
    *output = sum;
}
