// KER-01/DEV-01/DEV-05: one-plane Q5_0 down projection, source only.
// Private device entry for the isolated adapter in q5_plane.rs. Not linked,
// registered or called by the CPU library. See README.md for the contract
// and offline cubin build.

#include <cuda_fp16.h>

namespace {

constexpr unsigned int kWarp = 32;
constexpr unsigned int kWarpsPerCta = 4;
constexpr unsigned int kThreads = kWarp * kWarpsPerCta;
constexpr unsigned int kFullWarp = 0xffffffffu;
constexpr unsigned int kInputWidth = 640;
constexpr unsigned int kChannels = 2560;
constexpr unsigned int kGrid = (kChannels + kWarpsPerCta - 1) / kWarpsPerCta;  // 640
constexpr unsigned int kBlockBytes = 22;
constexpr unsigned int kBlocksPerRow = kInputWidth / kWarp;      // 20
constexpr unsigned int kPackedRowBytes = kBlocksPerRow * kBlockBytes;  // 440
static_assert(kInputWidth % kWarp == 0 && kPackedRowBytes == 440 && kGrid == 640);

// One 22-byte Q5_0 block: an unaligned little-endian binary16 scale at bytes
// 0-1, a 32-bit high-bit mask at 2-5 and sixteen packed nibble bytes. Lanes
// 0-15 take the low nibble of byte 6+lane, lanes 16-31 the high nibble; bit
// `lane` of the mask is the fifth bit. The packed view need not be aligned.
__device__ __forceinline__ float decode_weight(const unsigned char* block, unsigned int lane) {
    unsigned int half_bits = 0;
    unsigned int high_bits = 0;
    if (lane == 0) {
        half_bits = unsigned(block[0]) | (unsigned(block[1]) << 8);
        high_bits = unsigned(block[2]) | (unsigned(block[3]) << 8)
            | (unsigned(block[4]) << 16) | (unsigned(block[5]) << 24);
    }
    half_bits = __shfl_sync(kFullWarp, half_bits, 0);
    high_bits = __shfl_sync(kFullWarp, high_bits, 0);
    const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(half_bits)));
    const unsigned int packed = block[6 + (lane & 15u)];
    const unsigned int low = (packed >> ((lane >> 4) * 4)) & 15u;
    const unsigned int high = ((high_bits >> lane) & 1u) << 4;
    const int quant = static_cast<int>(low | high) - 16;
    return __fmul_rn(scale, static_cast<float>(quant));
}

}  // namespace

// One 640-value activation against one immutable 2560x640 Q5_0 plane. Every
// one of the 2560 channels is owned by exactly one warp leader, which consumes
// products in strict order: block 0 to 19, lane 0 to 31. Each product uses a
// separate round-to-nearest scale and activation multiply and each add rounds
// separately, so the sequence matches the ordered scalar reference. No FMA,
// tree, subtotal or reduced precision. The launcher preflights the exact
// spans and submits one packed 24-byte parameter buffer; these guards are
// defensive only and are not a typed rejection.
//
// The symbol is distinct from the historical six-parameter SIMT entry of the
// same projection because this three-parameter ABI is not interchangeable: a
// wrong image under the old name would read its arguments at different
// offsets, so a renamed entry makes the mismatch a load failure instead.
extern "C" __global__ void daflash_q5_0_down_plane_v1(
    const unsigned char* plane, const float* input, float* output) {
    if (gridDim.x != kGrid || gridDim.y != 1 || gridDim.z != 1
        || blockDim.x != kThreads || blockDim.y != 1 || blockDim.z != 1
        || !plane || !input || !output) {
        return;
    }
    const unsigned int channel = blockIdx.x * kWarpsPerCta + threadIdx.x / kWarp;
    if (channel >= kChannels) {
        return;  // Uniform within the warp, before any full-mask shuffle.
    }
    const unsigned int lane = threadIdx.x % kWarp;
    const unsigned char* packed_row = plane + channel * kPackedRowBytes;
    float sum = 0.0f;
    for (unsigned int block = 0; block < kBlocksPerRow; ++block) {
        const float weight = decode_weight(packed_row + block * kBlockBytes, lane);
        const float product = __fmul_rn(weight, input[block * kWarp + lane]);
        // All lanes perform each shuffle; only the leader adds, keeping one
        // running sum per channel across the whole K dimension.
#pragma unroll 1
        for (unsigned int source = 0; source < kWarp; ++source) {
            const float term = __shfl_sync(kFullWarp, product, source);
            if (lane == 0) {
                sum = __fadd_rn(sum, term);
            }
        }
    }
    if (lane == 0) {
        output[channel] = sum;
    }
}
