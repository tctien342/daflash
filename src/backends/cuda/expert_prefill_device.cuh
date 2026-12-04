#include <cuda_fp16.h>

namespace daflash_prefill_device {
constexpr unsigned kHidden = 640;
constexpr unsigned kPreparedStride = 3072;
constexpr unsigned kWidth = 2560;
}  // namespace daflash_prefill_device

// grid=(slots,1,1), block=(128,1,1). Each warp encodes five Q8_0 blocks.
// The caller zeros error before launch and checks it after settlement. On any
// error (status 1), discard the whole launch; a rejected block is not written.
extern "C" __global__ void daflash_expert_down_q8_prefill_v1(
    const float* gate_up, unsigned char* input, unsigned slots, unsigned* error) {
    using namespace daflash_prefill_device;
    const unsigned slot = blockIdx.x;
    if (slot >= slots) return;
    const float* gate = gate_up + static_cast<size_t>(slot) * (2 * kHidden);
    const float* up = gate + kHidden;
    unsigned char* prepared = input + static_cast<size_t>(slot) * kPreparedStride;
    const unsigned lane = threadIdx.x & 31;
    constexpr unsigned mask = 0xffffffffu;

    for (unsigned block = threadIdx.x / 32; block < kHidden / 32; block += 4) {
        const unsigned i = block * 32 + lane;
        const float g = gate[i];
        const float u = up[i];
        // Stock order: u * (g * sigmoid(g)). Use expf, not the fast intrinsic;
        // its result need not match the host libm for every finite input.
#if defined(DAFLASH_R19_D_WIDE_EXP)
        // Diagnostic arm: only round the exponential from a wider result.
        // This need not equal the pinned host expf on every input.
        const float e = __double2float_rn(exp(-static_cast<double>(g)));
#else
        const float e = expf(-g);
#endif
        const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
        const float x = __fmul_rn(u, __fmul_rn(g, sigmoid));
        if (__any_sync(mask, !isfinite(g) || !isfinite(u) || !isfinite(x))) {
            if (lane == 0) atomicOr(error, 1u);
            continue;
        }
        float max_abs = fabsf(x);
        for (unsigned shift = 16; shift != 0; shift >>= 1) {
            max_abs = fmaxf(max_abs, __shfl_down_sync(mask, max_abs, shift));
        }
        max_abs = __shfl_sync(mask, max_abs, 0);
        const float d = __fdiv_rn(max_abs, 127.0f);
        // x86 Q8_0 uses 127 / max, not a reciprocal of d or its FP16 encoding.
        const float id = max_abs == 0.0f ? 0.0f : __fdiv_rn(127.0f, max_abs);
        if (d >= 65520.0f || !isfinite(id)) {
            if (lane == 0) atomicOr(error, 1u);
            continue;
        }
        unsigned char* packed = prepared + block * 34;
        if (lane == 0) {
            const unsigned bits = __half_as_ushort(__float2half_rn(d));
            packed[0] = static_cast<unsigned char>(bits);
            packed[1] = static_cast<unsigned char>(bits >> 8);
        }
        packed[2 + lane] = static_cast<unsigned char>(__float2int_rn(__fmul_rn(x, id)));
    }
}

// grid=(10,rows,1), block=(256,1,1). refs and weights are in original
// rank order, shared last. The caller validates all indices and retains the
// disjoint input/output spans until this launch settles.
extern "C" __global__ void daflash_expert_rank_fold_prefill_v1(
    const float* a, const float* b, const int* refs, const float* weights, float* out,
    unsigned rows, unsigned ranks) {
    using namespace daflash_prefill_device;
    const unsigned row = blockIdx.y;
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= kWidth) return;
    const size_t first = static_cast<size_t>(row) * ranks;
    float sum = 0.0f;
    for (unsigned rank = 0; rank < ranks; ++rank) {
        const int ref = refs[first + rank];
        const float* src = ref >= 0 ? a : b;
        const unsigned index = ref >= 0 ? ref : ~ref;
        const float x = src[static_cast<size_t>(index) * kWidth + col];
        sum = __fadd_rn(sum, __fmul_rn(x, weights[first + rank]));
    }
    out[static_cast<size_t>(row) * kWidth + col] = sum;
}
