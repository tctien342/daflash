// Version-two prepared batch geometry: sixteen rows per CTA. Legacy v1
// symbols and their old geometry remain in expert_prepared.cu.
#pragma once

namespace {
constexpr unsigned kSubwarp = 8;
constexpr unsigned kRowsPerSubwarpBlock = kWarpThreads / kSubwarp;

// The legacy Q5_0 leaf shuffles the block header across the whole warp.
// Subwarp rows need their own header and the actual value index (0..31).
__device__ __forceinline__ float q5_subwarp_value(const unsigned char* p, unsigned i) {
    const unsigned qh = daflash_row_tree::le32(p + 2);
    const unsigned nibble = (p[6 + (i & 15)] >> (4 * (i >> 4))) & 15;
    const int q = static_cast<int>(nibble | (((qh >> i) & 1u) << 4)) - 16;
    return __fmul_rn(daflash_row_tree::f16_to_f32(daflash_row_tree::le16(p)), static_cast<float>(q));
}

// Visit all packed products in the same ascending order as the v1 leaf.
// Grouping changes register issue order only; it does not form subtotals.
template <unsigned Values, unsigned Bytes, unsigned Width,
          float (*Weight)(const unsigned char*, unsigned), float (*Act)(const unsigned char*, unsigned)>
__device__ __forceinline__ float ordered_subwarp(const unsigned char* w, const unsigned char* a,
                                                unsigned lane) {
    static_assert(Width % Values == 0 && Values % kSubwarp == 0);
    float acc = 0.0f;
    for (unsigned b = 0; b < Width / Values; ++b) {
        for (unsigned i = 0; i < Values; i += kSubwarp) {
            const unsigned v = i + lane;
            const float product = __fmul_rn(Weight(w + b * Bytes, v), Act(a, b * Values + v));
            float term[kSubwarp];
#pragma unroll
            for (unsigned j = 0; j < kSubwarp; ++j) term[j] = __shfl_sync(kWarpMask, product, j, kSubwarp);
#pragma unroll
            for (unsigned j = 0; j < kSubwarp; ++j) acc = __fadd_rn(acc, term[j]);
        }
    }
    return acc;
}

template<unsigned Rows> __device__ __forceinline__ void subwarp_batch(const daflash_batch::Row* batch) {
    static_assert(Rows % kRowsPerSubwarpBlock == 0);
    if (!fixed_batch_launch(Rows / kRowsPerSubwarpBlock, kWarpThreads) || !batch) return;
    __shared__ daflash_batch::Row desc;
    if (threadIdx.x == 0) desc = batch[blockIdx.y];
    __syncthreads();
    if (!desc.plane || !desc.input || !desc.output) return;
    const auto* w = reinterpret_cast<const unsigned char*>(desc.plane);
    const auto* a = reinterpret_cast<const unsigned char*>(desc.input);
    auto* output = reinterpret_cast<float*>(desc.output);
    if (desc.kind == kQ6KGateUp || desc.kind == kQ8_0GateUp || desc.kind == kQ8_0Down) {
        // The CPU-exact tree still uses complete warps. Four rounds cover the
        // same 16 rows using the original per-row block and hsum leaves.
        const unsigned lane = threadIdx.x % kWarpLane;
        for (unsigned part = 0; part < kRowsPerSubwarpBlock; part += kWarpRowsPerCta) {
            const unsigned row = blockIdx.x*kRowsPerSubwarpBlock + part + threadIdx.x/kWarpLane;
            float sum = 0.0f;
            if (prepared_batch_row<Rows / kWarpRowsPerCta>(desc, row, lane, &sum) && lane == 0) output[row] = sum;
        }
        return;
    }
    const unsigned row = blockIdx.x*kRowsPerSubwarpBlock + threadIdx.x/kSubwarp;
    const unsigned lane = threadIdx.x % kSubwarp;
    float sum;
    if constexpr (Rows == kGateUpRows) {
        switch (desc.kind) {
        case kIq2SGateUp:
            sum = ordered_subwarp<256,82,2560,daflash_cuda_row::decode_iq2_s,prepared_q8k_value>(w+820*row,a,lane); break;
        case kIq3XxsGateUp:
            sum = ordered_subwarp<256,98,2560,daflash_cuda_row::decode_iq3_xxs,prepared_q8k_value>(w+980*row,a,lane); break;
        case kIq4XsGateUp:
            sum = ordered_subwarp<256,136,2560,daflash_cuda_row::decode_iq4_xs,prepared_q8k_value>(w+1360*row,a,lane); break;
        default: return;
        }
    } else {
        switch (desc.kind) {
        case kQ2_0Down:
            sum = ordered_subwarp<64,18,640,daflash_cuda_row::decode_q2_0,prepared_q8_value>(w+180*row,a,lane); break;
        case kIq4NlDown:
            sum = ordered_subwarp<32,18,640,daflash_cuda_row::decode_iq4_nl,prepared_q8_value>(w+360*row,a,lane); break;
        case kQ5_0Down:
            sum = ordered_subwarp<32,22,640,q5_subwarp_value,prepared_q8_value>(w+440*row,a,lane); break;
        default: return;
        }
    }
    if (lane == 0) output[row] = sum;
}
} // namespace

extern "C" __global__ void daflash_expert_prepared_gate_batch_v2(const daflash_batch::Row* batch) {
    subwarp_batch<kGateUpRows>(batch);
}
extern "C" __global__ void daflash_expert_prepared_down_batch_v2(const daflash_batch::Row* batch) {
    subwarp_batch<kDownRows>(batch);
}
