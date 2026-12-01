// M3 routed-expert packed matvec: five expert projections in one SM120 cubin.
//
// This is the device half of the routed and shared MoE matvec. It defines one
// entry per packed expert dtype of the pinned QFN pack, includes the unchanged
// Q5_0 SIMT entry (`q5_0_raw.cu`) so one `--cubin` image serves every packed
// projection the adapter can match, and adds the binary32 shared-expert router,
// sigmoid, SiLU·mul and weighted-sum entries of the layer-0 FFN replay.
// Nothing here is linked into the CPU library: ordinary CPU execution still
// uses `kernels::dot_row` and needs no Driver or cubin.
//
// Fixed ABI, three device pointers, packed plane then f32 input then f32
// output:
//
//   void daflash_<dtype>_expert_v1(const unsigned char* plane,
//                                  const float* input, float* output);
//
// The geometry is compile-time because the ABI carries no width. A caller
// matches dtype and shape before it loads an entry, and a wrong image under a
// name reads a different shape, so a mismatch is an explicit selection failure
// rather than a silent misread.
//
// Shapes are the pack's own (src/model/tensors.rs): routed gate/up is
// 2,560 inputs -> 640 outputs, routed down is 640 inputs -> 2,560 outputs.
// Row stride is derived exactly as (input width / values per block) * bytes
// per block, with no padding between rows or experts:
//
//   entry                        dtype     values  bytes  width  blocks  stride  rows  grid
//   daflash_iq2_s_expert_v1      IQ2_S        256     82   2560      10     820   640     5
//   daflash_iq3_xxs_expert_v1    IQ3_XXS      256     98   2560      10     980   640     5
//   daflash_iq4_xs_expert_v1     IQ4_XS       256    136   2560      10    1360   640     5
//   daflash_q2_0_expert_v1       Q2_0          64     18    640      10     180  2560    20
//   daflash_iq4_nl_expert_v1     IQ4_NL        32     18    640      20     360  2560    20
//   daflash_q6_k_expert_v1       Q6_K         256    210   2560      10    2100   640     5
//   daflash_q8_0_gate_up_expert_v1 Q8_0        32     34   2560      80    2720   640     5
//   daflash_q8_0_expert_v1       Q8_0          32     34    640      20     680  2560    20
//
// The shared expert of the same layer is F32: a 2,560-input router row, its
// 2,560-wide sigmoid gate, SiLU·mul over 640 channels and the ordered weighted
// sum over the 2,560-wide down output. Those carry no packed plane and are the
// fixed-shape binary32 entries at the end of this file.
//
// The 640-input direction cannot tile a 256-value block (640 / 256 = 2.5), so
// IQ2_S, IQ3_XXS and IQ4_XS have no down entry; the pack stores IQ4_NL or Q2_0
// there, and Q5_0 in the other layers. Q2_0 at 2,560 inputs (40 blocks, 720
// bytes) and IQ4_NL at 2,560 (80 blocks, 1,440 bytes) would tile exactly, but
// no tensor in the pinned pack uses those shapes, so they have no entry. Each
// invocation asserts the derived stride against the literal from this table,
// so the compile fails if the two ever disagree.
//
// Q8_0 is the one dtype the pack stores in both directions: the shared down
// projection (640 inputs, 2,560 rows, `daflash_q8_0_expert_v1`) and layer 2's
// shared gate and up (2,560 inputs, 640 rows). A shape is not part of a symbol
// name, so the second shape carries its own name rather than reinterpreting
// the first one's geometry: `daflash_q8_0_gate_up_expert_v1`.
//
// Launch: 128 threads per block, one thread per output row, one block per 128
// rows (5 blocks for the 640-row gate/up shape, 20 for the 2,560-row down
// shape). Every thread walks its whole packed row in block then lane order and
// writes exactly one output, so the plane needs no transpose, no scratch and
// no per-row cooperation.
//
// Numerics: binary32 multiply then binary32 add, starting at +0, ascending
// block then lane, one rounding per operation, exactly as `kernels::dot_row`
// accumulates. The multiplies and adds are explicit `__fmul_rn`/`__fadd_rn`,
// so no contraction is possible even in a build that omits `--fmad=false`, and
// the image is built with `--ftz=false` so binary32 denormals survive. There is
// no shared-memory tree, no partial sum and no reduced precision. The decoder
// leaves are the validated scalar leaves of the #124 aggregate, copied
// byte-exact, so their codebook and scale rules are unchanged; the IQ
// codebooks carry the GGML MIT notice retained as `src/kernels/GGML-LICENSE`.
//
// Build offline, no device or Driver needed (a block comment keeps the shell
// continuations out of -Wcomment):
/*
  /usr/local/cuda/bin/nvcc --cubin --gpu-architecture=sm_120 \
    --fmad=false --ftz=false src/backends/cuda/expert_matvec.cu \
    -o "$SCRATCH/expert_matvec.cubin"
*/

#include <cuda_fp16.h>

#include "q5_0_raw.cu"

#include "row_common.cuh"
#include "q2_q6.cuh"
#include "iq2_iq3.cuh"
#include "iq4.cuh"

namespace {

// One thread per output row; `q5_0_raw.cu` keeps its own 128-thread SIMT
// constant in this same anonymous namespace, so this one is named for its role.
constexpr unsigned int kRowsPerBlock = 128;

// One packed row against one activation span: binary32 multiply, binary32 add,
// both round-to-nearest, in ascending block then lane order from +0. Decode is
// a compile-time leaf, never a runtime function object, and each entry asserts
// its plane fits 32-bit offsets, so the row walk needs no wide arithmetic.
template <unsigned int kBlockValues, unsigned int kBlockBytes, unsigned int kBlocksPerRow,
          float (*Decode)(const unsigned char*, unsigned int)>
__device__ __forceinline__ float row_dot_ordered(const unsigned char* packed, const float* input) {
    float sum = 0.0f;
    for (unsigned int block = 0; block < kBlocksPerRow; ++block) {
        const unsigned char* const block_bytes = packed + block * kBlockBytes;
        const float* const block_input = input + block * kBlockValues;
        for (unsigned int lane = 0; lane < kBlockValues; ++lane) {
            const float weight = Decode(block_bytes, lane);
            sum = __fadd_rn(sum, __fmul_rn(weight, block_input[lane]));
        }
    }
    return sum;
}

}  // namespace

// One entry per packed projection. BlockValues/BlockBytes are the stored GGML
// block, InputWidth and Rows are the projection's shape and RowBytes is the
// hand-derived stride from the table above, asserted against the derivation so
// a wrong shape cannot compile. These guards are defensive only: the launcher
// owns span validation and submits the 128-thread geometry.
#define DAFLASH_DEFINE_EXPERT_ROW(DType, BlockValues, BlockBytes, InputWidth, RowBytes, Rows)  \
    extern "C" __global__ void daflash_##DType##_expert_v1(                                    \
        const unsigned char* plane, const float* input, float* output) {                       \
        constexpr unsigned int kBlockValues = BlockValues;                                     \
        constexpr unsigned int kBlockBytes = BlockBytes;                                       \
        constexpr unsigned int kBlocksPerRow = (InputWidth) / kBlockValues;                    \
        constexpr unsigned int kRows = Rows;                                                   \
        constexpr unsigned int kGrid = kRows / kRowsPerBlock;                                  \
        static_assert((InputWidth) % kBlockValues == 0, "width must tile whole blocks");       \
        static_assert(kBlocksPerRow * kBlockBytes == (RowBytes), "stride must be exact");      \
        static_assert(kRows % kRowsPerBlock == 0, "rows must fill whole blocks");              \
        static_assert(kRows * (RowBytes) <= 0xFFFFFFFFu, "plane offsets must fit 32 bits");   \
        if (gridDim.x != kGrid || gridDim.y != 1 || gridDim.z != 1                             \
            || blockDim.x != kRowsPerBlock || blockDim.y != 1 || blockDim.z != 1               \
            || !plane || !input || !output) {                                                  \
            return;                                                                            \
        }                                                                                      \
        const unsigned int row = blockIdx.x * kRowsPerBlock + threadIdx.x;                     \
        output[row] = row_dot_ordered<kBlockValues, kBlockBytes, kBlocksPerRow,                \
                                      daflash_cuda_row::decode_##DType>(                       \
            plane + row * (RowBytes), input);                                                  \
    }

DAFLASH_DEFINE_EXPERT_ROW(iq2_s, 256, 82, 2560, 820, 640)
DAFLASH_DEFINE_EXPERT_ROW(iq3_xxs, 256, 98, 2560, 980, 640)
DAFLASH_DEFINE_EXPERT_ROW(iq4_xs, 256, 136, 2560, 1360, 640)
DAFLASH_DEFINE_EXPERT_ROW(q2_0, 64, 18, 640, 180, 2560)
DAFLASH_DEFINE_EXPERT_ROW(iq4_nl, 32, 18, 640, 360, 2560)

// Q8_0 (type 8): a little-endian half scale and 32 signed quants per 34-byte
// block. It lives here rather than beside the other scalar leaves only because
// this image is the only consumer so far; it follows their decode rule exactly.
namespace daflash_cuda_row {

DAFLASH_ROW_HD float decode_q8_0(const unsigned char* block, unsigned int lane) {
    const int quant_byte = block[2u + lane];
    const int quant = quant_byte - (quant_byte >= 128 ? 256 : 0);
    return f16_to_f32(load_le16(block)) * static_cast<float>(quant);
}

// Q8_0 decodes identically in both directions; only the shape and the grid
// differ, so the gate/up entry reuses this leaf under its own name.
DAFLASH_ROW_HD float decode_q8_0_gate_up(const unsigned char* block, unsigned int lane) {
    return decode_q8_0(block, lane);
}

}  // namespace daflash_cuda_row

DAFLASH_DEFINE_EXPERT_ROW(q6_k, 256, 210, 2560, 2100, 640)
DAFLASH_DEFINE_EXPERT_ROW(q8_0, 32, 34, 640, 680, 2560)
// The same Q8_0 decode over the gate/up direction: 2,560 inputs tile eighty
// 32-value blocks, and the 640 rows fill five blocks of 128 rows.
DAFLASH_DEFINE_EXPERT_ROW(q8_0_gate_up, 32, 34, 2560, 2720, 640)

#undef DAFLASH_DEFINE_EXPERT_ROW

namespace {

// Fixed-geometry guard for the binary32 entries below: the exact block and
// thread count the launcher submits, no partial block and no extra dimension.
__device__ __forceinline__ bool fixed_launch(unsigned int grid, unsigned int threads) {
    return gridDim.x == grid && gridDim.y == 1 && gridDim.z == 1 && blockDim.x == threads
        && blockDim.y == 1 && blockDim.z == 1;
}

// 1 / (1 + exp(-x)) with the exponential evaluated in double and rounded once
// to binary32, then a separate round-to-nearest add and divide, so no fused
// multiply-add and no flush-to-zero can enter the scalar result.
__device__ __forceinline__ float sigmoid_f32(float x) {
    const float exponential = static_cast<float>(exp(-static_cast<double>(x)));
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, exponential));
}

}  // namespace

// Shared router: one row of 2,560 binary32 weights against one activation
// span, accumulated ascending exactly as `row_dot_ordered` accumulates.
// Launch 1x1: one block, one thread, so the row order is the program order.
extern "C" __global__ void daflash_f32_shared_router_v1(
    const float* plane, const float* input, float* logit) {
    constexpr unsigned int kWidth = 2560;
    if (!fixed_launch(1, 1) || !plane || !input || !logit) return;
    float sum = 0.0f;
    for (unsigned int i = 0; i < kWidth; ++i) {
        sum = __fadd_rn(sum, __fmul_rn(plane[i], input[i]));
    }
    logit[0] = sum;
}

// Router gate of one token: the sigmoid of a single logit. Launch 1x1.
extern "C" __global__ void daflash_sigmoid_1_v1(const float* logit, float* scale) {
    if (!fixed_launch(1, 1) || !logit || !scale) return;
    scale[0] = sigmoid_f32(logit[0]);
}

// SiLU(gate) * up over the 640 gate/up channels. Launch 5x128, one element per
// thread, so each element is three round-to-nearest multiplies with no fusion.
extern "C" __global__ void daflash_swiglu_640_v1(
    const float* gate, const float* up, float* output) {
    constexpr unsigned int kWidth = 640;
    constexpr unsigned int kGrid = kWidth / kRowsPerBlock;  // 5
    static_assert(kWidth % kRowsPerBlock == 0, "width must fill whole blocks");
    if (!fixed_launch(kGrid, kRowsPerBlock) || !gate || !up || !output) return;
    const unsigned int element = blockIdx.x * kRowsPerBlock + threadIdx.x;
    output[element] = __fmul_rn(__fmul_rn(gate[element], sigmoid_f32(gate[element])), up[element]);
}

// One expert's weighted contribution into the running 2,560-wide sum, in
// submission order: one multiply then one add per element, both explicit.
// Launch 20x128. `scale` is the device scalar `daflash_sigmoid_1_v1` writes.
extern "C" __global__ void daflash_weighted_add_2560_v1(
    const float* down, const float* scale, float* accum) {
    constexpr unsigned int kWidth = 2560;
    constexpr unsigned int kGrid = kWidth / kRowsPerBlock;  // 20
    static_assert(kWidth % kRowsPerBlock == 0, "width must fill whole blocks");
    if (!fixed_launch(kGrid, kRowsPerBlock) || !down || !scale || !accum) return;
    const unsigned int element = blockIdx.x * kRowsPerBlock + threadIdx.x;
    accum[element] = __fadd_rn(accum[element], __fmul_rn(down[element], scale[0]));
}
