// M12 warp-per-row expert projections: the ordered per-row image plus eight
// warp-cooperative entries, one SM120 cubin.
//
// This file includes `expert_matvec.cu` unchanged, so the image it produces
// holds every entry the adapter already resolves -- the packed per-row
// projections, the unchanged Q5_0 SIMT entry of `q5_0_raw.cu`, and the
// binary32 shared-expert entries -- with the same code and the same ABI. It
// then adds one entry per packed projection that walks a single output row
// across a warp, because the per-row image submits only five blocks for the
// 640-row gate/up shape: 640 independent serial dot chains on five SMs. A warp
// per row spreads the same chains over 160 blocks, so the scheduler can overlap
// one row's serial chain with the decode of another.
//
// The ABI is the image's existing one, three device pointers, packed plane
// then f32 input then f32 output:
//
//   void daflash_<dtype>_expert_warp_v1(const unsigned char* plane,
//                                       const float* input, float* output);
//
// Geometry: 128 threads per block, four warps, one output row per warp, and
// one block per four rows, so the grid is the shape's row count over four:
//
//   entry                               dtype    values bytes width blocks stride rows grid
//   daflash_iq2_s_expert_warp_v1        IQ2_S       256     82  2560     10    820   640  160
//   daflash_iq3_xxs_expert_warp_v1      IQ3_XXS     256     98  2560     10    980   640  160
//   daflash_iq4_xs_expert_warp_v1       IQ4_XS      256    136  2560     10   1360   640  160
//   daflash_q2_0_expert_warp_v1         Q2_0         64     18   640     10    180  2560  640
//   daflash_iq4_nl_expert_warp_v1       IQ4_NL       32     18   640     20    360  2560  640
//   daflash_q6_k_expert_warp_v1         Q6_K        256    210  2560     10   2100   640  160
//   daflash_q8_0_expert_warp_v1         Q8_0         32     34   640     20    680  2560  640
//   daflash_q8_0_gate_up_expert_warp_v1 Q8_0         32     34  2560     80   2720   640  160
//
// Q5_0 has no warp entry here. Its down projection is already one warp per
// row (`daflash_q5_0_down_plane_v1` in `q5_0_raw.cu`, grid 640) and the packed
// Q5_0 gate/up planes this layer does not read have no entry in the image, so
// the included entry stays the only Q5_0 surface and remains unchanged.
//
// Numerics are designed to preserve the per-row entry's accumulation order,
// so the warp and per-row entries of one shape are built to produce the same
// sum and no tolerance enters the comparison. Device parity is unmeasured in
// this slice. A block is walked in ascending 32-value chunks; inside a chunk
// lane `l` decodes value `32 * chunk + l`, multiplies it by its activation
// with one round-to-nearest multiply, and every lane shuffles each term to
// lane 0, which adds the thirty-two terms in ascending lane order before it
// advances. Every lane runs every shuffle; only the add is conditional on the
// leader. The result is the block-then-value ascending chain from +0 that
// `row_dot_ordered` forms: one rounding per operation, no tree, no partial
// sum, no shared memory and no reduced precision.
//
// The decoders are the included file's frozen leaves, called with the same
// `(block, lane)` value index, so no codebook, scale or sign rule is restated
// here. Build offline, no device or Driver needed (a block comment keeps the
// shell continuations out of -Wcomment):
/*
  /usr/local/cuda/bin/nvcc --cubin --gpu-architecture=sm_120 \
    --fmad=false --ftz=false src/backends/cuda/expert_warp.cu \
    -o "$SCRATCH/expert_warp.cubin"
*/

#include "expert_matvec.cu"

namespace {

// Warp-per-row geometry. `q5_0_raw.cu`, included above, already names its own
// four-warp constants in this same anonymous namespace, so these carry the
// row-role suffix instead of repeating those names.
constexpr unsigned int kWarpLane = 32;
constexpr unsigned int kWarpRowsPerCta = 4;
constexpr unsigned int kWarpThreads = kWarpLane * kWarpRowsPerCta;  // 128
constexpr unsigned int kWarpMask = 0xffffffffu;

// One packed row against one activation span. `lane` is the calling thread's
// position in its warp; only lane 0 returns the row sum, and every lane runs
// every shuffle. The chain is ascending block, then ascending chunk, then
// ascending source lane, which is the ordered scalar chain over the row.
template <unsigned int kBlockValues, unsigned int kBlockBytes, unsigned int kBlocksPerRow,
          float (*Decode)(const unsigned char*, unsigned int)>
__device__ __forceinline__ float row_dot_warp_ordered(const unsigned char* packed,
                                                      const float* input, unsigned int lane) {
    constexpr unsigned int kChunksPerBlock = kBlockValues / kWarpLane;
    static_assert(kBlockValues % kWarpLane == 0,
                  "a stored block must tile whole warp chunks");
    float sum = 0.0f;
    for (unsigned int block = 0; block < kBlocksPerRow; ++block) {
        const unsigned char* const block_bytes = packed + block * kBlockBytes;
        const float* const block_input = input + block * kBlockValues;
        for (unsigned int chunk = 0; chunk < kChunksPerBlock; ++chunk) {
            const unsigned int value = chunk * kWarpLane + lane;
            const float weight = Decode(block_bytes, value);
            const float product = __fmul_rn(weight, block_input[value]);
            // All lanes perform each shuffle; the leader keeps the one running
            // sum of the row across the whole width.
#pragma unroll 1
            for (unsigned int source = 0; source < kWarpLane; ++source) {
                const float term = __shfl_sync(kWarpMask, product, source);
                if (lane == 0) {
                    sum = __fadd_rn(sum, term);
                }
            }
        }
    }
    return sum;
}

}  // namespace

// One entry per packed projection, the same guards and the same hand-derived
// strides as the per-row entries of the included image: a wrong shape cannot
// compile, and the launcher owns span validation. The launch guard is the
// included image's `fixed_launch`, so block and grid are held to the exact
// values this entry derives before any lane reads a plane.
#define DAFLASH_DEFINE_EXPERT_WARP(DType, BlockValues, BlockBytes, InputWidth, RowBytes, Rows) \
    extern "C" __global__ void daflash_##DType##_expert_warp_v1(                              \
        const unsigned char* plane, const float* input, float* output) {                     \
        constexpr unsigned int kBlockValues = BlockValues;                                   \
        constexpr unsigned int kBlockBytes = BlockBytes;                                     \
        constexpr unsigned int kBlocksPerRow = (InputWidth) / kBlockValues;                  \
        constexpr unsigned int kRows = Rows;                                                 \
        constexpr unsigned int kGrid = kRows / kWarpRowsPerCta;                              \
        static_assert((InputWidth) % kBlockValues == 0, "width must tile whole blocks");     \
        static_assert(kBlocksPerRow * kBlockBytes == (RowBytes), "stride must be exact");    \
        static_assert(kRows % kWarpRowsPerCta == 0, "rows must fill whole blocks");          \
        static_assert(kRows * (RowBytes) <= 0xFFFFFFFFu, "plane offsets must fit 32 bits");  \
        if (!fixed_launch(kGrid, kWarpThreads) || !plane || !input || !output) {             \
            return;                                                                          \
        }                                                                                    \
        const unsigned int row = blockIdx.x * kWarpRowsPerCta + threadIdx.x / kWarpLane;     \
        const unsigned int lane = threadIdx.x % kWarpLane;                                   \
        const float sum = row_dot_warp_ordered<kBlockValues, kBlockBytes, kBlocksPerRow,     \
                                              daflash_cuda_row::decode_##DType>(             \
            plane + row * (RowBytes), input, lane);                                          \
        if (lane == 0) {                                                                     \
            output[row] = sum;                                                               \
        }                                                                                    \
    }

DAFLASH_DEFINE_EXPERT_WARP(iq2_s, 256, 82, 2560, 820, 640)
DAFLASH_DEFINE_EXPERT_WARP(iq3_xxs, 256, 98, 2560, 980, 640)
DAFLASH_DEFINE_EXPERT_WARP(iq4_xs, 256, 136, 2560, 1360, 640)
DAFLASH_DEFINE_EXPERT_WARP(q2_0, 64, 18, 640, 180, 2560)
DAFLASH_DEFINE_EXPERT_WARP(iq4_nl, 32, 18, 640, 360, 2560)
DAFLASH_DEFINE_EXPERT_WARP(q6_k, 256, 210, 2560, 2100, 640)
DAFLASH_DEFINE_EXPERT_WARP(q8_0, 32, 34, 640, 680, 2560)
// The shared down direction again under the gate/up shape, exactly as the
// included image separates the two Q8_0 geometries by name.
DAFLASH_DEFINE_EXPERT_WARP(q8_0_gate_up, 32, 34, 2560, 2720, 640)
