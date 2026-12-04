// M12b prepared-operand expert projections: nine packed entries that multiply
// the caller's prepared GGML activation blocks instead of f32 values, in the
// same SM120 cubin as the ordered, warp-per-row and shared-FFN entries.
//
// This file includes `expert_warp.cu` unchanged, so the image it produces holds
// every entry the adapter already resolves -- the packed per-row projections,
// the warp-cooperative entries, the Q5_0 down SIMT entry of `q5_0_raw.cu`, and
// the binary32 shared-expert entries -- with the same code and the same ABI. It
// then adds one prepared entry per row of `q5_plane::PROJECTIONS`, keyed by
// `(dtype, width, rows)`, because an ordered projection against a quantized
// activation is a different operand reader over the same packed plane.
//
// ABI, the image's existing three device pointers, packed plane then prepared
// activation bytes then f32 output:
//
//   void daflash_<dtype>_expert_q8k_v1(const unsigned char* plane,
//                                      const unsigned char* prepared,
//                                      float* output);
//   void daflash_<dtype>_expert_q8_v1(const unsigned char* plane,
//                                     const unsigned char* prepared,
//                                     float* output);
//
// The suffix names the activation encoding the caller must produce, because that
// is the span the launcher validates and the only thing that distinguishes the
// two prepared families. A new operand kind gets a new symbol, so a stale image
// under a prepared name is a load failure rather than a silent misread of f32
// bytes as quants. Geometry is compile-time as everywhere in this image; the
// launcher owns span validation and the lifetime of the prepared bytes.
//
//   entry                              dtype  values bytes width blocks stride prepared rows grid leaf
//   daflash_iq2_s_expert_q8k_v1        IQ2_S     256    82  2560     10    820     2920  640  160 ordered
//   daflash_iq3_xxs_expert_q8k_v1      IQ3_XXS   256    98  2560     10    980     2920  640  160 ordered
//   daflash_iq4_xs_expert_q8k_v1       IQ4_XS    256   136  2560     10   1360     2920  640  160 ordered
//   daflash_q6_k_expert_q8k_v1         Q6_K      256   210  2560     10   2100     2920  640  160 tree
//   daflash_q8_0_gate_up_expert_q8_v1  Q8_0       32    34  2560     80   2720     2720  640  160 tree
//   daflash_q2_0_expert_q8_v1          Q2_0       64    18   640     10    180      680 2560  640 ordered
//   daflash_iq4_nl_expert_q8_v1        IQ4_NL     32    18   640     20    360      680 2560  640 ordered
//   daflash_q5_0_expert_q8_v1          Q5_0       32    22   640     20    440      680 2560  640 ordered
//   daflash_q8_0_expert_q8_v1          Q8_0       32    34   640     20    680      680 2560  640 tree
//
// `prepared` is the activation extent for the whole row set: ten Q8_K blocks of
// 292 bytes (2,920) for the 2,560-value gate/up inputs, twenty Q8_0 blocks of 34
// (680) for the 640-value down inputs, or eighty Q8_0 blocks (2,720) for layer
// 2's Q8_0 gate/up. The readers are value-indexed (`i / 256`, `i / 32`), so one
// pair covers weight blocks of 32, 64 and 256 values: Q2_0's 64-value block
// spans two Q8_0 activation blocks, and only the value index knows that.
//
// Launch: 128 threads per block, four warps, one output row per warp and one
// block per four rows, so the grid is the row count over four (160 or 640). That
// is the geometry `q5_plane::binding` submits for a warp entry, and it applies to
// Q5_0 too, whose retained raw entry keeps its own grid-640 mapping untouched.
//
// Arithmetic, in two families:
//   * ordered -- IQ2_S, IQ3_XXS, IQ4_XS, Q2_0, IQ4_NL and Q5_0. Ascending stored
//     block, then ascending 32-value chunk, then ascending source lane into lane
//     0's single running sum: one `__fmul_rn` per product and one `__fadd_rn` per
//     partial, starting from +0. That is the same chain as the warp entry, and it
//     is the chain `prepare_projection_input(x).dot_row(row)` forms for these
//     dtypes: the pinned CPU leaves for them were measured bitwise equal to the
//     scalar prepared projection (`leaf_bits = 0`), so they need the reader swap
//     and no new reduction. Weight decoding is the included image's frozen leaf
//     for each dtype -- Q5_0 keeps `decode_weight` from `q5_0_raw.cu`, a full-warp
//     exchange of the block header, safe here because the loop bounds are
//     compile-time and every lane of a warp is in the same iteration.
//   * tree -- Q6_K and Q8_0, whose CPU leaves are the pinned Broadwell
//     `ggml_vec_dot_q6_K_q8_K` / `ggml_vec_dot_q8_0_q8_0` lane trees: eight i32
//     partials per block, one fused scale multiply-add per block, then
//     `hsum_float_8`. The ordered chain cannot reproduce them (measured 4e-7..1e-6
//     relative per row), so these entries call the shared leaves in
//     `row_tree.cuh`, which the GDN projections also fold. Device parity for
//     these three rows is a design argument, not a measurement: no device run
//     backs this slice.
//
// Two further entries take a descriptor array instead of one plane triple, so a
// caller holding N prepared projections submits one launch instead of N:
//
//   void daflash_expert_prepared_gate_batch_v1(const daflash_batch::Row* batch);
//   void daflash_expert_prepared_down_batch_v1(const daflash_batch::Row* batch);
//
// `batch[blockIdx.y]` names one projection and its three device spans, and
// `gridDim.y` is the descriptor count, at most 22. Gate/up is 160 blocks of four
// rows per descriptor, down 640, so a kind runs only under the entry whose grid
// owns its row count. Arithmetic is unchanged: both entries call the same
// prepared row chain, ordered or tree, that the single-projection entries do.
// No adjacency between a gate/up pair and its down row is assumed.
//
// Nothing here decodes, dequantizes, allocates or launches: the prepared bytes
// arrive from the host and the launcher retains every span until the stream
// completes. One further pair groups a whole activation chunk into one launch: a
// descriptor carries up to 32 contiguous prepared slots, so a prompt chunk of N
// rows is one launch per direction instead of N. That pair lives in
// `expert_prefill.cuh`, included at the end of this file, and it leaves every
// entry above -- symbols, geometry and arithmetic -- unchanged. Build offline, no device or Driver needed (a block comment keeps the
// shell continuations out of -Wcomment):
/*
  /usr/local/cuda/bin/nvcc --cubin --gpu-architecture=sm_120                                        \
    --fmad=false --ftz=false src/backends/cuda/expert_prepared.cu                                   \
    -o "$SCRATCH/expert_prepared.cubin"
*/

#include <stddef.h>

#include "expert_warp.cu"

#include "row_tree.cuh"

// One batch descriptor, as the launcher declares it: three device pointers, the
// projection `kind`, and four reserved bytes. The kind is the row index of
// `q5_plane::PROJECTIONS`, because that is the table both sides validate a
// projection against. The layout is a wire contract, so it is asserted here
// instead of being derived from the fields.
namespace daflash_batch {

static_assert(sizeof(void*) == 8, "a device pointer must be 64-bit");

struct Row {
    unsigned long long plane;
    unsigned long long input;
    unsigned long long output;
    unsigned int kind;
    unsigned int reserved;
};

static_assert(sizeof(Row) == 32, "a batch descriptor is 32 bytes");
static_assert(alignof(Row) == 8, "a batch descriptor is 8-byte aligned");
static_assert(offsetof(Row, input) == 8 && offsetof(Row, output) == 16 && offsetof(Row, kind) == 24
                  && offsetof(Row, reserved) == 28,
              "a batch descriptor keeps its field offsets");

}  // namespace daflash_batch

namespace {

// One prepared Q8_K value: an f32 block scale at bytes 0..3 and 256 signed
// quants from byte 4. `i` is the value's index in the whole projection input, so
// the block base follows the 292-byte stride and the quant its offset inside the
// block. The trailing group sums are unused by these leaves.
__device__ __forceinline__ float prepared_q8k_value(const unsigned char* prepared, unsigned int i) {
    constexpr unsigned int kLanes = daflash_row_tree::kQ8kLanes;
    const unsigned char* block = prepared + daflash_row_tree::kQ8kBytes * (i / kLanes);
    return __fmul_rn(__uint_as_float(daflash_row_tree::le32(block)),
                     static_cast<float>(
                         daflash_row_tree::signed_byte(block[daflash_row_tree::kQ8kQuants +
                                                              i % kLanes])));
}

// One prepared Q8_0 value: an fp16 scale and 32 signed quants in 34 bytes. The
// activation block has the same layout as a Q8_0 weight block, so the included
// image's frozen leaf decodes it instead of a second copy of the same rule.
__device__ __forceinline__ float prepared_q8_value(const unsigned char* prepared, unsigned int i) {
    constexpr unsigned int kLanes = daflash_row_tree::kQ8_0Lanes;
    return daflash_cuda_row::decode_q8_0(prepared + daflash_row_tree::kQ8_0Bytes * (i / kLanes),
                                         i % kLanes);
}

// One prepared weight block against one activation block, folded in ascending
// block order into lane 0's single running sum. `lane` is the calling thread's
// position in its warp; only lane 0 returns the row sum and every lane runs
// every shuffle. `Weight` decodes a value inside the stored weight block,
// `Activation` a value of the whole prepared input.
template <unsigned int kBlockValues, unsigned int kBlockBytes, unsigned int kBlocksPerRow,
          float (*Weight)(const unsigned char*, unsigned int),
          float (*Activation)(const unsigned char*, unsigned int)>
__device__ __forceinline__ float row_dot_prepared_ordered(const unsigned char* packed,
                                                          const unsigned char* prepared,
                                                          unsigned int lane) {
    constexpr unsigned int kChunksPerBlock = kBlockValues / kWarpLane;
    static_assert(kBlockValues % kWarpLane == 0,
                  "a stored block must tile whole warp chunks");
    float sum = 0.0f;
    for (unsigned int block = 0; block < kBlocksPerRow; ++block) {
        const unsigned char* const block_bytes = packed + block * kBlockBytes;
        const unsigned int base = block * kBlockValues;
        for (unsigned int chunk = 0; chunk < kChunksPerBlock; ++chunk) {
            const unsigned int value = chunk * kWarpLane + lane;
            const float weight = Weight(block_bytes, value);
            const float product = __fmul_rn(weight, Activation(prepared, base + value));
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

// The same row as `row_dot_prepared_ordered`, with its `kTermsPerBroadcast`
// products broadcast as one group before any of them is added. One term at a
// time, an in-order warp stalls on the shuffle latency before each leader add;
// a group lets its shuffles issue back to back, so the running sum's dependent
// adds -- the only inherently serial part of an ordered row -- set the pace.
//
// The additions are the frozen ones: one `__fadd_rn` per product, ascending
// source lane inside a chunk, one chain from +0. A broadcast value is identical
// in every lane, so every lane can carry that chain and the leader is only the
// lane whose value is published; the leader-add predicate and the select the
// compiler builds from it leave the dependency chain entirely.
template <unsigned int kBlockValues, unsigned int kBlockBytes, unsigned int kBlocksPerRow,
          float (*Weight)(const unsigned char*, unsigned int),
          float (*Activation)(const unsigned char*, unsigned int),
          unsigned int kTermsPerBroadcast>
__device__ __forceinline__ float row_dot_prepared_ordered_grouped(const unsigned char* packed,
                                                                  const unsigned char* prepared,
                                                                  unsigned int lane) {
    constexpr unsigned int kChunksPerBlock = kBlockValues / kWarpLane;
    static_assert(kBlockValues % kWarpLane == 0,
                  "a stored block must tile whole warp chunks");
    static_assert(kTermsPerBroadcast > 1u && kWarpLane % kTermsPerBroadcast == 0,
                  "a group is more than one term and tiles whole warp chunks");
    float sum = 0.0f;
    for (unsigned int block = 0; block < kBlocksPerRow; ++block) {
        const unsigned char* const block_bytes = packed + block * kBlockBytes;
        const unsigned int base = block * kBlockValues;
        for (unsigned int chunk = 0; chunk < kChunksPerBlock; ++chunk) {
            const unsigned int value = chunk * kWarpLane + lane;
            const float weight = Weight(block_bytes, value);
            const float product = __fmul_rn(weight, Activation(prepared, base + value));
#pragma unroll 1
            for (unsigned int first = 0; first < kWarpLane; first += kTermsPerBroadcast) {
                float term[kTermsPerBroadcast];
#pragma unroll
                for (unsigned int index = 0; index < kTermsPerBroadcast; ++index) {
                    term[index] = __shfl_sync(kWarpMask, product, first + index);
                }
#pragma unroll
                for (unsigned int index = 0; index < kTermsPerBroadcast; ++index) {
                    sum = __fadd_rn(sum, term[index]);
                }
            }
        }
    }
    return sum;
}

// One prepared weight row through the shared pinned tree: each stored block is
// folded by `Step` into this lane's partial, then the eight partials reduce in
// the reference order. Every lane returns the same total, as in the GDN entries.
template <unsigned int kBlockBytes, unsigned int kActivationBytes, unsigned int kBlocksPerRow,
          float (*Step)(const unsigned char*, const unsigned char*, unsigned int, float)>
__device__ __forceinline__ float row_dot_prepared_tree(const unsigned char* packed,
                                                       const unsigned char* prepared,
                                                       unsigned int lane) {
    float acc = 0.0f;
    for (unsigned int block = 0; block < kBlocksPerRow; ++block) {
        acc = Step(packed + block * kBlockBytes, prepared + block * kActivationBytes, lane, acc);
    }
    return daflash_row_tree::hsum_ordered(acc);
}

}  // namespace

// One prepared entry per ordered projection: the included image's row geometry,
// the same ascending chain, and the prepared reader as the only difference. The
// weight leaf is the included image's own decoder, so no codebook or scale rule
// is restated here. `PreparedValues` asserts that the prepared blocks tile the
// input width, so a reader and a width that cannot belong together fail to
// compile.
//
// Each invocation also leaves one device row function, one grouped row function
// and one row count behind, because the batch entry of the same direction serves
// every ordered projection through this same geometry. The single-projection
// entries keep the ungrouped row function, so they stay the reference the
// grouped batch row is measured against.
#define DAFLASH_DEFINE_EXPERT_PREPARED_ROW(Entry, BlockValues, BlockBytes, InputWidth,         \
                                           RowBytes, Rows, PreparedValues, Weight, Activation)      \
    namespace {                                                                                     \
    constexpr unsigned int prepared_rows_##Entry = Rows;                                            \
    __device__ __forceinline__ float prepared_row_##Entry(                                          \
        const unsigned char* plane, const unsigned char* prepared, unsigned int row,                 \
        unsigned int lane) {                                                                        \
        constexpr unsigned int kBlockValues = BlockValues;                                          \
        constexpr unsigned int kBlockBytes = BlockBytes;                                            \
        constexpr unsigned int kBlocksPerRow = (InputWidth) / kBlockValues;                         \
        static_assert((InputWidth) % kBlockValues == 0, "width must tile whole blocks");           \
        static_assert((InputWidth) % (PreparedValues) == 0,                                         \
                      "prepared blocks must tile the input width");                                 \
        static_assert(kBlocksPerRow * kBlockBytes == (RowBytes), "stride must be exact");           \
        return row_dot_prepared_ordered<kBlockValues, kBlockBytes, kBlocksPerRow, Weight,            \
                                        Activation>(plane + row * (RowBytes), prepared, lane);      \
    }                                                                                               \
    template <unsigned int kTermsPerBroadcast>                                                      \
    __device__ __forceinline__ float prepared_row_grouped_##Entry(                                  \
        const unsigned char* plane, const unsigned char* prepared, unsigned int row,                 \
        unsigned int lane) {                                                                        \
        constexpr unsigned int kBlockValues = BlockValues;                                          \
        constexpr unsigned int kBlockBytes = BlockBytes;                                            \
        constexpr unsigned int kBlocksPerRow = (InputWidth) / kBlockValues;                         \
        static_assert(kBlocksPerRow * kBlockBytes == (RowBytes), "stride must be exact");           \
        return row_dot_prepared_ordered_grouped<kBlockValues, kBlockBytes, kBlocksPerRow, Weight,    \
                                                Activation, kTermsPerBroadcast>(                    \
            plane + row * (RowBytes), prepared, lane);                                              \
    }                                                                                               \
    }                                                                                               \
    extern "C" __global__ void daflash_##Entry##_v1(const unsigned char* plane,                     \
                                                    const unsigned char* prepared,                  \
                                                    float* output) {                                \
        constexpr unsigned int kRows = Rows;                                                        \
        constexpr unsigned int kGrid = kRows / kWarpRowsPerCta;                                     \
        static_assert(kRows % kWarpRowsPerCta == 0, "rows must fill whole blocks");                 \
        static_assert(kRows * (RowBytes) <= 0xFFFFFFFFu, "plane offsets must fit 32 bits");        \
        if (!fixed_launch(kGrid, kWarpThreads) || !plane || !prepared || !output) {                 \
            return;                                                                                 \
        }                                                                                           \
        const unsigned int row = blockIdx.x * kWarpRowsPerCta + threadIdx.x / kWarpLane;            \
        const unsigned int lane = threadIdx.x % kWarpLane;                                          \
        const float sum = prepared_row_##Entry(plane, prepared, row, lane);                          \
        if (lane == 0) {                                                                            \
            output[row] = sum;                                                                      \
        }                                                                                           \
    }

DAFLASH_DEFINE_EXPERT_PREPARED_ROW(iq2_s_expert_q8k, 256, 82, 2560, 820, 640,
                                   daflash_row_tree::kQ8kLanes, daflash_cuda_row::decode_iq2_s,
                                   prepared_q8k_value)
DAFLASH_DEFINE_EXPERT_PREPARED_ROW(iq3_xxs_expert_q8k, 256, 98, 2560, 980, 640,
                                   daflash_row_tree::kQ8kLanes, daflash_cuda_row::decode_iq3_xxs,
                                   prepared_q8k_value)
DAFLASH_DEFINE_EXPERT_PREPARED_ROW(iq4_xs_expert_q8k, 256, 136, 2560, 1360, 640,
                                   daflash_row_tree::kQ8kLanes, daflash_cuda_row::decode_iq4_xs,
                                   prepared_q8k_value)
DAFLASH_DEFINE_EXPERT_PREPARED_ROW(q2_0_expert_q8, 64, 18, 640, 180, 2560,
                                   daflash_row_tree::kQ8_0Lanes, daflash_cuda_row::decode_q2_0,
                                   prepared_q8_value)
DAFLASH_DEFINE_EXPERT_PREPARED_ROW(iq4_nl_expert_q8, 32, 18, 640, 360, 2560,
                                   daflash_row_tree::kQ8_0Lanes, daflash_cuda_row::decode_iq4_nl,
                                   prepared_q8_value)
// Q5_0 down: the retained raw entry's own frozen weight decode, with the
// prepared reader in place of its f32 activation span. The grid is 640 either
// way, but one warp now owns one row instead of one channel.
DAFLASH_DEFINE_EXPERT_PREPARED_ROW(q5_0_expert_q8, 32, 22, 640, 440, 2560,
                                   daflash_row_tree::kQ8_0Lanes, decode_weight,
                                   prepared_q8_value)

// One prepared entry per tree projection: the shared block leaf plus the
// reference reduction, with compile-time geometry and no staged tile. Each
// invocation also leaves one device row function and one row count behind for
// the batch entry, as the ordered macro does.
#define DAFLASH_DEFINE_EXPERT_PREPARED_TREE(Entry, BlockValues, BlockBytes, InputWidth,         \
                                            RowBytes, Rows, ActivationBytes, Step)                  \
    namespace {                                                                                     \
    constexpr unsigned int prepared_rows_##Entry = Rows;                                            \
    __device__ __forceinline__ float prepared_row_##Entry(                                          \
        const unsigned char* plane, const unsigned char* prepared, unsigned int row,                 \
        unsigned int lane) {                                                                        \
        constexpr unsigned int kBlockValues = BlockValues;                                          \
        constexpr unsigned int kBlockBytes = BlockBytes;                                            \
        constexpr unsigned int kBlocksPerRow = (InputWidth) / kBlockValues;                         \
        static_assert((InputWidth) % kBlockValues == 0, "width must tile whole blocks");           \
        static_assert(kBlocksPerRow * kBlockBytes == (RowBytes), "stride must be exact");           \
        static_assert(kBlocksPerRow * (ActivationBytes) <= 0xFFFFFFFFu,                              \
                      "prepared offsets must fit 32 bits");                                         \
        return row_dot_prepared_tree<kBlockBytes, ActivationBytes, kBlocksPerRow, Step>(             \
            plane + row * (RowBytes), prepared, lane);                                              \
    }                                                                                               \
    }                                                                                               \
    extern "C" __global__ void daflash_##Entry##_v1(const unsigned char* plane,                     \
                                                    const unsigned char* prepared,                  \
                                                    float* output) {                                \
        constexpr unsigned int kRows = Rows;                                                        \
        constexpr unsigned int kGrid = kRows / kWarpRowsPerCta;                                     \
        static_assert(kRows % kWarpRowsPerCta == 0, "rows must fill whole blocks");                 \
        static_assert(kRows * (RowBytes) <= 0xFFFFFFFFu, "plane offsets must fit 32 bits");        \
        if (!fixed_launch(kGrid, kWarpThreads) || !plane || !prepared || !output) {                 \
            return;                                                                                 \
        }                                                                                           \
        const unsigned int row = blockIdx.x * kWarpRowsPerCta + threadIdx.x / kWarpLane;            \
        const unsigned int lane = threadIdx.x % kWarpLane;                                          \
        const float total = prepared_row_##Entry(plane, prepared, row, lane);                        \
        if (lane == 0) {                                                                            \
            output[row] = total;                                                                    \
        }                                                                                           \
    }

DAFLASH_DEFINE_EXPERT_PREPARED_TREE(q6_k_expert_q8k, 256, 210, 2560, 2100, 640,
                                    daflash_row_tree::kQ8kBytes, daflash_row_tree::q6k_step)
DAFLASH_DEFINE_EXPERT_PREPARED_TREE(q8_0_gate_up_expert_q8, 32, 34, 2560, 2720, 640,
                                    daflash_row_tree::kQ8_0Bytes, daflash_row_tree::q8_0_step)
DAFLASH_DEFINE_EXPERT_PREPARED_TREE(q8_0_expert_q8, 32, 34, 640, 680, 2560,
                                    daflash_row_tree::kQ8_0Bytes, daflash_row_tree::q8_0_step)

namespace {

// Both prepared directions, as the row counts the batch entries derive their
// grids from.
constexpr unsigned int kGateUpRows = 640;
constexpr unsigned int kDownRows = 2560;
/// The most descriptors one launch may carry.
constexpr unsigned int kBatchRows = 22;

// The `kind` values a descriptor may carry: the row index of each projection in
// `q5_plane::PROJECTIONS`. That table's order is this order, so a row that moves
// there moves here too, and an entry the table gains needs a case of its own.
constexpr unsigned int kIq2SGateUp = 0;
constexpr unsigned int kIq3XxsGateUp = 1;
constexpr unsigned int kIq4XsGateUp = 2;
constexpr unsigned int kQ6KGateUp = 3;
constexpr unsigned int kQ8_0GateUp = 4;
constexpr unsigned int kQ2_0Down = 5;
constexpr unsigned int kIq4NlDown = 6;
constexpr unsigned int kQ5_0Down = 7;
constexpr unsigned int kQ8_0Down = 8;

// The batch entries' own broadcast group for the ordered chain: 32 products, a
// whole chunk, gathered before lane 0 adds them, so every shuffle of a chunk
// issues ahead of the first of its 32 dependent adds. The single-projection
// entries keep the ungrouped one, so they stay the reference this is measured
// against.
constexpr unsigned int kBatchTermsPerBroadcast = 32;

// The batch launch guard: the row grid must be exact, and the second dimension
// carries the descriptor count, which `fixed_launch` pins to one.
__device__ __forceinline__ bool fixed_batch_launch(unsigned int grid, unsigned int threads) {
    return gridDim.x == grid && gridDim.y >= 1 && gridDim.y <= kBatchRows && gridDim.z == 1
        && blockDim.x == threads && blockDim.y == 1 && blockDim.z == 1;
}

// One descriptor's row through the prepared chain its kind names. `kEntryGrid`
// is the entry's own block count, so a kind that writes a different row count is
// refused rather than launched under a plane it would walk past. Returns whether
// the row was computed; every lane of the warp agrees, as the leaves require.
template <unsigned int kEntryGrid>
__device__ __forceinline__ bool prepared_batch_row(const daflash_batch::Row& descriptor,
                                                   unsigned int row, unsigned int lane,
                                                   float* sum) {
    constexpr unsigned int kRows = kEntryGrid * kWarpRowsPerCta;
    const auto* plane = reinterpret_cast<const unsigned char*>(descriptor.plane);
    const auto* prepared = reinterpret_cast<const unsigned char*>(descriptor.input);
    // One case per ordered projection, then one per tree projection. Ordered
    // kinds take the batch's broadcast group; tree kinds call their pinned block
    // leaf unchanged, because their reduction order is already the reference
    // tree and there is no per-term broadcast to group.
#define DAFLASH_PREPARED_BATCH_ORDERED_CASE(Kind, Entry)                    \
    case Kind:                                                              \
        if (kRows != prepared_rows_##Entry) {                               \
            return false;                                                   \
        }                                                                   \
        *sum = prepared_row_grouped_##Entry<kBatchTermsPerBroadcast>(plane, prepared, row, lane); \
        return true;
#define DAFLASH_PREPARED_BATCH_TREE_CASE(Kind, Entry)                       \
    case Kind:                                                              \
        if (kRows != prepared_rows_##Entry) {                               \
            return false;                                                   \
        }                                                                   \
        *sum = prepared_row_##Entry(plane, prepared, row, lane);             \
        return true;
    switch (descriptor.kind) {
        DAFLASH_PREPARED_BATCH_ORDERED_CASE(kIq2SGateUp, iq2_s_expert_q8k)
        DAFLASH_PREPARED_BATCH_ORDERED_CASE(kIq3XxsGateUp, iq3_xxs_expert_q8k)
        DAFLASH_PREPARED_BATCH_ORDERED_CASE(kIq4XsGateUp, iq4_xs_expert_q8k)
        DAFLASH_PREPARED_BATCH_TREE_CASE(kQ6KGateUp, q6_k_expert_q8k)
        DAFLASH_PREPARED_BATCH_TREE_CASE(kQ8_0GateUp, q8_0_gate_up_expert_q8)
        DAFLASH_PREPARED_BATCH_ORDERED_CASE(kQ2_0Down, q2_0_expert_q8)
        DAFLASH_PREPARED_BATCH_ORDERED_CASE(kIq4NlDown, iq4_nl_expert_q8)
        DAFLASH_PREPARED_BATCH_ORDERED_CASE(kQ5_0Down, q5_0_expert_q8)
        DAFLASH_PREPARED_BATCH_TREE_CASE(kQ8_0Down, q8_0_expert_q8)
        default:
            return false;
    }
#undef DAFLASH_PREPARED_BATCH_TREE_CASE
#undef DAFLASH_PREPARED_BATCH_ORDERED_CASE
}

// The shared body of the two batch entries: blockIdx.y selects the descriptor
// and blockIdx.x the four rows this block's warps own. The descriptor index is
// uniform across the block, so one thread stages it and every warp reads the one
// shared copy; the leaves below keep no shared memory of their own.
template <unsigned int kEntryGrid>
__device__ __forceinline__ void prepared_batch_launch(const daflash_batch::Row* batch) {
    if (!fixed_batch_launch(kEntryGrid, kWarpThreads) || !batch) {
        return;
    }
    __shared__ daflash_batch::Row descriptor;
    if (threadIdx.x == 0) {
        descriptor = batch[blockIdx.y];
    }
    __syncthreads();
    if (!descriptor.plane || !descriptor.input || !descriptor.output) {
        return;
    }
    const unsigned int row = blockIdx.x * kWarpRowsPerCta + threadIdx.x / kWarpLane;
    const unsigned int lane = threadIdx.x % kWarpLane;
    float sum = 0.0f;
    if (!prepared_batch_row<kEntryGrid>(descriptor, row, lane, &sum)) {
        return;
    }
    if (lane == 0) {
        reinterpret_cast<float*>(descriptor.output)[row] = sum;
    }
}

}  // namespace

// Gate/up descriptors: 160 blocks of four rows each, one warp per row. A down
// kind in this array is skipped without writing.
extern "C" __global__ void daflash_expert_prepared_gate_batch_v1(
    const daflash_batch::Row* batch) {
    prepared_batch_launch<kGateUpRows / kWarpRowsPerCta>(batch);
}

// Down descriptors: 640 blocks of four rows each, one warp per row. A gate/up
// kind in this array is skipped without writing.
extern "C" __global__ void daflash_expert_prepared_down_batch_v1(
    const daflash_batch::Row* batch) {
    prepared_batch_launch<kDownRows / kWarpRowsPerCta>(batch);
}

#include "expert_subwarp.cuh"

#include "expert_prefill.cuh"
#include "expert_prefill_device.cuh"

#undef DAFLASH_DEFINE_EXPERT_PREPARED_ROW
#undef DAFLASH_DEFINE_EXPERT_PREPARED_TREE
