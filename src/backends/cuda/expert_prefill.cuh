// M17n grouped prepared experts: one descriptor carries a whole activation
// group, up to thirty-two prepared slots, so a prompt chunk costs one launch
// per projection direction instead of one per token.
//
// The prepared batch entries (`daflash_expert_prepared_gate_batch_v1/v2` and
// their down twins) take one prepared activation slot per descriptor and reach
// at most 22 of them. A prompt chunk has one prepared slot per prompt row, so a
// chunk of N rows submits N launches per direction under that ABI. These two
// entries keep the same 32-byte descriptor -- three device pointers, the
// projection `kind`, and the last four bytes now carrying the group width
// instead of being reserved -- and walk `count` contiguous slots per row:
//
//   void daflash_expert_prepared_gate_prefill_v1(const daflash_batch::Row* batch);
//   void daflash_expert_prepared_down_prefill_v1(const daflash_batch::Row* batch);
//
// ABI, `batch[blockIdx.y]`:
//
//   plane   packed weight plane, the same bytes and the same row order the
//           single-projection and batch entries read
//   input   slot 0 of this descriptor's prepared activation span; slot `s` starts
//           at `input + s * 3072` (the launcher's staging stride, which pads the
//           largest approved gate input of 2,920 bytes)
//   output  slot 0 of this descriptor's output rows; the descriptor writes only
//           its own rows inside a slot, so a gate and its up descriptor share a
//           slot (gate at +0, up at +2,560) and the next slot starts one gate/up
//           pair later
//   kind    the row index of `q5_plane::PROJECTIONS`, as for the batch entries
//   count   activation slots, 1..32; the batch entries leave it zero
//
// Per-application strides: `3072` prepared bytes per slot in both directions,
// `5120` output bytes per slot for gate/up -- one f32 gate row and one f32 up row
// of 640 values -- and `10240` for down -- one f32 row of 2,560 values. No
// adjacency between descriptors, kinds or activation slots is assumed beyond
// those strides.
//
// Geometry: 128 threads per block, sixteen rows per block, one block per sixteen
// output rows of the direction, and one launch dimension entry per descriptor:
// grid `(40, N, 1)` for the 640-row gate/up shape, `(160, N, 1)` for the 2,560-row
// down shape, with `N` the descriptor count, 1..704 (the batch image's 22
// descriptors at the largest group). Eight lanes carry one row -- the same
// subwarp partition the version-two batch entries use -- so one block holds
// sixteen rows of one descriptor.
//
// Arithmetic is unchanged from the single-slot prepared entries, slot by slot:
//
//   * ordered -- IQ2_S, IQ3_XXS, IQ4_XS, Q2_0, IQ4_NL and Q5_0. Ascending stored
//     block, then ascending value, then ascending source lane into a running sum
//     per slot: one `__fmul_rn` per product and one `__fadd_rn` per partial from
//     +0, which is the frozen ordered chain these dtypes hold bitwise equal to
//     the pinned CPU leaves. For a singleton, eight lanes decode and broadcast
//     their products in ascending lane order. For a group, each tile carries
//     up to eight slots, one per lane. The lanes broadcast decoded weights in
//     ascending order, and each live lane multiplies and accumulates only its
//     own slot. Wide groups reread the packed row once per tile so they need
//     not keep all thirty-two slots' sums in registers.
//   * tree -- Q6_K and Q8_0. Their CPU leaves are the pinned Broadwell lane trees
//     and cannot be reached with the ordered chain, so these kinds keep the full
//     warp per row and fold one slot's blocks in ascending order through the
//     shared leaf in `row_tree.cuh`, then reduce the eight partials once per
//     slot with `hsum_ordered`. Four rounds of one warp per row cover sixteen
//     rows; at most eight slots are live in registers per row.
//
// Q5_0 keeps the subwarp decode of `expert_subwarp.cuh`: the retained raw entry's
// `decode_weight` exchanges the block header across the whole warp, which is the
// wrong scope for eight-lane rows, and a row here must not read another row's
// header.
//
// The host prepares activation bytes and retains all input and output spans
// until the stream completes. Build offline without a device or Driver: this
// header is included
// at the end of `expert_prepared.cu`, so the entries land in that image with the
// geometry and leaves already in it.
#ifndef DAFLASH_CUDA_EXPERT_PREFILL_CUH
#define DAFLASH_CUDA_EXPERT_PREFILL_CUH

#if defined(DAFLASH_PREFILL_IMMA_WITNESS)
#include <new>
#include "expert_prefill_imma.cuh"
#endif

namespace {

// Activation slots one descriptor may carry, and the descriptor count one launch
// may carry: 22 descriptors -- the batch image's most -- at the largest group.
constexpr unsigned int kPrefillSlots = 32;
constexpr unsigned int kPrefillDescriptors = 22 * kPrefillSlots;

// The launcher's prepared staging stride per slot, and the output stride of one
// activation's own rows in each direction: a gate/up slot holds one gate row and
// its up row, a down slot holds one down row.
constexpr unsigned int kPrefillInputStride = 3072;
constexpr unsigned int kPrefillGateUpOutput = 2 * kGateUpRows * sizeof(float);
constexpr unsigned int kPrefillDownOutput = kDownRows * sizeof(float);

// The launch guard: the row grid must be exact and the second dimension carries
// the descriptor count. `fixed_launch` pins `gridDim.y` to one and `fixed_batch_launch`
// to the 22 descriptors of a one-slot batch, so this family keeps its own.
__device__ __forceinline__ bool fixed_prefill_launch(unsigned int grid, unsigned int threads) {
    return gridDim.x == grid && gridDim.y >= 1 && gridDim.y <= kPrefillDescriptors
        && gridDim.z == 1 && blockDim.x == threads && blockDim.y == 1 && blockDim.z == 1;
}

// The standalone leaf carries one slot; tile shapes carry up to eight.
// Ordered tiles assign one slot per lane. Tree tiles assign a warp to a row.
enum class PrefillGroup { kSingle, kPerLane, kTreeTile };

__host__ __device__ constexpr unsigned int prefill_group_slots(PrefillGroup group) {
    return group == PrefillGroup::kSingle ? 1u : kSubwarp;
}

// The standalone ordered leaf replicates its running sum across the lanes.
// Products advance in the ordered leaf's sequence -- ascending
// stored block, ascending value, ascending source lane inside a group of eight --
// so slot `s` accumulates exactly the products, in exactly the order, the
// single-slot row leaf accumulates them. Every lane runs every shuffle and holds
// an identical copy of every sum; only lane 0 of a row stores. `count` is uniform
// across the block, so every lane agrees on which slots exist.
template <unsigned int kSlotsUsed, unsigned int kValues, unsigned int kBytes, unsigned int kWidth,
          float (*Weight)(const unsigned char*, unsigned int),
          float (*Activation)(const unsigned char*, unsigned int)>
__device__ __forceinline__ void prefill_ordered_row(const unsigned char* packed,
                                                    const unsigned char* prepared,
                                                    unsigned int lane, unsigned int count,
                                                    float (&sum)[kPrefillSlots]) {
    static_assert(kSlotsUsed >= 1u && kSlotsUsed <= kPrefillSlots,
                  "a group carries one to thirty-two slots");
    static_assert(kWidth % kValues == 0 && kValues % kSubwarp == 0,
                  "a stored block must tile whole subwarp chunks");
#pragma unroll
    for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
        sum[slot] = 0.0f;
    }
    for (unsigned int block = 0; block < kWidth / kValues; ++block) {
        const unsigned char* const block_bytes = packed + block * kBytes;
        const unsigned int base = block * kValues;
        for (unsigned int group = 0; group < kValues; group += kSubwarp) {
            // One weight value, decoded once for every slot of the group.
            const float weight = Weight(block_bytes, group + lane);
            const unsigned int value = base + group + lane;
            float product[kSlotsUsed];
#pragma unroll
            for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
                product[slot] = __fmul_rn(
                    weight, Activation(prepared + slot * kPrefillInputStride, value));
            }
            // Ascending source lane, one rounded add per product: the ordered
            // chain, with the group's shuffles free to issue ahead of the adds.
#pragma unroll
            for (unsigned int source = 0; source < kSubwarp; ++source) {
#pragma unroll
                for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
                    if (slot < count) {
                        sum[slot] = __fadd_rn(
                            sum[slot], __shfl_sync(kWarpMask, product[slot], source, kSubwarp));
                    }
                }
            }
        }
    }
}

// One packed row against a group no wider than a row, one slot per lane: lane `l`
// owns slot `l` of the group for the whole row and holds its one running sum, so
// nothing is reduced across lanes at the end. The eight lanes still decode the
// group's eight weights cooperatively -- one value per lane, as the walk above
// does -- and the group is then folded once in ascending value order, broadcasting
// that lane's weight to the others for every slot the row owns at once: one
// shuffle per value instead of one per product. The lane that owns a slot loads,
// multiplies and adds in the sequence the standalone leaf forms, so that slot's
// sum is bitwise the standalone leaf's. The masked exchange needs every lane of the
// row, so all eight run the shuffles whichever slots exist; `count` is uniform
// across the block, so every row lane agrees on which slots are live.
template <unsigned int kValues, unsigned int kBytes, unsigned int kWidth,
          float (*Weight)(const unsigned char*, unsigned int),
          float (*Activation)(const unsigned char*, unsigned int)>
__device__ __forceinline__ float prefill_lane_row(const unsigned char* packed,
                                                  const unsigned char* prepared, unsigned int lane,
                                                  unsigned int count) {
    static_assert(kWidth % kValues == 0 && kValues % kSubwarp == 0,
                  "a stored block must tile whole subwarp chunks");
    const bool live = lane < count;
    const unsigned char* const slot = prepared + lane * kPrefillInputStride;
    float sum = 0.0f;
    for (unsigned int block = 0; block < kWidth / kValues; ++block) {
        const unsigned char* const block_bytes = packed + block * kBytes;
        const unsigned int base = block * kValues;
        for (unsigned int group = 0; group < kValues; group += kSubwarp) {
            const float weight = Weight(block_bytes, group + lane);
            // The group's eight weights are exchanged before any slot work starts,
            // in the standalone leaf's shape: every lane runs all eight, so no
            // lane's weight depends on which slots this row has. A lane without a
            // slot then contributes a zero product, which keeps the lanes on one
            // path and leaves that lane's activation load off.
            float broadcast[kSubwarp];
#pragma unroll
            for (unsigned int source = 0; source < kSubwarp; ++source) {
                broadcast[source] = __shfl_sync(kWarpMask, weight, source, kSubwarp);
            }
#pragma unroll
            for (unsigned int source = 0; source < kSubwarp; ++source) {
                const float activation =
                    live ? Activation(slot, base + group + source) : 0.0f;
                sum = __fadd_rn(sum, __fmul_rn(broadcast[source], activation));
            }
        }
    }
    return sum;
}

// The same row through the pinned tree leaves: one slot's blocks fold in ascending
// order, and the eight partials reduce once per slot after the last block. The
// warp takes all thirty-two lanes here, because `Step` exchanges four-lane groups
// across the warp and `hsum_ordered` gathers lane 4 * m.
template <unsigned int kSlotsUsed, unsigned int kValues, unsigned int kBytes, unsigned int kWidth,
          unsigned int kActivationBytes,
          float (*Step)(const unsigned char*, const unsigned char*, unsigned int, float)>
__device__ __forceinline__ void prefill_tree_row(const unsigned char* packed,
                                                 const unsigned char* prepared, unsigned int lane,
                                                 unsigned int count,
                                                 float (&sum)[kPrefillSlots]) {
    static_assert(kSlotsUsed >= 1u && kSlotsUsed <= kPrefillSlots,
                  "a group carries one to thirty-two slots");
    static_assert(kWidth % kValues == 0, "width must tile whole blocks");
#pragma unroll
    for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
        sum[slot] = 0.0f;
    }
    for (unsigned int block = 0; block < kWidth / kValues; ++block) {
#pragma unroll
        for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
            if (slot < count) {
                sum[slot] = Step(packed + block * kBytes,
                                 prepared + slot * kPrefillInputStride + block * kActivationBytes,
                                 lane, sum[slot]);
            }
        }
    }
#pragma unroll
    for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
        if (slot < count) {
            sum[slot] = daflash_row_tree::hsum_ordered(sum[slot]);
        }
    }
}

// The leader of a row writes that row for each slot the group carries. The slot
// is a compile-time index, so the sums stay in registers; `count` decides which of
// the instantiated slots are live.
template <unsigned int kOutputBytes, unsigned int kSlotsUsed>
__device__ __forceinline__ void prefill_store(float* output, unsigned int row, unsigned int count,
                                              const float (&sum)[kPrefillSlots]) {
    constexpr unsigned int kStride = kOutputBytes / sizeof(float);
#pragma unroll
    for (unsigned int slot = 0; slot < kSlotsUsed; ++slot) {
        if (slot < count) {
            output[slot * kStride + row] = sum[slot];
        }
    }
}

// Whoever holds a slot writes it: a per-lane group keeps its slot in the lane that
// accumulated it, so that lane stores one row; every other shape keeps the row
// leader's store above.
template <unsigned int kOutputBytes, PrefillGroup kGroup>
__device__ __forceinline__ void prefill_store_group(float* output, unsigned int row,
                                                    unsigned int lane, unsigned int count,
                                                    const float (&sum)[kPrefillSlots]) {
    constexpr unsigned int kStride = kOutputBytes / sizeof(float);
    if constexpr (kGroup == PrefillGroup::kPerLane) {
        if (lane < count) {
            output[lane * kStride + row] = sum[0];
        }
    } else {
        if (lane == 0) {
            prefill_store<kOutputBytes, prefill_group_slots(kGroup)>(output, row, count, sum);
        }
    }
}

// One prepared row leaf per projection: the shared readers, decode leaves and
// activation readers of the image are the arguments, so no codebook, scale or
// reduction rule is restated here. The geometry is stated per kind, as in every
// other prepared entry, and the asserts below fail the build if a stride and a
// block width cannot belong to each other; the row stride is the only number
// this family cannot derive from the block arguments.
#define DAFLASH_DEFINE_PREFILL_ORDERED(Entry, BlockValues, BlockBytes, InputWidth, RowBytes, \
                                       Weight, Activation)                                   \
    constexpr unsigned int prefill_row_bytes_##Entry = RowBytes;                             \
    template <unsigned int kSlotsUsed>                                                       \
    __device__ __forceinline__ void prefill_ordered_##Entry(                                 \
        const unsigned char* plane, const unsigned char* prepared, unsigned int lane,         \
        unsigned int count, float (&sum)[kPrefillSlots]) {                                   \
        static_assert((InputWidth) % (BlockValues) == 0, "width must tile whole blocks");     \
        static_assert((InputWidth) / (BlockValues) * (BlockBytes) == (RowBytes),              \
                      "stride must be exact");                                               \
        prefill_ordered_row<kSlotsUsed, BlockValues, BlockBytes, InputWidth, Weight,          \
                            Activation>(plane, prepared, lane, count, sum);                   \
    }                                                                                        \
    __device__ __forceinline__ float prefill_lane_##Entry(                                    \
        const unsigned char* plane, const unsigned char* prepared, unsigned int lane,          \
        unsigned int count) {                                                                  \
        static_assert((InputWidth) % (BlockValues) == 0, "width must tile whole blocks");      \
        static_assert((InputWidth) / (BlockValues) * (BlockBytes) == (RowBytes),               \
                      "stride must be exact");                                                \
        return prefill_lane_row<BlockValues, BlockBytes, InputWidth, Weight, Activation>(      \
            plane, prepared, lane, count);                                                    \
    }

#define DAFLASH_DEFINE_PREFILL_TREE(Entry, BlockValues, BlockBytes, InputWidth, RowBytes, \
                                    ActivationBytes, Step)                               \
    constexpr unsigned int prefill_row_bytes_##Entry = RowBytes;                          \
    template <unsigned int kSlotsUsed>                                                    \
    __device__ __forceinline__ void prefill_tree_##Entry(                                 \
        const unsigned char* plane, const unsigned char* prepared, unsigned int lane,      \
        unsigned int count, float (&sum)[kPrefillSlots]) {                                \
        static_assert((InputWidth) % (BlockValues) == 0, "width must tile whole blocks");  \
        static_assert((InputWidth) / (BlockValues) * (BlockBytes) == (RowBytes),           \
                      "stride must be exact");                                            \
        prefill_tree_row<kSlotsUsed, BlockValues, BlockBytes, InputWidth, ActivationBytes, \
                         Step>(plane, prepared, lane, count, sum);                        \
    }

DAFLASH_DEFINE_PREFILL_ORDERED(iq2_s_expert_q8k, 256, 82, 2560, 820, daflash_cuda_row::decode_iq2_s,
                               prepared_q8k_value)
DAFLASH_DEFINE_PREFILL_ORDERED(iq3_xxs_expert_q8k, 256, 98, 2560, 980,
                               daflash_cuda_row::decode_iq3_xxs, prepared_q8k_value)
DAFLASH_DEFINE_PREFILL_ORDERED(iq4_xs_expert_q8k, 256, 136, 2560, 1360,
                               daflash_cuda_row::decode_iq4_xs, prepared_q8k_value)
DAFLASH_DEFINE_PREFILL_ORDERED(q2_0_expert_q8, 64, 18, 640, 180, daflash_cuda_row::decode_q2_0,
                               prepared_q8_value)
DAFLASH_DEFINE_PREFILL_ORDERED(iq4_nl_expert_q8, 32, 18, 640, 360, daflash_cuda_row::decode_iq4_nl,
                               prepared_q8_value)
DAFLASH_DEFINE_PREFILL_ORDERED(q5_0_expert_q8, 32, 22, 640, 440, q5_subwarp_value,
                               prepared_q8_value)

DAFLASH_DEFINE_PREFILL_TREE(q6_k_expert_q8k, 256, 210, 2560, 2100, daflash_row_tree::kQ8kBytes,
                            daflash_row_tree::q6k_step)
DAFLASH_DEFINE_PREFILL_TREE(q8_0_gate_up_expert_q8, 32, 34, 2560, 2720,
                            daflash_row_tree::kQ8_0Bytes, daflash_row_tree::q8_0_step)
DAFLASH_DEFINE_PREFILL_TREE(q8_0_expert_q8, 32, 34, 640, 680, daflash_row_tree::kQ8_0Bytes,
                            daflash_row_tree::q8_0_step)

// The tree kinds of both directions: the two that need a whole warp per row
// through the pinned leaves. A kind outside both lists belongs to no prepared
// projection and is refused.
__device__ __forceinline__ bool prefill_kind_is_tree(unsigned int kind) {
    return kind == kQ6KGateUp || kind == kQ8_0GateUp || kind == kQ8_0Down;
}

// One descriptor's row for the group shape `kGroup`, through the leaf its kind
// names: `kTree` keeps the pinned tree leaves of Q6_K and Q8_0, otherwise the kind's
// ordered chain applies. `kRows` is the entry's own row count, so a kind of the
// other direction is refused instead of walked with a stride it does not have.
// Returns whether the row was computed.
template <unsigned int kRows, PrefillGroup kGroup, bool kTree>
__device__ __forceinline__ bool prepared_prefill_row(const daflash_batch::Row& descriptor,
                                                     unsigned int row, unsigned int lane,
                                                     unsigned int count, float (&sum)[kPrefillSlots]) {
    constexpr unsigned int kSlotsUsed = prefill_group_slots(kGroup);
    const auto* const plane = reinterpret_cast<const unsigned char*>(descriptor.plane);
    const auto* const prepared = reinterpret_cast<const unsigned char*>(descriptor.input);
#define DAFLASH_PREFILL_ORDERED_CASE(Kind, Entry)                                        \
    case Kind:                                                                           \
        if constexpr (kGroup == PrefillGroup::kPerLane) {                                 \
            sum[0] = prefill_lane_##Entry(plane + row * prefill_row_bytes_##Entry, prepared, \
                                          lane, count);                                    \
        } else {                                                                          \
            prefill_ordered_##Entry<kSlotsUsed>(plane + row * prefill_row_bytes_##Entry,   \
                                                prepared, lane, count, sum);               \
        }                                                                                 \
        return true;
#define DAFLASH_PREFILL_TREE_CASE(Kind, Entry)                                           \
    case Kind:                                                                           \
        prefill_tree_##Entry<kSlotsUsed>(plane + row * prefill_row_bytes_##Entry, prepared, \
                                         lane, count, sum);                                 \
        return true;
    if constexpr (kRows == kGateUpRows) {
        if constexpr (kTree) {
            switch (descriptor.kind) {
                DAFLASH_PREFILL_TREE_CASE(kQ6KGateUp, q6_k_expert_q8k)
                DAFLASH_PREFILL_TREE_CASE(kQ8_0GateUp, q8_0_gate_up_expert_q8)
                default:
                    return false;
            }
        } else {
            switch (descriptor.kind) {
                DAFLASH_PREFILL_ORDERED_CASE(kIq2SGateUp, iq2_s_expert_q8k)
                DAFLASH_PREFILL_ORDERED_CASE(kIq3XxsGateUp, iq3_xxs_expert_q8k)
                DAFLASH_PREFILL_ORDERED_CASE(kIq4XsGateUp, iq4_xs_expert_q8k)
                default:
                    return false;
            }
        }
    } else {
        if constexpr (kTree) {
            switch (descriptor.kind) {
                DAFLASH_PREFILL_TREE_CASE(kQ8_0Down, q8_0_expert_q8)
                default:
                    return false;
            }
        } else {
            switch (descriptor.kind) {
                DAFLASH_PREFILL_ORDERED_CASE(kQ2_0Down, q2_0_expert_q8)
                DAFLASH_PREFILL_ORDERED_CASE(kIq4NlDown, iq4_nl_expert_q8)
                DAFLASH_PREFILL_ORDERED_CASE(kQ5_0Down, q5_0_expert_q8)
                default:
                    return false;
            }
        }
    }
#undef DAFLASH_PREFILL_TREE_CASE
#undef DAFLASH_PREFILL_ORDERED_CASE
}

// One ordered row of group shape `kGroup`, from the leaf to the store: the row's
// slots are summed and then written by whoever holds them.
template <unsigned int kRows, PrefillGroup kGroup>
__device__ __forceinline__ bool prepared_prefill_ordered(const daflash_batch::Row& descriptor,
                                                         float* output, unsigned int row,
                                                         unsigned int lane, unsigned int count,
                                                         float (&sum)[kPrefillSlots]) {
    constexpr unsigned int kOutputBytes = kRows == kGateUpRows ? kPrefillGateUpOutput
                                                               : kPrefillDownOutput;
    if (!prepared_prefill_row<kRows, kGroup, false>(descriptor, row, lane, count, sum)) {
        return false;
    }
    prefill_store_group<kOutputBytes, kGroup>(output, row, lane, count, sum);
    return true;
}

// ---------------------------------------------------------------------------
// M23 pilot: one shared-memory tile for the widest IQ3_XXS gate groups.
//
// The lane-per-slot walks above give a thread one activation slot and one
// running sum per slot, so every ordered chain it forms is a single dependent
// add stream, and a block decodes its packed row once per row although every
// slot of that row needs the same value. A wide group instead stages the block's
// operands as f32 in shared memory and gives one thread four adjacent slots of
// one row: four independent ordered chains per thread, one packed weight decode
// per (row, value) for the whole block, one prepared decode per (slot, value) for
// the whole block.
//
// The arithmetic is not restated here. A slot still starts at +0 and folds
// ascending value with one `__fmul_rn` and one `__fadd_rn` per product, so it
// writes the f32 bytes the lane-per-slot walk writes. Staging only moves operands
// through shared memory: `decode_iq3_xxs` and `prepared_q8k_value` are the readers
// the rest of the image already uses, and a tile holds what they return.
//
// The slot tile is fully live. Every pass writes all thirty-two slots, an exact
// `+0.0f` standing in for a slot the group does not carry, and the prepared span
// is only read for the slots `count` covers -- so no thread ever consumes a
// shared word another thread did not write, at any width. The tile is declared
// `float4`, one quad of four adjacent slots per element, and read back as
// `float4`, so neither side reinterprets shared storage.
//
// Only this pilot's shape is tiled: gate/up IQ3_XXS rows at 16..32 slots. Every
// other kind, direction and width keeps the walks above, unchanged.
constexpr unsigned int kPrefillTileValues = 128;
constexpr unsigned int kPrefillTileThreads = kWarpThreads;
constexpr unsigned int kPrefillTileThreadsPerRow = kWarpThreads / kRowsPerSubwarpBlock;
constexpr unsigned int kPrefillTileSlotsPerThread = kPrefillSlots / kPrefillTileThreadsPerRow;
constexpr unsigned int kPrefillTileSlotQuads = kPrefillSlots / kPrefillTileSlotsPerThread;
constexpr unsigned int kPrefillTileRowValues = kPrefillTileValues / kPrefillTileThreadsPerRow;
constexpr unsigned int kPrefillTileValueStep = kPrefillTileThreads / kPrefillTileThreadsPerRow;
constexpr unsigned int kPrefillTileQuadValues =
    kPrefillTileValues * kPrefillTileSlotQuads / kPrefillTileThreads;
// Both strides are the natural ones: a value row of the whole block, sixteen
// weights or eight slot quads. A fill warp therefore writes thirty-two
// consecutive shared quads of four values, and the compute reads below stay
// inside one bank group each -- four rows broadcasting one weight, then eight
// threads reading eight adjacent slot quads.
constexpr unsigned int kPrefillTileWeightStride = kRowsPerSubwarpBlock;
constexpr unsigned int kPrefillTileMinSlots = 16;
static_assert(kPrefillTileThreadsPerRow * kPrefillTileSlotsPerThread == kPrefillSlots,
              "a tile must cover every slot of the group");
static_assert(kPrefillTileSlotsPerThread == 4u && kPrefillTileSlotQuads == 8u,
              "a slot quad is the four slots of one thread and the tile holds eight");
static_assert(kPrefillTileRowValues * kPrefillTileThreadsPerRow == kPrefillTileValues,
              "a weight fill pass must cover every value of the tile");
static_assert(kPrefillTileValueStep * kPrefillTileQuadValues == kPrefillTileValues,
              "a slot fill pass must cover every value of the tile");
static_assert(kPrefillTileValues * kPrefillTileSlotQuads % kPrefillTileThreads == 0,
              "a slot fill pass must divide evenly across its threads");

// Gate/up IQ3_XXS at a wide group is the one shape this pilot tiles.
__host__ __device__ constexpr bool prefill_tile_serves(unsigned int kind, unsigned int count) {
    return kind == kIq3XxsGateUp && count >= kPrefillTileMinSlots && count <= kPrefillSlots;
}

constexpr unsigned int kPrefillWeightTileWords = kPrefillTileValues * kPrefillTileWeightStride;
constexpr unsigned int kPrefillSlotTileQuads = kPrefillTileValues * kPrefillTileSlotQuads;

#if defined(DAFLASH_PREFILL_IMMA_WITNESS)
struct Iq3PrefillTile {
    float weights[kPrefillWeightTileWords];
    alignas(16) float4 slots[kPrefillSlotTileQuads];
};
struct ImmaPrefillTile {
    daflash_prefill_imma::Stage buffered[2];
};
union PrefillGateScratch {
    Iq3PrefillTile iq3;
    ImmaPrefillTile imma;
};
static_assert(sizeof(PrefillGateScratch) == sizeof(Iq3PrefillTile),
              "IMMA must fit within the existing grouped gate shared footprint");
#endif

// One block's sixteen gate/up rows of one descriptor, wide IQ3_XXS group only.
// Every thread of the block calls it once: the block fills a weight tile and a
// slot tile, folds its own rows over them in ascending value, and the thread that
// accumulated a slot writes that slot's row. `count` is uniform across the block.
__device__ __forceinline__ void prepared_prefill_iq3_tile(const daflash_batch::Row& descriptor,
                                                          float* output, unsigned int count,
                                                          float (&weight_tile)[kPrefillWeightTileWords],
                                                          float4 (&slot_tile)[kPrefillSlotTileQuads]) {
    constexpr unsigned int kBlockValues = 256;  // IQ3_XXS values per stored block
    constexpr unsigned int kBlockBytes = 98;
    constexpr unsigned int kRowBytes = 10u * kBlockBytes;
    constexpr unsigned int kInputWidth = 10u * kBlockValues;
    constexpr unsigned int kOutputStride = kPrefillGateUpOutput / sizeof(float);
    static_assert(kInputWidth % kPrefillTileValues == 0, "a tile must divide the row width");

    const auto* const plane = reinterpret_cast<const unsigned char*>(descriptor.plane);
    const auto* const prepared = reinterpret_cast<const unsigned char*>(descriptor.input);
    const unsigned int thread = threadIdx.x;
    // One row of this block and one quad of four adjacent slots of it: adjacent
    // threads hold adjacent slot quads, stage them, and read them back.
    const unsigned int local_row = thread / kPrefillTileThreadsPerRow;
    const unsigned int row = blockIdx.x * kRowsPerSubwarpBlock + local_row;
    const unsigned int quad = thread % kPrefillTileThreadsPerRow;
    const unsigned int first_slot = quad * kPrefillTileSlotsPerThread;
    const unsigned char* const packed = plane + row * kRowBytes;
    float sum[kPrefillTileSlotsPerThread];
#pragma unroll
    for (unsigned int slot = 0; slot < kPrefillTileSlotsPerThread; ++slot) {
        sum[slot] = 0.0f;
    }
    for (unsigned int base = 0; base < kInputWidth; base += kPrefillTileValues) {
        // Weight tile: thread `t` decodes row `t / 8` and every eighth value, so a
        // fill warp reads eight consecutive values of four packed rows and writes
        // two whole value rows of sixteen weights.
#pragma unroll
        for (unsigned int n = 0; n < kPrefillTileRowValues; ++n) {
            const unsigned int value = n * kPrefillTileThreadsPerRow + quad;
            const unsigned int absolute = base + value;
            weight_tile[value * kPrefillTileWeightStride + local_row] =
                daflash_cuda_row::decode_iq3_xxs(
                    packed + absolute / kBlockValues * kBlockBytes, absolute % kBlockValues);
        }
        // Slot tile: thread `t` fills quad `t % 8` of values `16 n + t / 8`, so a
        // fill warp writes thirty-two consecutive quads of one value and the
        // prepared span is read only for the slots this group carries. A slot past
        // `count` is exactly `+0.0f`, never a stale shared word.
#pragma unroll
        for (unsigned int n = 0; n < kPrefillTileQuadValues; ++n) {
            const unsigned int value = n * kPrefillTileValueStep + local_row;
            const float4 staged = make_float4(
                first_slot + 0u < count
                    ? prepared_q8k_value(
                          prepared + (first_slot + 0u) * kPrefillInputStride, base + value)
                    : 0.0f,
                first_slot + 1u < count
                    ? prepared_q8k_value(
                          prepared + (first_slot + 1u) * kPrefillInputStride, base + value)
                    : 0.0f,
                first_slot + 2u < count
                    ? prepared_q8k_value(
                          prepared + (first_slot + 2u) * kPrefillInputStride, base + value)
                    : 0.0f,
                first_slot + 3u < count
                    ? prepared_q8k_value(
                          prepared + (first_slot + 3u) * kPrefillInputStride, base + value)
                    : 0.0f);
            slot_tile[value * kPrefillTileSlotQuads + quad] = staged;
        }
        __syncthreads();
        // Ascending value, four orders at once: one rounded multiply and one
        // rounded add per product, in the sequence the lane-per-slot walk forms.
#pragma unroll 1
        for (unsigned int value = 0; value < kPrefillTileValues; ++value) {
            const float weight = weight_tile[value * kPrefillTileWeightStride + local_row];
            const float4 staged = slot_tile[value * kPrefillTileSlotQuads + quad];
            sum[0] = __fadd_rn(sum[0], __fmul_rn(weight, staged.x));
            sum[1] = __fadd_rn(sum[1], __fmul_rn(weight, staged.y));
            sum[2] = __fadd_rn(sum[2], __fmul_rn(weight, staged.z));
            sum[3] = __fadd_rn(sum[3], __fmul_rn(weight, staged.w));
        }
        __syncthreads();
    }
    // The thread that accumulated a slot writes that slot's row.
#pragma unroll
    for (unsigned int slot = 0; slot < kPrefillTileSlotsPerThread; ++slot) {
        if (first_slot + slot < count) {
            output[(first_slot + slot) * kOutputStride + row] = sum[slot];
        }
    }
}

// The shared body of both entries: `blockIdx.y` selects the descriptor and
// `blockIdx.x` the sixteen rows this block owns. The descriptor index and the
// slot count are uniform across the block, so one thread stages the descriptor
// and every warp reads the one shared copy. Wider groups process one tile at
// a time to bound register use. The 32-slot ABI and per-slot arithmetic stay
// unchanged.
template <unsigned int kRows, bool kUseImma = false>
__device__ __forceinline__ void prepared_prefill_launch(const daflash_batch::Row* batch) {
    constexpr unsigned int kGrid = kRows / kRowsPerSubwarpBlock;
    constexpr unsigned int kOutputBytes =
        kRows == kGateUpRows ? kPrefillGateUpOutput : kPrefillDownOutput;
    static_assert(kRows % kRowsPerSubwarpBlock == 0, "rows must fill whole blocks");
    if (!fixed_prefill_launch(kGrid, kWarpThreads) || !batch) {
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
    // The last descriptor field is this family's activation-slot count: the
    // prepared spans and the written rows are contiguous at the strides above.
    const unsigned int count = descriptor.reserved;
    if (count < 1u || count > kPrefillSlots) {
        return;
    }
    float* const output = reinterpret_cast<float*>(descriptor.output);
    constexpr unsigned int kOutputStride = kOutputBytes / sizeof(float);
#if defined(DAFLASH_PREFILL_IMMA_WITNESS)
    if constexpr (kUseImma) {
        static_assert(kRows == daflash_prefill_imma::kRows && kWarpThreads == 128 &&
                      kRowsPerSubwarpBlock == 16 && kWarpLane == 32 &&
                      kPrefillSlots == daflash_prefill_imma::kSlots &&
                      kPrefillInputStride == sizeof(uint32_t) * daflash_prefill_imma::kActStride &&
                      kOutputStride == daflash_prefill_imma::kOutputStride,
                      "IMMA tile must match the gate-prefill launch and Row layout");
        // A CTA chooses at most one member and never switches. The descriptor
        // stays separate. Start the selected lifetime before any shared loads
        // or cp.async stores; neither branch reuses the storage after return.
        __shared__ PrefillGateScratch scratch;
        const auto addresses = descriptor.plane | descriptor.input | descriptor.output;
        if (descriptor.kind == kIq4XsGateUp && count >= 4u && (addresses & 3u) == 0) {
            if (threadIdx.x == 0) ::new (&scratch.imma) ImmaPrefillTile;
            __syncthreads();
            daflash_prefill_imma::gate<true>(reinterpret_cast<const uint32_t*>(descriptor.plane),
                                            reinterpret_cast<const uint32_t*>(descriptor.input),
                                            output, count, scratch.imma.buffered);
            return;
        }
        if (prefill_tile_serves(descriptor.kind, count)) {
            if (threadIdx.x == 0) ::new (&scratch.iq3) Iq3PrefillTile;
            __syncthreads();
            prepared_prefill_iq3_tile(descriptor, output, count, scratch.iq3.weights, scratch.iq3.slots);
            return;
        }
    } else
#else
    static_assert(!kUseImma, "the IMMA entry requires the private image");
#endif
    if constexpr (kRows == kGateUpRows) {
        // Preserve the original static layout for the stock entry.
        if (prefill_tile_serves(descriptor.kind, count)) {
            __shared__ float weights[kPrefillWeightTileWords];
            __shared__ __align__(16) float4 slots[kPrefillSlotTileQuads];
            prepared_prefill_iq3_tile(descriptor, output, count, weights, slots);
            return;
        }
    }
    float sum[kPrefillSlots];
    if (prefill_kind_is_tree(descriptor.kind)) {
        // The tree step exchanges four-lane groups across a warp. Each of four
        // rounds covers one row per warp, with no cross-slot reduction.
        const unsigned int lane = threadIdx.x % kWarpLane;
        const unsigned int first_row =
            blockIdx.x * kRowsPerSubwarpBlock + threadIdx.x / kWarpLane;
#pragma unroll 1
        for (unsigned int first = 0; first < count; first += kSubwarp) {
            const unsigned int live = min(count - first, kSubwarp);
            auto tile = descriptor;
            tile.input += first * kPrefillInputStride;
            float* const out = output + first * kOutputStride;
            for (unsigned int part = 0; part < kRowsPerSubwarpBlock; part += kWarpRowsPerCta) {
                const unsigned int row = first_row + part;
                if (!prepared_prefill_row<kRows, PrefillGroup::kTreeTile, true>(
                        tile, row, lane, live, sum)) {
                    return;
                }
                if (lane == 0) {
                    prefill_store<kOutputBytes, kSubwarp>(out, row, live, sum);
                }
            }
        }
        return;
    }

    // An ordered row is eight lanes wide, so one block covers sixteen rows.
    const unsigned int row = blockIdx.x * kRowsPerSubwarpBlock + threadIdx.x / kSubwarp;
    const unsigned int lane = threadIdx.x % kSubwarp;
    if (count == 1u) {
        prepared_prefill_ordered<kRows, PrefillGroup::kSingle>(descriptor, output, row, lane,
                                                               count, sum);
        return;
    }
#pragma unroll 1
    for (unsigned int first = 0; first < count; first += kSubwarp) {
        const unsigned int live = min(count - first, kSubwarp);
        auto tile = descriptor;
        tile.input += first * kPrefillInputStride;
        if (!prepared_prefill_ordered<kRows, PrefillGroup::kPerLane>(
                tile, output + first * kOutputStride, row, lane, live, sum)) {
            return;
        }
    }
}

}  // namespace

// Gate/up descriptors: 40 blocks of sixteen rows each. A down kind in this array
// is skipped without writing.
extern "C" __global__ void daflash_expert_prepared_gate_prefill_v1(
    const daflash_batch::Row* batch) {
    prepared_prefill_launch<kGateUpRows>(batch);
}

#if defined(DAFLASH_PREFILL_IMMA_WITNESS)
// Optional SM120 entry for long prefill. A mixed wave launches once and
// non-eligible descriptors take the same arithmetic leaves as stock.
extern "C" __global__ void daflash_expert_prepared_gate_prefill_imma_v1(
    const daflash_batch::Row* batch) {
    prepared_prefill_launch<kGateUpRows, true>(batch);
}
#endif

// Down descriptors: 160 blocks of sixteen rows each. A gate/up kind in this array
// is skipped without writing.
extern "C" __global__ void daflash_expert_prepared_down_prefill_v1(
    const daflash_batch::Row* batch) {
    prepared_prefill_launch<kDownRows>(batch);
}

#undef DAFLASH_DEFINE_PREFILL_TREE
#undef DAFLASH_DEFINE_PREFILL_ORDERED

#endif  // DAFLASH_CUDA_EXPERT_PREFILL_CUH
