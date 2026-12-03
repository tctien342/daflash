// M21 KER-01/03/04 chunk prefill: batched exact activation encoders and dense
// projections for one prompt chunk.
//
// A prompt chunk has one activation row per position, and every dense projection
// of a layer walks the same packed weight rows for all of them. The single-row
// entries re-read each packed weight block once per position; these entries fold
// a whole chunk in one launch and read a weight block once for `kBatchChunk`
// positions. What changes is how many positions share one read of a weight block
// and which span each launch walks. What does not change is a single arithmetic
// step: for every (position, output row) pair the fold chain is the one its
// qualified single-row entry runs, in the same order, so a chunk result must be
// bit-identical to that entry applied position by position.
//
//   * Q6_K / Q8_0 keep the tree cut: eight threads per output row, one per i32
//     partial, the ascending block chain and the closing `row_total` of
//     `daflash_gdn_proj_q6k_v4` / `daflash_gdn_proj_q8_v4`. A thread holds one
//     accumulator per position, so the weight fields it reads once serve the
//     whole chunk. Eight threads per row means one 256-thread CTA covers 32
//     output rows.
//   * F32 and BF16 keep the ordered cut: one warp per output row, because the
//     pinned chain is a warp-wide exchange. The lane's weight value is loaded
//     once per step and fused into every position's chain, so a CTA of eight
//     warps covers 8 output rows.
//   * the encoders encode one prepared block (or one value, for BF16) per
//     thread through the same body the single-row encoder uses, with the
//     position as the launch's second dimension.
//
// Output element of weight row `r` and chunk position `b` is
// `output[b * output_stride_words + r]`; the prepared (or, for F32/BF16, the
// projected) input row of position `b` starts at `encoded + b *
// input_stride_bytes`. Both strides are honoured exactly and are never assumed to
// be the "natural" row size, so a padded span needs no second entry. A packed
// weight row keeps the stride of its dtype as the single-row entries state it.
// Every prepared row is copied block by block, so such a row needs no alignment;
// an F32 row is read as f32 and a BF16 row as uint16, so those two spans keep
// their natural alignment across `input_stride_bytes`.
//
// Tails: an output row beyond `rows` folds nothing and writes nothing (its weight
// pointer is clamped to row 0 only so the read stays inside the span), a position
// beyond `batch` is not part of the CTA's chunk, and `rows == 0` or `batch == 0`
// is a launch the owner must not submit. Widths follow the single-row entries
// exactly: Q6_K needs `width % 256 == 0`, Q8_0 needs `width % 32 == 0`, F32 and
// BF16 take any width (body plus the exact scalar remainder).
//
// Spans, all caller-checked and non-overlapping: `bad` is the layer status word
// with the bits and the "still writes a complete deterministic block" rule of the
// single-row encoders, and every status-bearing encoder entry ORs into it rather
// than resetting it, so the owner clears the span once per chunk. The BF16
// encoder has no status bit in its single-row contract -- a non-finite activation
// must reach the settle as a non-finite code -- and leaves `bad` untouched; it
// takes the argument only so one launch shape covers the encoder family. Every
// launch uses the legacy default stream and every span must stay live and
// unchanged until it completes. Nothing here allocates, validates, launches or
// sequences.
//
// This header is included at the end of `gdn_projection.cu`, so its entries land
// in every image that includes that cut (gdn, hc, qsa_full) next to the leaves
// they fold. It reopens `gdn_proj` and reuses `q6_fold`, `q8_fold`,
// `read_q6_weight`, `read_q8_weight`, `row_total`, `f32_tree` and the two Q8
// encoder bodies rather than restate a stride, a code, a scale, an encoder step
// or a reduction. The prepared-BF16 chain has no such shared definition: its
// owner is `qsa_full_projection.cu`, a separate image that is not visible here, so
// this cut restates that chain from its documented order and must stay equal to
// it.
#ifndef DAFLASH_CUDA_GDN_PREFILL_CUH
#define DAFLASH_CUDA_GDN_PREFILL_CUH

namespace gdn_proj {

// ---------------------------------------------------------------------------
// Geometry. `kBatchChunk` is both the number of positions one CTA folds per
// weight read and the length of every thread's accumulator array, so it has to
// stay a compile-time count: the fold loops are unrolled over it and index those
// registers with constant indices. The chunk loops skip the positions a partial
// chunk does not have, so no accumulator is ever read for a position outside
// `batch`. The grid's second dimension is the chunk index, so one launch carries
// at most `kBatchChunk * 65535` positions.
// ---------------------------------------------------------------------------

constexpr uint32_t kBatchChunk = 8;
constexpr uint32_t kTreeRowsPerCta = kThreads / kPartialThreads;   // 32 output rows
constexpr uint32_t kOrderedRowsPerCta = kWarpsPerBlock;            // 8 output rows

// One staged pass holds a chunk of positions over this many activation blocks. A
// Q6_K block is 292 bytes and a Q8_0 block 34, so these segments keep the static
// tile under 10 KiB while leaving a pass long enough to amortize the two
// block-wide barriers.
constexpr uint32_t kQ6kSegment = 4;
constexpr uint32_t kQ8Segment = 16;
constexpr uint32_t kTileBytesLimit = 10u * 1024u;

static_assert(kTreeRowsPerCta == 32u, "the tree cut covers 32 output rows per CTA");
static_assert(kOrderedRowsPerCta == 8u, "the ordered cut covers 8 output rows per CTA");
static_assert(kBatchChunk * kQ6kSegment * kQ8kBytes <= kTileBytesLimit,
              "a Q6_K chunk pass stages Q8_K blocks and stays in static shared memory");
static_assert(kBatchChunk * (kQ8Segment * kQ8_0Bytes + 4u * kQ8Segment) <= kTileBytesLimit,
              "a Q8_0 chunk pass, scales included, stays in static shared memory");
static_assert(kQ8kBytes % 4u == 0u, "a staged Q8_K block keeps its word alignment");
static_assert(kQ8_0Bytes % 2u == 0u, "a staged Q8_0 block keeps its field parity");

// ---------------------------------------------------------------------------
// Shared activation windows: `kBatchChunk` positions of `kSegment` blocks, copied
// byte for byte, plus (Q8_0) each block's expanded f32 scale, which is the
// activation factor the Q8_0 fold takes. The Q6_K projection stages Q8_K blocks,
// which its fold reads as words, so that window is word aligned and a block's 292
// bytes keep it; the caller's span needs no alignment because every read of it is
// a byte copy.
// ---------------------------------------------------------------------------

struct Q6ChunkTile {
    __align__(4) uint8_t bytes[kBatchChunk * kQ6kSegment * kQ8kBytes];
};

// Q8_0 blocks carry their fp16 scale in the block the fold reads, so a pass
// expands it once here for the whole CTA instead of once per output row and
// position.
struct Q8ChunkTile {
    __align__(4) uint8_t bytes[kBatchChunk * kQ8Segment * kQ8_0Bytes];
    float scale[kBatchChunk * kQ8Segment];
};

// Copy this pass's blocks of every live position into the window and return the
// number of blocks the pass covers. Every thread of the CTA participates; the
// caller owns the barriers on either side.
template <uint32_t kBlockBytes, uint32_t kSegment, bool kWithScales>
__device__ __forceinline__ uint32_t stage_chunk(uint8_t* window, float* scales,
                                                const uint8_t* encoded, uint32_t base,
                                                uint32_t stride, uint32_t blocks,
                                                uint32_t first, uint32_t chunk) {
    const uint32_t take = blocks - base < kSegment ? blocks - base : kSegment;
    const uint32_t bytes = take * kBlockBytes;
    for (uint32_t j = 0; j < chunk; ++j) {
        const uint8_t* from = encoded + static_cast<unsigned long long>(first + j) * stride +
                              static_cast<unsigned long long>(base) * kBlockBytes;
        uint8_t* to = window + j * kSegment * kBlockBytes;
        for (uint32_t i = threadIdx.x; i < bytes; i += kThreads) to[i] = from[i];
        if (kWithScales) {
            for (uint32_t i = threadIdx.x; i < take; i += kThreads) {
                scales[j * kSegment + i] = f16_to_f32(le16(from + i * kBlockBytes));
            }
        }
    }
    return take;
}

// ---------------------------------------------------------------------------
// Encoders. One 256-value Q8_K block or one 32-value Q8_0 block per CTA, exactly
// the body of the single-row entry with the position chosen by the launch; the
// block bodies are shared with those entries, so a position's prepared bytes
// cannot differ between the two paths.
// ---------------------------------------------------------------------------

extern "C" __global__ void daflash_prefill_encode_q8k_v1(const float* input, uint8_t* encoded,
                                                         uint32_t width, uint32_t batch,
                                                         uint32_t input_stride_words,
                                                         uint32_t output_stride_bytes,
                                                         uint32_t* bad) {
    const uint32_t block = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (block >= width / kQ8kLanes || row >= batch) return;
    encode_q8k_block(input + static_cast<unsigned long long>(row) * input_stride_words +
                         block * kQ8kLanes,
                     encoded + static_cast<unsigned long long>(row) * output_stride_bytes +
                         block * kQ8kBytes,
                     threadIdx.x, bad);
}

extern "C" __global__ void daflash_prefill_encode_q8_v1(const float* input, uint8_t* encoded,
                                                        uint32_t width, uint32_t batch,
                                                        uint32_t input_stride_words,
                                                        uint32_t output_stride_bytes,
                                                        uint32_t* bad) {
    const uint32_t block = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (block >= width / kQ8_0Lanes || row >= batch) return;
    encode_q8_block(input[static_cast<unsigned long long>(row) * input_stride_words +
                          block * kQ8_0Lanes + threadIdx.x],
                    encoded + static_cast<unsigned long long>(row) * output_stride_bytes +
                        block * kQ8_0Bytes,
                    threadIdx.x, bad);
}

// One thread per value, one position per grid slot: the BF16 encoder's single-row
// body with the position chosen by the launch. A finite value rounds to the
// nearest even code on its low half; a non-finite one takes no rounding, because
// its exponent is already all ones and truncation keeps it non-finite where
// rounding could carry a full payload back into a finite code. This encoder has
// no status bit and leaves `bad` untouched.
extern "C" __global__ void daflash_prefill_encode_bf16_v1(const float* input, uint8_t* encoded,
                                                          uint32_t width, uint32_t batch,
                                                          uint32_t input_stride_words,
                                                          uint32_t output_stride_bytes,
                                                          uint32_t* bad) {
    (void)bad;
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (at >= width || row >= batch) return;
    const uint32_t bits =
        __float_as_uint(input[static_cast<unsigned long long>(row) * input_stride_words + at]);
    uint16_t* out = reinterpret_cast<uint16_t*>(
        encoded + static_cast<unsigned long long>(row) * output_stride_bytes);
    out[at] = (bits & 0x7f800000u) == 0x7f800000u
                  ? static_cast<uint16_t>(bits >> 16)
                  : static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// ---------------------------------------------------------------------------
// Q6_K and Q8_0 chunk projections: the tree cut, 32 output rows per CTA.
// ---------------------------------------------------------------------------

// Every thread of the warp reaches `row_total` for every position, so the exchange
// stays warp-wide and a partial chunk leaves the unused positions folded at zero
// without writing them.
extern "C" __global__ void daflash_prefill_proj_q6k_v1(
    const uint8_t* weight, const uint8_t* encoded, float* output, uint32_t width, uint32_t rows,
    uint32_t batch, uint32_t input_stride_bytes, uint32_t output_stride_words) {
    constexpr uint32_t kBlockWords = kQ8kBytes / 4u;
    constexpr uint32_t kRowWords = kQ6kSegment * kBlockWords;
    __shared__ Q6ChunkTile tile;
    const uint32_t partial = threadIdx.x % kPartialThreads;   // this thread's i32 partial
    const uint32_t row = blockIdx.x * kTreeRowsPerCta + threadIdx.x / kPartialThreads;
    const uint32_t blocks = width / kQ8kLanes;
    const uint32_t first = blockIdx.y * kBatchChunk;
    const uint32_t chunk = batch - first < kBatchChunk ? batch - first : kBatchChunk;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ6kBytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t* window = reinterpret_cast<const uint32_t*>(tile.bytes);

    float acc[kBatchChunk];
#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) acc[j] = 0.0f;

    for (uint32_t base = 0; base < blocks; base += kQ6kSegment) {
        const uint32_t take = stage_chunk<kQ8kBytes, kQ6kSegment, false>(
            tile.bytes, nullptr, encoded, base, input_stride_bytes, blocks, first, chunk);
        __syncthreads();
        if (row < rows) {
            const uint8_t* w = packed_row + static_cast<unsigned long long>(base) * kQ6kBytes;
            for (uint32_t k = 0; k < take; ++k) {
                Q6Weight fields;
                read_q6_weight(w, partial, &fields);
                const uint32_t* staged = window + k * kBlockWords;
#pragma unroll
                for (uint32_t j = 0; j < kBatchChunk; ++j) {
                    if (j < chunk) {
                        acc[j] = q6_fold(fields, staged + j * kRowWords, partial, acc[j]);
                    }
                }
                w += kQ6kBytes;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) {
        const float total = row_total(acc[j]);
        if (j < chunk && row < rows && partial == 0u) {
            output[static_cast<unsigned long long>(first + j) * output_stride_words + row] = total;
        }
    }
}

// The Q8_0 twin of the entry above: the same cells and staged pass, with one
// exact four-lane integer sum and one fused multiply-add per block per position.
extern "C" __global__ void daflash_prefill_proj_q8_v1(
    const uint8_t* weight, const uint8_t* encoded, float* output, uint32_t width, uint32_t rows,
    uint32_t batch, uint32_t input_stride_bytes, uint32_t output_stride_words) {
    __shared__ Q8ChunkTile tile;
    const uint32_t group = threadIdx.x % kPartialThreads;   // this thread's quant group
    const uint32_t row = blockIdx.x * kTreeRowsPerCta + threadIdx.x / kPartialThreads;
    const uint32_t at = kQ8_0Quants + 4u * group;
    const uint32_t blocks = width / kQ8_0Lanes;
    const uint32_t first = blockIdx.y * kBatchChunk;
    const uint32_t chunk = batch - first < kBatchChunk ? batch - first : kBatchChunk;
    const unsigned long long row_bytes = static_cast<unsigned long long>(blocks) * kQ8_0Bytes;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);

    float acc[kBatchChunk];
#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) acc[j] = 0.0f;

    for (uint32_t base = 0; base < blocks; base += kQ8Segment) {
        const uint32_t take = stage_chunk<kQ8_0Bytes, kQ8Segment, true>(
            tile.bytes, tile.scale, encoded, base, input_stride_bytes, blocks, first, chunk);
        __syncthreads();
        if (row < rows) {
            const uint8_t* w = packed_row + static_cast<unsigned long long>(base) * kQ8_0Bytes;
            for (uint32_t k = 0; k < take; ++k) {
                Q8Weight fields;
                read_q8_weight(w, at, &fields);
                const uint8_t* staged = tile.bytes + k * kQ8_0Bytes;
#pragma unroll
                for (uint32_t j = 0; j < kBatchChunk; ++j) {
                    if (j < chunk) {
                        acc[j] = q8_fold(fields, staged + j * kQ8Segment * kQ8_0Bytes, at,
                                         tile.scale[j * kQ8Segment + k], acc[j]);
                    }
                }
                w += kQ8_0Bytes;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) {
        const float total = row_total(acc[j]);
        if (j < chunk && row < rows && group == 0u) {
            output[static_cast<unsigned long long>(first + j) * output_stride_words + row] = total;
        }
    }
}

// ---------------------------------------------------------------------------
// F32 and BF16 chunk projections: the ordered cut, one warp per output row. The
// lane's weight value is loaded once per step and every position folds it into its
// own chain in the same step order, so a position's sequence of rounded products
// and rounded adds is exactly the single-row entry's.
// ---------------------------------------------------------------------------

extern "C" __global__ void daflash_prefill_proj_f32_v1(
    const uint8_t* weight, const uint8_t* encoded, float* output, uint32_t width, uint32_t rows,
    uint32_t batch, uint32_t input_stride_bytes, uint32_t output_stride_words) {
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
    const uint32_t row = blockIdx.x * kOrderedRowsPerCta + threadIdx.x / kWarp;
    const uint32_t first = blockIdx.y * kBatchChunk;
    const uint32_t chunk = batch - first < kBatchChunk ? batch - first : kBatchChunk;
    const unsigned long long row_bytes = static_cast<unsigned long long>(width) * 4u;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t body = width - width % kF32Step;

    float acc[kBatchChunk];
#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) acc[j] = 0.0f;

    if (row < rows) {
        for (uint32_t base = 0; base < body; base += kF32Step) {
            const uint32_t at = base + lane;
            const float w = __uint_as_float(le32(packed_row + 4ull * at));
#pragma unroll
            for (uint32_t j = 0; j < kBatchChunk; ++j) {
                if (j < chunk) {
                    const float* x = reinterpret_cast<const float*>(
                        encoded + static_cast<unsigned long long>(first + j) * input_stride_bytes);
                    acc[j] = __fmaf_rn(w, x[at], acc[j]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) {
        float total = f32_tree(acc[j]);
        if (j < chunk && row < rows && lane == 0u) {
            // The row's scalar remainder, each product rounded before it is added,
            // exactly as the single-row entry closes its row.
            const float* x = reinterpret_cast<const float*>(
                encoded + static_cast<unsigned long long>(first + j) * input_stride_bytes);
            for (uint32_t i = body; i < width; ++i) {
                total += __uint_as_float(le32(packed_row + 4ull * i)) * x[i];
            }
            output[static_cast<unsigned long long>(first + j) * output_stride_words + row] = total;
        }
    }
}

// The prepared-BF16 lane of the row dot: the top half of the f32 is the code unit
// and the low half is zero, so this is a shift and never a converting round.
__device__ __forceinline__ float bf16_expand(uint16_t code) {
    return __uint_as_float(static_cast<uint32_t>(code) << 16);
}

// One ordered 32-lane group, the reference's single ascending f32 chain: every
// product is one separate multiply of two exactly expanded lanes and every add
// folds exactly one rounded product into the running sum. This is the chain
// `daflash_qsa_proj_bf16_v1` walks; it is restated here because that entry's
// helpers live in the QSA image.
__device__ __forceinline__ void bf16_ordered_group(float weight, float activation, float* sum) {
#pragma unroll
    for (uint32_t i = 0; i < kWarp; ++i) {
        const float product =
            __fmul_rn(__shfl_sync(kFullWarp, weight, i), __shfl_sync(kFullWarp, activation, i));
        *sum = __fadd_rn(*sum, product);
    }
}

// The remainder group of a width that is not a multiple of the 32-lane step. The
// bound is uniform across the warp, and a lane past the end contributes a
// duplicate of the row's last value that this bound then never folds in.
__device__ __forceinline__ void bf16_ordered_remainder(float weight, float activation,
                                                      uint32_t count, float* sum) {
    for (uint32_t i = 0; i < count; ++i) {
        const float product =
            __fmul_rn(__shfl_sync(kFullWarp, weight, i), __shfl_sync(kFullWarp, activation, i));
        *sum = __fadd_rn(*sum, product);
    }
}

extern "C" __global__ void daflash_prefill_proj_bf16_v1(
    const uint8_t* weight, const uint8_t* encoded, float* output, uint32_t width, uint32_t rows,
    uint32_t batch, uint32_t input_stride_bytes, uint32_t output_stride_words) {
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
    const uint32_t row = blockIdx.x * kOrderedRowsPerCta + threadIdx.x / kWarp;
    const uint32_t first = blockIdx.y * kBatchChunk;
    const uint32_t chunk = batch - first < kBatchChunk ? batch - first : kBatchChunk;
    const unsigned long long row_bytes = static_cast<unsigned long long>(width) * 2u;
    const uint8_t* packed_row = weight + row_bytes * (row < rows ? row : 0u);
    const uint32_t body = width - width % kWarp;
    const uint32_t remainder = width - body;

    float sum[kBatchChunk];
#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) sum[j] = 0.0f;

    if (row < rows) {
        for (uint32_t base = 0; base < body; base += kWarp) {
            const uint32_t at = base + lane;
            const float w = bf16_expand(reinterpret_cast<const uint16_t*>(packed_row)[at]);
#pragma unroll
            for (uint32_t j = 0; j < kBatchChunk; ++j) {
                if (j < chunk) {
                    const uint16_t* a = reinterpret_cast<const uint16_t*>(
                        encoded + static_cast<unsigned long long>(first + j) * input_stride_bytes);
                    bf16_ordered_group(w, bf16_expand(a[at]), &sum[j]);
                }
            }
        }
        if (remainder != 0u) {
            // Only reachable for a width that is not a multiple of 32, and then
            // `width` is non-zero, so the clamp stays inside both spans. Every
            // position shares the lane's kept index; only its value differs.
            const uint32_t at = body + lane;
            const uint32_t kept = at < width ? at : width - 1u;
            const float w = bf16_expand(reinterpret_cast<const uint16_t*>(packed_row)[kept]);
#pragma unroll
            for (uint32_t j = 0; j < kBatchChunk; ++j) {
                if (j < chunk) {
                    const uint16_t* a = reinterpret_cast<const uint16_t*>(
                        encoded + static_cast<unsigned long long>(first + j) * input_stride_bytes);
                    bf16_ordered_remainder(w, bf16_expand(a[kept]), remainder, &sum[j]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0; j < kBatchChunk; ++j) {
        if (j < chunk && row < rows && lane == 0u) {
            output[static_cast<unsigned long long>(first + j) * output_stride_words + row] = sum[j];
        }
    }
}

}  // namespace gdn_proj

#endif  // DAFLASH_CUDA_GDN_PREFILL_CUH
