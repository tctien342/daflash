// KER-01 / MOD-05 Qwen4 single-row tail: the F32 arithmetic one decode step needs
// around the packed projections, for Qwen4-35B-A3B's fixed geometry.
//
// Source-only asset. Every span is caller-owned and every entry is one launch on
// the caller's stream: nothing here allocates, uploads, builds a context,
// validates a call or sequences a step. The packed projections are not repeated
// here - `qwen4_projection.cu` (`daflash_qwen4_*_mmvq_v1`, dense Q8_0 and the
// routed formats) runs them against the same F32 rows this file produces, and
// `iq4.cuh` decodes the IQ4_NL table rows.
//
// Ported from Basalt at commit 8471072 (`src/models/qwen4exp/kernels/`):
// `hc_fused.cu` (the hyper-connection read: grouped norm, gated stream mix,
// scaled injection), `native_router.cu` (softmax top-k selection),
// `native_moe.cu` (weighted fold with the shared expert) and
// `native_ple_postops.cu` (the PLE post-ops after the key/value projections).
// Basalt is MIT, Copyright (c) 2026 Jesús Gulfo, derived in part from Strata; the
// notice travels beside this file as `src/models/qwen4/LICENSE.basalt`. Basalt's
// persistent-CTA queues, TMA prefetch, 8-bit matrix copies, expert tiers and
// non-resident stores are not ported: one row on one card needs none of them, and
// its own comment records that the 8-bit copies change the bits.
//
// Cross-checked against llama.cpp 74e7f446 (`src/models/qwen4exp.cpp`), the golden
// this route is measured with:
//   * `hc_init`: the residual starts as `hc` identical copies of the embedding.
//   * `build_hc_mix`: the grouped RMS of each stream against the [n_embd, hc]
//     gamma, `lo` scaled by 1/hc and gated by SiLU, `mixed` the mean of
//     `xn * sigmoid(gate)`, and `inject` scaled by 1/hc then `2 * sigmoid`.
//   * `build_hc_combine`: `residual + block_out * (2 * sigmoid(inject))`.
//   * `build_moe_ffn`: softmax over all experts, stable top-k, renormalised by the
//     selected sum clamped from below at 6.103515625e-5 (the F16 minimum; this
//     pack sets no `expert_weights_norm_eps`, so that clamp is the one applied),
//     the experts summed in rank order, then the shared expert added once, scaled
//     by its own sigmoid gate.
//   * `build_ple`: grouped norms of the key and of the hidden streams, the
//     per-stream dot scaled by 1/sqrt(n_embd), `sign(s) * sqrt(max(|s|, 1e-6))`
//     (ggml's `sgn` is 0 at a signed zero, `op_sgn` in `ggml-cuda/unary.cu`)
//     through the sigmoid, the value broadcast over the streams, the grouped norm
//     of that, a depthwise causal conv of kernel 4 and dilation 3
//     (`out[c] = sum_k taps[k, c] * x[c, t - (3 - k) * 3]`, so nine tokens of
//     history), SiLU, and the sum into the residual streams.
//
// Numerics (--fmad=false --ftz=false): every product, add, divide and square root
// below is separately rounded; the only fused operations are the mix chain and the
// fold's second and later ranks, which write `__fmaf_rn` explicitly. `sigmoid` is
// `1 / (1 + expf(-x))` and `silu` is `x / (1 + expf(-x))`, the gates and the
// activation as the pinned references write them, with their f32 exponential and
// one division each. The grouped RMS sums the squares in an f32 block tree and
// takes `rsqrtf(mean + eps)` - the Basalt pin's chain, as llama.cpp's own CUDA
// norm is f32 too - rather than the f64 ordered mean of `src/cpu/hc.rs`; the two
// differ by about one ULP of the scale, and the 2048-wide mean scales by the exact
// reciprocal instead of dividing. Where the pinned graph materialises a mul before
// an add - the PLE gate's product, the fold's first rank, SiLU - this file does the
// same.
//
// Geometry, fixed for Qwen4-35B-A3B: hidden 2048, four hyper-connection streams
// (8192 wide), low rank 256, 256 experts with 8 selected, expert width 512, PLE
// history 9 and 4 taps over the same 8192 channels.
//
// Launch geometry is stated per entry below. Grids and blocks are exact: no entry
// has a tail, and no entry reads its own launch dimensions.

#include <cfloat>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "iq4.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This source cut targets sm_120 only"
#endif

namespace qwen4_tail {

using daflash_cuda_row::decode_iq4_nl;
using daflash_cuda_row::f16_to_f32;

constexpr uint32_t kWarp = 32;
constexpr uint32_t kThreads = 256;              // one block covers a 2048-value span
constexpr uint32_t kHidden = 2048;              // n_embd
constexpr uint32_t kStreams = 4;                // hyper-connection count
constexpr uint32_t kWide = kHidden * kStreams;  // one residual stream set
constexpr uint32_t kRank = 256;                 // hyper-connection low rank
constexpr uint32_t kExperts = 256;              // routed experts
constexpr uint32_t kSelected = 8;               // top-k ranks
constexpr uint32_t kExpertWidth = 512;          // one routed expert's width
constexpr uint32_t kHistory = 9;                // (conv kernel - 1) * dilation
constexpr uint32_t kTaps = 4;                   // PLE conv kernel
constexpr uint32_t kDilation = kHistory / (kTaps - 1u);  // 3

static_assert(kWide == 8192, "the wide residual is four 2048-wide streams");
static_assert(kHidden % kThreads == 0 && kWide % kThreads == 0,
              "one block must cover a stream and the wide span in whole steps");
static_assert(kExperts % kWarp == 0, "one warp must hold whole expert rows");
static_assert(kRank % kWarp == 0 && kRank < kHidden, "the rank block must fill one warp set");
static_assert(kExpertWidth % kThreads == 0, "the expert width must fill whole blocks");
static_assert(kDilation * (kTaps - 1u) == kHistory, "the taps must span the history");

// 1 / count, exact: four and 2048 are powers of two, so the reciprocal is exact
// and a multiply by it holds the bits of the division it replaces.
constexpr float kInvStreams = 1.0f / static_cast<float>(kStreams);
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
// 1 / sqrt(2048), rounded once, as the pinned graph's host-side scale is.
constexpr float kInvSqrtHidden = 0.022097086912079608f;

// 1 / (1 + exp(-x)): the exponential, the add and the divide each rounded once.
__device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// SiLU as both references evaluate it: `x / (1 + exp(-x))`, one division rather
// than a reciprocal times x, so the activation matches their bits.
__device__ __forceinline__ float silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

// The sum over all 32 lanes, every lane holding it afterwards.
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (uint32_t offset = kWarp / 2u; offset != 0u; offset >>= 1u) {
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// The whole 256-thread block's sum, every lane holding it afterwards: the warps'
// totals, then those eight in one lane tree.
__device__ __forceinline__ float block_sum(float value) {
    constexpr uint32_t kWarps = kThreads / kWarp;
    __shared__ float partials[kWarps];
    const uint32_t lane = threadIdx.x % kWarp;
    const float total = warp_sum(value);
    if (lane == 0u) partials[threadIdx.x / kWarp] = total;
    __syncthreads();
    return warp_sum(lane < kWarps ? partials[lane] : 0.0f);
}

// One 2048-value stream's grouped RMS and gamma: the input is staged before the
// scale, so the destination may alias the source.
__device__ __forceinline__ void grouped_norm(const float* values, const float* gamma, float eps,
                                             float* dest) {
    __shared__ float staged[kHidden];
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) staged[i] = values[i];
    __syncthreads();
    float squares = 0.0f;
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        squares = __fadd_rn(squares, __fmul_rn(staged[i], staged[i]));
    }
    const float mean = __fmul_rn(block_sum(squares), kInvHidden);
    const float scale = rsqrtf(__fadd_rn(mean, eps));
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        dest[i] = __fmul_rn(__fmul_rn(staged[i], scale), gamma[i]);
    }
}

// One F32 row of 2048 weights against one activation row: each lane walks the row
// from its own index, then the warp tree. Lane 0 holds the total. The router rows
// and the shared expert's gate row share it.
__device__ __forceinline__ float row_dot(const float* weight, const float* x, uint32_t lane) {
    float acc = 0.0f;
    for (uint32_t i = lane; i < kHidden; i += kWarp) {
        acc = __fmaf_rn(weight[i], x[i], acc);
    }
    return warp_sum(acc);
}

}  // namespace qwen4_tail

using namespace qwen4_tail;

// The residual's seed: `hc` identical copies of the embedding row (`hc_init`).
// Grid kStreams x block 256, one CTA per stream.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_hc_seed_v1(
    const float* __restrict__ emb, float* __restrict__ residual) {
    float* stream = residual + blockIdx.x * kHidden;
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) stream[i] = emb[i];
}

// A grouped norm, one launch per 8192-value tensor that needs it: a
// hyper-connection read's `xn`, and each of the PLE's three norms (projected key,
// hidden streams, gated value). Grid kStreams x block 256, one CTA per stream:
// `gamma` is the tensor's [2048, 4] weight, stream `c` at [c * 2048, +2048).
// The destination may alias the source.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_hc_norm_v1(
    const float* x, const float* __restrict__ gamma, float eps, float* xn) {
    const uint32_t at = blockIdx.x * kHidden;
    grouped_norm(x + at, gamma + at, eps, xn + at);
}

// The rank bottleneck's activation: `silu(down / hc)` over the kRank values, which
// the down projection leaves unscaled. 1 x block kRank (= 256).
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_hc_lo_v1(
    const float* __restrict__ down, float* __restrict__ lo) {
    lo[threadIdx.x] = silu(__fmul_rn(down[threadIdx.x], kInvStreams));
}

// The gated stream mix and the scatter weights. Grid kHidden / 256 x block 256.
// `mixed[d]` is the mean over the streams of `xn * sigmoid(gate)`, accumulated in
// stream order from +0; the first `hc` lanes also write `scatter[c]`, the
// `2 * sigmoid(inject / hc)` weight the half's block output is scattered with.
// A read without an injection - the head mixer - passes `inject` and `scatter` as
// null, and only `mixed` is written.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_hc_mix_v1(
    const float* __restrict__ xn, const float* __restrict__ gate,
    const float* __restrict__ inject, float* __restrict__ mixed,
    float* __restrict__ scatter) {
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t stream = 0; stream < kStreams; ++stream) {
        const uint32_t offset = stream * kHidden + at;
        acc = __fmaf_rn(xn[offset], sigmoid(gate[offset]), acc);
    }
    mixed[at] = __fmul_rn(acc, kInvStreams);
    if (scatter != nullptr && at < kStreams) {
        scatter[at] = __fmul_rn(2.0f, sigmoid(__fmul_rn(inject[at], kInvStreams)));
    }
}

// The block output written back into the residual streams (`build_hc_combine`):
// every stream adds the same `block_out` scaled by its own `scatter` weight, so a
// zero injection weight is a plain residual add. Grid kStreams x block 256.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_hc_scatter_v1(
    const float* __restrict__ block_out, const float* __restrict__ scatter,
    float* __restrict__ residual) {
    const float weight = scatter[blockIdx.x];
    float* stream = residual + blockIdx.x * kHidden;
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        stream[i] = __fadd_rn(stream[i], __fmul_rn(block_out[i], weight));
    }
}

// The token embedding: row `token` of the pack's IQ4_NL table as F32. A row is 2048
// values in 64 blocks of 18 bytes. Grid kHidden / 256 x block 256.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_embed_iq4nl_v1(
    const uint8_t* __restrict__ table, uint32_t token, float* __restrict__ out) {
    constexpr uint32_t kBlockValues = 32;  // IQ4_NL: 32 values in an 18-byte block
    constexpr uint32_t kBlockBytes = 18;
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;
    const uint8_t* row =
        table + static_cast<uint64_t>(token) * (kHidden / kBlockValues) * kBlockBytes;
    out[at] = decode_iq4_nl(row + (at / kBlockValues) * kBlockBytes, at % kBlockValues);
}

// The router's F32 projection: the kExperts expert rows of 2048 weights against
// `mixed`. Grid kExperts / 4 x block 128, one warp per expert row, lane 0 writing
// that row's logit.
extern "C" __global__ __launch_bounds__(4 * kWarp) void daflash_qwen4_router_f32_v1(
    const float* __restrict__ weight, const float* __restrict__ x,
    float* __restrict__ logits) {
    const uint32_t lane = threadIdx.x % kWarp;
    const uint32_t row = blockIdx.x * 4u + threadIdx.x / kWarp;
    const float total = row_dot(weight + static_cast<uint64_t>(row) * kHidden, x, lane);
    if (lane == 0u) logits[row] = total;
}

// The shared expert's own gate: the sigmoid of one F32 2048-value row against
// `mixed`, no router weight. 1 x block 128; the first warp computes it.
extern "C" __global__ __launch_bounds__(4 * kWarp) void daflash_qwen4_shared_gate_v1(
    const float* __restrict__ weight, const float* __restrict__ x,
    float* __restrict__ scale) {
    if (threadIdx.x >= kWarp) return;
    const float total = row_dot(weight, x, threadIdx.x);
    if (threadIdx.x == 0u) scale[0] = sigmoid(total);
}

// MoE selection over all kExperts logits: the softmax, then the kSelected largest
// probabilities with ties broken by the lower expert index, renormalised by their
// sum clamped from below at the F16 minimum the pinned router uses. 1 x block
// (32, 8): the first warp holds the 256 probabilities, kExperts / 32 per lane, and
// the other rows leave. `ids` is kSelected int32 on an aligned span.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_router_top8_v1(
    const float* __restrict__ logits, int32_t* __restrict__ ids,
    float* __restrict__ weights) {
    if (threadIdx.y != 0u) return;
    constexpr uint32_t kPerLane = kExperts / kWarp;  // 8
    constexpr float kDenominatorFloor = 6.103515625e-5f;
    const uint32_t lane = threadIdx.x;
    float values[kPerLane];
#pragma unroll
    for (uint32_t i = 0; i < kPerLane; ++i) values[i] = logits[lane + i * kWarp];

    float maximum = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < kPerLane; ++i) maximum = fmaxf(maximum, values[i]);
#pragma unroll
    for (uint32_t offset = kWarp / 2u; offset != 0u; offset >>= 1u) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kPerLane; ++i) {
        values[i] = expf(values[i] - maximum);
        sum = __fadd_rn(sum, values[i]);
    }
    const float reciprocal = __fdiv_rn(1.0f, warp_sum(sum));
#pragma unroll
    for (uint32_t i = 0; i < kPerLane; ++i) {
        values[i] = __fmul_rn(values[i], reciprocal);
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }

    // Each rank takes the largest probability left; on a tie the lower expert index
    // wins. The selected sum accumulates in the winning lane, as the pinned router
    // does, so several picks in one lane add in selection order.
    float selected = 0.0f;
    float selected_sum = 0.0f;
    for (uint32_t rank = 0; rank < kSelected; ++rank) {
        float best = values[0];
        uint32_t expert = lane;
#pragma unroll
        for (uint32_t i = 1; i < kPerLane; ++i) {
            if (values[i] > best) {
                best = values[i];
                expert = lane + i * kWarp;
            }
        }
#pragma unroll
        for (uint32_t offset = kWarp / 2u; offset != 0u; offset >>= 1u) {
            const float other = __shfl_xor_sync(0xffffffffu, best, offset);
            const uint32_t other_expert = __shfl_xor_sync(0xffffffffu, expert, offset);
            if (other > best || (other == best && other_expert < expert)) {
                best = other;
                expert = other_expert;
            }
        }
        if ((expert & (kWarp - 1u)) == lane) {
            values[expert / kWarp] = -INFINITY;
            ids[rank] = static_cast<int32_t>(expert);
            selected_sum = __fadd_rn(selected_sum, best);
        }
        if (rank == lane) selected = best;
    }
    const float denominator = fmaxf(warp_sum(selected_sum), kDenominatorFloor);
    if (lane < kSelected) {
        weights[lane] = __fmul_rn(selected, __fdiv_rn(1.0f, denominator));
    }
}

// The selection in the routed projection's own group record, so the expert IDs
// stay on the device: 5 u32 per rank - expert id, this rank's slot (token 0, so
// slot = rank), then three padding slots - which is the worklist
// daflash_qwen4_*_routed_v1 reads at group index `rank`. 1 x block 32; the first
// kSelected lanes each write one record.
extern "C" __global__ __launch_bounds__(kWarp) void daflash_qwen4_route_groups_v1(
    const int32_t* __restrict__ ids, uint32_t* __restrict__ groups) {
    constexpr uint32_t kSlots = 4;        // activation slots per routed group record
    constexpr uint32_t kPadding = 0xffffffffu;
    const uint32_t rank = threadIdx.x;
    if (rank >= kSelected) return;
    uint32_t* record = groups + rank * 5u;
    record[0] = static_cast<uint32_t>(ids[rank]);
    record[1] = rank;
#pragma unroll
    for (uint32_t slot = 2; slot < 1u + kSlots; ++slot) record[slot] = kPadding;
}

// SiLU(gate) * up over the kExpertWidth channels, in that order. Grid
// kExpertWidth / 256 x block 256.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_swiglu_512_v1(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out) {
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;
    out[at] = __fmul_rn(silu(gate[at]), up[at]);
}

// The routed fold: the kSelected ranks' down rows weighted and summed in rank
// order, then the shared expert added once. Grid kHidden / 256 x block 256.
// `parts` is kSelected rows of 2048 in rank order. Without a shared expert
// `shared` and `shared_scale` are both null; `shared` alone is an unscaled row.
// The first product rounds and later ranks fuse, as the pinned weighted reduction
// documents; the shared expert is neither weighted nor part of the fused chain.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_moe_fold_v1(
    const float* __restrict__ parts, const float* __restrict__ weights,
    const float* __restrict__ shared, const float* __restrict__ shared_scale,
    float* __restrict__ out) {
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;
    float sum = __fmul_rn(parts[at], weights[0]);
#pragma unroll
    for (uint32_t rank = 1; rank < kSelected; ++rank) {
        sum = __fmaf_rn(parts[rank * kHidden + at], weights[rank], sum);
    }
    if (shared != nullptr) {
        const float value =
            shared_scale == nullptr ? shared[at] : __fmul_rn(shared[at], shared_scale[0]);
        sum = __fadd_rn(sum, value);
    }
    out[at] = sum;
}

// The PLE gate of one row: the per-stream dot of the normalized key and query
// scaled by 1/sqrt(n_embd), the signed square root of its magnitude floored at
// 1e-6, and the sigmoid of that. Grid kStreams x block 256, one CTA per stream.
// Every thread's product is materialised before it is added, as the pinned
// SUM_ROWS + MUL pair does, so no product fuses into the chain.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_ple_gate_v1(
    const float* __restrict__ key, const float* __restrict__ query,
    float* __restrict__ gate) {
    const uint32_t at = blockIdx.x * kHidden;
    float partial = 0.0f;
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        partial = __fadd_rn(partial, __fmul_rn(key[at + i], query[at + i]));
    }
    const float scaled = __fmul_rn(kInvSqrtHidden, block_sum(partial));
    const float magnitude = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
    const float sign = static_cast<float>((scaled > 0.0f) - (scaled < 0.0f));
    if (threadIdx.x == 0u) gate[blockIdx.x] = sigmoid(__fmul_rn(sign, magnitude));
}

// The value projection broadcast over the streams and scaled by its stream's gate:
// `gated[c * 2048 + d] = value[d] * gate[c]`. Grid kWide / 256 x block 256.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_ple_gated_v1(
    const float* __restrict__ value, const float* __restrict__ gate,
    float* __restrict__ gated) {
    const uint32_t at = blockIdx.x * kThreads + threadIdx.x;
    gated[at] = __fmul_rn(value[at % kHidden], gate[at / kHidden]);
}

// The PLE depthwise causal conv (kernel 4, dilation 3), its activation and the sum
// into the residual streams, with the history advanced in the same pass: channel
// `c` keeps its last nine normalized values at `history[c * 9, +9)`, oldest first,
// so tap `k` reads `history[c * 9 + 3 * k]` and the last tap this step's
// normalized value. One thread owns a channel, so the read, the result and the
// shift need no second launch and no row of history leaves the device. Grid
// kWide / 256 x block 256; `result` may alias `hidden`, so neither is restrict.
extern "C" __global__ __launch_bounds__(kThreads) void daflash_qwen4_ple_conv_v1(
    const float* __restrict__ normalized, const uint16_t* __restrict__ taps,
    const float* hidden, const float* __restrict__ gated, float* __restrict__ history,
    float* result) {
    const uint32_t channel = blockIdx.x * kThreads + threadIdx.x;
    float* past = history + channel * kHistory;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        const float x = tap + 1u == kTaps ? normalized[channel] : past[tap * kDilation];
        const float weight = f16_to_f32(taps[channel * kTaps + tap]);
        const float term = __fmul_rn(x, weight);
        sum = tap == 0u ? term : __fadd_rn(sum, term);
    }
    const float activation = silu(sum);
    result[channel] = __fadd_rn(hidden[channel], __fadd_rn(gated[channel], activation));
    float kept[kHistory];
#pragma unroll
    for (uint32_t r = 1; r < kHistory; ++r) kept[r - 1u] = past[r];
    kept[kHistory - 1u] = normalized[channel];
#pragma unroll
    for (uint32_t r = 0; r < kHistory; ++r) past[r] = kept[r];
}
