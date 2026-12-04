// MOD-05 Qwen4-35B-A3B single-token state kernels: the GDN mixer and the
// sparse-attention (QSA) state path at Qwen4 widths, one token per launch.
// Nothing else lives here: no projection, no KV tier, no host path, no context.
// The owner launches these entries on its own stream with caller-owned device
// spans and reads the layer output itself (see "Caller contract" below).
//
// Ported from Basalt (`src/models/qwen4exp/kernels/`,
// commit 8471072;
// MIT, Copyright (c) 2026 Jesús Gulfo, derived in part from Strata; license text
// and the Strata notice at `src/models/qwen4/LICENSE.basalt`):
// `native_gdn.cu` (delta-rule step), `native_gdn_preprocess.cu` (conv+SiLU, L2
// norm, beta/gate activation, gated norm), `native_qsa.cu` (head norm, sigmoid
// gate), `native_rope.cu` (partial rotation, text-position form) and
// `qsa_decode_attn.cu` (selected-cell attention with a masked selection).
// Basalt adapted those in turn from llama.cpp `ggml/src/ggml-cuda/`
// (`gated_delta_net.cu`, `norm.cu`, `unary.cu`, `ssm-conv.cu`, `rope.cu`,
// `ggml/src/ggml-cpu/ops.cpp`), MIT, Copyright (c) 2023-2026 the ggml authors;
// that license text is `src/backends/cuda/expert_mmvq/LICENSE.ggml`.
//
// Corrected against the pinned reference build `74e7f4465` ("model: qwen4",
// llama.cpp #33626): `src/models/qwen4exp.cpp` `build_layer_attn_linear`,
// `build_qkvz`, `build_attn_qsa`, `src/models/delta-net-base.cpp`,
// `src/models/models.h` (`build_gdn_l2_norm`) and `ggml/src/ggml-cuda/
// gated_delta_net.cu`. The in-tree transcriptions `src/cpu/gdn.rs` and
// `src/cpu/qsa.rs` were the working oracle for every operation order, and
// `src/model/variants.rs` the geometry.
//
// Deliberate differences from the sources, all decided with the runner:
//   * State layout. The recurrent bank keeps this tree's committed layout
//     `(i, head, j)`, `state[(i * value_heads + head) * width + j]`, so the
//     owner's allocator and the CPU module describe one state. Basalt and the
//     pinned CUDA op store `(head, j, i)` transposed for a warp-per-column
//     register block. Only the arithmetic is ported: each thread owns one
//     output column `j` for a whole head, so a warp's 32 columns stay
//     contiguous and every `i` step is one coalesced row read.
//   * Double buffering. The delta entry reads `state` and writes a complete
//     `next_state`; the two spans must not overlap. The owner swaps after the
//     launch, so a failed launch cannot publish a half-written matrix.
//   * K/V residency. `k_pool`/`v_pool` are BF16, cell-major, as the MOD-05
//     numerical profile declares. Basalt's paged/streaming pool handles
//     (page table, `-1` pages, quantized modes) are not ported: the owner
//     resolves cells itself and this file reads a flat BF16 pool.
//   * Selection. This milestone qualifies at most 128 visible cells, where the
//     selection is the causal prefix and no block can be pruned, so the owner
//     passes that ordered list and nothing in this file ranks or pools blocks.
//     The masking stays the reference's: a sentinel cell and any cell at or past
//     the causal frontier contribute nothing. Streaming, block ranking and
//     top-K selection (CAC-07) are not carried here and are not claimed.
//   * Compile without `--use_fast_math`. Basalt builds these kernels with it to
//     match llama.cpp's CUDA backend; the reference logits here come from the
//     pinned CPU build, which keeps exact `expf`/`log1pf` and no
//     multiply-add contraction, so the owner builds with `--fmad=false
//     --ftz=false` and every rounding-sensitive op names its intrinsic.
//
// Caller contract:
//   * Every span is a positive number of F32 elements at 4-byte alignment
//     (`uint32_t` for a cell list, 2-byte for a BF16 pool), owned and alive
//     until the launch stream completes. No two spans overlap except where an
//     entry says in-place is allowed.
//   * Geometry is pinned to Qwen4-35B-A3B (`docs/qwen4.md`): GDN 16 key / 32
//     value heads of 128, 8,192 convolution channels, four taps; QSA 16 query /
//     2 KV heads of 256, rotation 64 of 256 at base 1e7, RMS epsilon 1e-6. Each
//     entry checks its own launch geometry, so a launch for another variant
//     writes nothing and sets `bad`.
//   * `bad` is one `uint32_t` the owner zeroes before the layer and reads after
//     the last launch. Bit 0 (`kNonFinite`) means a non-finite operand,
//     successor or output; bit 1 (`kIncomplete`) means a launch that did not
//     match the pinned geometry. Both are layer failures: retire the session,
//     never commit the bank.
//   * A non-finite layer output is the owner's other failure signal. These
//     entries propagate non-finite operands (an infinite `alpha` is legitimate
//     and stays finite through the softplus guard) and the owner must check the
//     output spans it consumes, as it does for the projection cut.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This private source cut targets sm_120 only"
#endif

namespace qwen4_state {

// ---------------------------------------------------------------------------
// Geometry. Qwen4-35B-A3B, one entry per width this file supports.
// ---------------------------------------------------------------------------

constexpr uint32_t kWidth = 128;             // GDN head width
constexpr uint32_t kKeyHeads = 16;           // GDN key/query heads
constexpr uint32_t kValueHeads = 32;         // GDN value heads and recurrent matrices
constexpr uint32_t kKernel = 4;              // convolution taps, newest input last
constexpr uint32_t kTaps = kKernel - 1;      // kept history columns
constexpr uint32_t kKeyDim = kKeyHeads * kWidth;    // 2,048
constexpr uint32_t kValueDim = kValueHeads * kWidth;  // 4,096
constexpr uint32_t kChannels = 2 * kKeyDim + kValueDim;  // 8,192
constexpr uint32_t kStateStride = kValueHeads * kWidth;
constexpr uint32_t kStateLen = kWidth * kStateStride;
constexpr uint32_t kNormRows = 2 * kKeyHeads;

constexpr uint32_t kHeads = 16;              // QSA query heads
constexpr uint32_t kKvHeads = 2;             // QSA KV heads
constexpr uint32_t kHeadWidth = 256;         // QSA key/value width
constexpr uint32_t kGroup = kHeads / kKvHeads;      // query heads per KV head
constexpr uint32_t kKvCellWords = kKvHeads * kHeadWidth;
constexpr uint32_t kRotate = 64;             // rotated slice of a 256-wide row
constexpr uint32_t kFusedRow = 2 * kHeadWidth;  // query|gate pair per head

// One CTA per GDN channel bank or head; one thread per column.
constexpr uint32_t kThreads = 128;
constexpr uint32_t kConvCtas = kChannels / kThreads;   // 64
constexpr uint32_t kHeadCtas = kValueHeads;            // 32
// QSA entries: one CTA per row or head, one thread per column.
constexpr uint32_t kNormThreads = 256;
constexpr uint32_t kPairs = kRotate / 2;     // rotation pairs, one thread each

// The reference's softplus guard: above it `log1p(exp(x))` adds nothing but can
// overflow, so the value passes through unchanged.
constexpr float kSoftplusThreshold = 20.0f;
// The selected-cell ceiling of one attention launch: 4,096 u32 cells and the
// 16 KiB of shared scores it implies.
constexpr uint32_t kMaxCells = 4096;

constexpr uint32_t kNonFinite = 1u;
constexpr uint32_t kIncomplete = 2u;

static_assert(kKeyDim == 2048 && kValueDim == 4096 && kChannels == 8192);
static_assert(kStateLen == 524288 && kStateStride == 4096);
static_assert(kConvCtas * kThreads == kChannels && kConvCtas == 64);
static_assert(kNormRows <= kConvCtas && kNormRows == 32);
static_assert(kHeadCtas * kThreads == kValueDim && kHeadCtas == 32);
static_assert(kGroup == 8 && kKvCellWords == 512 && kFusedRow == 512);
static_assert(kRotate <= kHeadWidth && kPairs == 32);
static_assert(kKernel == 4 && kTaps == 3);
static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4 && sizeof(__nv_bfloat16) == 2);

// NaN fails both bounds and an infinity fails one, so this rejects exactly the
// values the CPU modules' `is_finite` refuses without depending on a math macro.
__device__ __forceinline__ bool finite(float x) { return x >= -FLT_MAX && x <= FLT_MAX; }

// A launch that does not match the pinned geometry cannot be repaired inside the
// kernel: report it from one thread so the owner retires the layer instead of
// reading a half-written bank.
__device__ __forceinline__ void incomplete(uint32_t* bad) {
    if (threadIdx.x == 0 && blockIdx.x == 0) atomicOr(bad, kIncomplete);
}

__device__ __forceinline__ void flag_non_finite(uint32_t* bad) { atomicOr(bad, kNonFinite); }

// One CTA per row or head, one thread per column, no extra dimensions.
__device__ __forceinline__ bool pinned(uint32_t ctas, uint32_t threads) {
    return gridDim.x == ctas && gridDim.y == 1 && gridDim.z == 1 && blockDim.x == threads &&
           blockDim.y == 1 && blockDim.z == 1;
}

// A runtime row count: the grid must agree with the count the entry was given.
__device__ __forceinline__ bool rows_match(uint32_t rows, uint32_t threads) {
    return rows != 0 && gridDim.x == rows && gridDim.y == 1 && gridDim.z == 1 &&
           blockDim.x == threads && blockDim.y == 1 && blockDim.z == 1;
}

__device__ __forceinline__ float softplus(float x) {
    return x > kSoftplusThreshold ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// The graph's SiLU, on the whole packed convolution output before the q|k|v
// split.
__device__ __forceinline__ float silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

// `1 / sqrt(width)` as the reference computes it in f32: the readout scale of
// the delta rule and the second rounding step of the GDN L2 norm.
__device__ __forceinline__ float inverse_root(uint32_t width) {
    return __fdiv_rn(1.0f, sqrtf(static_cast<float>(width)));
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 value) { return __bfloat162float(value); }

// All three reductions close their barrier AFTER the result is read into a
// register. A caller may reuse the same scratch for its next reduction (the
// attention score loop does), and the barrier of the last tree step only
// protects the writes: without the trailing barrier a lagging warp could still
// be reading scratch[0] while a leading warp overwrites the whole array.
//
// ggml's RMS norm rounds the reduction to f32 before eps is added, and its
// reductions accumulate in double, so the mean is a double tree down to one f32.
__device__ __forceinline__ double block_sum_double(double value, double* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t step = blockDim.x >> 1; step != 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
        __syncthreads();
    }
    const double result = scratch[0];
    __syncthreads();
    return result;
}

// The f32 tree the pinned CUDA kernels use for a dot product, a sum of weights
// and a maximum. The result is broadcast to every thread.
__device__ __forceinline__ float block_sum_float(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t step = blockDim.x >> 1; step != 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] = __fadd_rn(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_max_float(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t step = blockDim.x >> 1; step != 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

// ---------------------------------------------------------------------------
// GDN mixer.
// ---------------------------------------------------------------------------

// Depthwise causal convolution plus SiLU over the packed channels, with the
// successor history. Grid 64 x 128: one thread per channel.
//
// Tap 0 reads the OLDEST kept history column and the new input is tap
// `kernel - 1`, as `ggml_ssm_conv` does. The successor drops the oldest column
// and appends the new input, so the history stays newest-last.
static __device__ __forceinline__ float gdn_conv_channel(const float* qkv, const float* history,
                                                         const float* filter, float* next_history,
                                                         uint32_t* bad) {
    const uint32_t channel = blockIdx.x * kThreads + threadIdx.x;
    const float* const weights = filter + channel * kKernel;
    const float* const kept = history + channel * kTaps;
    const float input = qkv[channel];

    float taps[kTaps];
    float sum = 0.0f;
    bool ok = finite(input);
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        taps[tap] = kept[tap];
        ok = ok && finite(taps[tap]) && finite(weights[tap]);
        sum = __fadd_rn(sum, __fmul_rn(taps[tap], weights[tap]));
    }
    ok = ok && finite(weights[kTaps]);
    sum = __fadd_rn(sum, __fmul_rn(input, weights[kTaps]));

    // Built in registers first so the successor is checked before it is stored.
    float successor[kTaps];
    for (uint32_t tap = 0; tap + 1 < kTaps; ++tap) successor[tap] = taps[tap + 1];
    successor[kTaps - 1] = input;
    const float activated_value = silu(sum);
    for (uint32_t tap = 0; tap < kTaps; ++tap) {
        ok = ok && finite(successor[tap]);
        next_history[channel * kTaps + tap] = successor[tap];
    }
    if (!ok || !finite(activated_value)) flag_non_finite(bad);
    return activated_value;
}

// `build_gdn_l2_norm` in place over the q and k heads: `rms_norm(x, eps/n) *
// 1/sqrt(n)`. Grid 32 x 128: one CTA per 128-wide head row, one thread per
// column.
//
// The eps is absolute on the SQUARED norm, never on the mean, and the two
// scalings stay separate because the reference rounds twice.
static __device__ __forceinline__ float gdn_normalise(float x, float eps, uint32_t* bad) {
    using namespace qwen4_state;
    __shared__ double squares[kThreads];
    const double total = block_sum_double(static_cast<double>(__fmul_rn(x, x)), squares);
    const float mean = static_cast<float>(total / static_cast<double>(kWidth));
    const float eps_over_width = __fdiv_rn(eps, static_cast<float>(kWidth));
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps_over_width)));
    const float normalised = __fmul_rn(__fmul_rn(x, scale), inverse_root(kWidth));

    if (!finite(x) || !finite(mean) || !finite(normalised)) flag_non_finite(bad);
    return normalised;
}

// The whole GDN pre-recurrence stage in one launch: convolution over the packed
// channels, then the L2 norm of the q and k heads. The first 32 CTAs own one full
// q or k head each, so they reuse their own block reduction; the value CTAs skip
// it. This is the only convolution entry: no caller wants the raw conv output.
extern "C" __global__ void daflash_qwen4_gdn_conv_l2_v1(const float* qkv, const float* history,
                                                        const float* filter, float* next_history,
                                                        float* activated, float eps, uint32_t* bad) {
    using namespace qwen4_state;
    static_assert(kWidth == kThreads, "one convolution CTA per head row");
    if (!pinned(kConvCtas, kThreads)) {
        incomplete(bad);
        return;
    }
    float x = gdn_conv_channel(qkv, history, filter, next_history, bad);
    if (blockIdx.x < kNormRows) x = gdn_normalise(x, eps, bad);
    activated[blockIdx.x * kThreads + threadIdx.x] = x;
}

// The delta rule: decay the head's matrix, write `k (x) (v - S^T k) * beta` into
// it, then read it out through q. Grid 32 x 128: one CTA per value head, one
// thread per output column j, so a warp's columns are contiguous and each `i`
// step is one coalesced 512-byte transaction.
//
// `beta_alpha` is the fused `ssm_beta_alpha` projection row: `beta` occupies the
// first `kValueHeads` values and `alpha` the next, which is the reference's
// `ggml_view_4d`/`ggml_view_3d` pair over one matmul. Value head h reads the
// beta at h and the alpha at kValueHeads + h.
//
// `state` is read only and `next_state` is written in full; the ABI forbids
// overlap between them. The decayed column is left in `next_state` by the first
// pass and read back by the second, which keeps a 128-value column out of
// registers and shared memory.
extern "C" __global__ void daflash_qwen4_gdn_delta_v1(const float* activated, const float* beta_alpha,
                                                      const float* dt, const float* ssm_a,
                                                      const float* state, float* next_state,
                                                      float* readout, uint32_t* bad) {
    using namespace qwen4_state;
    if (!pinned(kHeadCtas, kThreads)) {
        incomplete(bad);
        return;
    }
    const uint32_t head = blockIdx.x;
    // Value head h reads key/query head h % key_heads, as `fastmodulo` does in
    // the pinned op once q and k are repeated over the value heads.
    const uint32_t source = head % kKeyHeads;
    const float* const q_row = activated + source * kWidth;
    const float* const k_row = activated + kKeyDim + source * kWidth;
    const float v = activated[2 * kKeyDim + head * kWidth + threadIdx.x];

    const float alpha_h = beta_alpha[kValueHeads + head];
    const float dt_h = dt[head];
    const float a_h = ssm_a[head];
    const float beta_h = beta_alpha[head];
    const float decay = expf(__fmul_rn(softplus(__fadd_rn(alpha_h, dt_h)), a_h));
    const float gain = sigmoid(beta_h);
    const size_t column = static_cast<size_t>(head) * kWidth + threadIdx.x;

    bool ok = finite(alpha_h) && finite(dt_h) && finite(a_h) && finite(beta_h) &&
              finite(decay) && finite(gain) && finite(v);

    // Decay the whole column, and contract it against k on the way: every
    // element is multiplied by the decay exactly once, which is what makes
    // per-column work identical to the reference's row-major decay pass.
    float contraction = 0.0f;
    for (uint32_t i = 0; i < kWidth; ++i) {
        const size_t at = column + static_cast<size_t>(i) * kStateStride;
        const float decayed = __fmul_rn(state[at], decay);
        next_state[at] = decayed;
        contraction = __fadd_rn(contraction, __fmul_rn(decayed, k_row[i]));
    }
    const float delta = __fmul_rn(__fsub_rn(v, contraction), gain);

    // Rank-1 update of the same column, then the readout of the updated column.
    float dot = 0.0f;
    for (uint32_t i = 0; i < kWidth; ++i) {
        const size_t at = column + static_cast<size_t>(i) * kStateStride;
        const float updated = __fadd_rn(next_state[at], __fmul_rn(k_row[i], delta));
        next_state[at] = updated;
        dot = __fadd_rn(dot, __fmul_rn(updated, q_row[i]));
        ok = ok && finite(updated);
    }
    const float scaled = __fmul_rn(dot, inverse_root(kWidth));

    readout[head * kWidth + threadIdx.x] = scaled;
    if (!ok || !finite(contraction) || !finite(delta) || !finite(scaled)) flag_non_finite(bad);
}

// The closing norm: `rms_norm(readout, eps) * ssm_norm * sigmoid(z)`. Grid 32 x
// 128: one CTA per value head, one thread per column.
//
// The mean is rounded to f32 before eps is added and the three multiplies stay
// separate, matching the reference's `ggml_compute_forward_rms_norm_f32` order.
// `z` is the gate half of the fused `attn_qkv_gate` projection: the qkv block is
// `kChannels` wide and z follows it, so the owner passes `qkv_gate + kChannels`.
extern "C" __global__ void daflash_qwen4_gdn_norm_gate_v1(const float* readout, const float* z,
                                                          const float* norm, float eps, float* gated,
                                                          uint32_t* bad) {
    using namespace qwen4_state;
    if (!pinned(kHeadCtas, kThreads)) {
        incomplete(bad);
        return;
    }
    const uint32_t at = blockIdx.x * kWidth + threadIdx.x;
    const float value = readout[at];

    __shared__ double squares[kThreads];
    const double total = block_sum_double(static_cast<double>(__fmul_rn(value, value)), squares);
    const float mean = static_cast<float>(total / static_cast<double>(kWidth));
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
    const float gamma = norm[threadIdx.x];
    const float gate = z[at];
    const float gated_value = __fmul_rn(__fmul_rn(__fmul_rn(value, scale), gamma), sigmoid(gate));

    gated[at] = gated_value;
    if (!finite(value) || !finite(mean) || !finite(gamma) || !finite(gate) || !finite(gated_value))
        flag_non_finite(bad);
}

// ---------------------------------------------------------------------------
// QSA state path.
// ---------------------------------------------------------------------------

// Weighted RMS norm over `rows` rows of `width`, read with `in_stride` and
// written tightly packed. One CTA per row, one thread per column (threads beyond
// the width contribute zero to the reduction).
//
// Two callers, both of them QSA head rows: the query rows of the fused
// query|gate projection (`in_stride` = the row pair, 512) and the key rows
// (`in_stride` = 256, `in` may alias `out`). `eps` is added to the mean.
extern "C" __global__ void daflash_qwen4_qsa_rms_norm_v1(const float* in, const float* gamma,
                                                         float* out, uint32_t rows, uint32_t width,
                                                         uint32_t in_stride, float eps,
                                                         uint32_t* bad) {
    using namespace qwen4_state;
    if (!rows_match(rows, kNormThreads) || width == 0 || width > kNormThreads ||
        in_stride < width) {
        incomplete(bad);
        return;
    }
    const uint32_t row = blockIdx.x;
    const float* const source = in + static_cast<size_t>(row) * in_stride;
    float* const destination = out + static_cast<size_t>(row) * width;

    float value = 0.0f;
    double squares = 0.0;
    for (uint32_t col = threadIdx.x; col < width; col += kNormThreads) {
        value = source[col];
        squares += static_cast<double>(__fmul_rn(value, value));
    }
    __shared__ double reduced[kNormThreads];
    const double total = block_sum_double(squares, reduced);
    const float mean = static_cast<float>(total / static_cast<double>(width));
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));

    bool ok = finite(mean) && finite(scale);
    for (uint32_t col = threadIdx.x; col < width; col += kNormThreads) {
        const float x = source[col];
        const float gamma_col = gamma[col];
        const float normalised = __fmul_rn(__fmul_rn(x, scale), gamma_col);
        destination[col] = normalised;
        ok = ok && finite(x) && finite(gamma_col) && finite(normalised);
    }
    if (!ok) flag_non_finite(bad);
}

// Partial rotation, split-half pairs `(i, i + rotate/2)`, pair `i` turning by
// `position * base^(-2i/rotate)`, in place over `rows` rows of `width`. Grid
// `rows` x 32: one thread per pair, so only the rotated slice is touched and the
// remaining columns of a 256-wide QSA row pass through.
//
// The angle follows the reference's f32 recurrence: `theta_scale = base^(-2/
// rotate)` once, then the angle of a pair is the previous one times
// `theta_scale`, so a step's rotation matches the kernels that produced the
// pinned logits. Text-only positions are equal in all three IMRoPE sections
// (11/11/10 of the 32 pairs, fourth section empty), so section routing reduces
// to this one position; `src/cpu/qsa.rs` `imrope` documents that reduction.
extern "C" __global__ void daflash_qwen4_qsa_rope_v1(float* rows, uint32_t rows_count, uint32_t width,
                                                     uint32_t rotate, float base, uint32_t position,
                                                     uint32_t* bad) {
    using namespace qwen4_state;
    if (!rows_match(rows_count, kPairs) || width < rotate || rotate != kRotate ||
        !finite(base) || base <= 0.0f) {
        incomplete(bad);
        return;
    }
    const uint32_t row = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    float* const values = rows + static_cast<size_t>(row) * width;

    const float theta_scale = powf(base, __fdiv_rn(-2.0f, static_cast<float>(rotate)));
    float theta = static_cast<float>(position);
    for (uint32_t i = 0; i < pair; ++i) theta = __fmul_rn(theta, theta_scale);

    float sin_value = 0.0f, cos_value = 0.0f;
    sincosf(theta, &sin_value, &cos_value);
    const float a = values[pair];
    const float b = values[pair + rotate / 2];
    values[pair] = __fsub_rn(__fmul_rn(a, cos_value), __fmul_rn(b, sin_value));
    values[pair + rotate / 2] = __fadd_rn(__fmul_rn(a, sin_value), __fmul_rn(b, cos_value));
    if (!finite(theta) || !finite(cos_value) || !finite(sin_value) || !finite(a) || !finite(b))
        flag_non_finite(bad);
}

// Append one token's key and value rows to the BF16 pool at `cell`. Grid 2 x
// 256: one CTA per KV head, one thread per column.
//
// The pool is cell-major, `pool[(cell * kv_heads + head) * width + col]`, so a
// cell is one contiguous 1 KiB block per head bank. Rounding to BF16 is
// round-to-nearest-even, the same conversion `ggml_cpy` uses for this profile;
// it is the declared loss of the route, not an optimisation.
extern "C" __global__ void daflash_qwen4_qsa_append_v1(const float* key, const float* value,
                                                       __nv_bfloat16* k_pool, __nv_bfloat16* v_pool,
                                                       uint32_t cell, uint32_t* bad) {
    using namespace qwen4_state;
    if (!pinned(kKvHeads, kHeadWidth)) {
        incomplete(bad);
        return;
    }
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const size_t at = static_cast<size_t>(cell) * kKvCellWords + head * kHeadWidth + col;
    const size_t row = static_cast<size_t>(head) * kHeadWidth + col;
    const float key_value = key[row];
    const float value_value = value[row];
    const __nv_bfloat16 key_bf16 = __float2bfloat16_rn(key_value);
    const __nv_bfloat16 value_bf16 = __float2bfloat16_rn(value_value);
    k_pool[at] = key_bf16;
    v_pool[at] = value_bf16;
    // A finite F32 above the BF16 range would round to an infinity here, so the
    // stored value is read back rather than assumed: the pool is the route's
    // declared lossy tier, not a lossy cast nobody looked at.
    if (!finite(key_value) || !finite(value_value) || !finite(bf16_to_f32(key_bf16)) ||
        !finite(bf16_to_f32(value_bf16))) {
        flag_non_finite(bad);
    }
}

// Dense grouped-query attention over the kept cells, for one token. Grid 16 x
// 256: one CTA per query head, one thread per column.
//
// `cells` is the owner's ordered, strictly ascending selection ending with this
// cell; at the lengths this milestone qualifies it is the causal prefix. A slot
// at or above `live` is a sentinel (the reference's `n_kv` dump row) and
// contributes nothing; so does a slot at or past `visible`, the causal
// frontier, which is what makes this a masked causal step. Scores are formed
// first, exactly as the reference does, then a single softmax over the kept
// slots and the value sum, so no online rescaling moves a weight.
//
// Query head h reads KV head h / group, the reference's head map. Scale is
// 1/sqrt(width), and the constant 1/sqrt(256) = 0.0625 is exact.
extern "C" __global__ void daflash_qwen4_qsa_attn_v1(const float* query, const __nv_bfloat16* k_pool,
                                                     const __nv_bfloat16* v_pool,
                                                     const uint32_t* cells, uint32_t n_cells,
                                                     uint32_t live, uint32_t visible, float* context,
                                                     uint32_t* bad) {
    using namespace qwen4_state;
    if (gridDim.x != kHeads || gridDim.y != 1 || gridDim.z != 1 || blockDim.x != kHeadWidth ||
        blockDim.y != 1 || blockDim.z != 1 || n_cells == 0 || n_cells > kMaxCells || live == 0 ||
        visible == 0) {
        incomplete(bad);
        return;
    }
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t kv = head / kGroup;

    __shared__ float query_row[kHeadWidth];
    __shared__ float scores[kMaxCells];
    __shared__ float scratch[kNormThreads];

    query_row[col] = query[head * kHeadWidth + col];
    __syncthreads();

    // Scores: one coalesced BF16 row read per slot, then a block-wide sum. A
    // masked slot is never read, so a sentinel cell needs no backing in the pool;
    // the mask is uniform over the CTA because it depends on the cell only.
    const float q = query_row[col];
    const uint32_t frontier = visible < live ? visible : live;
    for (uint32_t slot = 0; slot < n_cells; ++slot) {
        const uint32_t cell = cells[slot];
        const bool kept = cell < frontier;
        const float partial = kept ? __fmul_rn(q, bf16_to_f32(k_pool[static_cast<size_t>(cell) * kKvCellWords +
                                                                kv * kHeadWidth + col]))
                                   : 0.0f;
        const float dot = block_sum_float(partial, scratch);
        if (threadIdx.x == 0) {
            scores[slot] = kept ? __fmul_rn(dot, inverse_root(kHeadWidth)) : -INFINITY;
        }
        __syncthreads();
    }

    // One softmax over the kept slots.
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    for (uint32_t slot = threadIdx.x; slot < n_cells; slot += kHeadWidth) {
        local_max = fmaxf(local_max, scores[slot]);
    }
    const float top = block_max_float(local_max, scratch);
    for (uint32_t slot = threadIdx.x; slot < n_cells; slot += kHeadWidth) {
        const float weight = scores[slot] == -INFINITY ? 0.0f : expf(__fsub_rn(scores[slot], top));
        scores[slot] = weight;
        local_sum = __fadd_rn(local_sum, weight);
    }
    // An all-masked row has no context to report: the reference divides by a zero
    // weight sum. That is a failure signal here, not a zero context, so the row is
    // zeroed and the trivially unusable result is flagged.
    const float total = block_sum_float(local_sum, scratch);
    if (!(total > 0.0f) || !finite(total) || !finite(top)) {
        flag_non_finite(bad);
        context[head * kHeadWidth + col] = 0.0f;
        return;
    }
    const float inverse_total = __fdiv_rn(1.0f, total);

    // Value accumulation, in the selection's own order. A masked slot carries a
    // zero weight and is skipped, so a sentinel cell is never read from the pool.
    float acc = 0.0f;
    for (uint32_t slot = 0; slot < n_cells; ++slot) {
        const float weight = __fmul_rn(scores[slot], inverse_total);
        if (weight == 0.0f) continue;
        const uint32_t cell = cells[slot];
        const float value = bf16_to_f32(v_pool[static_cast<size_t>(cell) * kKvCellWords + kv * kHeadWidth + col]);
        acc = __fadd_rn(acc, __fmul_rn(weight, value));
    }
    context[head * kHeadWidth + col] = acc;
    if (!finite(acc)) flag_non_finite(bad);
}

// The sigmoid output gate: `context * sigmoid(gate)` where the gate is the
// second half of each query head's fused query|gate row. Grid 16 x 256.
extern "C" __global__ void daflash_qwen4_qsa_gate_v1(const float* context, const float* q_gate,
                                                     float* out, uint32_t* bad) {
    using namespace qwen4_state;
    if (!pinned(kHeads, kHeadWidth)) {
        incomplete(bad);
        return;
    }
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t at = head * kHeadWidth + col;
    const float gate = q_gate[head * kFusedRow + kHeadWidth + col];
    const float gated = __fmul_rn(context[at], sigmoid(gate));
    out[at] = gated;
    if (!finite(context[at]) || !finite(gate) || !finite(gated)) flag_non_finite(bad);
}

}  // namespace qwen4_state
