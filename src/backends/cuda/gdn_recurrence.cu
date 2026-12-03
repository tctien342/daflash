// KER-03 private source cut: the pinned-shape GDN recurrence for one token.
// No host or runtime path; the Rust owner stages operands, launches the four
// entries in order (conv, l2, delta, gate) on the legacy stream and reads `bad`
// before committing the successor state.
//
// Geometry is the pinned pack of API.md v1: per-head width 128, 16 key heads,
// 48 value heads, convolution kernel 4 keeping three history columns. Each entry
// pins its own grid, because a smaller launch would leave part of an output bank
// unwritten and `bad` is the only status channel this ABI has.
//
// Numeric contract. `src/cpu/gdn.rs` is the reference and this cut follows its
// operation order, because op order is rounding order:
//
// * every product and partial sum stays f32 in the reference's order, with the
//   rounding forced by the __f*_rn intrinsics so that `--fmad=false` is not the
//   only thing keeping a multiply-add unfused;
// * the L2 and RMS reductions accumulate the f32 squares in f64 and round the
//   mean to f32 BEFORE the epsilon is added, as the reference's `ggml_float`
//   reductions do;
// * the recurrent state keeps the CPU module's committed layout `(i, head, j)`,
//   `state[(i*48 + h)*128 + j]`, so a port needs no transposition;
// * the decay multiplies the column before the rank-1 update, and the readout
//   reads the column after it;
// * a non-finite operand, successor value or output sets bit 0 of `bad`; an
//   incomplete launch sets bit 1. Either is a failure for the owner; the two bits
//   differ only to make the diagnosis cheaper.
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This private source cut targets sm_120 only"
#endif

// The owner includes this source into one translation unit with the packed
// projection cut, so everything but the entries is scoped: an unnamed namespace
// would collide with that cut's helpers instead of staying private.
namespace gdn_rec {

// Pinned geometry. The lengths below are element counts of the banks API.md v1
// names, so a caller that disagrees with them is caught by the grid pin.
constexpr uint32_t kWidth = 128;
constexpr uint32_t kKeyHeads = 16;
constexpr uint32_t kValueHeads = 48;
constexpr uint32_t kKernel = 4;
constexpr uint32_t kTaps = kKernel - 1;
constexpr uint32_t kKeyDim = kKeyHeads * kWidth;
constexpr uint32_t kValueDim = kValueHeads * kWidth;
constexpr uint32_t kChannels = 2 * kKeyDim + kValueDim;
// Floats between two `i` rows of one head's matrix, and between two heads.
constexpr uint32_t kStateStride = kValueHeads * kWidth;
constexpr uint32_t kStateLen = kWidth * kStateStride;
// L2 covers the packed q and k blocks only; v is not normalised.
constexpr uint32_t kNormRows = 2 * kKeyHeads;

constexpr uint32_t kThreads = 128;
constexpr uint32_t kConvCtas = kChannels / kThreads;
constexpr uint32_t kNormCtas = kNormRows;
constexpr uint32_t kHeadCtas = kValueHeads;

// The reference's softplus guard: above it log1p(exp(x)) adds nothing and can
// overflow, so the value passes through unchanged.
constexpr float kSoftplusThreshold = 20.0f;

constexpr uint32_t kNonFinite = 1u;
constexpr uint32_t kIncomplete = 2u;

static_assert(kKeyDim == 2048 && kValueDim == 6144 && kChannels == 10240);
static_assert(kStateLen == 786432 && kStateStride == 6144);
static_assert(kConvCtas * kThreads == kChannels && kConvCtas == 80);
static_assert(kNormCtas * kThreads == 2 * kKeyDim && kNormCtas == 32);
static_assert(kHeadCtas * kThreads == kValueDim && kHeadCtas == 48);
static_assert(kTaps == 3 && kKernel == 4);
static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4);

// NaN fails both bounds and an infinity fails one, so this rejects exactly the
// values the reference's `is_finite` refuses without depending on a math macro.
__device__ __forceinline__ bool finite(float x) { return x >= -FLT_MAX && x <= FLT_MAX; }

// The pinned launch: one CTA per row or head, one thread per column. Every entry
// is entered uniformly, so the early return below is not a divergent barrier.
__device__ __forceinline__ bool pinned(uint32_t ctas) {
    return gridDim.x == ctas && gridDim.y == 1 && gridDim.z == 1 && blockDim.x == kThreads &&
           blockDim.y == 1 && blockDim.z == 1;
}

// A short launch cannot be repaired inside the kernel: report it from one thread
// so the owner retires the layer instead of reading a half-written bank.
__device__ __forceinline__ void incomplete(uint32_t* bad) {
    if (threadIdx.x == 0 && blockIdx.x == 0) atomicOr(bad, kIncomplete);
}

__device__ __forceinline__ void flag_non_finite(uint32_t* bad) { atomicOr(bad, kNonFinite); }

__device__ __forceinline__ float softplus(float x) {
    return x > kSoftplusThreshold ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// The graph's SiLU, on the whole packed conv output before the q|k|v split.
__device__ __forceinline__ float silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

// `1 / sqrt(width)` as the reference computes it in f32: the readout scale of the
// delta rule and the second rounding step of the L2 norm.
__device__ __forceinline__ float inverse_root(uint32_t width) {
    return __fdiv_rn(1.0f, sqrtf(static_cast<float>(width)));
}

// The reduction order inside a row is not observable at f64 precision, but the
// width is, so the tree is a plain halving over the block's own shared row.
__device__ __forceinline__ double block_sum_double(double value, double* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t step = blockDim.x >> 1; step != 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
        __syncthreads();
    }
    return scratch[0];
}

}  // namespace gdn_rec

// Depthwise causal convolution plus SiLU over the packed channels, with the
// successor history. Grid 80 x 128: one thread per channel.
//
// Tap 0 reads the OLDEST kept history column and the new input is tap
// `kernel - 1`, as the reference's conv step does. The successor drops the oldest
// column and appends the new input, so the history stays newest-last.
static __device__ __forceinline__ float gdn_conv_channel(const float* qkv, const float* history,
                                                         const float* filter, float* next_history,
                                                         uint32_t* bad) {
    using namespace gdn_rec;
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

extern "C" __global__ void daflash_gdn_conv_v1(const float* qkv, const float* history,
                                               const float* filter, float* next_history,
                                               float* activated, uint32_t* bad) {
    using namespace gdn_rec;
    if (!pinned(kConvCtas)) {
        incomplete(bad);
        return;
    }
    activated[blockIdx.x * kThreads + threadIdx.x] =
        gdn_conv_channel(qkv, history, filter, next_history, bad);
}

// `build_gdn_l2_norm` in place over the q and k heads: `rms_norm(x, eps/n) *
// 1/sqrt(n)`. Grid 32 x 128: one CTA per 128-wide head row, one thread per column.
//
// The eps is absolute on the SQUARED norm, never on the mean, and the two scalings
// stay separate because the reference rounds twice. v follows k in `activated` and
// is left untouched.
static __device__ __forceinline__ float gdn_normalise(float x, float eps, uint32_t* bad) {
    using namespace gdn_rec;
    __shared__ double squares[kThreads];
    const double total = block_sum_double(static_cast<double>(__fmul_rn(x, x)), squares);
    const float mean = static_cast<float>(total / static_cast<double>(kWidth));
    const float eps_over_width = __fdiv_rn(eps, static_cast<float>(kWidth));
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps_over_width)));
    const float normalised =
        __fmul_rn(__fmul_rn(x, scale), inverse_root(kWidth));

    if (!finite(x) || !finite(mean) || !finite(normalised)) flag_non_finite(bad);
    return normalised;
}

extern "C" __global__ void daflash_gdn_l2_v1(float* activated, float eps, uint32_t* bad) {
    using namespace gdn_rec;
    if (!pinned(kNormCtas)) {
        incomplete(bad);
        return;
    }
    float* const values = activated + blockIdx.x * kWidth;
    values[threadIdx.x] = gdn_normalise(values[threadIdx.x], eps, bad);
}

// Each of the first 32 convolution CTAs already owns one full q/k head.
// Reuse the same block reduction before writing it. The value CTAs skip it.
extern "C" __global__ void daflash_gdn_conv_l2_v1(const float* qkv, const float* history,
                                                  const float* filter, float* next_history,
                                                  float* activated, float eps, uint32_t* bad) {
    using namespace gdn_rec;
    static_assert(kWidth == kThreads, "one convolution CTA per head row");
    if (!pinned(kConvCtas)) {
        incomplete(bad);
        return;
    }
    float x = gdn_conv_channel(qkv, history, filter, next_history, bad);
    if (blockIdx.x < kNormCtas) x = gdn_normalise(x, eps, bad);
    activated[blockIdx.x * kThreads + threadIdx.x] = x;
}

// The delta rule: decay the head's matrix, write `k (x) (v - S^T k) * beta` into
// it, then read it out through q. Grid 48 x 128: one CTA per value head, one
// thread per output column j, so a warp's columns are contiguous and each `i`
// step is one coalesced 512-byte transaction.
//
// `state` is read only and `next_state` is written in full; the ABI forbids
// overlap between them. The decayed column is left in `next_state` by the first
// pass and read back by the second, which keeps a 128-value column out of
// registers and shared memory.
extern "C" __global__ void daflash_gdn_delta_v1(const float* activated, const float* alpha,
                                                const float* beta, const float* dt,
                                                const float* a, const float* state,
                                                float* next_state, float* readout,
                                                uint32_t* bad) {
    using namespace gdn_rec;
    if (!pinned(kHeadCtas)) {
        incomplete(bad);
        return;
    }
    const uint32_t head = blockIdx.x;
    // Value head h reads key/query head h % key_heads, not the interleaved rival.
    const uint32_t source = head % kKeyHeads;
    const float* const q_row = activated + source * kWidth;
    const float* const k_row = activated + kKeyDim + source * kWidth;
    const float v = activated[2 * kKeyDim + head * kWidth + threadIdx.x];

    const float alpha_h = alpha[head], dt_h = dt[head], a_h = a[head], beta_h = beta[head];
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

// The closing norm: `rms_norm(readout, eps) * ssm_norm * sigmoid(z)`. Grid 48 x
// 128: one CTA per value head, one thread per column.
//
// The mean is rounded to f32 before eps is added and the three multiplies stay
// separate, matching the reference's `ggml_compute_forward_rms_norm_f32` order.
extern "C" __global__ void daflash_gdn_gate_v1(const float* readout, const float* z,
                                               const float* norm, float eps, float* gated,
                                               uint32_t* bad) {
    using namespace gdn_rec;
    if (!pinned(kHeadCtas)) {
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
    const float gated_value =
        __fmul_rn(__fmul_rn(__fmul_rn(value, scale), gamma), sigmoid(gate));

    gated[at] = gated_value;
    if (!finite(value) || !finite(mean) || !finite(gamma) || !finite(gate) || !finite(gated_value))
        flag_non_finite(bad);
}
