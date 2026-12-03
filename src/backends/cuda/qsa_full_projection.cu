// KER-04 M11 QSA BF16 activation encoder, BF16 projections and the fused query
// gate.
//
// Source-only asset: the owner links this text into the one CUDA translation
// unit `qsa_full.cu` with `gdn_projection.cu`, `qsa_index.cu` and
// `qsa_selected_f32.cu`, so every file-private helper lives in namespace
// `qsa_projection` and only the ABI entries at the end have external linkage.
// Nothing here allocates, validates, launches or sequences; Rust owns the
// resident buffers, the launch order, the settle and the host-side check.
//
// Numeric contract, each entry against the pinned CPU path, because op order is
// rounding order:
//
// * `daflash_qsa_encode_bf16_v1` is `src/kernels/activation.rs::encode_bf16`:
//   the f32 bits rounded to BF16 by round-to-nearest-even on the low 16 bits,
//   not truncated. Exact rounding is what makes a prepared span bit-identical to
//   the CPU encoder, and the same rounding carries a finite maximum into an
//   infinity exactly where round-to-nearest overflows, which the CPU encoder
//   refuses as a scale overflow rather than saturating to the largest finite
//   code. Saturating would hand the projection a plausible finite lane, so this
//   cut lets the infinity through and the owner rejects the row either way.
// * `daflash_qsa_proj_bf16_v1` is that file's prepared BF16 row dot
//   (`PreparedInput::dot`) and the AVX2 leaf that must reproduce it: every
//   product is one separate f32 multiply of two exactly expanded BF16 lanes, and
//   every add folds exactly one rounded product into the running sum in
//   ascending lane order. There is no fused multiply-add, no per-lane partial
//   accumulator and no pairwise tree anywhere in the row: the dot is the
//   reference's single ordered f32 chain from lane 0 to lane width-1.
// * `daflash_qsa_gate_v1` is `src/cpu/qsa.rs::apply_gate`: the reciprocal of
//   `1 + exp(-gate)` is formed first, then one separate multiply by the pre-gate
//   context value of that head. The exponential is the CUDA `expf` where the
//   reference calls `f32::exp`, so this entry reproduces the reference's
//   expression, not its bits: the encoder and the BF16 dot are the two entries
//   that claim identity, and the gate's remaining difference is the
//   exponential's own, which the owner measures against its declared boundary.
//
// Every step the reference rounds separately is named with __fmul_rn, __fadd_rn
// or __fdiv_rn, so no flag, macro or later inlining can fuse or reassociate one,
// and the unit is built with --fmad=false --ftz=false as well.
//
// Launch geometry, chosen before implementation and reported to the owner:
//   * encoder: block `kEncodeBlock` (256), grid ceil(width / 256) over one
//     activation row, one thread per value.
//   * projections: block `kThreads` (256, 8 warps), grid ceil(rows / 8), one
//     warp per weight row. A warp loads its own 32-lane group of both operands
//     coalesced, expands both lanes locally and hands them to every lane with
//     `__shfl_sync` in ascending lane order, so the ordered chain above is what
//     all 32 lanes walk: memory is cooperative, the arithmetic is not. Every
//     production width is a multiple of the 32-lane group; a width that is not
//     gets one bounded remainder group so the row stays exact.
//   * gate: block `kThreads` (256 = one head width), grid `kQHeads` (24), one
//     CTA and one thread per column of one query head.
//
// Spans, all caller-checked: `x` is `width` f32 values, `encoded` is `width`
// two-byte values (little-endian BF16 in a host-visible buffer), a weight span
// is `rows` packed BF16 rows of `width` values in stored row order, `out` is
// `rows` f32 values, `q_gate` is `2 * kQHeads * kHeadWidth` f32 of fused
// `[Q256, gate256]` per head, `context` and `out` are `kQHeads * kHeadWidth` f32,
// and no two spans overlap. Every launch uses the legacy default stream; every
// span must stay live and unchanged until the stream completes.
//
// This cut has no status word, and the owner's contract is that a non-finite
// operand must reach the settle as a non-finite result instead of a plausible
// finite row. So the encoder never turns a non-finite activation into a finite
// BF16 (the CPU encoder refuses such an input outright), the projection carries
// that lane through its ordered chain, and the gate overrides its own product
// when the gate lane is not finite, where the reference's sigmoid would
// otherwise map an infinity onto 1 or 0 and quietly mask it.

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This source cut targets sm_120 only"
#endif

// The owner includes this source with the GDN, index and M8 cuts, so the helpers
// are scoped to a named namespace rather than left at file scope.
namespace qsa_projection {

constexpr uint32_t kWarp = 32;
constexpr uint32_t kWarpsPerBlock = 8;
constexpr uint32_t kThreads = kWarp * kWarpsPerBlock;
constexpr uint32_t kFullWarp = 0xffffffffu;
constexpr uint32_t kEncodeBlock = 256;

// Pinned query geometry of this model; the gate's launch is stated in heads and
// columns, so these are what its grid and block are checked against.
constexpr uint32_t kQHeads = 24;
constexpr uint32_t kHeadWidth = 256;
constexpr uint32_t kFusedHead = 2 * kHeadWidth;

// One quiet binary32 NaN, so a masked non-finite gate still fails the owner's
// finiteness check deterministically instead of inheriting a payload from
// whatever the exponential produced.
constexpr uint32_t kQuietNaN = 0x7fc00000u;

static_assert((kWarp & (kWarp - 1)) == 0 && kWarpsPerBlock * kWarp == kThreads);
static_assert(kThreads == kEncodeBlock && kThreads == kHeadWidth);
static_assert(kQHeads == 24 && kHeadWidth == 256 && kFusedHead == 512);

// Reference `bf16_lane`: the top half of the f32 is the code unit and the low
// half is zero, so 0x0001 expands to 0x00010000 with an exact value and 0x8000
// expands to -0. This is a shift, never a conversion with its own rounding.
__device__ __forceinline__ float expand_bf16(uint16_t code) {
    return __uint_as_float(static_cast<uint32_t>(code) << 16);
}

// Reference `round_shift(bits, 16) as u16`: add half an ulp less one and the
// surviving bit, then drop the low half. That is round-to-nearest with ties to
// even for every finite input, including a carry into the exponent, so the
// largest finite magnitudes round to an infinity instead of to the largest
// finite code.
//
// A non-finite input takes no rounding: its exponent is already all ones, so
// truncation keeps the code non-finite, while rounding would let a full payload
// carry the sum back into a finite code. Truncation does not keep which
// non-finite value it was -- a NaN payload can cut down to an infinity -- and it
// is only non-finiteness the owner needs: the row must not arrive at the
// projection as a plausible finite lane. The CPU encoder refuses such an input
// rather than encoding it.
__device__ __forceinline__ uint16_t encode_bf16(uint32_t bits) {
    const uint32_t exponent = bits & 0x7f800000u;
    if (exponent == 0x7f800000u) return static_cast<uint16_t>(bits >> 16);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// The reference's sigmoid, in its order: negate, exponentiate, add one, divide
// one by the sum. Rust's f32 division and __fdiv_rn are both correctly rounded,
// so only the exponential can differ, at its documented error.
__device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// NaN fails both bounds and an infinity fails one, which rejects exactly the
// values `is_finite` refuses without depending on a math macro.
__device__ __forceinline__ bool finite(float x) { return x >= -FLT_MAX && x <= FLT_MAX; }

// One ordered 32-lane group of the row dot. Each lane owns one already expanded
// weight lane and one activation lane of the group; walking the shuffles in
// ascending order is what produces the reference's single f32 chain rather than
// 32 partial sums, so every lane holds the same running sum afterwards.
__device__ __forceinline__ void ordered_group(float weight, float activation, float* sum) {
#pragma unroll
    for (uint32_t i = 0; i < kWarp; ++i) {
        const float product =
            __fmul_rn(__shfl_sync(kFullWarp, weight, i), __shfl_sync(kFullWarp, activation, i));
        *sum = __fadd_rn(*sum, product);
    }
}

// The remainder group of a width that is not a multiple of 32. The bound is
// uniform across the warp, and a lane past the end contributes a duplicate of
// the row's last value that this bound then never folds in.
__device__ __forceinline__ void ordered_remainder(float weight, float activation, uint32_t count,
                                                  float* sum) {
    for (uint32_t i = 0; i < count; ++i) {
        const float product =
            __fmul_rn(__shfl_sync(kFullWarp, weight, i), __shfl_sync(kFullWarp, activation, i));
        *sum = __fadd_rn(*sum, product);
    }
}

// ABI entries.
//
// The encoder writes one two-byte code unit per activation value; the owner
// sizes the span from the same width it launches with.
extern "C" __global__ void daflash_qsa_encode_bf16_v1(const float* x, uint16_t* encoded,
                                                      uint32_t width) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= width) return;
    encoded[at] = encode_bf16(__float_as_uint(x[at]));
}

// Grid ceil(rows / 8) x block 256: one warp per row, lane 0 publishing the sum
// every lane computed. A warp past `rows` returns before it addresses either
// operand, so a tail block never reads a row the owner did not stage.
extern "C" __global__ void daflash_qsa_proj_bf16_v1(const uint16_t* weight, const uint16_t* encoded,
                                                    float* out, uint32_t width, uint32_t rows) {
    const uint32_t lane = threadIdx.x & (kWarp - 1u);
    const uint32_t row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
    if (row >= rows) return;

    const uint16_t* row_weights =
        weight + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(width);    const uint32_t body = width - width % kWarp;
    float sum = 0.0f;
    for (uint32_t base = 0; base < body; base += kWarp) {
        const float w = expand_bf16(row_weights[base + lane]);
        const float a = expand_bf16(encoded[base + lane]);
        ordered_group(w, a, &sum);
    }
    const uint32_t remainder = width - body;
    if (remainder != 0u) {
        // Only reachable for a width that is not a multiple of 32, and then
        // `width` is non-zero, so the clamp stays inside both spans.
        const uint32_t at = body + lane;
        const uint32_t kept = at < width ? at : width - 1u;
        const float w = expand_bf16(row_weights[kept]);
        const float a = expand_bf16(encoded[kept]);
        ordered_remainder(w, a, remainder, &sum);
    }
    if (lane == 0u) out[row] = sum;
}

// Grid kQHeads x block kThreads: one head per CTA, one column per thread. The
// fused row of the head is [Q256, gate256], so the gate column sits one head
// width past the query column the M8 attention consumed.
//
// A non-finite gate is replaced by the quiet NaN instead of its product, as
// API.md requires: the reference's sigmoid maps an infinity onto 1 or 0, so an
// unmasked one would publish a finite row that looks computed. This is the one
// place the entry is deliberately not `apply_gate`.
extern "C" __global__ void daflash_qsa_gate_v1(const float* q_gate, const float* context,
                                               float* out) {
    if (blockIdx.x >= kQHeads || threadIdx.x >= kHeadWidth) return;
    const uint32_t at = blockIdx.x * kHeadWidth + threadIdx.x;
    const float gate = q_gate[blockIdx.x * kFusedHead + kHeadWidth + threadIdx.x];
    const float gated = __fmul_rn(context[at], sigmoid(gate));
    out[at] = finite(gate) ? gated : __uint_as_float(kQuietNaN);
}

}  // namespace qsa_projection
