//! Broadwell AVX2 leaves for Q2_0 and Q5_0 prepared projection rows (KER-04, M5).
//!
//! [`prepare_projection_input`] encodes both weight types as Q8_0 activation
//! blocks (32 lanes, fp16 scale, signed quants). Each leaf unpacks one complete
//! packed weight row with AVX2, scales eight lanes at a time, multiplies them
//! against the matching prepared lanes, and folds the products into one sum in
//! row order. That is the arithmetic of the scalar [`dot_row`] path: every
//! product is rounded before its own addition, no product is fused with an add,
//! and no fp16 scale is converted by hardware, so a leaf result is bitwise
//! equal to the scalar prepared result, zero rows included.
//!
//! [`q2_0_expert`] and [`q5_0_expert`] are the integer form of the same two
//! dots: exact integer partials scaled and accumulated in `f32` in a
//! different order from the scalar prepared result.
//!
//! [`q2_0_expert_f16c`] and [`q5_0_expert_f16c`] use hardware fp16 decode,
//! which matches [`half`] for every non-NaN scale. The registry selects
//! them only with both AVX2 and F16C.
//!
//! [`prepare_projection_input`]: crate::kernels::prepare_projection_input
//! [`dot_row`]: crate::kernels::activation::PreparedInput::dot_row
#![cfg(target_arch = "x86_64")]

use crate::kernels::half;
use std::arch::x86_64::*;

/// One Q2_0 block: an fp16 scale and 64 two-bit codes packed by code plane.
const Q2_BLOCK: usize = 18;
/// One Q5_0 block: an fp16 scale, 32 high bits and 32 low-nibble lane bytes.
const Q5_BLOCK: usize = 22;
/// One prepared Q8_0 block: an fp16 scale and 32 signed quants.
const ACT_BLOCK: usize = 34;

/// Dot one complete Q2_0 row with its prepared Q8_0 activation.
///
/// # Safety
///
/// The caller must have detected AVX2 on this thread's CPU and pass one
/// complete row: `weights` holds exactly `blocks * 18` bytes and `input`
/// exactly `blocks * 2 * 34` prepared bytes. Both slices may be arbitrarily
/// unaligned; no byte outside those blocks is read and nothing is allocated.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q2_0(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert_eq!(weights.len() % Q2_BLOCK, 0);
    debug_assert_eq!(input.len(), weights.len() / Q2_BLOCK * 2 * ACT_BLOCK);
    let mut sum = 0.0f32;
    let mut activations = input.chunks_exact(ACT_BLOCK);
    for block in weights.chunks_exact(Q2_BLOCK) {
        // Safety: the caller passes one complete block and its two complete
        // activation blocks, so every load below stays inside those slices.
        unsafe {
            let scale = _mm256_set1_ps(half(block));
            let codes = interleave_codes(_mm_loadu_si128(block.as_ptr().add(2).cast()));
            for (sub, activation) in activations.by_ref().take(2).enumerate() {
                let activation_scale = _mm256_set1_ps(half(activation));
                let quants = activation.as_ptr().add(2);
                for group in 0..2 {
                    let chunk = codes[2 * sub + group];
                    let at = quants.add(16 * group);
                    fold8(
                        &mut sum,
                        q2_weights(chunk, scale),
                        q8_lanes(at, activation_scale),
                    );
                    fold8(
                        &mut sum,
                        q2_weights(_mm_srli_si128::<8>(chunk), scale),
                        q8_lanes(at.add(8), activation_scale),
                    );
                }
            }
        }
    }
    sum
}

/// Dot one complete Q5_0 row with its prepared Q8_0 activation.
///
/// # Safety
///
/// The same caller contract as [`q2_0`], with Q5_0 geometry: `weights` holds
/// exactly `blocks * 22` bytes and `input` exactly `blocks * 34` prepared bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q5_0(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert_eq!(weights.len() % Q5_BLOCK, 0);
    debug_assert_eq!(input.len(), weights.len() / Q5_BLOCK * ACT_BLOCK);
    let mut sum = 0.0f32;
    for (block, activation) in weights
        .chunks_exact(Q5_BLOCK)
        .zip(input.chunks_exact(ACT_BLOCK))
    {
        // Safety: the caller passes one complete block and its complete
        // activation block, so every unaligned load below stays inside them.
        unsafe {
            let scale = _mm256_set1_ps(half(block));
            let activation_scale = _mm256_set1_ps(half(activation));
            let high = _mm256_set1_epi32(i32::from_le_bytes(block[2..6].try_into().unwrap()));
            let low = _mm_loadu_si128(block.as_ptr().add(6).cast());
            let quants = activation.as_ptr().add(2);
            for plane in 0..2 {
                for group in 0..2 {
                    let lane = 16 * plane + 8 * group;
                    let bytes = if group == 0 {
                        low
                    } else {
                        _mm_srli_si128::<8>(low)
                    };
                    let nibbles = _mm256_cvtepu8_epi32(bytes);
                    let nibbles = if plane == 0 {
                        nibbles
                    } else {
                        _mm256_srli_epi32::<4>(nibbles)
                    };
                    let code = _mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(nibbles, _mm256_set1_epi32(15)),
                            _mm256_slli_epi32::<4>(_mm256_and_si256(
                                _mm256_srlv_epi32(
                                    high,
                                    _mm256_add_epi32(
                                        _mm256_set1_epi32(lane as i32),
                                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                    ),
                                ),
                                _mm256_set1_epi32(1),
                            )),
                        ),
                        _mm256_set1_epi32(16),
                    );
                    let weights = _mm256_mul_ps(_mm256_cvtepi32_ps(code), scale);
                    fold8(
                        &mut sum,
                        weights,
                        q8_lanes(quants.add(lane), activation_scale),
                    );
                }
            }
        }
    }
    sum
}

/// Dot one complete Q2_0 row with its prepared Q8_0 activation using exact
/// integer lane products (V5/KER-04).
///
/// Each 32-lane prepared block contributes one `i32` sum of `(code - 1) *
/// quant`. `vpmaddubsw` pairs an unsigned code with a signed quant, so the `-1`
/// code offset is the only correction: the same instruction over a lane of ones
/// gives the pair's quant sum, and the `i16` difference carries both centred
/// products exactly. A Q2_0 code is at most 3 and a prepared quant at most 128
/// in magnitude, so a code pair sums to at most 768 and its centred pair to at
/// most 1024: no `i16` saturation, no sign manoeuvre, and `-128` needs no
/// special case. The two halves of a block keep their own activation scale;
/// each takes one rounded `weight scale * activation scale * sum` add in row
/// order, so only that grouping departs from the float [`q2_0`] leaf.
///
/// # Safety
///
/// The caller contract of [`q2_0`]: on a CPU with AVX2, `weights` holds exactly
/// `blocks * 18` bytes and `input` exactly `blocks * 2 * 34` prepared bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q2_0_expert(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert_eq!(weights.len() % Q2_BLOCK, 0);
    debug_assert_eq!(input.len(), weights.len() / Q2_BLOCK * 2 * ACT_BLOCK);
    // Safety: the caller supplies AVX2 and complete checked row blocks.
    unsafe { q2_grouped::<false>(weights, input) }
}

/// [`q2_0_expert`] with the F16C fp16 decode.
///
/// The block arithmetic, the prepared operand and the `i32` partial are
/// identical, so this leaf differs from [`q2_0_expert`] only in how the fp16
/// scales reach `f32`: the hardware decode matches [`half`] for every non-NaN
/// pattern, which the leaf tests compare bitwise. The registry checks both AVX2
/// and F16C before selecting it.
///
/// # Safety
///
/// The caller contract of [`q2_0`]: on a CPU with AVX2 and F16C, `weights` holds
/// exactly `blocks * 18` bytes and `input` exactly `blocks * 2 * 34` prepared
/// bytes.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn q2_0_expert_f16c(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert_eq!(weights.len() % Q2_BLOCK, 0);
    debug_assert_eq!(input.len(), weights.len() / Q2_BLOCK * 2 * ACT_BLOCK);
    // Safety: the caller supplies AVX2, F16C and complete checked row blocks.
    unsafe { q2_grouped::<true>(weights, input) }
}

/// The two exact eight-lane `i32` partials of one Q2_0 block.
///
/// `vpmaddubsw` pairs an unsigned code with a signed quant, so the `-1` code
/// offset is the only correction: the same instruction over a lane of ones
/// gives the pair's quant sum, and the `i16` difference carries both centred
/// products exactly. A Q2_0 code is at most 3 and a prepared quant at most 128
/// in magnitude, so a code pair sums to at most 768 and its centred pair to at
/// most 1024: no `i16` saturation, no sign manoeuvre, and `-128` needs no
/// special case.
///
/// # Safety
///
/// Requires AVX2; `block` points at one complete Q2_0 block and `act` at its two
/// complete prepared Q8_0 blocks.
#[inline(always)]
unsafe fn q2_exact_partials(block: *const u8, act: *const u8) -> (__m256i, __m256i) {
    let ones = _mm256_set1_epi8(1);
    let unit = _mm256_set1_epi16(1);
    let centred = |codes: __m256i, quant: __m256i| {
        // The `i16` difference of the two `vpmaddubsw` results is exact, and
        // `vpmaddwd` against ones widens each pair without saturating.
        unsafe {
            let raw = _mm256_maddubs_epi16(codes, quant);
            let bias = _mm256_maddubs_epi16(ones, quant);
            _mm256_madd_epi16(_mm256_sub_epi16(raw, bias), unit)
        }
    };
    // Safety: the caller passes one complete block and its two complete
    // activation blocks, so every load below stays inside those slices.
    unsafe {
        let codes = interleave_codes(_mm_loadu_si128(block.add(2).cast()));
        let first = _mm256_set_m128i(codes[1], codes[0]);
        let second = _mm256_set_m128i(codes[3], codes[2]);
        (
            centred(first, _mm256_loadu_si256(act.add(2).cast())),
            centred(second, _mm256_loadu_si256(act.add(ACT_BLOCK + 2).cast())),
        )
    }
}

/// The two rounded scale factors of one Q2_0 block, one per prepared half.
///
/// Each is the `weight scale * activation scale` left factor of that half's
/// row-order add. The F16C arm converts both stored halves with one
/// `vcvtph2ps`, which matches [`half`] for every non-NaN pattern, and its
/// product rounds exactly like the two independent `f32` multiplications it
/// replaces.
///
/// # Safety
///
/// Requires AVX2, and F16C in the F16C arm; `block` points at one complete Q2_0
/// block and `act` at its two complete prepared Q8_0 blocks.
#[inline(always)]
unsafe fn q2_scale_products<const F16C: bool>(block: *const u8, act: *const u8) -> (f32, f32) {
    // Safety: the caller passes one complete block and its two complete
    // activation blocks, so both two-byte scale reads stay inside them.
    unsafe {
        let weight = std::slice::from_raw_parts(block, Q2_BLOCK);
        let first = std::slice::from_raw_parts(act, 2);
        let second = std::slice::from_raw_parts(act.add(ACT_BLOCK), 2);
        if F16C {
            (
                super::expert::half_product_f16c(weight, first),
                super::expert::half_product_f16c(weight, second),
            )
        } else {
            let scale = half(weight);
            (scale * half(first), scale * half(second))
        }
    }
}

/// Both exact integer totals of one block, rounded to `f32`.
///
/// One `vphaddd` tree folds the two eight-lane vectors together, so a block's
/// two `i32` sums cost one reduction instead of two. Every total is below
/// `2^14`, so each rounds to `f32` exactly and the tree's integer order cannot
/// change it.
///
/// # Safety
///
/// Requires AVX2; both vectors hold the eight-lane partials of one block.
#[inline(always)]
unsafe fn q2_pair_sums(first: __m256i, second: __m256i) -> (f32, f32) {
    // Register-only moves and adds of the caller's two vectors.
    unsafe {
        let pairs = _mm256_hadd_epi32(first, second);
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(pairs),
            _mm256_extracti128_si256::<1>(pairs),
        );
        let lanes = _mm_cvtepi32_ps(_mm_hadd_epi32(halves, halves));
        (
            _mm_cvtss_f32(lanes),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(lanes, lanes)),
        )
    }
}

/// One row of exact per-block totals, two blocks in flight.
///
/// Both blocks' partials and both halves' scale products are computed before
/// the first `f32` add, so the unpack, multiply and reduction of block `n + 1`
/// overlap the reduction of block `n`. The `f32` adds themselves stay in row
/// order — block `n` half 0, block `n` half 1, then block `n + 1` — and each is
/// one rounded `scale * activation scale * exact sum`, so the row keeps the bits
/// of the block-at-a-time [`q2_0_expert`] sequence.
#[inline(always)]
unsafe fn q2_grouped<const F16C: bool>(weights: &[u8], input: &[u8]) -> f32 {
    // Safety: the entry point establishes AVX2, and F16C in the F16C arm. Each
    // iteration hands the helpers two complete blocks and their four complete
    // prepared blocks inside the caller's slices.
    unsafe {
        let blocks = weights.len() / Q2_BLOCK;
        let mut sum = 0.0f32;
        let (mut w, mut a) = (weights.as_ptr(), input.as_ptr());
        let mut done = 0;
        while done + 2 <= blocks {
            let (first, second) = q2_exact_partials(w, a);
            let (third, fourth) = q2_exact_partials(w.add(Q2_BLOCK), a.add(2 * ACT_BLOCK));
            let (left, right) = q2_scale_products::<F16C>(w, a);
            let (next_left, next_right) =
                q2_scale_products::<F16C>(w.add(Q2_BLOCK), a.add(2 * ACT_BLOCK));
            let (sub_left, sub_right) = q2_pair_sums(first, second);
            let (next_sub_left, next_sub_right) = q2_pair_sums(third, fourth);
            sum += left * sub_left;
            sum += right * sub_right;
            sum += next_left * next_sub_left;
            sum += next_right * next_sub_right;
            w = w.add(2 * Q2_BLOCK);
            a = a.add(4 * ACT_BLOCK);
            done += 2;
        }
        if done < blocks {
            let (first, second) = q2_exact_partials(w, a);
            let (left, right) = q2_scale_products::<F16C>(w, a);
            let (sub_left, sub_right) = q2_pair_sums(first, second);
            sum += left * sub_left;
            sum += right * sub_right;
        }
        sum
    }
}

/// Dot one complete Q5_0 row with its prepared Q8_0 activation using exact
/// integer lane products (V5/KER-04).
///
/// Each 32-lane block contributes eight exact `i32` partial sums of
/// `(code - 16) * quant`. The unsigned
/// `0..=31` code is the low or high nibble of the lane's byte with its high-bit
/// plane bit, so `vpmaddubsw` can pair it with the signed quant directly and the
/// `-16` offset is the only correction: subtracting `16 *` the pair's quant sum
/// leaves both centred products exactly. A code pair sums to at most 7936, the
/// shifted quant pair to at most 4096, and the centred pair to at most 4096
/// because each centred code is at most 16: no `i16` saturation and no sign
/// manoeuvre, so `-128` is an ordinary signed operand. Apply the block
/// scale to the exact partials, accumulate eight f32 lanes and fold once
/// per row. This differs from the ordered float [`q5_0`] leaf.
///
/// The high-bit plane is spread over its lane bytes by one dword multiply per
/// block ([`high_bits`]) instead of a scalar step per bit.
///
/// # Safety
///
/// The caller contract of [`q5_0`]: on a CPU with AVX2, `weights` holds exactly
/// `blocks * 22` bytes and `input` exactly `blocks * 34` prepared bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q5_0_expert(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert_eq!(weights.len() % Q5_BLOCK, 0);
    debug_assert_eq!(input.len(), weights.len() / Q5_BLOCK * ACT_BLOCK);
    // Safety: the caller supplies AVX2 and complete checked row blocks.
    unsafe { q5_grouped::<false>(weights, input) }
}

/// [`q5_0_expert`] with the F16C fp16 decode.
///
/// The block arithmetic and the prepared operand match [`q5_0_expert`].
/// Hardware fp16 decode matches the scalar values for non-NaN patterns.
///
/// # Safety
///
/// The caller contract of [`q5_0`]: on a CPU with AVX2 and F16C, `weights`
/// holds exactly `blocks * 22` bytes and `input` exactly `blocks * 34` prepared
/// bytes.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn q5_0_expert_f16c(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert_eq!(weights.len() % Q5_BLOCK, 0);
    debug_assert_eq!(input.len(), weights.len() / Q5_BLOCK * ACT_BLOCK);
    // Safety: the caller supplies AVX2, F16C and complete checked row blocks.
    unsafe { q5_grouped::<true>(weights, input) }
}

#[inline(always)]
unsafe fn q5_grouped<const F16C: bool>(weights: &[u8], input: &[u8]) -> f32 {
    // Safety: the entry point establishes AVX2, and F16C in the F16C arm.
    // Each iteration hands the scale decoder and the dot two full blocks.
    unsafe {
        let mut sum = _mm256_setzero_ps();
        for (block, activation) in weights
            .chunks_exact(Q5_BLOCK)
            .zip(input.chunks_exact(ACT_BLOCK))
        {
            let scale = if F16C {
                super::expert::half_product_f16c(block, activation)
            } else {
                half(block) * half(activation)
            };
            let partial = _mm256_cvtepi32_ps(q5_block(block, activation));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(scale), partial));
        }
        super::expert::sum_f32_8(sum)
    }
}

/// One Q5_0 block's eight integer partials.
///
/// # Safety
///
/// Requires AVX2; `block` is one complete Q5_0 block and `activation` is its
/// complete prepared Q8_0 block.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q5_block(block: &[u8], activation: &[u8]) -> __m256i {
    let ones = _mm256_set1_epi8(1);
    let unit = _mm256_set1_epi16(1);
    let fifteen = _mm256_set1_epi8(15);
    // Lane `4 * k + b` of a block needs bit `4 * k + b` of the high plane.
    let shift = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    // Safety: the caller passes one complete block and its complete activation
    // block, so every unaligned load below stays inside them.
    unsafe {
        let high = _mm256_set1_epi32(u32::from_le_bytes(block[2..6].try_into().unwrap()) as i32);
        let nibbles = _mm256_broadcastsi128_si256(_mm_loadu_si128(block.as_ptr().add(6).cast()));
        let codes = _mm256_or_si256(
            _mm256_blend_epi32::<0b1111_0000>(
                _mm256_and_si256(nibbles, fifteen),
                _mm256_and_si256(_mm256_srli_epi16::<4>(nibbles), fifteen),
            ),
            high_bits(high, shift),
        );
        let q = _mm256_loadu_si256(activation.as_ptr().add(2).cast());
        let raw = _mm256_maddubs_epi16(codes, q);
        let bias = _mm256_slli_epi16::<4>(_mm256_maddubs_epi16(ones, q));
        _mm256_madd_epi16(_mm256_sub_epi16(raw, bias), unit)
    }
}

/// Spread the 32 Q5_0 high bits over their lane bytes: byte `i` becomes `0x10`
/// when bit `i` of `high` is set, in row order.
///
/// Every dword of `high` holds its own copy of the plane shifted down to the
/// nibble that belongs to its four lanes. Multiplying a nibble by
/// `0x1020_4080` moves its bit `b` onto bit 7 of byte `b` of that dword, so one
/// mask and one shift put the four lanes' high bits in place. A nibble is below
/// 16 and the multiplier below `2^28`, so the product stays inside its dword:
/// no carry reaches a neighbouring byte or lane.
///
/// # Safety
///
/// Requires AVX2 for the per-dword variable shift and the dword multiply.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn high_bits(high: __m256i, shift: __m256i) -> __m256i {
    let nibbles = _mm256_and_si256(_mm256_srlv_epi32(high, shift), _mm256_set1_epi32(15));
    let bits = _mm256_mullo_epi32(nibbles, _mm256_set1_epi32(0x1020_4080));
    _mm256_srli_epi32::<3>(_mm256_and_si256(
        bits,
        _mm256_set1_epi32(0x8080_8080u32 as i32),
    ))
}

/// Split one Q2_0 code group into four eight-lane-aligned chunks in row order.
/// Byte `j` carries lanes `4 * j + shift / 2`, so chunk `c` holds lanes
/// `16 * c..16 * c + 16` of the block, `+0..8` then `+8..16` inside it.
///
/// # Safety
///
/// Requires AVX2 for the byte shuffles; `bytes` is the block's 16 code bytes.
#[target_feature(enable = "avx2")]
unsafe fn interleave_codes(bytes: __m128i) -> [__m128i; 4] {
    // These are register-only moves and shuffles of the caller's value.
    {
        let mask = _mm_set1_epi8(3);
        let code = [
            _mm_and_si128(bytes, mask),
            _mm_and_si128(_mm_srli_epi16::<2>(bytes), mask),
            _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask),
            _mm_and_si128(_mm_srli_epi16::<6>(bytes), mask),
        ];
        let low = [
            _mm_unpacklo_epi8(code[0], code[1]),
            _mm_unpacklo_epi8(code[2], code[3]),
        ];
        let high = [
            _mm_unpackhi_epi8(code[0], code[1]),
            _mm_unpackhi_epi8(code[2], code[3]),
        ];
        [
            _mm_unpacklo_epi16(low[0], low[1]),
            _mm_unpackhi_epi16(low[0], low[1]),
            _mm_unpacklo_epi16(high[0], high[1]),
            _mm_unpackhi_epi16(high[0], high[1]),
        ]
    }
}

/// Widen eight Q2_0 codes into weights exactly as the scalar decoder does:
/// `f32::from(code - 1) * scale`.
///
/// # Safety
///
/// Requires AVX2 for the zero-extending byte conversion of the given lanes.
#[target_feature(enable = "avx2")]
unsafe fn q2_weights(bytes: __m128i, scale: __m256) -> __m256 {
    // A register-only conversion of eight caller-supplied lanes.
    {
        let code = _mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(1));
        _mm256_mul_ps(_mm256_cvtepi32_ps(code), scale)
    }
}

/// Widen eight prepared quants and apply their block scale as the scalar
/// prepared dot does: `scale * f32::from(quant)`.
///
/// # Safety
///
/// `quants` points at eight readable prepared lanes of a checked block.
#[target_feature(enable = "avx2")]
unsafe fn q8_lanes(quants: *const u8, scale: __m256) -> __m256 {
    // Safety: the caller passes eight lanes inside its own activation block.
    unsafe {
        let quant = _mm256_cvtepi8_epi32(_mm_loadl_epi64(quants.cast()));
        _mm256_mul_ps(_mm256_cvtepi32_ps(quant), scale)
    }
}

/// Multiply eight weight and activation lanes and add each product to `sum` in
/// lane order. No product is fused with its addition.
///
/// # Safety
///
/// Requires AVX2 for the unaligned store of the rounded products.
#[target_feature(enable = "avx2")]
unsafe fn fold8(sum: &mut f32, weights: __m256, activation: __m256) {
    let mut products = [0.0f32; 8];
    // Safety: `products` has exactly eight f32 slots for an unaligned store.
    unsafe { _mm256_storeu_ps(products.as_mut_ptr(), _mm256_mul_ps(weights, activation)) };
    for product in products {
        *sum += product;
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{DType, dot_row, prepare_projection_input};
    use super::*;

    const SCALES: [[u8; 2]; 5] = [
        [0x00, 0x3c], // +1
        [0x00, 0x00], // +0
        [0x01, 0x00], // smallest positive subnormal
        [0x00, 0x94], // -0.5
        [0xff, 0x7b], // largest finite fp16
    ];

    /// One prepared Q8_0 block in the encoder's byte order.
    fn act_block(scale: [u8; 2], quants: &[i8]) -> Vec<u8> {
        let mut block = Vec::with_capacity(ACT_BLOCK);
        block.extend_from_slice(&scale);
        block.extend(quants.iter().map(|&q| q as u8));
        block
    }

    /// The prepared lanes the scalar kernel consumes through one block.
    fn lanes(blocks: &[u8]) -> Vec<f32> {
        blocks
            .chunks_exact(ACT_BLOCK)
            .flat_map(|b| {
                let scale = half(b);
                b[2..].iter().map(move |&q| scale * f32::from(q as i8))
            })
            .collect()
    }

    fn packed_row(block_bytes: usize, blocks: usize, salt: usize) -> Vec<u8> {
        let mut row = vec![0u8; blocks * block_bytes];
        for (block, data) in row.chunks_exact_mut(block_bytes).enumerate() {
            for (j, value) in data.iter_mut().enumerate() {
                *value = (j * 149 + block * 71 + salt * 37) as u8;
            }
            data[..2].copy_from_slice(&SCALES[(block + salt) % SCALES.len()]);
        }
        row
    }

    fn prepared(width: usize) -> Vec<u8> {
        let mut blocks = Vec::with_capacity(width / 32 * ACT_BLOCK);
        for block in 0..width / 32 {
            let mut quants: Vec<i8> = (0..32)
                .map(|lane| ((lane * 31 + block * 17) % 255) as i32 as i8)
                .collect();
            quants[0] = -128;
            quants[1] = 127;
            blocks.extend(act_block(SCALES[(block + 3) % SCALES.len()], &quants));
        }
        blocks
    }

    /// Call a leaf through one byte of lead padding so no row is aligned.
    fn unaligned<const N: usize>(row: &[u8]) -> ([u8; N], usize) {
        assert!(row.len() < N);
        let mut padded = [0xa5u8; N];
        padded[1..=row.len()].copy_from_slice(row);
        (padded, 1)
    }

    #[test]
    fn q2_0_matches_scalar_row_order_bitwise() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for blocks in [1usize, 2, 7, 10] {
            for salt in 0..SCALES.len() {
                let row = packed_row(Q2_BLOCK, blocks, salt);
                let activation = prepared(blocks * 64);
                let (padded, at) = unaligned::<181>(&row);
                // Safety: exactly `blocks` Q2_0 blocks and twice as many
                // prepared Q8_0 blocks are passed.
                let got = unsafe { q2_0(&padded[at..at + row.len()], &activation) };
                let want = dot_row(DType::Q2_0, &row, &lanes(&activation)).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "blocks {blocks} salt {salt}");
            }
        }
    }

    #[test]
    fn q5_0_matches_scalar_row_order_bitwise() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for blocks in [1usize, 2, 7, 20] {
            for salt in 0..SCALES.len() {
                let row = packed_row(Q5_BLOCK, blocks, salt);
                let activation = prepared(blocks * 32);
                let (padded, at) = unaligned::<441>(&row);
                // Safety: exactly `blocks` Q5_0 blocks and as many prepared
                // Q8_0 blocks are passed.
                let got = unsafe { q5_0(&padded[at..at + row.len()], &activation) };
                let want = dot_row(DType::Q5_0, &row, &lanes(&activation)).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "blocks {blocks} salt {salt}");
            }
        }
    }

    #[test]
    fn signed_extrema_and_zero_rows_keep_scalar_bits() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Every Q2_0 code value, all 32 Q5_0 codes, both weight extremes and a
        // prepared block whose extremes are -128 and 127.
        for dtype in [DType::Q2_0, DType::Q5_0] {
            let (lanes_per_block, bytes) = dtype.block();
            let mut row: Vec<u8> = (0..bytes).map(|j| ((j * 43) % 251) as u8).collect();
            row[..2].copy_from_slice(&SCALES[0]);
            let mut quants: Vec<i8> = (0..lanes_per_block)
                .map(|lane| (lane as i32 * 5 - 100) as i8)
                .collect();
            quants[0] = -128;
            quants[lanes_per_block - 1] = 127;
            let activation: Vec<u8> = quants
                .chunks(32)
                .flat_map(|block| act_block(SCALES[0], block))
                .collect();
            let want = dot_row(dtype, &row, &lanes(&activation)).unwrap();
            // Safety: one complete block of `dtype` and its prepared blocks.
            let got = unsafe {
                match dtype {
                    DType::Q2_0 => q2_0(&row, &activation),
                    _ => q5_0(&row, &activation),
                }
            };
            assert_eq!(got.to_bits(), want.to_bits(), "{dtype:?}");

            let zero = vec![0u8; bytes];
            // Safety: as above, now with a zero-packed row.
            let got = unsafe {
                match dtype {
                    DType::Q2_0 => q2_0(&zero, &activation),
                    _ => q5_0(&zero, &activation),
                }
            };
            assert_eq!(got.to_bits(), 0, "{dtype:?} zero row");
        }
        // Safety: empty rows carry no block and read no lane.
        assert_eq!(unsafe { q2_0(&[], &[]) }.to_bits(), 0);
        // Safety: as above.
        assert_eq!(unsafe { q5_0(&[], &[]) }.to_bits(), 0);
    }

    /// One prepared Q8_0 block with unit fp16 scales: every lane product is an
    /// integer, so every exact reading of the row is representable in `f32`.
    const UNIT: [u8; 2] = [0x00, 0x3c];

    /// Rewrite every `block`-byte block's fp16 scale to `scale`.
    fn rescale(bytes: &mut [u8], block: usize, scale: [u8; 2]) {
        for bytes in bytes.chunks_exact_mut(block) {
            bytes[..2].copy_from_slice(&scale);
        }
    }

    /// Call an integer leaf on matching complete geometries.
    fn expert(dtype: DType, weights: &[u8], activation: &[u8]) -> f32 {
        // Safety: callers pass one complete row and its prepared blocks and
        // each test first requires AVX2 on this CPU.
        unsafe {
            match dtype {
                DType::Q2_0 => q2_0_expert(weights, activation),
                DType::Q5_0 => q5_0_expert(weights, activation),
                _ => unreachable!("the integer leaves cover Q2_0 and Q5_0"),
            }
        }
    }

    #[test]
    fn f16c_leaves_reproduce_the_avx2_leaves_bitwise() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("f16c")
        {
            return;
        }
        // The two tiers differ only in how a stored fp16 scale reaches `f32`,
        // and that decode is exact for every stored scale, subnormal and
        // extreme ones included. Stored scales, four block counts and unaligned
        // rows must therefore give the same bits.
        for dtype in [DType::Q2_0, DType::Q5_0] {
            let (lanes_per_block, bytes) = dtype.block();
            for blocks in [1usize, 2, 7, 20] {
                for salt in 0..SCALES.len() {
                    let row = packed_row(bytes, blocks, salt);
                    let activation = prepared(blocks * lanes_per_block);
                    let (padded, at) = unaligned::<700>(&row);
                    let row = &padded[at..at + row.len()];
                    // Safety: one complete row and its complete prepared
                    // blocks, with AVX2 and F16C both required above.
                    unsafe {
                        let (avx2, f16c) = match dtype {
                            DType::Q2_0 => (
                                q2_0_expert(row, &activation),
                                q2_0_expert_f16c(row, &activation),
                            ),
                            _ => (
                                q5_0_expert(row, &activation),
                                q5_0_expert_f16c(row, &activation),
                            ),
                        };
                        assert_eq!(
                            avx2.to_bits(),
                            f16c.to_bits(),
                            "{dtype:?} blocks {blocks} salt {salt}"
                        );
                    }
                }
            }
        }
    }

    /// The routed Q2_0 bits as an independent scalar program: one rounded
    /// `weight scale * activation scale * exact sum` add per prepared half, in
    /// row order, decoded from the wire layout. Byte `j` of a code group holds
    /// lanes `4 * j..4 * j + 3`, and a group's 32 lanes are one prepared block.
    fn q2_row_order_reference(weights: &[u8], input: &[u8]) -> f32 {
        let mut sum = 0.0f32;
        let mut prepared = input.chunks_exact(ACT_BLOCK);
        for block in weights.chunks_exact(Q2_BLOCK) {
            let scale = half(block);
            for codes in block[2..].chunks_exact(8) {
                let activation = prepared.next().unwrap();
                let mut exact = 0i64;
                for (byte, quants) in codes.iter().zip(activation[2..].chunks_exact(4)) {
                    for (plane, &quant) in quants.iter().enumerate() {
                        let code = i64::from((byte >> (2 * plane)) & 3) - 1;
                        exact += code * i64::from(quant as i8);
                    }
                }
                sum += scale * half(activation) * exact as f32;
            }
        }
        sum
    }

    #[test]
    fn expert_q2_leaf_keeps_the_routed_row_order_bits() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // The routed leaf runs two blocks in flight and shares one reduction
        // between a block's halves, and its F16C arm decodes both scales with
        // hardware. None of that may change the arithmetic, so every row must
        // keep the bit sequence of the block-at-a-time reference.
        let compare = |weights: &[u8], activation: &[u8], case: &str| {
            let want = q2_row_order_reference(weights, activation);
            // Safety: complete rows and prepared blocks, with AVX2 required
            // above and F16C required for its own arm.
            unsafe {
                assert_eq!(
                    q2_0_expert(weights, activation).to_bits(),
                    want.to_bits(),
                    "avx2 {case}"
                );
                if std::arch::is_x86_feature_detected!("f16c") {
                    assert_eq!(
                        q2_0_expert_f16c(weights, activation).to_bits(),
                        want.to_bits(),
                        "f16c {case}"
                    );
                }
            }
        };
        for blocks in [0usize, 1, 2, 3, 7, 10, 20, 80] {
            for salt in 0..SCALES.len() {
                let row = packed_row(Q2_BLOCK, blocks, salt);
                let activation = prepared(blocks * 64);
                for lead in [0usize, 1, 3] {
                    let mut weights = vec![0xa5u8; lead];
                    weights.extend_from_slice(&row);
                    let mut input = vec![0x5au8; lead];
                    input.extend_from_slice(&activation);
                    compare(
                        &weights[lead..],
                        &input[lead..],
                        &format!("blocks {blocks} salt {salt} lead {lead}"),
                    );
                }
            }
        }
        // Signed extrema: the centred code stays within `-1..=2`, so `-128` is
        // the widest product, and the reduction must carry it exactly.
        for lane in 0..64usize {
            for quant in [0x80u8, 0x7f, 0x00] {
                let mut row = vec![0x55u8; Q2_BLOCK];
                row[..2].copy_from_slice(&SCALES[0]);
                row[2 + lane / 4] |= 3 << (2 * (lane % 4));
                let mut activation = vec![0u8; 2 * ACT_BLOCK];
                activation[..2].copy_from_slice(&SCALES[0]);
                activation[ACT_BLOCK..ACT_BLOCK + 2].copy_from_slice(&SCALES[0]);
                activation[2 + lane] = quant;
                compare(&row, &activation, &format!("lane {lane} quant {quant:#x}"));
            }
        }
    }

    /// Independent exact reading of one row: per prepared block, the `f64`
    /// product of its two fp16 scales and the `i64` sum of coded lane products.
    /// Decoded from the wire layout, without the row visitor or vector code.
    fn integer_blocks(dtype: DType, row: &[u8], activation: &[u8]) -> Vec<(f64, i64)> {
        let mut blocks = Vec::new();
        let mut prepared = activation.chunks_exact(ACT_BLOCK);
        match dtype {
            DType::Q2_0 => {
                for block in row.chunks_exact(Q2_BLOCK) {
                    let scale = f64::from(half(block));
                    for codes in block[2..].chunks_exact(8) {
                        let activation = prepared.next().unwrap();
                        let mut partial = 0i64;
                        for (byte, group) in codes.iter().zip(activation[2..].chunks_exact(4)) {
                            for (shift, &quant) in [0u8, 2, 4, 6].into_iter().zip(group) {
                                let code = i64::from((byte >> shift) & 3) - 1;
                                partial += code * i64::from(quant as i8);
                            }
                        }
                        let factor = scale * f64::from(half(activation));
                        blocks.push((factor, partial));
                    }
                }
            }
            DType::Q5_0 => {
                for block in row.chunks_exact(Q5_BLOCK) {
                    let activation = prepared.next().unwrap();
                    let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
                    let mut partial = 0i64;
                    for plane in 0..2 {
                        for (lane, &byte) in block[6..].iter().enumerate() {
                            let bit = (high >> (16 * plane as u32 + lane as u32)) & 1;
                            let code = (byte >> (4 * plane)) & 15 | (bit as u8) << 4;
                            let quant = activation[2 + 16 * plane + lane] as i8;
                            partial += (i64::from(code) - 16) * i64::from(quant);
                        }
                    }
                    let factor = f64::from(half(block)) * f64::from(half(activation));
                    blocks.push((factor, partial));
                }
            }
            _ => unreachable!("the integer leaves cover Q2_0 and Q5_0"),
        }
        blocks
    }

    /// The exact `f64` dot the integer reading gives for one row.
    fn exact_dot(dtype: DType, row: &[u8], activation: &[u8]) -> f64 {
        integer_blocks(dtype, row, activation)
            .into_iter()
            .map(|(factor, partial)| factor * partial as f64)
            .sum()
    }

    #[test]
    fn expert_leaves_match_scalar_bitwise_on_unit_scales() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Unit scales leave every lane product an integer, so the scalar
        // prepared dot and the exact integer reading are both exact and the
        // integer leaf must reproduce them bit for bit.
        for dtype in [DType::Q2_0, DType::Q5_0] {
            let (lanes_per_block, bytes) = dtype.block();
            for blocks in [1usize, 2, 7] {
                for salt in 0..SCALES.len() {
                    let mut row = packed_row(bytes, blocks, salt);
                    rescale(&mut row, bytes, UNIT);
                    let mut activation = prepared(blocks * lanes_per_block);
                    rescale(&mut activation, ACT_BLOCK, UNIT);
                    let scalar = dot_row(dtype, &row, &lanes(&activation)).unwrap();
                    let exact = exact_dot(dtype, &row, &activation) as f32;
                    let got = expert(dtype, &row, &activation);
                    assert_eq!(got.to_bits(), scalar.to_bits(), "{dtype:?} {blocks} {salt}");
                    assert_eq!(got.to_bits(), exact.to_bits(), "{dtype:?} {blocks} {salt}");
                }
            }
        }
    }

    #[test]
    fn expert_leaves_sweep_the_signed_minimum_lane_by_lane() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Every code at its maximum, unit scales and one lane at the other
        // signed extreme inside an all-127 or all--128 block: the pair sums
        // reach the leaf's largest magnitudes, and -128 is where `vpmaddubsw`
        // and any sign manoeuvre would differ. Uniform codes cannot show lane
        // order; the unit-scale and single-code fixtures do that.
        for dtype in [DType::Q2_0, DType::Q5_0] {
            let (lanes_per_block, bytes) = dtype.block();
            let mut row = vec![0xffu8; bytes];
            row[..2].copy_from_slice(&UNIT);
            for base in [127i8, -128] {
                let other = if base == 127 { -128 } else { 127 };
                for at in 0..lanes_per_block {
                    let quants: Vec<i8> = (0..lanes_per_block)
                        .map(|lane| if lane == at { other } else { base })
                        .collect();
                    let activation: Vec<u8> = quants
                        .chunks(32)
                        .flat_map(|quants| act_block(UNIT, quants))
                        .collect();
                    let scalar = dot_row(dtype, &row, &lanes(&activation)).unwrap();
                    let got = expert(dtype, &row, &activation);
                    assert_eq!(
                        got.to_bits(),
                        scalar.to_bits(),
                        "{dtype:?} {base} lane {at}"
                    );
                    assert_eq!(
                        got.to_bits(),
                        (exact_dot(dtype, &row, &activation) as f32).to_bits(),
                        "{dtype:?} {base} lane {at}"
                    );
                }
            }
        }
    }

    #[test]
    fn expert_leaves_align_each_weight_lane_with_its_prepared_lane() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // One distinct weight code and one nonzero quant lane, unit scales: the
        // exact result is that single centred product, so a swapped lane,
        // nibble half, or high-bit plane bit changes the value instead of
        // hiding in a uniform partial sum.
        for dtype in [DType::Q2_0, DType::Q5_0] {
            let (lanes_per_block, _) = dtype.block();
            let centred_code = if dtype == DType::Q2_0 { 2 } else { 15 };
            for lane in 0..lanes_per_block {
                let row = single_code_row(dtype, lane);
                for quant_lane in [
                    lane,
                    (lane + 7) % lanes_per_block,
                    (lane + lanes_per_block / 2) % lanes_per_block,
                ] {
                    let mut quants = vec![0i8; lanes_per_block];
                    quants[quant_lane] = 5;
                    let activation: Vec<u8> = quants
                        .chunks(32)
                        .flat_map(|quants| act_block(UNIT, quants))
                        .collect();
                    let want = if quant_lane == lane {
                        (centred_code * 5) as f32
                    } else {
                        0.0
                    };
                    let got = expert(dtype, &row, &activation);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dtype:?} code lane {lane} quant lane {quant_lane}"
                    );
                }
            }
        }
    }

    /// One packed row whose only nonzero code sits in `lane`; every other code
    /// is its type's zero code (1 for Q2_0, raw 16 for Q5_0) under unit scales.
    fn single_code_row(dtype: DType, lane: usize) -> Vec<u8> {
        let mut row = match dtype {
            DType::Q2_0 => vec![0x55u8; Q2_BLOCK],
            _ => {
                // Nibbles zero with every high-plane bit set encode code 16.
                let mut row = vec![0u8; Q5_BLOCK];
                row[2..6].fill(0xff);
                row
            }
        };
        row[..2].copy_from_slice(&UNIT);
        match dtype {
            DType::Q2_0 => row[2 + lane / 4] |= 3 << (2 * (lane % 4)),
            _ if lane < 16 => row[6 + lane] |= 15,
            _ => row[6 + lane - 16] |= 15 << 4,
        }
        row
    }

    #[test]
    fn expert_leaves_track_scalar_within_relative_l2() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Stored fp16 scales, one-block dot groups, unaligned operands: the
        // integer leaf groups a block into one rounded scale product, so only
        // this vector bound is expected to hold against the scalar row order.
        for dtype in [DType::Q2_0, DType::Q5_0] {
            let (lanes_per_block, bytes) = dtype.block();
            let (blocks, rows) = (40usize, 19usize);
            let (mut scalar_error, mut integer_error, mut norm) = (0.0f64, 0.0f64, 0.0f64);
            for salt in 0..rows {
                let row = packed_row(bytes, blocks, salt);
                let activation = prepared(blocks * lanes_per_block);
                // One byte of lead padding keeps both operands unaligned.
                let leading = |bytes: &[u8]| {
                    let mut padded = vec![0xa5u8];
                    padded.extend_from_slice(bytes);
                    padded
                };
                let (row, activation) = (leading(&row), leading(&activation));
                let (row, activation) = (&row[1..], &activation[1..]);
                let got = expert(dtype, row, activation);
                let scalar = dot_row(dtype, row, &lanes(activation)).unwrap();
                let exact = exact_dot(dtype, row, activation);
                assert!(got.is_finite() && scalar.is_finite(), "{dtype:?} {salt}");
                scalar_error += (f64::from(got) - f64::from(scalar)).powi(2);
                integer_error += (f64::from(got) - exact).powi(2);
                norm += exact.powi(2);
            }
            assert!(norm > 0.0);
            let scalar_rel_l2 = (scalar_error / norm).sqrt();
            let integer_rel_l2 = (integer_error / norm).sqrt();
            assert!(
                scalar_rel_l2 <= 1e-5,
                "{dtype:?} scalar rel-L2 {scalar_rel_l2:e}"
            );
            assert!(
                integer_rel_l2 <= 1e-5,
                "{dtype:?} integer rel-L2 {integer_rel_l2:e}"
            );
            println!("{dtype:?}: scalar rel-L2 {scalar_rel_l2:e}, exact rel-L2 {integer_rel_l2:e}");
        }
    }

    #[test]
    fn matches_prepared_projection_dot() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Inputs whose maximum magnitude is 127 encode as an fp16 scale of 1.0
        // with unchanged integer quants, so the same bytes can be built here
        // and the leaf compared with the production prepared dot.
        let width = 640;
        let input: Vec<f32> = (0..width)
            .map(|lane| {
                if lane % 32 == 0 {
                    127.0
                } else {
                    (((lane * 29 + 7) % 255) as i32 - 127) as f32
                }
            })
            .collect();
        assert_eq!(
            input.iter().copied().map(|x| x.abs()).fold(0.0, f32::max),
            127.0
        );
        let mut activation = Vec::with_capacity(width / 32 * ACT_BLOCK);
        for block in input.chunks_exact(32) {
            let quants: Vec<i8> = block.iter().map(|&x| x as i8).collect();
            activation.extend(act_block([0x00, 0x3c], &quants));
        }

        for blocks in [1usize, 10] {
            let row = packed_row(Q2_BLOCK, blocks, 1);
            let prepared = prepare_projection_input(DType::Q2_0, &input[..blocks * 64]).unwrap();
            // Safety: the row and operand hold the same block count.
            let got = unsafe { q2_0(&row, &activation[..blocks * 2 * ACT_BLOCK]) };
            assert_eq!(
                got.to_bits(),
                prepared.dot_row_scalar(&row).unwrap().to_bits(),
                "Q2_0 blocks {blocks}"
            );

            let row = packed_row(Q5_BLOCK, blocks, 2);
            let prepared = prepare_projection_input(DType::Q5_0, &input[..blocks * 32]).unwrap();
            // Safety: as above for Q5_0 geometry.
            let got = unsafe { q5_0(&row, &activation[..blocks * ACT_BLOCK]) };
            assert_eq!(
                got.to_bits(),
                prepared.dot_row_scalar(&row).unwrap().to_bits(),
                "Q5_0 blocks {blocks}"
            );
        }
    }
}
