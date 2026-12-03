//! AVX2 leaves for the Q8_0, BF16 and F32 prepared projections (KER-04, M5).
//!
//! Each leaf borrows one complete packed weight row and the matching prepared
//! activation row (see [`crate::kernels::PreparedInput`]) and returns the same
//! f32 dot as the scalar prepared kernel in `kernels/activation.rs`, which
//! stays the oracle and the fallback. A leaf never prepares, validates,
//! allocates or writes state: shape, dtype and packed length are checked by the
//! dispatcher before it is entered, and the row may be unaligned.
//!
//! Q8_0 and F32 keep the pinned Broadwell lane structure of the scalar path and
//! are bit-identical to it. BF16 has no pinned vector tree in the scalar
//! prepared path (it accumulates in row order in f32), so the leaf vectorizes
//! only the decode and the product and keeps that ordered fold.

use crate::kernels::half;

/// One Q8_0 block: binary16 block scale and 32 signed quants.
const Q8_0_BYTES: usize = 34;
/// F32 lanes per pinned accumulator and per vector step.
const F32_STEP: usize = 32;

/// One Q8_0 packed row against one prepared Q8_0 activation row.
///
/// Pinned Broadwell `ggml_vec_dot_q8_0_q8_0` lane structure: eight exact i32
/// partials per 32-lane block, one fused block-scale multiply-add into each
/// lane, then the kernel's `hsum_float_8` tree.
///
/// # Safety
///
/// The caller must have detected AVX2 and FMA on this CPU, and pass one
/// complete Q8_0 row with its prepared activation: both slices are the same
/// whole number of 34-byte blocks with no padding. Prepared quants are within
/// `-127..=127`, which is what keeps the sign and saturating-pair tricks exact
/// (a `-128` activation byte can saturate the pair sum). Unaligned loads are
/// fine.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q8_0(weights: &[u8], input: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), input.len());
    // Safety: both slices hold whole blocks, so the 32-byte loads at `+2` stay
    // inside the current block.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for (weight, activation) in weights
            .chunks_exact(Q8_0_BYTES)
            .zip(input.chunks_exact(Q8_0_BYTES))
        {
            let d = _mm256_set1_ps(half(weight) * half(activation));
            let w = _mm256_loadu_si256(weight.as_ptr().add(2).cast());
            let x = _mm256_loadu_si256(activation.as_ptr().add(2).cast());
            // |w| is exact for every i8 but -128, whose products with prepared
            // quants (<=127) still fit the 16-bit pair sum. `madd` then adds two
            // pairs into the i32 partial of one 4-lane group.
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            let groups = _mm256_madd_epi16(pairs, ones);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(groups), acc);
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
            + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
    }
}

/// One BF16 packed row against one prepared BF16 activation row.
///
/// The scalar path for this dtype sums the products in row order in f32, so the
/// leaf only unpacks and multiplies eight lanes at a time and adds the eight
/// rounded products in that same order. No FMA, no reassociation: the result is
/// bit-identical to the scalar prepared dot.
///
/// # Safety
///
/// The caller must have detected AVX2 on this CPU, and pass one complete BF16
/// row with its prepared activation: both slices hold the same width of
/// little-endian binary16 lanes (`2 * width` bytes) with no padding. Unaligned
/// loads are fine.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn bf16(weights: &[u8], input: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), input.len());
    let width = weights.len() / 2;
    let body = width - width % 8;
    // Safety: the body covers `body <= width` whole 8-lane groups, so every
    // 16-byte load at `2 * lane` stays inside both slices.
    unsafe {
        let mut sum = 0.0f32;
        let mut products = [0.0f32; 8];
        for offset in (0..body * 2).step_by(16) {
            let w = _mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(weights.as_ptr().add(offset).cast())),
                16,
            );
            let x = _mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(input.as_ptr().add(offset).cast())),
                16,
            );
            let product = _mm256_mul_ps(_mm256_castsi256_ps(w), _mm256_castsi256_ps(x));
            _mm256_storeu_ps(products.as_mut_ptr(), product);
            for &product in &products {
                sum += product;
            }
        }
        for lane in body..width {
            sum += bf16_lane(weights, lane) * bf16_lane(input, lane);
        }
        sum
    }
}

/// One F32 packed row against the borrowed prepared F32 activations.
///
/// Pinned Broadwell `ggml_vec_dot_f32`: four 8-lane fused accumulators over a
/// 32-lane step in row order, the macro's tree reduction, then the scalar
/// remainder in row order with each product rounded before it is added.
///
/// # Safety
///
/// The caller must have detected AVX2 and FMA on this CPU, and pass one
/// complete F32 row (`4 * input.len()` bytes, little-endian) with the prepared
/// activation it was prepared for. Unaligned loads are fine.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn f32(weights: &[u8], input: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), input.len() * 4);
    let width = input.len();
    let body = width - width % F32_STEP;
    // Safety: the body covers `body <= width` whole 32-lane steps, so every
    // 32-byte weight load at `4 * lane` and 8-lane activation load at `lane`
    // stays inside its slice.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (values, bytes) in input[..body]
            .chunks_exact(F32_STEP)
            .zip(weights[..body * 4].chunks_exact(F32_STEP * 4))
        {
            for (lane, (value, weight)) in acc
                .iter_mut()
                .zip(values.chunks_exact(8).zip(bytes.chunks_exact(32)))
            {
                *lane = _mm256_fmadd_ps(
                    _mm256_loadu_ps(weight.as_ptr().cast()),
                    _mm256_loadu_ps(value.as_ptr()),
                    *lane,
                );
            }
        }
        let mut lanes = [[0.0f32; 8]; 4];
        for (lane, values) in lanes.iter_mut().zip(acc) {
            _mm256_storeu_ps(lane.as_mut_ptr(), values);
        }
        let lane_sum =
            |lane: usize| (lanes[0][lane] + lanes[2][lane]) + (lanes[1][lane] + lanes[3][lane]);
        let folded = |lane: usize| lane_sum(lane) + lane_sum(lane + 8 / 2);
        let mut sum = (folded(0) + folded(1)) + (folded(2) + folded(3));
        for (value, weight) in input[body..]
            .iter()
            .zip(weights[body * 4..].chunks_exact(4))
        {
            sum += f32::from_bits(crate::kernels::le_u32(weight)) * value;
        }
        sum
    }
}

/// Project paired rows from exact F32 high words. The upper 16 bits in
/// each word are row A; the lower 16 are row B. Both keep four independent
/// FMA chains and the same reduction tree as the ordinary F32 dot.
///
/// # Safety
/// AVX2/FMA must be available. Input width is a positive multiple of 32.
/// Packed holds input.len() words per pair, and out has two slots per pair.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn f32_high_words(packed: &[u32], input: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert!(input.len() > 0 && input.len().is_multiple_of(32));
    debug_assert_eq!(packed.len() / input.len() * 2, out.len());
    let mask = _mm256_set1_epi32(0xffff_0000u32 as i32);
    let fold = |acc: [__m256; 4]| {
        // SAFETY: called only from this AVX2+FMA leaf.
        unsafe {
            let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
            let lanes = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            let halves = _mm_hadd_ps(lanes, lanes);
            _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps::<0x55>(halves, halves)))
        }
    };
    for (weights, output) in packed
        .chunks_exact(input.len())
        .zip(out.chunks_exact_mut(2))
    {
        let mut a = [_mm256_setzero_ps(); 4];
        let mut b = [_mm256_setzero_ps(); 4];
        for (x, w) in input.chunks_exact(32).zip(weights.chunks_exact(32)) {
            for lane in 0..4 {
                // SAFETY: lane is one of four 8-wide groups in these whole chunks.
                unsafe {
                    let words = _mm256_loadu_si256(w.as_ptr().add(lane * 8).cast());
                    let x = _mm256_loadu_ps(x.as_ptr().add(lane * 8));
                    let wa = _mm256_castsi256_ps(_mm256_and_si256(words, mask));
                    let wb = _mm256_castsi256_ps(_mm256_slli_epi32(words, 16));
                    a[lane] = _mm256_fmadd_ps(wa, x, a[lane]);
                    b[lane] = _mm256_fmadd_ps(wb, x, b[lane]);
                }
            }
        }
        output[0] = fold(a);
        output[1] = fold(b);
    }
}

/// Expand one little-endian binary16 lane of a BF16 row.
fn bf16_lane(row: &[u8], lane: usize) -> f32 {
    let bytes = [row[2 * lane], row[2 * lane + 1]];
    f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16)
}

#[cfg(test)]
#[path = "q8_bf16_f32/tests.rs"]
mod tests;
