//! Integer reductions shared by prepared routed experts.

use std::arch::x86_64::*;

/// Encode one prepared Q8_K sum group and return its exact signed sum.
///
/// # Safety
/// Requires AVX2, sixteen f32 inputs and sixteen output bytes. Products
/// `id * input` must be finite and within the Q8_K scale range (±128).
#[target_feature(enable = "avx2")]
pub(in crate::kernels) unsafe fn encode_q8_k_group(id: f32, input: &[f32], out: &mut [u8]) -> i16 {
    debug_assert_eq!(input.len(), 16);
    debug_assert_eq!(out.len(), 16);
    let id = _mm256_set1_ps(id);
    // Safety: the two unaligned eight-lane reads are inside this input group.
    let (a, b) = unsafe {
        (
            _mm256_mul_ps(id, _mm256_loadu_ps(input.as_ptr())),
            _mm256_mul_ps(id, _mm256_loadu_ps(input.as_ptr().add(8))),
        )
    };
    let round = |v| {
        _mm256_cvttps_epi32(_mm256_round_ps::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(v))
    };
    let words = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(round(a), round(b)));
    let bytes = _mm_packs_epi16(
        _mm256_castsi256_si128(words),
        _mm256_extracti128_si256::<1>(words),
    );
    // Safety: the output is exactly one unaligned 16-byte group.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), bytes) };
    let pairs = _mm_maddubs_epi16(_mm_set1_epi8(1), bytes);
    let totals = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
    let totals = _mm_hadd_epi32(totals, totals);
    _mm_cvtsi128_si32(_mm_hadd_epi32(totals, totals)) as i16
}

/// Decode one fp16 scale on the F16C expert path.
///
/// # Safety
/// Requires F16C and at least two bytes in `block`.
#[inline]
#[target_feature(enable = "f16c")]
pub(super) unsafe fn half_f16c(block: &[u8]) -> f32 {
    let bits = i32::from(u16::from_le_bytes([block[0], block[1]]));
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
}

/// Decode and multiply two fp16 scales with one conversion.
///
/// # Safety
/// Requires F16C and at least two bytes in each block.
#[inline]
#[target_feature(enable = "f16c")]
pub(super) unsafe fn half_product_f16c(w: &[u8], x: &[u8]) -> f32 {
    let bits = i32::from_le_bytes([w[0], w[1], x[0], x[1]]);
    let scales = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    _mm_cvtss_f32(_mm_mul_ss(scales, _mm_shuffle_ps::<0x55>(scales, scales)))
}

/// Sum 32 signed code × signed quant pairs. Codes are in `-127..=127`, so
/// their sign can be flipped without overflow. Quant magnitude is unsigned
/// (including 128), making every pair at most 32,512 in magnitude, below i16
/// saturation. All subsequently summed values fit i32 exactly.
///
/// # Safety
/// Requires AVX2 and codes in the documented range.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_i8_32(codes: __m256i, quants: __m256i) -> i32 {
    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(quants), _mm256_sign_epi8(codes, quants));
    let quarters = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    // SAFETY: AVX2 is available at this call site.
    unsafe { sum_i32_8(quarters) }
}

/// Reduce eight scaled dot-product lanes at the end of a row.
///
/// # Safety
/// Requires AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn sum_f32_8(lanes: __m256) -> f32 {
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehdup_ps(pairs)))
}

/// # Safety
/// Requires AVX2. The total and intermediate additions must fit i32 for a
/// mathematical sum; all callers supply bounded dot products.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn sum_i32_8(lanes: __m256i) -> i32 {
    let halves = _mm_add_epi32(
        _mm256_castsi256_si128(lanes),
        _mm256_extracti128_si256::<1>(lanes),
    );
    let pairs = _mm_hadd_epi32(halves, halves);
    _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs))
}
