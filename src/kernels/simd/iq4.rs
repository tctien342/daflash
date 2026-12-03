//! IQ4_NL and IQ4_XS packed-row leaves for prepared projections (KER-04, M5).
//!
//! Compiled for x86-64 only; the declaring module gates it. Both leaves take
//! one complete packed weight row and the prepared activation blocks for the
//! same width, and return the row dot. The caller owns every check:
//!
//! * `weights` is a nonzero whole number of IQ4 blocks: 18 bytes / 32 lanes for
//!   IQ4_NL, 136 bytes / 256 lanes for IQ4_XS (`manifest::DType::block`).
//! * `input` holds the prepared operand for that same width: Q8_0 blocks of 34
//!   bytes for IQ4_NL, Q8_K blocks of 292 bytes for IQ4_XS. Its block count
//!   times the weight block bytes equals `weights.len()`.
//! * The CPU supports AVX2. Nothing here probes features or revalidates shape.
//!
//! Both slices may be unaligned; every load stays inside its own block range
//! and no lane is presumed to be padding. Neither leaf allocates, writes, or
//! keeps state, and both are free of fused operations.
//!
//! Arithmetic is the scalar prepared projection's own. The binary16 block scale
//! (with the integer group scale for IQ4_XS) is applied to the codebook value,
//! the prepared activation quant is dequantized into f32, the two are
//! multiplied, and the products enter one f32 accumulator in row order. Only
//! the nibble unpack, the codebook lookup and those two rounded multiplies are
//! vectorized, so a row is bit-identical to the scalar prepared dot: same
//! intermediate values, same rounding, same addition order. The pinned x86
//! GGML kernels for these types accumulate integer lanes instead; reproducing
//! that lane tree would change the result and is not what these leaves are for.
//!
//! [`iq4_nl_expert`] and [`iq4_xs_expert`] are the integer-lane counterparts of
//! the two leaves above. They read the same prepared blocks, sum the exact
//! `code * quant` products of one 32-lane group in i32, and apply that group's
//! scale once, which is the pinned kernels' shape. The integer partials carry no
//! rounding, so a row differs from the ordered leaves only by where the scale
//! multiplies land; the two agree to the bound their tests pin. The quant is the
//! unsigned magnitude operand of `vpmaddubsw`, so a prepared `-128` keeps its 128
//! magnitude, and the codebook is the signed operand, whose largest magnitude is
//! 127 and therefore cannot overflow when negated. The same bounds keep every
//! `vpmaddubsw` pair inside i16, so no pair saturates.

use crate::kernels::half;
use std::arch::x86_64::*;

/// GGML `kvalues_iq4nl` in the pinned order; licence in `kernels/GGML-LICENSE`.
const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Lanes that share one set of sixteen IQ4 quant bytes.
const GROUP_LANES: usize = 32;
/// Prepared activation lanes converted per vector.
const VECTOR_LANES: usize = 8;
/// IQ4_NL block: binary16 scale, then sixteen quant bytes.
const IQ4_NL_BYTES: usize = 18;
/// IQ4_XS block: binary16 scale, high group-scale bits, four low-scale bytes,
/// then 8 groups of sixteen quant bytes.
const IQ4_XS_BYTES: usize = 136;
const IQ4_XS_GROUPS: usize = 8;
/// Q8_0 block: binary16 scale, then 32 signed quants.
const Q8_0_BYTES: usize = 34;
const Q8_0_QUANTS: usize = 2;
/// Q8_K block: f32 scale, 256 signed quants, then sixteen signed sums that the
/// IQ4 dot does not read.
const Q8_K_BYTES: usize = 4 + 256 + 32;
const Q8_K_QUANTS: usize = 4;

/// Dot one IQ4_NL weight row with the prepared Q8_0 operand of the same width.
///
/// # Safety
/// AVX2 must be available. `weights` must be a nonzero multiple of 18 bytes and
/// `input` must hold exactly `weights.len() / 18` Q8_0 blocks, as documented in
/// the module contract; both slices may be unaligned.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq4_nl(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert!(!weights.is_empty() && weights.len().is_multiple_of(IQ4_NL_BYTES));
    debug_assert_eq!(weights.len() / IQ4_NL_BYTES * Q8_0_BYTES, input.len());
    // Safety: AVX2 covers the SSSE3 and AVX loads below, and each load stays
    // inside one checked block of a slice the caller sized.
    let table = unsafe { _mm_loadu_si128(CODEBOOK.as_ptr().cast()) };
    let mut acc = 0.0;
    for (block, prepared) in weights
        .chunks_exact(IQ4_NL_BYTES)
        .zip(input.chunks_exact(Q8_0_BYTES))
    {
        let scale = _mm256_set1_ps(half(block));
        let activation = _mm256_set1_ps(half(prepared));
        // Safety: the block holds sixteen quant bytes at 2..18 and the matching
        // prepared block holds 32 quants at 2..34.
        let products = unsafe {
            group_products(
                _mm_loadu_si128(block.as_ptr().add(2).cast()),
                table,
                scale,
                activation,
                prepared.as_ptr().add(Q8_0_QUANTS),
            )
        };
        // One ordered fold over the whole block, exactly as the scalar path.
        for product in products {
            acc += product;
        }
    }
    acc
}

/// Dot one IQ4_XS weight row with the prepared Q8_K operand of the same width.
///
/// # Safety
/// AVX2 must be available. `weights` must be a nonzero multiple of 136 bytes
/// and `input` must hold exactly `weights.len() / 136` Q8_K blocks, as
/// documented in the module contract; both slices may be unaligned.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq4_xs(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert!(!weights.is_empty() && weights.len().is_multiple_of(IQ4_XS_BYTES));
    debug_assert_eq!(weights.len() / IQ4_XS_BYTES * Q8_K_BYTES, input.len());
    // Safety: see `iq4_nl`; the Q8_K scale is the leading f32 of each block.
    let table = unsafe { _mm_loadu_si128(CODEBOOK.as_ptr().cast()) };
    let mut acc = 0.0;
    for (block, prepared) in weights
        .chunks_exact(IQ4_XS_BYTES)
        .zip(input.chunks_exact(Q8_K_BYTES))
    {
        let d = half(block);
        let high = u16::from_le_bytes([block[2], block[3]]);
        let activation = _mm256_set1_ps(f32::from_le_bytes([
            prepared[0],
            prepared[1],
            prepared[2],
            prepared[3],
        ]));
        for group in 0..IQ4_XS_GROUPS {
            // Groups pair their low scale nibbles in byte 4 + group / 2 and take
            // the top two scale bits from the shared high word, then bias by -32.
            let low = (block[4 + group / 2] >> (4 * (group % 2))) & 0x0f;
            let scale = i16::from(low) | (((high >> (2 * group)) & 3) as i16) << 4;
            let group_scale = _mm256_set1_ps(d * f32::from(scale - 32));
            // Safety: this group covers sixteen quant bytes at 8 + 16 * group and
            // the prepared block carries its 32 quants at 4 + 32 * group.
            let products = unsafe {
                group_products(
                    _mm_loadu_si128(block.as_ptr().add(8 + 16 * group).cast()),
                    table,
                    group_scale,
                    activation,
                    prepared.as_ptr().add(Q8_K_QUANTS + GROUP_LANES * group),
                )
            };
            for product in products {
                acc += product;
            }
        }
    }
    acc
}

/// Dot one IQ4_NL weight row with the prepared Q8_0 operand of the same width,
/// accumulating each block's integer lane products before the scale.
///
/// # Safety
/// The same contract as [`iq4_nl`]: AVX2 must be available, `weights` must be a
/// nonzero multiple of 18 bytes and `input` must hold exactly
/// `weights.len() / 18` Q8_0 blocks; both slices may be unaligned.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq4_nl_expert(weights: &[u8], input: &[u8]) -> f32 {
    // Safety: same AVX2 and row-geometry contract.
    unsafe { iq4_nl_grouped::<false>(weights, input) }
}

/// # Safety
/// Requires F16C as well as the contract of [`iq4_nl_expert`].
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn iq4_nl_expert_f16c(weights: &[u8], input: &[u8]) -> f32 {
    // Safety: AVX2, F16C and complete checked row blocks.
    unsafe { iq4_nl_grouped::<true>(weights, input) }
}

#[inline(always)]
unsafe fn iq4_nl_grouped<const F16C: bool>(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert!(!weights.is_empty() && weights.len().is_multiple_of(IQ4_NL_BYTES));
    debug_assert_eq!(weights.len() / IQ4_NL_BYTES * Q8_0_BYTES, input.len());
    // Safety: as `iq4_nl`; one 16-byte codebook and one block pair per group.
    let table = unsafe { _mm_loadu_si128(CODEBOOK.as_ptr().cast()) };
    let mut acc = 0.0;
    for (block, prepared) in weights
        .chunks_exact(IQ4_NL_BYTES)
        .zip(input.chunks_exact(Q8_0_BYTES))
    {
        let scale = if F16C {
            // Safety: only the F16C entry enables this path; both are full blocks.
            unsafe { super::expert::half_product_f16c(block, prepared) }
        } else {
            half(block) * half(prepared)
        };
        // Safety: the block holds sixteen quant bytes at 2..18 and the matching
        // prepared block exactly 32 quants at 2..34.
        let products = unsafe {
            super::expert::dot_i8_32(
                iq4_codes(_mm_loadu_si128(block.as_ptr().add(2).cast()), table),
                _mm256_loadu_si256(prepared.as_ptr().add(Q8_0_QUANTS).cast()),
            )
        };
        acc += scale * products as f32;
    }
    acc
}

/// Dot one IQ4_XS weight row with the prepared Q8_K operand of the same width,
/// accumulating each group's integer lane products before its group scale.
///
/// # Safety
/// The same contract as [`iq4_xs`]: AVX2 must be available, `weights` must be a
/// nonzero multiple of 136 bytes and `input` must hold exactly
/// `weights.len() / 136` Q8_K blocks; both slices may be unaligned.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq4_xs_expert(weights: &[u8], input: &[u8]) -> f32 {
    // Safety: same AVX2 and row-geometry contract.
    unsafe { iq4_xs_grouped::<false>(weights, input) }
}

/// # Safety
/// Requires F16C as well as the contract of [`iq4_xs_expert`].
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn iq4_xs_expert_f16c(weights: &[u8], input: &[u8]) -> f32 {
    // Safety: AVX2, F16C and complete checked row blocks.
    unsafe { iq4_xs_grouped::<true>(weights, input) }
}

#[inline(always)]
unsafe fn iq4_xs_grouped<const F16C: bool>(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert!(!weights.is_empty() && weights.len().is_multiple_of(IQ4_XS_BYTES));
    debug_assert_eq!(weights.len() / IQ4_XS_BYTES * Q8_K_BYTES, input.len());
    // Safety: as `iq4_nl_expert`; the Q8_K scale is the leading f32 of each
    // block and each group reads its own sixteen quant bytes.
    let table = unsafe { _mm_loadu_si128(CODEBOOK.as_ptr().cast()) };
    let mut acc = 0.0;
    for (block, prepared) in weights
        .chunks_exact(IQ4_XS_BYTES)
        .zip(input.chunks_exact(Q8_K_BYTES))
    {
        let d = if F16C {
            // Safety: only the F16C entry enables this path on a full block.
            unsafe { super::expert::half_f16c(block) }
        } else {
            half(block)
        };
        let high = u16::from_le_bytes([block[2], block[3]]);
        let activation = f32::from_le_bytes([prepared[0], prepared[1], prepared[2], prepared[3]]);
        for group in 0..IQ4_XS_GROUPS {
            let low = (block[4 + group / 2] >> (4 * (group % 2))) & 0x0f;
            let scale = i16::from(low) | (((high >> (2 * group)) & 3) as i16) << 4;
            let group_scale = (d * f32::from(scale - 32)) * activation;
            // Safety: this group covers sixteen quant bytes at 8 + 16 * group and
            // the prepared block carries its 32 quants at 4 + 32 * group.
            let products = unsafe {
                super::expert::dot_i8_32(
                    iq4_codes(
                        _mm_loadu_si128(block.as_ptr().add(8 + 16 * group).cast()),
                        table,
                    ),
                    _mm256_loadu_si256(
                        prepared
                            .as_ptr()
                            .add(Q8_K_QUANTS + GROUP_LANES * group)
                            .cast(),
                    ),
                )
            };
            acc += group_scale * products as f32;
        }
    }
    acc
}

/// One IQ4 group's 32 signed codes in row order: plane zero is the low nibble
/// of each of the sixteen packed bytes, plane one its high nibble.
///
/// # Safety
/// AVX2 must be available and `packed` must hold sixteen readable IQ4 bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq4_codes(packed: __m128i, table: __m128i) -> __m256i {
    let mask = _mm_set1_epi8(0x0f);
    let low = _mm_shuffle_epi8(table, _mm_and_si128(packed, mask));
    // The 16-bit shift borrows the neighbouring byte; the byte mask drops it, so
    // each lane keeps only its own high nibble.
    let high = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(packed), mask));
    _mm256_set_m128i(high, low)
}

/// The 32 lane products of one IQ4 group, in row order: plane zero is the low
/// nibble of each quant byte, plane one its high nibble.
///
/// Each product is `fl(fl(scale * code) * fl(activation * quant))`, the same
/// three separately rounded operations the scalar decode and dot perform.
///
/// # Safety
/// AVX2 must be available, `quants` must hold sixteen readable IQ4 quant bytes
/// and `activation` 32 readable prepared quants.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn group_products(
    quants: __m128i,
    table: __m128i,
    scale: __m256,
    activation: __m256,
    quants_at: *const u8,
) -> [f32; GROUP_LANES] {
    let low = _mm_and_si128(quants, _mm_set1_epi8(0x0f));
    // The 16-bit shift borrows the neighbouring byte; the byte mask drops it, so
    // each lane keeps only its own high nibble.
    let high = _mm_and_si128(_mm_srli_epi16::<4>(quants), _mm_set1_epi8(0x0f));
    let mut products = [0.0f32; GROUP_LANES];
    for (plane, nibbles) in [low, high].into_iter().enumerate() {
        let codes = _mm_shuffle_epi8(table, nibbles);
        let planes = [codes, _mm_srli_si128::<8>(codes)];
        for (vector, codes) in planes.into_iter().enumerate() {
            let offset = 16 * plane + VECTOR_LANES * vector;
            let code = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
            // Safety: `offset` is at most 24, so these eight prepared quants stay
            // inside the caller's 32-lane group.
            let quant = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                _mm_loadl_epi64(quants_at.add(offset).cast())
            }));
            let product =
                _mm256_mul_ps(_mm256_mul_ps(scale, code), _mm256_mul_ps(activation, quant));
            // Safety: `products` holds GROUP_LANES f32 and `offset` is a multiple
            // of eight below that; storeu accepts an unaligned destination.
            unsafe { _mm256_storeu_ps(products.as_mut_ptr().add(offset), product) };
        }
    }
    products
}

#[cfg(test)]
#[path = "iq4/tests.rs"]
mod tests;
