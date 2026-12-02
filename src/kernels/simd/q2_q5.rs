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
