//! AVX2 IQ3_XXS row dot against one prepared Q8_K activation (KER-04, M5).
//!
//! The leaf unpacks the grid codes and activation quants and computes the
//! same group scale and separately rounded weight, activation and product as
//! the portable prepared dot. Negation flips the weight's sign bit. The 256
//! products of each block enter one f32 accumulator in row order.
//!
//! The pinned `ggml_vec_dot_iq3_xxs_q8_K` lane tree rounds differently. It is
//! not suitable for the registry's scalar-parity contract.

use super::super::{ggml_tables::IQ3XXS_GRID, half, le_u32};
use core::arch::x86_64::{
    __m128i, __m256, _mm_cvtsi64_si128, _mm_loadl_epi64, _mm256_castsi256_ps, _mm256_cvtepi8_epi32,
    _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_mul_ps, _mm256_set1_ps, _mm256_slli_epi32,
    _mm256_storeu_ps, _mm256_xor_ps,
};

/// Lanes of one IQ3_XXS block, and of the prepared Q8_K block that feeds it.
const LANES: usize = 256;
/// Grid index bytes: one per four-lane grid word.
const GRID_BYTES: usize = LANES / 4;
/// Sign/scale bytes: one 32-bit word per 32-lane group, holding four seven-bit
/// sign masks and the group's 4-bit scale.
const SIGN_BYTES: usize = LANES / 8;
/// Packed IQ3_XXS bytes per block: binary16 scale, grid indexes, sign/scale.
const BLOCK_BYTES: usize = 2 + GRID_BYTES + SIGN_BYTES;
/// Prepared Q8_K bytes per block: f32 scale, 256 quants, sixteen i16 lane sums.
/// This leaf reads only the scale and the quants.
const INPUT_BYTES: usize = 4 + LANES + 2 * (LANES / 16);
/// 32-lane groups per block, and the four eight-lane sub-blocks in each.
const GROUPS: usize = LANES / 32;
const SUBS: usize = 4;

/// Dot one packed IQ3_XXS row against one prepared Q8_K input, using the
/// portable prepared dot's scalar accumulation order.
///
/// # Safety
///
/// The caller (the prepared projection dispatcher) must have established:
/// * `weights` is exactly one IQ3_XXS row of `blocks * 98` bytes and `input`
///   the matching prepared Q8_K bytes, `blocks * 292`, for the same width. A
///   short `input` stops the loop instead of reading padding.
/// * The CPU supports `avx2`. The dispatcher's feature check, not this leaf,
///   decides availability; no FMA is used or required.
///
/// Either slice may start at any address: every load is unaligned and reads
/// only the checked block bytes. No allocation (one 1 KiB stack buffer holds a
/// block's products), no state write.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq3_xxs(weights: &[u8], input: &[u8]) -> f32 {
    debug_assert!(weights.len().is_multiple_of(BLOCK_BYTES));
    debug_assert_eq!(
        weights.len() / BLOCK_BYTES * INPUT_BYTES,
        input.len(),
        "packed and prepared block counts must match"
    );
    let mut products = [0.0_f32; LANES];
    let mut sum = 0.0_f32;
    // Safety: the caller established `avx2` and the exact block extents, so
    // every intrinsic and offset below stays inside both slices.
    unsafe {
        for (weight, prepared) in weights
            .chunks_exact(BLOCK_BYTES)
            .zip(input.chunks_exact(INPUT_BYTES))
        {
            let grid = &weight[2..2 + GRID_BYTES];
            let signs = &weight[2 + GRID_BYTES..];
            let block_scale = half(weight);
            // One broadcast activation scale per block; each lane's
            // `d_act * q` rounding is the scalar's own.
            let scale_act = _mm256_set1_ps(f32::from_bits(le_u32(prepared)));
            let q8 = prepared.as_ptr().add(4);
            for group in 0..GROUPS {
                let aux = le_u32(signs.get_unchecked(4 * group..));
                // The scalar's group scale: `d * (0.5 + n) * 0.5`.
                let scale = _mm256_set1_ps(block_scale * (0.5 + (aux >> 28) as f32) * 0.5);
                for sub in 0..SUBS {
                    let at = 8 * group + 2 * sub;
                    // Safety: two grid index bytes and eight quants of this
                    // 32-lane group, inside the checked block.
                    let codes = grid_codes(*grid.get_unchecked(at), *grid.get_unchecked(at + 1));
                    let quants = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        q8.add(32 * group + 8 * sub).cast::<__m128i>(),
                    ));
                    // Seven sign bits cover the eight lanes of the sub-block.
                    let sign7 = ((aux >> (7 * sub as u32)) & 127) as usize;
                    let negate = _mm256_slli_epi32::<31>(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                        SIGN_BITS[sign7] as i64,
                    )));
                    let weight =
                        _mm256_xor_ps(_mm256_mul_ps(scale, codes), _mm256_castsi256_ps(negate));
                    let activation = _mm256_mul_ps(scale_act, _mm256_cvtepi32_ps(quants));
                    _mm256_storeu_ps(
                        products.as_mut_ptr().add(32 * group + 8 * sub),
                        _mm256_mul_ps(weight, activation),
                    );
                }
            }
            // The gate's ordering: one f32 addition per lane, in row order.
            for &product in &products {
                sum += product;
            }
        }
    }
    sum
}

/// The eight grid codes of one 32-lane group's sub-block, as f32 lanes.
///
/// The first grid word fills lanes 0..4 (plane 0) and the second lanes 4..8
/// (plane 1), which is the packed block's own `plane * 4 + lane` lane order.
#[inline]
unsafe fn grid_codes(first: u8, second: u8) -> __m256 {
    // Safety: grid indexes are bytes, so both lookups are inside the table.
    unsafe {
        let packed = u64::from(*IQ3XXS_GRID.get_unchecked(usize::from(first)))
            | (u64::from(*IQ3XXS_GRID.get_unchecked(usize::from(second))) << 32);
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed as i64)))
    }
}

/// Eight sign flag bytes per seven-bit pattern: byte `lane` is 1 when the lane
/// is negated. Upstream stores the same masks as `keven_signs_q2xs`, where the
/// parity of the seven bits supplies the eighth.
const SIGN_BITS: [u64; 128] = sign_bits_table();

const fn sign_bits_table() -> [u64; 128] {
    let mut table = [0_u64; 128];
    let mut index = 0;
    while index < 128 {
        let signs7 = index as u8;
        let signs = signs7 | (((signs7.count_ones() & 1) as u8) << 7);
        let mut bits = 0_u64;
        let mut lane = 0;
        while lane < 8 {
            if (signs >> lane) & 1 == 1 {
                bits |= 1_u64 << (8 * lane);
            }
            lane += 1;
        }
        table[index] = bits;
        index += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::decode_row;
    use crate::manifest::DType;

    #[test]
    #[ignore = "requires the original-pack L0 IQ3_XXS routed fixtures and GCC results"]
    fn routed_gate_up_rows_match_prepared_scalar_and_gcc() {
        use crate::kernels::{activation::simd_entries, prepare_projection_input};
        use std::{
            fs::File,
            io::{Read, Seek, SeekFrom},
            path::PathBuf,
        };

        const WIDTH: usize = 2560;
        const ROWS: usize = 640;
        const PLANES: usize = 10;
        assert!(
            super::super::select(DType::IQ3XXS).is_some(),
            "requires AVX2"
        );
        let root = PathBuf::from(std::env::var_os("DAFLASH_IQ3_CASES").unwrap());
        let mut acts = File::open(std::env::var_os("DAFLASH_IQ3_ACTS").unwrap()).unwrap();
        let read_capture = |file: &mut File, offset, size| {
            file.seek(SeekFrom::Start(offset)).unwrap();
            let mut bytes = vec![0; size];
            file.read_exact(&mut bytes).unwrap();
            bytes
        };
        // This is the second hc_mixed-0, the producer for the routed MoE.
        let x = read_capture(&mut acts, 43_748_608, WIDTH * 4);
        let x: Vec<f32> = x
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let prepared = prepare_projection_input(DType::IQ3XXS, &x).unwrap();
        assert_eq!(
            prepared.prepared_bytes().unwrap(),
            std::fs::read(root.join("act_q8k.bin")).unwrap()
        );
        let stride = DType::IQ3XXS.row_bytes(WIDTH as u64).unwrap();
        for (name, offset) in [("gate", 43_777_488), ("up", 43_803_088)] {
            let weights = std::fs::read(root.join(format!("rows_{name}.bin"))).unwrap();
            let gcc = std::fs::read(root.join(format!("gcc_{name}.f32le"))).unwrap();
            assert_eq!(weights.len(), stride * ROWS * PLANES);
            assert_eq!(gcc, read_capture(&mut acts, offset, ROWS * PLANES * 4));
            let before = simd_entries();
            let mut error = 0.0;
            let mut norm = 0.0;
            for (i, (row, y)) in weights
                .chunks_exact(stride)
                .zip(gcc.chunks_exact(4))
                .enumerate()
            {
                let oracle = f32::from_le_bytes(y.try_into().unwrap());
                let got = prepared.dot_row(row).unwrap();
                let scalar = prepared.dot_row_scalar(row).unwrap();
                assert!(got.is_finite() && oracle.is_finite(), "{name} row {i}");
                assert_eq!(got.to_bits(), scalar.to_bits(), "{name} row {i}");
                error += (f64::from(got) - f64::from(oracle)).powi(2);
                norm += f64::from(oracle).powi(2);
            }
            let entries = simd_entries() - before;
            assert_eq!(entries, ROWS * PLANES, "{name} SIMD entries");
            assert!(norm > 0.0, "{name} GCC oracle norm");
            let rel_l2 = (error / norm).sqrt();
            assert!(rel_l2 <= 1e-5, "{name}: {rel_l2:e}");
            println!(
                "L0_expert_{name}: {entries} dispatched rows bit-equal to scalar, GCC rel-L2 {rel_l2:e}"
            );
        }
    }

    fn leaf(weights: &[u8], input: &[u8]) -> Option<f32> {
        super::super::select(DType::IQ3XXS).map(|_| {
            // Safety: the registry admitted AVX2, and each caller constructs
            // complete matched blocks for this direct leaf test.
            unsafe { iq3_xxs(weights, input) }
        })
    }

    fn weight_block(scale: [u8; 2], seed: usize) -> [u8; BLOCK_BYTES] {
        let mut block = [0_u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&scale);
        for (j, byte) in block[2..].iter_mut().enumerate() {
            *byte = (j * 73 + seed * 107 + 19) as u8;
        }
        block
    }

    fn prepared_block(scale: f32, quant: i8, seed: usize) -> [u8; INPUT_BYTES] {
        let mut block = [0_u8; INPUT_BYTES];
        block[..4].copy_from_slice(&scale.to_le_bytes());
        for (j, byte) in block[4..4 + LANES].iter_mut().enumerate() {
            // Prepared Q8_K quants stay in -127..=127, the encoder's range.
            *byte = (i16::from(quant) + (j * seed) as i16).clamp(-127, 127) as i8 as u8;
        }
        block
    }

    /// The scalar row dot's own arithmetic, written out lane by lane: group
    /// scale, per-lane weight and activation rounding, one ordered f32 add per
    /// lane. The leaf has to match this value bit for bit.
    fn ordered(weights: &[u8], input: &[u8]) -> f32 {
        let mut sum = 0.0_f32;
        for (w, x) in weights
            .chunks_exact(BLOCK_BYTES)
            .zip(input.chunks_exact(INPUT_BYTES))
        {
            let d = half(w);
            let scale_act = f32::from_bits(le_u32(x));
            let quants = &x[4..4 + LANES];
            for group in 0..GROUPS {
                let aux = le_u32(&w[2 + GRID_BYTES + 4 * group..]);
                let scale = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for sub in 0..SUBS {
                    let signs7 = ((aux >> (7 * sub as u32)) & 127) as u8;
                    let sign = signs7 | (((signs7.count_ones() & 1) as u8) << 7);
                    for plane in 0..2 {
                        let index = w[2 + 8 * group + 2 * sub + plane];
                        let codes = IQ3XXS_GRID[usize::from(index)].to_le_bytes();
                        for (lane, code) in codes.iter().enumerate() {
                            let bit = plane * 4 + lane;
                            let weight = scale * f32::from(*code);
                            let weight = if (sign >> bit) & 1 == 1 {
                                -weight
                            } else {
                                weight
                            };
                            let quant = f32::from(quants[32 * group + 8 * sub + bit] as i8);
                            sum += weight * (scale_act * quant);
                        }
                    }
                }
            }
        }
        sum
    }

    /// Eight-lane tree sum of the same products, for the order-sensitivity
    /// guard: a reordered fold is faster but is not this leaf's result.
    fn tree(weights: &[u8], input: &[u8]) -> f32 {
        let mut lanes = [0.0_f32; 8];
        for (w, x) in weights
            .chunks_exact(BLOCK_BYTES)
            .zip(input.chunks_exact(INPUT_BYTES))
        {
            let d = half(w);
            let scale_act = f32::from_bits(le_u32(x));
            let quants = &x[4..4 + LANES];
            for group in 0..GROUPS {
                let aux = le_u32(&w[2 + GRID_BYTES + 4 * group..]);
                let scale = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for sub in 0..SUBS {
                    let signs7 = ((aux >> (7 * sub as u32)) & 127) as u8;
                    let sign = signs7 | (((signs7.count_ones() & 1) as u8) << 7);
                    for plane in 0..2 {
                        let index = w[2 + 8 * group + 2 * sub + plane];
                        let codes = IQ3XXS_GRID[usize::from(index)].to_le_bytes();
                        for (lane, code) in codes.iter().enumerate() {
                            let bit = plane * 4 + lane;
                            let weight = scale * f32::from(*code);
                            let weight = if (sign >> bit) & 1 == 1 {
                                -weight
                            } else {
                                weight
                            };
                            let quant = f32::from(quants[32 * group + 8 * sub + bit] as i8);
                            lanes[bit] += weight * (scale_act * quant);
                        }
                    }
                }
            }
        }
        ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
            + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
    }

    /// Rows whose scales carry full mantissas, so both the products and the
    /// fold actually round instead of staying exactly representable.
    fn rows(seed: usize, blocks: usize) -> (Vec<u8>, Vec<u8>) {
        (
            (0..blocks)
                .flat_map(|block| weight_block([0xab, 0x35], seed * 7 + block))
                .collect(),
            (0..blocks)
                .flat_map(|block| {
                    prepared_block(
                        1.0 / (3.0 + (seed * 7 + block) as f32),
                        (seed as i8) - 12,
                        3 + block,
                    )
                })
                .collect(),
        )
    }

    #[test]
    fn zero_activation_and_zero_scale_are_exactly_zero() {
        if leaf(&[], &[]).is_none() {
            return;
        }
        let weights = weight_block([0x00, 0x38], 1);
        let prepared = prepared_block(0.003_906_25, 37, 5);
        assert_eq!(leaf(&[0; BLOCK_BYTES], &[0; INPUT_BYTES]), Some(0.0));
        assert_eq!(leaf(&weights, &prepared_block(0.0, 0, 1)), Some(0.0));
        assert_eq!(leaf(&weight_block([0x00, 0x00], 1), &prepared), Some(0.0));
    }

    #[test]
    fn one_code_row_is_exactly_half() {
        // One block, grid index 0 is four codes of 4, an even sign word cannot
        // add parity, every quantum is one: 256 * (0.5 * 0.5 * 0.5 * 4) * 2^-8.
        let mut weights = [0_u8; BLOCK_BYTES];
        weights[..2].copy_from_slice(&[0x00, 0x38]);
        let prepared = prepared_block(0.003_906_25, 1, 0);
        if leaf(&weights, &prepared).is_none() {
            return;
        }
        assert_eq!(leaf(&weights, &prepared), Some(0.5));
    }

    #[test]
    fn matched_rows_are_bitwise_equal_to_the_ordered_scalar() {
        if leaf(&[], &[]).is_none() {
            return;
        }
        for seed in 0..24 {
            let (weights, input) = rows(seed, 1 + seed % 10);
            let want = ordered(&weights, &input);
            let got = leaf(&weights, &input).unwrap();
            assert!(want.is_finite() && got.is_finite(), "seed {seed}");
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "seed {seed}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn reordering_the_fold_would_change_the_row() {
        let mut changed = 0;
        for seed in 0..24 {
            let (weights, input) = rows(seed, 1 + seed % 10);
            if ordered(&weights, &input).to_bits() != tree(&weights, &input).to_bits() {
                changed += 1;
            }
        }
        // The guard is only meaningful if the ordered fold actually differs
        // from a tree on this data, so a future reordering cannot pass silently.
        assert!(
            changed >= 12,
            "only {changed} of 24 rows differ from a tree"
        );
    }

    #[test]
    fn unaligned_rows_match_aligned_rows() {
        let weights = weight_block([0x00, 0x38], 9);
        let prepared = prepared_block(0.003_906_25, 21, 7);
        let Some(aligned) = leaf(&weights, &prepared) else {
            return;
        };
        let mut padded_weights = [0xaa_u8; BLOCK_BYTES + 3];
        padded_weights[1..1 + BLOCK_BYTES].copy_from_slice(&weights);
        let mut padded_input = [0x55_u8; INPUT_BYTES + 5];
        padded_input[3..3 + INPUT_BYTES].copy_from_slice(&prepared);
        assert_eq!(
            leaf(
                &padded_weights[1..1 + BLOCK_BYTES],
                &padded_input[3..3 + INPUT_BYTES]
            ),
            Some(aligned)
        );
    }

    #[test]
    fn signed_extremes_match_the_ordered_scalar() {
        let max_code = IQ3XXS_GRID
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .max()
            .expect("nonempty grid");
        assert_eq!(max_code, 62);
        // A four-lane integer pair stays far inside i16 as well.
        assert!(2 * i32::from(max_code) * 128 <= i32::from(i16::MAX));

        let mut weights = weight_block([0x00, 0x38], 3);
        // All sign bits set on every group, and the largest group scale.
        for group in 0..GROUPS {
            weights[2 + GRID_BYTES + 4 * group..][..4]
                .copy_from_slice(&0xffff_ffff_u32.to_le_bytes());
        }
        let prepared = prepared_block(0.003_906_25, -127, 0);
        let Some(got) = leaf(&weights, &prepared) else {
            return;
        };
        let want = ordered(&weights, &prepared);
        assert!(got.is_finite() && got != 0.0);
        assert_eq!(got.to_bits(), want.to_bits(), "{got} vs {want}");
    }

    #[test]
    fn decoded_row_and_prepared_quants_agree_with_the_leaf_value() {
        // Independent of the packed-block reading above: the crate's golden-
        // checked decoder against the prepared quants, in f64. The leaf's own
        // rounding is the scalar's, so the two must stay within 1e-6 relative.
        let (weights, input) = rows(5, 3);
        let Some(got) = leaf(&weights, &input) else {
            return;
        };
        let width = LANES * (weights.len() / BLOCK_BYTES);
        let mut decoded = vec![0.0_f32; width];
        decode_row(DType::IQ3XXS, &weights, &mut decoded).unwrap();
        let mut exact = 0.0_f64;
        for (block, x) in input.chunks_exact(INPUT_BYTES).enumerate() {
            let scale = f64::from(f32::from_bits(le_u32(x)));
            for (lane, &weight) in decoded[block * LANES..(block + 1) * LANES]
                .iter()
                .enumerate()
            {
                exact += f64::from(weight) * (scale * f64::from(x[4 + lane] as i8));
            }
        }
        let relative = (f64::from(got) - exact).abs() / exact.abs();
        assert!(relative <= 1e-6, "{relative:.3e}");
    }
}
