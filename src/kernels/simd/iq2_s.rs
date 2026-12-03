//! AVX2 `IQ2_S` row dot against one prepared `Q8_K` activation (KER-04, M5).
//!
//! The leaf takes one complete packed weight row and the Q8_K blocks prepared
//! once for the projection. The caller owns every check:
//! `weights` is a nonzero whole number of 82-byte blocks, `input` holds exactly
//! that many 292-byte Q8_K blocks, the row width is a nonzero multiple of 256,
//! and `avx2` is present. Neither slice needs to be aligned, no lane is presumed
//! to be padding, nothing allocates or writes outside the returned value.
//!
//! The dot keeps the scalar prepared projection's per-slot scale, separate
//! multiply rounding, sign application and single row-order accumulator. The
//! tests also compare against the pinned GCC capture and, when FMA is
//! available, a test-only transcription of its x86 lane tree.

use super::super::{ggml_tables::IQ2S_GRID, half, le_u32};
use crate::manifest::DType;

/// Lanes of one IQ2_S block, and of the prepared Q8_K block that feeds it.
const LANES: usize = 256;
/// Packed IQ2_S bytes per block: binary16 scale at 0, 32 grid index bytes at 2,
/// 32 sign masks at 34, eight high-index bytes at 66 and eight scale bytes at 74.
const WEIGHT_BLOCK: usize = DType::IQ2S.block().1;
/// Prepared Q8_K bytes per block: f32 scale, 256 quants, 16 little-endian i16
/// group sums. The sums are unused: IQ2_S carries no per-group bias.
const PREPARED_BLOCK: usize = 4 + LANES + 2 * (LANES / 16);
/// Lanes of one grid slot: one grid word, one sign byte, one scale nibble.
const SLOT_LANES: usize = 8;
/// Grid slots of one group of four slots.
const SLOTS: usize = 4;
/// Groups of a block, each covering 32 lanes.
const GROUPS: usize = LANES / 32;

/// `pshufb` control that repeats one sign byte over the eight lanes it masks.
const MASK1: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
];
/// One bit per lane, repeated for the four 32-lane slots of a block group.
const MASK2: [u8; 32] = [
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4,
    8, 16, 32, 64, 128,
];

/// `1 + 2 * nibble` per group, as the `i16` pair `vpmaddwd` consumes: lanes
/// 0..8 take the low nibble of the group's byte (slots 0, 1) and lanes 8..16
/// the high nibble (slots 2, 3). One entry replaces a build of both lanes.
static NIBBLE_SCALE: [[i16; 16]; 256] = nibble_scale();

const fn nibble_scale() -> [[i16; 16]; 256] {
    let mut table = [[0i16; 16]; 256];
    let mut byte = 0;
    while byte < 256 {
        let low = 1 + 2 * ((byte & 15) as i16);
        let high = 1 + 2 * ((byte >> 4) as i16);
        let mut lane = 0;
        while lane < 8 {
            table[byte][lane] = low;
            lane += 1;
        }
        while lane < 16 {
            table[byte][lane] = high;
            lane += 1;
        }
        byte += 1;
    }
    table
}

/// Dot one complete IQ2_S row with its prepared Q8_K activation, in the scalar
/// prepared projection's arithmetic and row order.
///
/// # Safety
///
/// `avx2` is present. `weights.len()` is a multiple of [`WEIGHT_BLOCK`] and
/// `input.len()` is that block count times [`PREPARED_BLOCK`]; both may be
/// unaligned and every load stays inside its own block. A shorter `input`
/// accumulates fewer blocks instead of erroring, so the dispatcher checks it.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn iq2_s(weights: &[u8], input: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    debug_assert!(weights.len().is_multiple_of(WEIGHT_BLOCK));
    debug_assert_eq!(input.len(), weights.len() / WEIGHT_BLOCK * PREPARED_BLOCK);
    // Safety: the constants are 32 bytes each and outlive the loads.
    let (mask1, mask2) = unsafe {
        (
            _mm256_loadu_si256(MASK1.as_ptr().cast()),
            _mm256_loadu_si256(MASK2.as_ptr().cast()),
        )
    };
    let mut acc = 0.0f32;
    for (block, prepared) in weights
        .chunks_exact(WEIGHT_BLOCK)
        .zip(input.chunks_exact(PREPARED_BLOCK))
    {
        // The scalar decode reads both block scales as f32 once per block.
        let scale = half(block);
        let activation = _mm256_set1_ps(f32::from_bits(le_u32(prepared)));
        let mut products = [0.0f32; 32];
        for group in 0..GROUPS {
            let high = block[66 + group];
            let nibbles = block[74 + group];
            // `visit_iq2s` forms `d * (0.5 + n) * 0.25` per slot, left to right.
            let scale_low = _mm256_set1_ps((scale * (0.5 + f32::from(nibbles & 15))) * 0.25);
            let scale_high = _mm256_set1_ps((scale * (0.5 + f32::from(nibbles >> 4))) * 0.25);
            let signs = _mm256_and_si256(
                _mm256_shuffle_epi8(
                    _mm256_set1_epi32(le_u32(&block[34 + 4 * group..]) as i32),
                    mask1,
                ),
                mask2,
            );
            let negative = _mm256_cmpeq_epi8(signs, mask2);
            let (lower, upper) = (
                _mm256_castsi256_si128(negative),
                _mm256_extracti128_si256::<1>(negative),
            );
            for slot in 0..SLOTS {
                let index = usize::from(block[2 + 4 * group + slot])
                    | (usize::from((high >> (2 * slot)) & 3) << 8);
                // Safety: the slot covers eight prepared lanes at `4 + 32 * group
                // + 8 * slot`, inside the caller's block, and the grid word is a
                // u64 whose eight bytes are the slot's codes.
                let (code, quant, sign) = unsafe {
                    let bytes = match slot {
                        0 => lower,
                        1 => _mm_srli_si128::<8>(lower),
                        2 => upper,
                        _ => _mm_srli_si128::<8>(upper),
                    };
                    (
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                            IQ2S_GRID[index] as i64,
                        ))),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            prepared
                                .as_ptr()
                                .add(4 + 32 * group + SLOT_LANES * slot)
                                .cast(),
                        ))),
                        _mm256_castsi256_ps(_mm256_slli_epi32::<31>(_mm256_cvtepi8_epi32(bytes))),
                    )
                };
                let weight = if slot < SLOTS / 2 {
                    scale_low
                } else {
                    scale_high
                };
                // `fl(scale * code)`, sign flip, `fl(q8k.d * quant)`, `fl(w * x)`.
                let weight = _mm256_xor_ps(_mm256_mul_ps(weight, code), sign);
                let product = _mm256_mul_ps(weight, _mm256_mul_ps(activation, quant));
                // Safety: the slot writes its own eight lanes of `products`.
                unsafe {
                    _mm256_storeu_ps(products.as_mut_ptr().add(SLOT_LANES * slot), product);
                }
            }
            for product in products {
                acc += product;
            }
        }
    }
    acc
}

/// Dot a routed IQ2_S row in the pinned x86 lane tree, not scalar row order.
///
/// This follows `ggml_vec_dot_iq2_s_q8_K` in `ggml-cpu/arch/x86/quants.c`
/// at `918fe468`: eight exact i32 partials per block, an FMA into eight f32
/// lanes, then `hsum_float_8` and the final `0.125`. The sign trick here also
/// accepts a full signed byte, including -128, as a prepared quant.
///
/// # Safety
///
/// `avx2` and `fma` are present, and the geometry contract is [`iq2_s`]'s.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq2_s_expert(weights: &[u8], input: &[u8]) -> f32 {
    // SAFETY: the caller proved AVX2/FMA and the packed extents.
    unsafe { iq2_s_grouped::<false>(weights, input) }
}

/// The same lane tree with a BMI2 grid-index expansion and F16C scale decode.
///
/// # Safety
/// AVX2, FMA, F16C and BMI2 are present, with the same extents as `iq2_s`.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
pub(super) unsafe fn iq2_s_expert_bmi2(weights: &[u8], input: &[u8]) -> f32 {
    // SAFETY: the caller proved the complete ISA and packed extents.
    unsafe { iq2_s_grouped::<true>(weights, input) }
}

#[inline(always)]
unsafe fn iq2_s_grouped<const BMI2_F16C: bool>(weights: &[u8], input: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    debug_assert!(weights.len().is_multiple_of(WEIGHT_BLOCK));
    debug_assert_eq!(input.len(), weights.len() / WEIGHT_BLOCK * PREPARED_BLOCK);
    // Safety: the constants are 32 bytes each and outlive the loads.
    let (mask1, mask2) = unsafe {
        (
            _mm256_loadu_si256(MASK1.as_ptr().cast()),
            _mm256_loadu_si256(MASK2.as_ptr().cast()),
        )
    };
    // Safety: the prepared block count is exact, so every 32-lane activation
    // load at `4 + 32 * group` with `group < GROUPS` stays inside its block.
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (w, x) in weights
            .chunks_exact(WEIGHT_BLOCK)
            .zip(input.chunks_exact(PREPARED_BLOCK))
        {
            // Pinned AVX2 computes `fp16(x.d) * y.d` once per block, in f32.
            let scale = if BMI2_F16C {
                super::expert::half_f16c(w)
            } else {
                half(w)
            };
            let d = _mm256_set1_ps(scale * f32::from_bits(le_u32(x)));
            let mut sumi = _mm256_setzero_si256();
            for group in 0..GROUPS {
                let high = w[66 + group];
                let index = if BMI2_F16C {
                    // Deposit four low bytes and their two-bit high fields
                    // into independent u16s. Each index is at most 1023.
                    let lo = w.as_ptr().add(2 + 4 * group).cast::<u32>().read_unaligned();
                    _pdep_u64(u64::from(lo), 0x00ff_00ff_00ff_00ff)
                        | _pdep_u64(u64::from(high), 0x0300_0300_0300_0300)
                } else {
                    0
                };
                let index = |slot: usize| {
                    if BMI2_F16C {
                        ((index >> (16 * slot)) & 1023) as usize
                    } else {
                        usize::from(w[2 + 4 * group + slot])
                            | (usize::from((high >> (2 * slot)) & 3) << 8)
                    }
                };
                // Four 8-lane grid words in lane order: slot 0 occupies lanes 0..8.
                let grid = _mm256_set_epi64x(
                    IQ2S_GRID[index(3)] as i64,
                    IQ2S_GRID[index(2)] as i64,
                    IQ2S_GRID[index(1)] as i64,
                    IQ2S_GRID[index(0)] as i64,
                );
                // The four sign bytes of this group are one little-endian word.
                let signs = _mm256_set1_epi32(le_u32(&w[34 + 4 * group..]) as i32);
                let bits = _mm256_and_si256(_mm256_shuffle_epi8(signs, mask1), mask2);
                let negative = _mm256_cmpeq_epi8(bits, mask2);
                let q8 = _mm256_loadu_si256(x.as_ptr().add(4 + 32 * group).cast());
                let q8_negative = _mm256_cmpgt_epi8(_mm256_setzero_si256(), q8);
                let sign = _mm256_xor_si256(negative, q8_negative);
                let signed_grid = if BMI2_F16C {
                    _mm256_sign_epi8(grid, _mm256_or_si256(sign, _mm256_set1_epi8(1)))
                } else {
                    _mm256_sub_epi8(_mm256_xor_si256(sign, grid), sign)
                };
                // abs(-128) is 128 in the unsigned operand. A pair is bounded
                // by 2 * 128 * 43; an i32 partial has at most 32 terms, each
                // further scaled by <=31, and is still exact as f32.
                let dot = _mm256_maddubs_epi16(_mm256_abs_epi8(q8), signed_grid);
                // Scale slots: `1 + 2 * low nibble` over lanes 0..16 (slots 0,1)
                // and `1 + 2 * high nibble` over lanes 16..32 (slots 2,3), held
                // as the exact `i16` pair per nibble byte.
                // This unaligned read covers one complete 32-byte table entry.
                let scale =
                    _mm256_loadu_si256(NIBBLE_SCALE[usize::from(w[74 + group])].as_ptr().cast());
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dot, scale));
            }
            // Pinned per-block fused scale multiply-add; integer partials are exact.
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi), acc);
        }
        // `hsum_float_8`: high half onto low, `movehl`, `movehdup`, then 0.125.
        let mut sum = _mm_add_ps(_mm256_extractf128_ps(acc, 1), _mm256_castps256_ps128(acc));
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
        0.125 * _mm_cvtss_f32(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{PreparedInput, activation::simd_entries, prepare_projection_input};

    /// The exact prepared bytes of the Q8_K candidate.
    fn prepared_bytes<'a>(input: &'a PreparedInput<'a>) -> &'a [u8] {
        input
            .prepared_bytes()
            .expect("prepared Q8_K bytes for an IQ2_S row")
    }

    fn scalar(prepared: &PreparedInput<'_>, weights: &[u8]) -> f32 {
        prepared.dot_row_scalar(weights).expect("one checked row")
    }

    fn ordered(prepared: &PreparedInput<'_>, weights: &[u8]) -> f32 {
        // Safety: the CPU has AVX2 and the row and its prepared blocks are one
        // checked row of the prepared width.
        unsafe { iq2_s(weights, prepared_bytes(prepared)) }
    }

    fn pinned(prepared: &PreparedInput<'_>, weights: &[u8]) -> f32 {
        // Safety: as `ordered`, plus FMA.
        unsafe { iq2_s_expert(weights, prepared_bytes(prepared)) }
    }

    fn has_avx2() -> bool {
        super::super::select(DType::IQ2S).is_some()
    }

    fn has_pinned_isa() -> bool {
        let isa = super::super::Isa::detect();
        isa.avx2 && isa.fma
    }

    /// Deterministic packed rows. Every byte pattern is a valid block: the grid
    /// index byte is a full u8 and the two high bits index the same grid, so no
    /// byte sequence needs sanitizing. Binary16 block scales vary per block,
    /// including one negative block, while the zero-scale case is set up by the
    /// caller that needs it.
    fn packed(width: usize, rows: usize) -> Vec<u8> {
        let blocks = width / LANES;
        let mut out = Vec::with_capacity(blocks * WEIGHT_BLOCK * rows);
        for row in 0..rows {
            for block in 0..blocks {
                let at = out.len();
                out.extend(
                    (0..WEIGHT_BLOCK)
                        .map(|j| (j * 73 + (j / 3) * 17 + 19 + block * 107 + row * 29) as u8),
                );
                let scale = [0x3400u16, 0xb000, 0x2800, 0x2000][(block + row) % 4];
                out[at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }
        out
    }

    fn activation(width: usize) -> Vec<f32> {
        (0..width)
            .map(|i| (((i * 7 + 3) % 23) as i32 - 11) as f32 * 0.125)
            .collect()
    }

    #[test]
    fn ordered_leaf_is_bitwise_against_scalar() {
        if !has_avx2() {
            return;
        }
        for width in [LANES, 2 * LANES, 2560] {
            let rows = packed(width, 3);
            // One leading byte: no pointer alignment is required.
            let mut unaligned = vec![0u8; rows.len() + 1];
            unaligned[1..].copy_from_slice(&rows);
            let stride = width / LANES * WEIGHT_BLOCK;
            let values = activation(width);
            let prepared = prepare_projection_input(DType::IQ2S, &values).unwrap();
            for (index, row) in unaligned[1..].chunks_exact(stride).enumerate() {
                let want = scalar(&prepared, row);
                assert_eq!(
                    ordered(&prepared, row).to_bits(),
                    want.to_bits(),
                    "width {width} row {index}"
                );
            }
        }
    }

    #[test]
    fn pinned_leaf_tracks_the_scalar_oracle() {
        if !has_pinned_isa() {
            return;
        }
        for width in [LANES, 2 * LANES, 2560] {
            let rows = packed(width, 1);
            let stride = width / LANES * WEIGHT_BLOCK;
            let values = activation(width);
            let prepared = prepare_projection_input(DType::IQ2S, &values).unwrap();
            let want = scalar(&prepared, &rows[..stride]);
            let got = pinned(&prepared, &rows[..stride]);
            assert!(want.is_finite() && got.is_finite(), "width {width}");
            // The pinned tree is exact against the GGML operator, so its spread
            // from the row-order scalar is the scalar's own accumulation drift.
            assert!(
                (got - want).abs() <= 2e-5 * want.abs(),
                "width {width}: {got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn expert_integer_dot_preserves_negative_128_with_weight_signs() {
        if !has_pinned_isa() {
            return;
        }
        let mut row = packed(LANES, 1);
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // weight scale 1
        let stride = 4 + LANES + 32;
        let mut input = vec![0u8; stride + 1];
        let prepared = &mut input[1..]; // unaligned Q8 block
        prepared[..4].copy_from_slice(&1.0f32.to_le_bytes());
        for lane in [0, 7, 8, 15, 16, 31, 254, 255] {
            prepared[4 + lane] = 128;
            let slot = lane / 8;
            let group = slot / 4;
            let index = usize::from(row[2 + slot])
                | (usize::from((row[66 + group] >> (2 * (slot % 4))) & 3) << 8);
            let code = IQ2S_GRID[index].to_le_bytes()[lane % 8];
            let negative = row[34 + slot] & (1 << (lane % 8)) != 0;
            let nibble = (row[74 + group] >> (4 * ((slot % 4) / 2))) & 15;
            let want =
                f32::from(code) * f32::from(1 + 2 * nibble) * if negative { 16.0 } else { -16.0 };
            // SAFETY: detected ISA and exactly one complete pair of blocks.
            assert_eq!(unsafe { iq2_s_expert(&row, prepared) }, want, "lane {lane}");
            prepared[4 + lane] = 0;
        }
    }

    #[test]
    fn nibble_scale_table_keeps_low_and_high_lane_halves() {
        for (byte, lanes) in NIBBLE_SCALE.iter().enumerate() {
            assert_eq!(lanes[..8], [1 + 2 * (byte as i16 & 15); 8]);
            assert_eq!(lanes[8..], [1 + 2 * (byte as i16 >> 4); 8]);
        }
    }

    #[test]
    fn bmi2_grid_expansion_keeps_the_v5_row_bits() {
        if !has_pinned_isa()
            || !std::arch::is_x86_feature_detected!("f16c")
            || !std::arch::is_x86_feature_detected!("bmi2")
        {
            return;
        }
        for width in [LANES, 3 * LANES, 2560] {
            let mut weights = vec![0];
            weights.extend(packed(width, 128));
            let mut input = vec![0];
            let values = activation(width);
            let prepared = prepare_projection_input(DType::IQ2S, &values).unwrap();
            input.extend(prepared_bytes(&prepared));
            for block in input[1..].chunks_exact_mut(PREPARED_BLOCK) {
                block[4] = 128;
                block[31] = 128;
            }
            for row in weights[1..].chunks_exact(width / LANES * WEIGHT_BLOCK) {
                // SAFETY: detected ISA and complete, unaligned row blocks.
                let (want, got) = unsafe {
                    (
                        iq2_s_expert(row, &input[1..]),
                        iq2_s_expert_bmi2(row, &input[1..]),
                    )
                };
                assert_eq!(want.to_bits(), got.to_bits(), "width {width}");
            }
        }
    }

    #[test]
    fn zero_scale_and_zero_activation_are_exact_zero() {
        if !has_avx2() {
            return;
        }
        let leaves = [ordered, pinned];
        let leaves = &leaves[..1 + usize::from(has_pinned_isa())];
        let width = 2 * LANES;
        let values = activation(width);
        let prepared = prepare_projection_input(DType::IQ2S, &values).unwrap();
        let zero_weight = packed(width, 1);
        let mut zero = zero_weight.clone();
        for block in zero.chunks_exact_mut(WEIGHT_BLOCK) {
            block[..2].fill(0);
        }
        for leaf in leaves {
            assert_eq!(leaf(&prepared, &zero).to_bits(), 0.0f32.to_bits());
            assert_eq!(
                leaf(&prepared, &zero).to_bits(),
                scalar(&prepared, &zero).to_bits()
            );
        }

        let zeros = [0.0; LANES];
        let silent = prepare_projection_input(DType::IQ2S, &zeros).unwrap();
        let one_block = packed(LANES, 1);
        for leaf in leaves {
            assert_eq!(leaf(&silent, &one_block).to_bits(), 0.0f32.to_bits());
            assert_eq!(
                leaf(&silent, &one_block).to_bits(),
                scalar(&silent, &one_block).to_bits()
            );
        }
    }

    #[test]
    fn non_finite_weight_scale_stays_non_finite() {
        if !has_avx2() {
            return;
        }
        let values = activation(LANES);
        let prepared = prepare_projection_input(DType::IQ2S, &values).unwrap();
        let mut weights = packed(LANES, 1);
        for scale in [0x7c00u16, 0xfc00, 0x7e00] {
            weights[..2].copy_from_slice(&scale.to_le_bytes());
            assert!(
                !ordered(&prepared, &weights).is_finite(),
                "scale {scale:#06x}"
            );
            assert!(
                !scalar(&prepared, &weights).is_finite(),
                "scale {scale:#06x}"
            );
        }
    }

    fn operator_fixture_root() -> std::path::PathBuf {
        std::env::var_os("DAFLASH_OPCOVERAGE_ROOT")
            .filter(|root| !root.is_empty())
            .expect("set DAFLASH_OPCOVERAGE_ROOT to the operator-case directory")
            .into()
    }

    /// Bounded original-pack check against the pinned operator: the IQ2_S routes
    /// that the operator coverage fixture captured (L8 routed gate and up, ten
    /// planes of 640 real rows) are replayed with the same activation. The
    /// ordered leaf must be bit-identical to the scalar prepared dot on every
    /// row and stay within `1e-5` relative L2 of the pinned GCC result; the
    /// pinned leaf, when it reaches the same rows, reproduces them outright.
    /// Ignored by default because it reads that bounded fixture; a missing
    /// fixture fails instead of reporting a pass.
    #[test]
    #[ignore = "requires DAFLASH_OPCOVERAGE_ROOT and the bounded operator fixture"]
    fn matches_pinned_reference_rows() {
        assert!(has_avx2(), "IQ2_S fixture requires AVX2");
        let compare_pinned = has_pinned_isa();
        let entries_before = simd_entries();
        let mut cases_seen = [false; 2];
        let root = operator_fixture_root();
        let cases = std::fs::read_to_string(root.join("cases.tsv"))
            .unwrap_or_else(|error| panic!("{}: {error}", root.display()));
        let floats = |name: String| -> Vec<f32> {
            let path = root.join(&name);
            std::fs::read(&path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
                .chunks_exact(4)
                .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
                .collect()
        };
        for line in cases.lines().skip(1) {
            let fields: Vec<&str> = line.split('\t').collect();
            let (label, dtype) = (fields[0], fields[1]);
            if dtype != "IQ2_S" {
                continue;
            }
            let case = match label {
                "L8_expert_gate" => 0,
                "L8_expert_up" => 1,
                _ => continue,
            };
            assert!(!cases_seen[case], "duplicate case {label}");
            cases_seen[case] = true;
            let (width, rows, stride, planes) = (
                fields[2].parse::<usize>().unwrap(),
                fields[3].parse::<usize>().unwrap(),
                fields[4].parse::<usize>().unwrap(),
                fields[5].parse::<usize>().unwrap(),
            );
            assert_eq!((width, rows, planes), (2560, 640, 10), "{label}");
            assert_eq!(stride, width / LANES * WEIGHT_BLOCK, "{label} stride");
            let weights = std::fs::read(root.join(format!("{label}.w.bin"))).unwrap();
            let input = floats(format!("{label}.x.bin"));
            let reference = floats(format!("{label}.y.bin"));
            assert_eq!(weights.len(), stride * rows * planes, "{label} planes");
            assert_eq!(input.len(), width * planes, "{label} input");
            assert_eq!(reference.len(), rows * planes, "{label} reference");
            let (mut equal_pinned, mut equal_scalar) = (0usize, 0usize);
            let (mut squared, mut energy) = (0.0f64, 0.0f64);
            for plane in 0..planes {
                let x = &input[plane * width..(plane + 1) * width];
                let prepared = prepare_projection_input(DType::IQ2S, x).unwrap();
                let plane_weights = &weights[plane * rows * stride..(plane + 1) * rows * stride];
                for (index, row) in plane_weights.chunks_exact(stride).enumerate() {
                    let scalar = scalar(&prepared, row);
                    let got = prepared.dot_row(row).unwrap();
                    let reference = reference[plane * rows + index];
                    assert!(
                        scalar.is_finite() && got.is_finite() && reference.is_finite(),
                        "{label} plane {plane}"
                    );
                    if compare_pinned {
                        equal_pinned +=
                            usize::from(pinned(&prepared, row).to_bits() == reference.to_bits());
                    }
                    // The gated property: the leaf is the scalar dot, bit for bit.
                    assert_eq!(
                        got.to_bits(),
                        scalar.to_bits(),
                        "{label} plane {plane} row {index}"
                    );
                    equal_scalar += 1;
                    let error = f64::from(got) - f64::from(reference);
                    squared += error * error;
                    energy += f64::from(reference) * f64::from(reference);
                }
            }
            let rows = rows * planes;
            assert!(energy > 0.0);
            let l2 = (squared / energy).sqrt();
            println!(
                "{label}: {rows} dispatched rows, ordered==scalar {equal_scalar}/{rows}, GCC rel-L2 {l2:.3e}"
            );
            assert_eq!(equal_scalar, rows, "{label} scalar identity");
            assert!(l2 <= 1e-5, "{label} GCC rel-L2 {l2:.3e}");
            if compare_pinned {
                assert_eq!(equal_pinned, rows, "{label} pinned comparison");
            }
        }
        assert_eq!(cases_seen, [true; 2]);
        assert_eq!(
            simd_entries() - entries_before,
            12_800,
            "actual SIMD entries"
        );
    }

    /// Fixed alternating A/B over the same real rows and prepared activation.
    /// Both arms consume `stride` packed bytes per row. A missing fixture fails.
    #[test]
    #[ignore = "singleton-CPU timing; needs the bounded operator fixture"]
    fn microbench_packed_throughput() {
        use std::hint::black_box;
        use std::time::Instant;
        assert!(has_avx2(), "IQ2_S timing requires AVX2");
        let root = operator_fixture_root();
        let mut status: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // Safety: `status` is a valid, writable cpu_set_t.
        assert_eq!(
            unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut status) },
            0
        );
        let allowed: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
            .filter(|cpu| unsafe { libc::CPU_ISSET(*cpu, &status) })
            .collect();
        assert_eq!(allowed, [0], "pin IQ2_S timing to CPU 0");
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        let weights = std::fs::read(root.join("L8_expert_gate.w.bin")).unwrap();
        let input = std::fs::read(root.join("L8_expert_gate.x.bin")).unwrap();
        let input: Vec<f32> = input
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let (width, stride, rows) = (2560, 820, 640);
        let prepared = prepare_projection_input(DType::IQ2S, &input[..width]).unwrap();
        let rows_bytes = &weights[..stride * rows];
        println!("affinity {allowed:?}, load {load}, {stride} packed bytes per row, {rows} rows");
        // Warm both arms once over every row, then alternate fixed replicates.
        for row in rows_bytes.chunks_exact(stride) {
            black_box(scalar(&prepared, black_box(row)));
            black_box(ordered(&prepared, black_box(row)));
        }
        const REPLICATES: usize = 200;
        let (mut scalar_ns, mut ordered_ns) = (0u128, 0u128);
        let mut sink = 0.0f32;
        for _ in 0..REPLICATES {
            let start = Instant::now();
            for row in rows_bytes.chunks_exact(stride) {
                sink += scalar(&prepared, black_box(row));
            }
            scalar_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            for row in rows_bytes.chunks_exact(stride) {
                sink += ordered(&prepared, black_box(row));
            }
            ordered_ns += start.elapsed().as_nanos();
        }
        black_box(sink);
        let bytes = (stride * rows * REPLICATES) as f64;
        let (scalar_gbs, ordered_gbs) = (bytes / scalar_ns as f64, bytes / ordered_ns as f64);
        println!(
            "scalar {:.3} GB/s ({:.1} ns/row), ordered {:.3} GB/s ({:.1} ns/row), {:.2}x",
            scalar_gbs,
            scalar_ns as f64 / (rows * REPLICATES) as f64,
            ordered_gbs,
            ordered_ns as f64 / (rows * REPLICATES) as f64,
            ordered_gbs / scalar_gbs,
        );
    }
}
