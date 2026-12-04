use super::*;

mod replay;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn prepared_dispatch_checks_extent_and_respects_isa_masks() {
    use crate::kernels::simd;

    for dtype in [
        DType::IQ2S,
        DType::IQ3XXS,
        DType::IQ4NL,
        DType::IQ4XS,
        DType::Q2_0,
        DType::Q5_0,
        DType::Q6K,
        DType::Q8_0,
        DType::BF16,
        DType::F32,
    ] {
        let mut input = vec![1.0; 256];
        input[3] = -0.125;
        let row = vec![0; dtype.row_bytes(256).unwrap()];
        let mut prepared = prepare_projection_input(dtype, &input)
            .unwrap()
            .into_owned();
        let scalar = prepared.dot_row_scalar(&row).unwrap().to_bits();
        let entries = simd_entries;
        let before = entries();
        assert!(matches!(
            prepared.dot_row(&row[1..]),
            Err(KernelError::PackedLength { .. })
        ));
        assert_eq!(entries(), before);
        let enabled = simd::select(dtype).is_some();
        assert_eq!(prepared.dot_row(&row).unwrap().to_bits(), scalar);
        assert_eq!(entries(), before + usize::from(enabled), "{dtype:?}");
        for (avx2, fma) in [(false, true), (true, false)] {
            prepared.leaf = simd::select_masked(dtype, avx2, fma);
            let expect_leaf =
                avx2 && enabled && !matches!(dtype, DType::Q6K | DType::Q8_0 | DType::F32);
            let before = entries();
            assert_eq!(
                prepared.dot_row(&row).unwrap().to_bits(),
                scalar,
                "{dtype:?}"
            );
            assert_eq!(entries(), before + usize::from(expect_leaf), "{dtype:?}");
        }
    }
}

fn encoded<'a>(prepared: &'a PreparedInput<'_>) -> &'a [u8] {
    match &prepared.values {
        Values::Bf16(bytes) | Values::Q8_0(bytes) | Values::Q8K(bytes) => bytes,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        Values::Q2Wave { bytes, .. } => bytes,
        Values::F32(_) => panic!("F32 must be borrowed"),
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q2_wave_retains_the_canonical_bytes_and_v5_sum_order() {
    for width in [64, 192, 640] {
        let x: Vec<_> = (0..width)
            .map(|i| {
                if i % 32 == 0 {
                    -2.
                } else {
                    ((i * 67 % 135) as f32 - 67.) / 35.
                }
            })
            .collect();
        let reference = PreparedInput::for_routed_expert(DType::Q2_0, &x).unwrap();
        let wave = PreparedInput::for_routed_wave(DType::Q2_0, &x)
            .unwrap()
            .into_owned();
        assert_eq!(encoded(&wave), encoded(&reference));
        let size = DType::Q2_0.row_bytes(width as u64).unwrap();
        let mut row = vec![0; size + 1];
        assert!(wave.dot_row(&row).is_err());
        for i in 0..19 {
            for (block, bytes) in row[1..].chunks_exact_mut(18).enumerate() {
                let scale = [0x8000_u16, 0x0001, 0x3388, 0xbc00, 0x7bff][(i + block) % 5];
                bytes[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, byte) in bytes[2..].iter_mut().enumerate() {
                    *byte = (j * 59 + block * 61 + i * 31) as u8;
                }
            }
            assert_eq!(
                wave.dot_row(&row[1..]).unwrap().to_bits(),
                reference.dot_row(&row[1..]).unwrap().to_bits(),
                "width {width}, case {i}"
            );
        }
    }
}

#[test]
fn q8_view_borrows_the_native_projection_blocks() {
    use crate::kernels::PreparedQ8;

    for (dtypes, width, len, q8k) in [
        (
            [DType::Q2_0, DType::Q5_0, DType::Q8_0, DType::IQ4NL],
            640,
            680,
            false,
        ),
        (
            [DType::Q6K, DType::IQ2S, DType::IQ3XXS, DType::IQ4XS],
            2560,
            2920,
            true,
        ),
    ] {
        let input: Vec<_> = (0..width)
            .map(|i| (i as f32 % 31.0 - 15.0) / 16.0)
            .collect();
        for dtype in dtypes {
            let prepared = prepare_projection_input(dtype, &input).unwrap();
            let original = encoded(&prepared).as_ptr();
            let prepared = prepared.into_owned();
            let (view_width, bytes) = match (q8k, prepared.q8_blocks()) {
                (false, Some(PreparedQ8::Q8_0 { width, bytes }))
                | (true, Some(PreparedQ8::Q8K { width, bytes })) => (width, bytes),
                _ => panic!("wrong activation format for {dtype:?}"),
            };
            assert_eq!(view_width, width);
            assert_eq!(bytes.len(), len);
            assert_eq!(bytes.as_ptr(), original);
            assert!(std::ptr::eq(bytes, encoded(&prepared)));
        }
    }
}

#[test]
fn q8_view_excludes_other_operands_and_requires_valid_preparation() {
    for dtype in [DType::F32, DType::BF16] {
        let prepared = prepare_projection_input(dtype, &[0.25; 32]).unwrap();
        assert!(prepared.q8_blocks().is_none(), "{dtype:?}");
    }
    assert!(matches!(
        prepare_projection_input(DType::IQ2S, &[0.25; 255]),
        Err(ActivationError::InvalidWidth {
            dtype: DType::IQ2S,
            width: 255
        })
    ));
    assert!(matches!(
        prepare_projection_input(DType::Q2_0, &[f32::NAN; 64]),
        Err(ActivationError::NonFiniteInput { lane: 0 })
    ));
}

#[test]
fn f32_borrows_and_preserves_input_bits() {
    let input = [-0.0, f32::from_bits(1), f32::MAX];
    let prepared = prepare_projection_input(DType::F32, &input).unwrap();
    assert!(
        matches!(&prepared.values, Values::F32(Cow::Borrowed(x)) if std::ptr::eq(*x, &input[..]))
    );
    let packed = [1.0f32, -1.0, 0.125].map(f32::to_le_bytes).concat();
    // Three lanes have no vector body, so the prepared order is the raw one.
    assert_eq!(
        prepared.dot_row(&packed).unwrap().to_bits(),
        crate::kernels::dot_row(DType::F32, &packed, &input)
            .unwrap()
            .to_bits()
    );
}

/// Lanes of the prepared F32 fixture: a full mantissa in `[0.5, 1.0)` for the
/// weight and `[2.0, 4.0)` for the activation, with signs that vary per lane.
fn f32_weight_lane(i: u32) -> f32 {
    let sign = u32::from((i * 3) % 5 < 2) * 0x8000_0000;
    f32::from_bits(sign | 0x3f00_0000 | (i.wrapping_mul(2_654_435_761) % 0x0080_0000))
}

fn f32_activation_lane(i: u32) -> f32 {
    let sign = u32::from((i * 7).is_multiple_of(4)) * 0x8000_0000;
    f32::from_bits(sign | 0x4000_0000 | ((i.wrapping_mul(40_503) + 12_345) % 0x0080_0000))
}

#[test]
fn f32_dot_matches_pinned_broadwell_accumulators() {
    // Golden bits from the pinned ggml_vec_dot_f32 object code
    // (`vec.cpp.o` of GGML 918fe468, -O3 -march=native on Broadwell) executed
    // over these exact lanes. Every width is a multiple of 32 except 80, whose
    // sixteen leftover lanes take the scalar remainder loop.
    for (width, expected) in [
        (32, 0x4047_3a4f),
        (80, 0x417b_9a17),
        (96, 0x41ad_7082),
        (10240, 0x4511_33ca),
    ] {
        let input: Vec<f32> = (0..width).map(|i| f32_activation_lane(i as u32)).collect();
        let packed: Vec<u8> = (0..width)
            .flat_map(|i| f32_weight_lane(i as u32).to_le_bytes())
            .collect();
        let prepared = prepare_projection_input(DType::F32, &input).unwrap();
        let dot = prepared.dot_row(&packed).unwrap().to_bits();
        assert_eq!(dot, expected, "width {width}");
    }

    // The raw dot is the row-order sum of the same lanes, so the vector body
    // and its reduction are distinguishable from it.
    let input: Vec<f32> = (0..96).map(f32_activation_lane).collect();
    let packed: Vec<u8> = (0..96u32)
        .flat_map(|i| f32_weight_lane(i).to_le_bytes())
        .collect();
    let row_order = crate::kernels::dot_row(DType::F32, &packed, &input).unwrap();
    let prepared = prepare_projection_input(DType::F32, &input).unwrap();
    assert_ne!(
        prepared.dot_row(&packed).unwrap().to_bits(),
        row_order.to_bits()
    );
}

#[test]
fn bf16_and_fp16_round_nearest_even() {
    let input = [
        0x3f80_8000,
        0x3f81_8000,
        0xbf80_8000,
        0x0000_8000,
        0x0001_8000,
        0x8000_0000,
    ]
    .map(f32::from_bits);
    let prepared = prepare_projection_input(DType::BF16, &input).unwrap();
    let expected = [0x3f80u16, 0x3f82, 0xbf80, 0, 2, 0x8000];
    assert_eq!(encoded(&prepared), expected.map(u16::to_le_bytes).concat());

    for (value, bits) in [
        (0.0, Some(0)),
        (2.0f32.powi(-25), Some(0)),
        (f32::from_bits(0x3300_0001), Some(1)),
        (3.0 * 2.0f32.powi(-25), Some(2)),
        (1023.5 * 2.0f32.powi(-24), Some(0x0400)),
        (1.0 + 2.0f32.powi(-11), Some(0x3c00)),
        (1.0 + 3.0 * 2.0f32.powi(-11), Some(0x3c02)),
        (65504.0, Some(0x7bff)),
        (65519.0, Some(0x7bff)),
        (65520.0, None),
    ] {
        assert_eq!(positive_fp16(value), bits, "{value}");
    }
}

#[test]
fn q8_0_broadwell_reciprocal_and_ties() {
    // The same signed lanes, expressed as exact f32 bits, are in oracle_witness.cpp.
    let mut input = [0.0; 32];
    input[..3].copy_from_slice(&[
        f32::from_bits(0x3e99_999a),
        f32::from_bits(0x3b68_36d4),
        -f32::from_bits(0x3b68_36d4),
    ]);
    let mut x86 = [0u8; 34];
    x86[..5].copy_from_slice(&[0xd6, 0x18, 127, 1, (-1i8) as u8]);
    let prepared = prepare_projection_input(DType::Q8_0, &input).unwrap();
    assert_eq!(encoded(&prepared), x86);
    let mut weights = [0; 34];
    weights[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    weights[3] = 1;
    weights[4] = (-1i8) as u8;
    // The native Mac vec_dot over the x86-source bytes gives the same
    // answer; over the NEON-converted bytes it gives twice this answer.
    assert_eq!(prepared.dot_row(&weights).unwrap().to_bits(), 0x3b9a_c000);

    // True half-way values for an exact multiplier of 128: RNE (unlike
    // quantize_row_q8_0_ref's roundf) maps ±0.5 to zero and ±1.5 to ±2.
    let grid = 1.0 / 128.0;
    input[..6].copy_from_slice(&[
        127.0 * grid,
        -127.0 * grid,
        0.5 * grid,
        -0.5 * grid,
        1.5 * grid,
        -1.5 * grid,
    ]);
    let prepared = prepare_projection_input(DType::Q8_0, &input).unwrap();
    assert_eq!(encoded(&prepared)[..8], [0, 0x20, 127, 129, 0, 0, 2, 254]);
    assert_eq!(encoded(&prepared)[8..], [0; 26]);

    let neg_zero = [-0.0; 32];
    let prepared = prepare_projection_input(DType::Q8_0, &neg_zero).unwrap();
    assert_eq!(encoded(&prepared), [0; 34]);
}

#[test]
fn q8_k_uses_first_signed_extremum_with_group_sums_and_zero_block() {
    let mut input = [0.0; 3 * 256];
    for (i, block) in input.chunks_exact_mut(256).take(2).enumerate() {
        let sign = if i == 0 { 1.0 } else { -1.0 };
        block[..4].copy_from_slice(&[127.0 * sign, -127.0 * sign, 0.5, -0.5]);
        block[16..19].copy_from_slice(&[1.5, -2.5, 3.0]);
        block[255] = -15.0;
    }
    input[512] = -0.0;
    let prepared = prepare_projection_input(DType::Q6K, &input).unwrap();
    for (i, b) in encoded(&prepared)
        .chunks_exact(Q8_K_BYTES)
        .take(2)
        .enumerate()
    {
        let d = if i == 0 { -1.0f32 } else { 1.0 };
        let mut expected = [0u8; Q8_K_BYTES];
        expected[..4].copy_from_slice(&d.to_le_bytes());
        expected[4..8].copy_from_slice(&[129, 127, 0, 0]);
        for (lane, q) in [(16, 2), (17, -2), (18, 3), (255, -15)] {
            expected[4 + lane] = (q * d as i8) as u8;
        }
        expected[262..264].copy_from_slice(&(3 * d as i16).to_le_bytes());
        expected[290..292].copy_from_slice(&(-15 * d as i16).to_le_bytes());
        assert_eq!(b, expected);
    }
    assert_eq!(encoded(&prepared)[2 * Q8_K_BYTES..], [0; Q8_K_BYTES]);
}

#[test]
fn reuses_input_for_distinct_unaligned_rows_and_checks_packed_length() {
    // Q2_0's weight blocks are 64 lanes; both 32-lane activation blocks matter.
    let mut input = [0.0; 64];
    input[31] = 127.0 / 128.0;
    input[63] = -127.0 / 128.0;
    let prepared = prepare_projection_input(DType::Q2_0, &input).unwrap();
    let mut unaligned = [0xaa; 19];
    let row = &mut unaligned[1..];
    row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    row[17] = 0xea;
    assert_eq!(prepared.dot_row(row), Ok(-127.0 / 128.0));
    row[17] = 0x6a;
    assert_eq!(prepared.dot_row(row), Ok(127.0 / 128.0));
    for actual in [0, 17, 19] {
        assert_eq!(
            prepared.dot_row(&unaligned[..actual]),
            Err(KernelError::PackedLength {
                expected: 18,
                actual
            })
        );
    }
}

#[test]
fn rejects_bad_inputs_before_exposing_prepared_data() {
    for (dtype, width) in [
        (DType::F32, 0),
        (DType::BF16, 0),
        (DType::Q8_0, 31),
        (DType::Q2_0, 32),
        (DType::Q6K, 257),
    ] {
        let input = vec![0.0; width];
        assert_eq!(
            prepare_projection_input(dtype, &input).unwrap_err(),
            ActivationError::InvalidWidth { dtype, width }
        );
    }
    assert_eq!(
        prepare_projection_input(DType::F16, &[0.0; 256]).unwrap_err(),
        ActivationError::UnsupportedWeightDtype { dtype: DType::F16 }
    );
    for dtype in [DType::Q4K, DType::Q5K] {
        // Both now prepare Q8_K blocks, so a partial 256-lane block is a width
        // error rather than an unsupported weight type.
        assert_eq!(
            prepare_projection_input(dtype, &[0.0; 384]).unwrap_err(),
            ActivationError::InvalidWidth { dtype, width: 384 }
        );
    }
    for dtype in [DType::F32, DType::BF16, DType::IQ4NL, DType::IQ4XS] {
        let mut input = [0.0; 256];
        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            input[255] = nonfinite;
            assert_eq!(
                prepare_projection_input(dtype, &input).unwrap_err(),
                ActivationError::NonFiniteInput { lane: 255 }
            );
        }
    }
    for (dtype, outlier) in [
        (DType::BF16, f32::MAX),
        (DType::Q8_0, 65520.0 * 127.0),
        (DType::Q8_0, f32::MIN_POSITIVE),
        (DType::Q6K, f32::MIN_POSITIVE),
        (DType::Q6K, f32::MAX),
    ] {
        let width = dtype.block().0;
        let mut input = vec![0.0; 2 * width];
        input[width] = outlier;
        assert_eq!(
            prepare_projection_input(dtype, &input).unwrap_err(),
            ActivationError::ScaleOverflow { block: 1 }
        );
    }
    // A finite reciprocal is allowed to reconstruct zero after FP16 scale underflow.
    let input = [1e-8; 32];
    let prepared = prepare_projection_input(DType::Q8_0, &input).unwrap();
    assert_eq!(&encoded(&prepared)[..2], &[0; 2]);
    assert_eq!(&encoded(&prepared)[2..], &[127; 32]);
}

#[test]
fn q8_0_pair_dot_matches_pinned_broadwell_lane_order() {
    // Four Q8_0 blocks of dyadic activation lanes. `0x4097_f165` is
    // ggml_vec_dot_q8_0_q8_0 from the pinned x86 AVX2 object code over these
    // exact prepared bytes and weight blocks; `0x4097_f167` is the row-order
    // expansion of the same values, so the golden separates the orderings.
    let input: Vec<f32> = (0..128)
        .map(|i| ((i * i) % 61) as f32 * 0.015625 - 0.5)
        .collect();
    let prepared = prepare_projection_input(DType::Q8_0, &input).unwrap();
    let mut packed = vec![0u8; 4 * Q8_0_BYTES];
    for (block_index, block) in packed.chunks_exact_mut(Q8_0_BYTES).enumerate() {
        block[..2]
            .copy_from_slice(&[0x1c2d_u16, 0x2d40, 0x1a49, 0x1e66][block_index].to_le_bytes());
        for (lane, q) in block[2..].iter_mut().enumerate() {
            *q = (((lane * 3 + block_index * 5) % 255) as i32 - 127) as i8 as u8;
        }
    }
    assert_eq!(prepared.dot_row(&packed).unwrap().to_bits(), 0x4097_f165);

    let mut row_order = 0.0f32;
    let weights = packed
        .chunks_exact(Q8_0_BYTES)
        .flat_map(|b| dequant_quants(half(b), &b[2..]));
    let activations = encoded(&prepared)
        .chunks_exact(Q8_0_BYTES)
        .flat_map(|b| dequant_quants(half(b), &b[2..]));
    for (weight, activation) in weights.zip(activations) {
        row_order += weight * activation;
    }
    assert_eq!(row_order.to_bits(), 0x4097_f167);
}

#[test]
fn q6k_prepared_dot_fuses_the_block_scale() {
    // Two blocks whose lane partials are large and partly cancel: a separately
    // rounded `d * partial + acc` gives 0x46217071 here, the fused form the
    // pinned kernel uses gives the bits asserted below.
    let mut word = 20_261_202u32;
    let mut next = || {
        word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        word
    };
    let mut row = vec![0u8; 2 * Q6_K_BYTES];
    for byte in &mut row {
        *byte = next() as u8;
    }
    row[Q6_K_SCALE..Q6_K_SCALE + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
    row[Q6_K_BYTES + Q6_K_SCALE..].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
    let input: Vec<f32> = (0..2 * Q8_K_LANES)
        .map(|_| (next() >> 8) as f32 / 16_777_216.0 - 0.5)
        .collect();
    let prepared = prepare_projection_input(DType::Q6K, &input).unwrap();

    // Golden bits from the same one-row `ggml_mul_mat` replay as above.
    assert_eq!(prepared.dot_row(&row).unwrap().to_bits(), 0x4621_7070);
}

#[test]
fn q6k_prepared_dot_keeps_the_reference_lane_structure() {
    // One Q6_K block exercising all sixteen group scales, both high-bit planes
    // and a non-unit block scale. The pinned kernel converts eight i32 lane
    // partials to f32 per block, so this case is sensitive to the lane
    // structure: the exact sum below is 6.1e-7 relative away from it.
    let mut row = [0u8; Q6_K_BYTES];
    for (lane, byte) in row[..128].iter_mut().enumerate() {
        *byte = (lane * 7 + 3) as u8;
    }
    for (lane, byte) in row[128..192].iter_mut().enumerate() {
        *byte = (lane * 5 + 1) as u8;
    }
    for (group, scale) in row[Q6_K_SCALES..Q6_K_SCALE].iter_mut().enumerate() {
        *scale = (group as i8 - 8) as u8;
    }
    row[Q6_K_SCALE..].copy_from_slice(&0x2c00u16.to_le_bytes()); // 0.0625
    let input: Vec<f32> = (0..Q8_K_LANES)
        .map(|lane| ((lane % 17) as f32 - 8.0) * 0.125 + 0.125 * (lane / 64) as f32)
        .collect();
    let prepared = prepare_projection_input(DType::Q6K, &input).unwrap();

    // Golden bits produced by the pinned kernel itself: one Q6_K row and this
    // activation through `ggml_mul_mat` at GGML 918fe468 on x86-64 AVX2.
    assert_eq!(prepared.dot_row(&row).unwrap().to_bits(), 0x4183_7998);

    // Independent group-major evaluation of the same integer block dot: it uses
    // the sixteen 16-lane groups and their stored sums, not the lane partials.
    let q = encoded(&prepared);
    let mut exact = 0.0f64;
    for group in 0..Q8_K_SUM_GROUP {
        let half = group / 8;
        let plane = (group % 8) / 2;
        let offset = 16 * (group % 2);
        let low = 64 * half + 32 * (plane % 2) + offset;
        let high = 128 + 32 * half + offset;
        let mut dot = 0i64;
        for lane in 0..16 {
            let code = ((row[low + lane] >> (4 * (plane / 2))) & 0x0f)
                | (((row[high + lane] >> (2 * plane)) & 3) << 4);
            dot += i64::from(code) * i64::from(q[4 + 16 * group + lane] as i8);
        }
        let sums = &q[4 + Q8_K_LANES..];
        let sum = i64::from(i16::from_le_bytes([sums[2 * group], sums[2 * group + 1]]));
        let scale = i64::from(row[Q6_K_SCALES + group] as i8);
        exact += ((dot - 32 * sum) * scale) as f64;
    }
    let exact = exact * f64::from(f32::from_bits(le_u32(q))) * f64::from(half(&row[Q6_K_SCALE..]));
    let got = f64::from(prepared.dot_row(&row).unwrap());
    assert!(
        (got - exact).abs() <= 2e-6 * exact.abs(),
        "{got} vs {exact}"
    );
}

/// A Q4_K/Q5_K row of `blocks` blocks: every block has a nonzero minimum, eight
/// distinct group scales and minimums, all four rotating block scales and
/// minimums differ in sign and magnitude, and every Q5_K high-bit group carries
/// both values. The activations are dyadic and have a nonzero mean, so the
/// stored 16-lane sums that carry the minimum correction are nonzero too.
fn q45k_fixture(dtype: DType, blocks: usize) -> (Vec<u8>, Vec<f32>) {
    let unit = dtype.row_bytes(256).unwrap();
    let mut row = vec![0u8; blocks * unit];
    for (index, block) in row.chunks_exact_mut(unit).enumerate() {
        // f16 block scales 0.5, -0.25, 1.5, 0.03125 and minimums 0.0625, 0.25,
        // -0.5, 0.5.
        block[..2].copy_from_slice(&[0x3800u16, 0xb400, 0x3e00, 0x2a00][index % 4].to_le_bytes());
        block[2..4].copy_from_slice(&[0x2c00u16, 0x3400, 0xb800, 0x3800][index % 4].to_le_bytes());
        for (j, byte) in block[4..16].iter_mut().enumerate() {
            *byte = (j * 37 + 11 + index * 53) as u8;
        }
        for (j, byte) in block[Q45K_QUANTS..].iter_mut().enumerate() {
            *byte = (j * 73 + 5 + index * 29) as u8;
        }
    }
    let input: Vec<f32> = (0..blocks * Q8_K_LANES)
        .map(|i| ((i * 41 % 97) as f32 - 48.0) * 0.0625)
        .collect();
    (row, input)
}

/// The exact dot of a packed row's dequantized weights with the prepared Q8_K
/// activations, and the sum of the magnitudes of its terms. The weights come
/// from the independent scalar decoder and the activations from the prepared
/// bytes, so this is the value the pinned f32 lane order approximates rather
/// than a second copy of that order.
fn exact_dot(dtype: DType, row: &[u8], q8: &[u8]) -> (f64, f64) {
    let mut weights = vec![0.0; q8.len() / Q8_K_BYTES * Q8_K_LANES];
    crate::kernels::decode_row(dtype, row, &mut weights).unwrap();
    let activations = q8
        .chunks_exact(Q8_K_BYTES)
        .flat_map(|b| dequant_quants(f32::from_bits(le_u32(b)), &b[4..4 + Q8_K_LANES]));
    weights
        .iter()
        .zip(activations)
        .fold((0.0, 0.0), |(sum, norm), (&w, x)| {
            let term = f64::from(w) * f64::from(x);
            (sum + term, norm + term.abs())
        })
}

#[test]
fn q45k_prepared_dot_matches_the_pinned_lane_order() {
    // Two widths either side of the 1024-lane MoE expert row, so a lane order
    // that only survives one block count cannot pass. The golden bits are the
    // pinned `ggml_vec_dot_q4_K_q8_K` / `ggml_vec_dot_q5_K_q8_K` AVX2 branch at
    // 74e7f446 fed these exact weight bytes and the prepared Q8_K activations:
    // they pin the eight i32 lane partials, the one fused block-scale
    // multiply-add per block, and the Q4_K four-lane / Q5_K scalar minimum
    // correction separately, none of which a tolerance can distinguish.
    for (dtype, goldens) in [
        (DType::Q4K, [(2, 0x4419_7bc3u32), (8, 0xc609_3522)]),
        (DType::Q5K, [(2, 0xc5c0_6e7b), (8, 0xc650_1404)]),
    ] {
        for (blocks, golden) in goldens {
            let (row, input) = q45k_fixture(dtype, blocks);
            let prepared = prepare_projection_input(dtype, &input).unwrap();
            assert!(matches!(
                prepared.q8_blocks(),
                Some(PreparedQ8::Q8K { width, .. }) if width == input.len()
            ));
            let got = prepared.dot_row(&row).unwrap();
            assert_eq!(got.to_bits(), golden, "{dtype:?} at {blocks} blocks");
            let (exact, norm) = exact_dot(dtype, &row, encoded(&prepared));
            assert!(exact != 0.0 && norm > 0.0);
            assert!(
                (f64::from(got) - exact).abs() <= 1e-5 * exact.abs(),
                "{dtype:?} at {blocks} blocks: {got} vs {exact} over {norm}"
            );
        }

        let unit = dtype.row_bytes(256).unwrap();
        let (row, input) = q45k_fixture(dtype, 2);
        let prepared = prepare_projection_input(dtype, &input).unwrap();
        let golden = prepared.dot_row(&row).unwrap().to_bits();

        // A partial row is refused; an unaligned start reads the same bits.
        let expected = row.len();
        for actual in [0, expected - 1, expected + 1] {
            let mut longer = row.clone();
            longer.push(0);
            assert_eq!(
                prepared.dot_row(&longer[..actual]).unwrap_err(),
                KernelError::PackedLength { expected, actual }
            );
        }
        let mut unaligned = vec![0xaa];
        unaligned.extend_from_slice(&row);
        assert_eq!(prepared.dot_row(&unaligned[1..]).unwrap().to_bits(), golden);

        // With every code lane zeroed only the stored minimums remain, so the
        // result is the minimum correction alone: the eight group minimums, the
        // stored 16-lane activation sums and `dmin`, with no code term. The
        // scalar decoder carries exactly `-dmin * minimum` on every lane.
        let mut zeroed = row.clone();
        for block in zeroed.chunks_exact_mut(unit) {
            block[Q45K_QUANTS..].fill(0);
        }
        let (exact, norm) = exact_dot(dtype, &zeroed, encoded(&prepared));
        let got = f64::from(prepared.dot_row(&zeroed).unwrap());
        assert!(exact != 0.0 && norm > 0.0);
        assert!(
            (got - exact).abs() <= 1e-5 * exact.abs(),
            "{dtype:?} minimum: {got} vs {exact} over {norm}"
        );
    }
}
