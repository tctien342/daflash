use super::*;

mod replay;

fn encoded<'a>(prepared: &'a PreparedInput<'_>) -> &'a [u8] {
    match &prepared.values {
        Values::Bf16(bytes) | Values::Q8_0(bytes) | Values::Q8K(bytes) => bytes,
        Values::F32(_) => panic!("F32 must be borrowed"),
    }
}

#[test]
fn f32_borrows_and_preserves_input_bits() {
    let input = [-0.0, f32::from_bits(1), f32::MAX];
    let prepared = prepare_projection_input(DType::F32, &input).unwrap();
    assert!(matches!(prepared.values, Values::F32(x) if std::ptr::eq(x, &input[..])));
    let packed = [1.0f32, -1.0, 0.125].map(f32::to_le_bytes).concat();
    assert_eq!(
        prepared.dot_row(&packed).unwrap().to_bits(),
        dot_row(DType::F32, &packed, &input).unwrap().to_bits()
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
    for dtype in [DType::F16, DType::Q4K, DType::Q5K] {
        assert_eq!(
            prepare_projection_input(dtype, &[0.0; 256]).unwrap_err(),
            ActivationError::UnsupportedWeightDtype { dtype }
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
