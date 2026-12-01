use super::*;

#[path = "replay.rs"]
mod replay;

// Pack test values starting from ordinary lane-order codes. Each set of four
// planes becomes two low-byte streams and a single high-byte stream.
fn pack_block(codes: [u8; 256], scales: [i8; 16], half_bits: u16) -> [u8; 210] {
    let mut w = [0; 210];
    for (h, codes) in codes.chunks_exact(128).enumerate() {
        for lane in 0..32 {
            let [a, b, c, d] = [
                codes[lane],
                codes[32 + lane],
                codes[64 + lane],
                codes[96 + lane],
            ];
            w[64 * h + lane] = (a & 15) | (c << 4);
            w[64 * h + 32 + lane] = (b & 15) | (d << 4);
            w[128 + 32 * h + lane] = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6);
        }
    }
    w[192..208].copy_from_slice(&scales.map(|s| s as u8));
    w[208..].copy_from_slice(&half_bits.to_le_bytes());
    w
}

// Independent full decode: scatter from the wire's byte streams, not from the
// kernel's 16-lane group indexing. Materialize both float rows and use f64
// products and sums; Q8_K group-sum bytes play no role in this oracle.
fn decode_q6(w: &[u8]) -> Vec<f32> {
    let mut values = Vec::new();
    for block in w.chunks_exact(210) {
        let bits = u16::from_le_bytes(block[208..].try_into().unwrap());
        let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
        let exponent = i32::from((bits >> 10) & 31);
        assert!(exponent < 31);
        let mantissa = f32::from(bits & 1023);
        let d = if exponent == 0 {
            sign * mantissa * 2.0f32.powi(-24)
        } else {
            sign * (1024.0 + mantissa) * 2.0f32.powi(exponent - 25)
        };
        let mut codes = [0u8; 256];
        for (i, &byte) in block[..128].iter().enumerate() {
            let out = (i / 64) * 128 + (i % 64);
            codes[out] = byte & 15;
            codes[out + 64] = byte >> 4;
        }
        for (i, &byte) in block[128..192].iter().enumerate() {
            let out = (i / 32) * 128 + (i % 32);
            for (plane, upper) in [byte, byte >> 2, byte >> 4, byte >> 6]
                .into_iter()
                .enumerate()
            {
                codes[out + plane * 32] += 16 * (upper & 3);
            }
        }
        values.extend(codes.iter().enumerate().map(|(i, &code)| {
            let scale = block[192 + i / 16] as i8;
            d * f32::from(scale) * f32::from(i16::from(code) - 32)
        }));
    }
    values
}

fn decode_q8(x: &[u8]) -> Vec<f32> {
    x.chunks_exact(292)
        .flat_map(|b| {
            let d = f32::from_le_bytes(b[..4].try_into().unwrap());
            b[4..260].iter().map(move |&q| d * f32::from(q as i8))
        })
        .collect()
}

fn activation_bytes<'a>(input: &'a PreparedInput<'_>) -> &'a [u8] {
    match &input.values {
        Values::Q8K(bytes) => bytes,
        _ => panic!("not Q8_K"),
    }
}

fn assert_oracle(result: f32, weights: &[u8], activation: &[u8]) -> f64 {
    let w = decode_q6(weights);
    let x = decode_q8(activation);
    assert_eq!(w.len(), x.len());
    let (dot, abs_terms) = w.iter().zip(x).fold((0.0, 0.0), |(dot, abs), (&w, x)| {
        let v = f64::from(w) * f64::from(x);
        (dot + v, abs + v.abs())
    });
    // In these normal-range fixtures, allow one activation dequantization
    // rounding, integer-to-f32 conversion, scale product, block multiply and
    // one f32 sum per block. Using sum(abs(terms)) also handles cancellation.
    let nu = (weights.len() / 210 + 4) as f64 * (0.5 * f64::from(f32::EPSILON));
    let bound = (nu / (1.0 - nu)) * abs_terms;
    assert!(
        (f64::from(result) - dot).abs() <= bound,
        "packed {result}, oracle {dot}, bound {bound}"
    );
    dot
}

#[test]
fn multi_row_multi_block_uses_signed_lanes_and_all_scales() {
    let pattern = std::array::from_fn(|i| ((i * 13 + i / 7) % 64) as u8);
    let scales = [
        -128, -127, -79, -47, -19, -5, -1, 0, 1, 2, 7, 21, 46, 81, 109, 127,
    ];
    let a = pack_block(pattern, scales, 0x3400); // 1/4
    let b = pack_block(pattern.map(|q| 63 - q), scales, 0xb800); // -1/2
    let mut packed = vec![255]; // deliberately unaligned start
    packed.extend([a, b, b, a].into_iter().flatten());
    let projection = Q6KProjection::new("nonuniform", DType::Q6K, 512, 2, &packed[1..]).unwrap();
    let input: Vec<_> = (0..512)
        .map(|i| ((((i % 256) * 17 + (i / 29)) % 255) - 127) as f32 / 8.0)
        .collect();
    let prepared = projection.prepare(&input).unwrap();
    let result = projection.project(&prepared).unwrap();
    assert_eq!(result.len(), 2);
    assert_ne!(result[0], result[1]);
    for (&dot, row) in result.iter().zip(packed[1..].chunks_exact(420)) {
        assert_oracle(dot, row, activation_bytes(&prepared));
    }
    let reuse = Q6KProjection::new("second view", DType::Q6K, 512, 1, &packed[421..]).unwrap();
    assert_eq!(reuse.project(&prepared).unwrap(), [result[1]]);
}

#[test]
fn extrema_zero_codes_and_zero_blocks_are_exact() {
    let mut packed = Vec::new();
    for code in [0, 63, 32] {
        packed.extend(pack_block([code; 256], [-128; 16], 0x3c00));
        packed.extend(pack_block([63; 256], [127; 16], 0));
    }
    let projection = Q6KProjection::new("extrema", DType::Q6K, 512, 3, &packed).unwrap();
    for input in [127.0, -127.0] {
        let mut lanes = [127.0; 512];
        lanes[..256].fill(input);
        let prepared = projection.prepare(&lanes).unwrap();
        let result = projection.project(&prepared).unwrap();
        assert_eq!(
            result,
            [
                256.0 * -32.0 * -128.0 * input,
                256.0 * 31.0 * -128.0 * input,
                0.0
            ]
        );
        for (&dot, row) in result.iter().zip(packed.chunks_exact(420)) {
            assert_oracle(dot, row, activation_bytes(&prepared));
        }
    }
    let zero = projection.prepare(&[0.0; 512]).unwrap();
    assert_eq!(projection.project(&zero).unwrap(), [0.0; 3]);
    // Prove all-zero activation blocks do not terminate the dot early.
    let mut mixed = [127.0; 512];
    mixed[..256].fill(0.0);
    let last = pack_block([0; 256], [-128; 16], 0x3c00);
    packed[210..420].copy_from_slice(&last);
    let p = Q6KProjection::new("mixed zero", DType::Q6K, 512, 3, &packed).unwrap();
    assert_eq!(
        p.project(&p.prepare(&mixed).unwrap()).unwrap(),
        [256.0 * -32.0 * -128.0 * 127.0, 0.0, 0.0]
    );
}

#[test]
fn malformed_geometry_and_wrong_prepared_type_are_rejected() {
    let construct = |dtype, width, rows, bytes: &[u8]| {
        Q6KProjection::new("shape", dtype, width, rows, bytes)
            .unwrap_err()
            .kind
    };
    assert_eq!(
        construct(DType::Q8_0, 256, 1, &[0; 210]),
        Failure::WeightDtype(DType::Q8_0)
    );
    for width in [0, 255, 257, usize::MAX] {
        assert_eq!(construct(DType::Q6K, width, 1, &[]), Failure::Width(width));
    }
    assert_eq!(construct(DType::Q6K, 256, 0, &[]), Failure::Rows(0));
    assert_eq!(
        construct(DType::Q6K, 256, usize::MAX, &[]),
        Failure::ExtentOverflow {
            row_bytes: 210,
            rows: usize::MAX
        }
    );
    for actual in [419, 421] {
        assert_eq!(
            construct(DType::Q6K, 256, 2, &vec![0; actual]),
            Failure::PackedLength {
                expected: 420,
                actual
            }
        );
    }

    let p = Q6KProjection::new("incompatible", DType::Q6K, 256, 1, &[0; 210]).unwrap();
    for dtype in [DType::Q8_0, DType::IQ4XS] {
        let wrong_type = prepare_projection_input(dtype, &[0.0; 256]).unwrap();
        assert_eq!(
            p.project(&wrong_type).unwrap_err().kind,
            Failure::InputDtype(dtype)
        );
    }
    let wrong_width = p.prepare(&[0.0; 512]).unwrap_err();
    assert_eq!(
        wrong_width.kind,
        Failure::InputWidth {
            expected: 256,
            actual: 512
        }
    );
    let wrong_width = prepare_projection_input(DType::Q6K, &[0.0; 512]).unwrap();
    let error = p.project(&wrong_width).unwrap_err();
    assert_eq!(
        error.kind,
        Failure::InputWidth {
            expected: 256,
            actual: 512
        }
    );
    assert_eq!(
        error.to_string(),
        "Q6_K projection \"incompatible\": expected input width 256, got 512"
    );
}

#[test]
fn errors_preserve_tensor_lane_and_block_context() {
    let mut packed = [0; 840];
    packed[838..].copy_from_slice(&0x7e00u16.to_le_bytes());
    let p = Q6KProjection::new("bad.scale", DType::Q6K, 512, 2, &packed).unwrap();
    let mut lanes = [0.0; 512];
    lanes[511] = f32::INFINITY;
    let error = p.prepare(&lanes).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Q6_K projection \"bad.scale\": non-finite projection input at lane 511"
    );
    assert_eq!(
        error.source().unwrap().downcast_ref::<ActivationError>(),
        Some(&ActivationError::NonFiniteInput { lane: 511 })
    );
    lanes[511] = f32::MIN_POSITIVE;
    let error = p.prepare(&lanes).unwrap_err();
    assert_eq!(
        error.source().unwrap().downcast_ref::<ActivationError>(),
        Some(&ActivationError::ScaleOverflow { block: 1 })
    );
    let input = p.prepare(&[0.0; 512]).unwrap();
    let error = p.project(&input).unwrap_err();
    assert_eq!(
        error.kind,
        Failure::NonFiniteWeightScale { row: 1, block: 1 }
    );
    assert_eq!(
        error.to_string(),
        "Q6_K projection \"bad.scale\": non-finite weight scale at row 1, block 1"
    );
    assert!(error.source().is_none());
}

#[test]
fn non_finite_running_dot_is_rejected_at_the_failing_block() {
    let block = pack_block([33; 256], [1; 16], 0x3c00);
    let packed = [block, block].concat();
    let p = Q6KProjection::new("overflow", DType::Q6K, 512, 1, &packed).unwrap();
    // Each block subtotal is finite (roughly 0.64*MAX); their sum overflows.
    let prepared = p.prepare(&[f32::MAX / 400.0; 512]).unwrap();
    assert_eq!(
        p.project(&prepared).unwrap_err().kind,
        Failure::NonFiniteDot { row: 0, block: 1 }
    );
}
