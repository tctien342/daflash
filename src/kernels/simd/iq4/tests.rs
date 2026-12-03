use super::*;
use crate::{
    kernels::{dot_row, prepare_projection_input},
    manifest::DType,
};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    hint::black_box,
    path::{Path, PathBuf},
    time::Instant,
};

/// (packed weight bytes, prepared activation bytes) per block.
fn block_bytes(dtype: DType) -> (usize, usize) {
    match dtype {
        DType::IQ4NL => (IQ4_NL_BYTES, Q8_0_BYTES),
        DType::IQ4XS => (IQ4_XS_BYTES, Q8_K_BYTES),
        other => panic!("no IQ4 blocks for {other:?}"),
    }
}

/// Deterministic packed bytes; the scale fields are overwritten per block so a
/// row covers positive, negative, subnormal and zero scales.
fn packed_row(dtype: DType, blocks: usize) -> Vec<u8> {
    let (bytes, scale) = match dtype {
        DType::IQ4NL => (
            IQ4_NL_BYTES,
            [0x3400u16, 0x2000, 0xb000, 0x2800, 0x0001, 0x0000, 0x3c00],
        ),
        DType::IQ4XS => (
            IQ4_XS_BYTES,
            [0x3c00, 0x2400, 0xa800, 0x0002, 0x0000, 0x3800, 0xbc00],
        ),
        other => panic!("no IQ4 packing for {other:?}"),
    };
    let mut row: Vec<u8> = (0..blocks * bytes)
        .map(|j| (j * 73 + (j / 3) * 17 + 19) as u8)
        .collect();
    for (block, data) in row.chunks_exact_mut(bytes).enumerate() {
        data[..2].copy_from_slice(&scale[block % scale.len()].to_le_bytes());
    }
    row
}

/// Prepared activation blocks with the same lane patterns the writer emits.
fn prepared_blocks(dtype: DType, blocks: usize) -> Vec<u8> {
    match dtype {
        DType::IQ4NL => {
            let scales = [0x3000u16, 0x2400, 0x0001, 0x0000, 0xb000];
            let mut bytes = vec![0u8; blocks * Q8_0_BYTES];
            for (block, data) in bytes.chunks_exact_mut(Q8_0_BYTES).enumerate() {
                data[..2].copy_from_slice(&scales[block % scales.len()].to_le_bytes());
                for (lane, q) in data[2..].iter_mut().enumerate() {
                    *q = (lane as i32 * 37 + block as i32 * 11 - 97) as i8 as u8;
                }
            }
            bytes
        }
        DType::IQ4XS => {
            let scales = [0.03125f32, -0.0078125, 3.5e-6, 0.0, 1.0];
            let mut bytes = vec![0u8; blocks * Q8_K_BYTES];
            for (block, data) in bytes.chunks_exact_mut(Q8_K_BYTES).enumerate() {
                data[..4].copy_from_slice(&scales[block % scales.len()].to_le_bytes());
                for (lane, q) in data[4..4 + 256].iter_mut().enumerate() {
                    *q = (lane as i32 * 53 + block as i32 * 29 - 191) as i8 as u8;
                }
            }
            bytes
        }
        other => panic!("no prepared IQ4 operand for {other:?}"),
    }
}

/// The f32 lanes the prepared encoder stores: one rounded `scale * quant` each.
fn prepared_lanes(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        DType::IQ4NL => bytes
            .chunks_exact(Q8_0_BYTES)
            .flat_map(|b| {
                let scale = half(b);
                b[2..].iter().map(move |&q| scale * f32::from(q as i8))
            })
            .collect(),
        DType::IQ4XS => bytes
            .chunks_exact(Q8_K_BYTES)
            .flat_map(|b| {
                let scale = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                b[4..4 + 256]
                    .iter()
                    .map(move |&q| scale * f32::from(q as i8))
            })
            .collect(),
        other => panic!("no prepared IQ4 operand for {other:?}"),
    }
}

fn leaf(dtype: DType, weights: &[u8], prepared: &[u8]) -> f32 {
    // Safety: AVX2 is present on this host and the slices carry whole blocks.
    unsafe {
        match dtype {
            DType::IQ4NL => iq4_nl(weights, prepared),
            DType::IQ4XS => iq4_xs(weights, prepared),
            other => panic!("no IQ4 leaf for {other:?}"),
        }
    }
}

/// Same value, and for the non-finite cases the scalar row also returns NaN.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

#[test]
fn synthetic_rows_match_the_scalar_row_bit_for_bit() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    for (dtype, blocks) in [(DType::IQ4NL, [1, 3, 80]), (DType::IQ4XS, [1, 2, 10])]
        .into_iter()
        .flat_map(|(dtype, widths)| widths.map(move |n| (dtype, n)))
    {
        let row = packed_row(dtype, blocks);
        let prepared = prepared_blocks(dtype, blocks);
        let lanes = prepared_lanes(dtype, &prepared);
        // Unaligned by three bytes at both ends: no pointer alignment is assumed.
        let mut row_biased = vec![0xa5; row.len() + 6];
        row_biased[3..3 + row.len()].copy_from_slice(&row);
        let mut prepared_biased = vec![0x5a; prepared.len() + 6];
        prepared_biased[3..3 + prepared.len()].copy_from_slice(&prepared);
        let want = dot_row(dtype, &row, &lanes).unwrap();
        let got = leaf(
            dtype,
            &row_biased[3..3 + row.len()],
            &prepared_biased[3..3 + prepared.len()],
        );
        assert!(same(got, want), "{dtype:?} x{blocks}: {got:e} != {want:e}");
        assert!(
            got.is_finite() || want.is_nan(),
            "{dtype:?} x{blocks}: unexpected {got:e}"
        );
    }
}

#[test]
fn zero_rows_are_exactly_zero_and_signed_extremes_match() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    for dtype in [DType::IQ4NL, DType::IQ4XS] {
        let (bytes, prepared_bytes) = block_bytes(dtype);
        let mut row = vec![0u8; 4 * bytes];
        let mut prepared = vec![0u8; 4 * prepared_bytes];
        // Zero row against zero activation: both paths must yield exact +0.0.
        assert_eq!(leaf(dtype, &row, &prepared).to_bits(), 0.0f32.to_bits());
        let lanes = prepared_lanes(dtype, &prepared);
        assert_eq!(
            dot_row(dtype, &row, &lanes).unwrap().to_bits(),
            0.0f32.to_bits()
        );
        // All codebook lows and highs at their signed extremes, activation quants
        // at -128 and 127, and a scale of 1.0 or -1.0 in every block.
        for (block, data) in row.chunks_exact_mut(bytes).enumerate() {
            data[..2].copy_from_slice(&[0x00, if block % 2 == 0 { 0x3c } else { 0xbc }]);
            for q in &mut data[2..] {
                *q = if block % 3 == 0 { 0x0f } else { 0xf0 };
            }
        }
        for (block, data) in prepared.chunks_exact_mut(prepared_bytes).enumerate() {
            // A unit activation scale, so the extremes reach a nonzero result.
            match dtype {
                DType::IQ4NL => data[..2].copy_from_slice(&0x3c00u16.to_le_bytes()),
                _ => data[..4].copy_from_slice(&1.0_f32.to_le_bytes()),
            }
            let quants = match dtype {
                DType::IQ4NL => data[2..].as_mut(),
                _ => data[4..4 + 256].as_mut(),
            };
            for (lane, q) in quants.iter_mut().enumerate() {
                *q = if (lane + block) % 2 == 0 { 0x80 } else { 0x7f };
            }
        }
        let mut row_biased = vec![0u8; row.len() + 1];
        row_biased[1..].copy_from_slice(&row);
        let mut prepared_biased = vec![0u8; prepared.len() + 1];
        prepared_biased[1..].copy_from_slice(&prepared);
        let lanes = prepared_lanes(dtype, &prepared);
        let want = dot_row(dtype, &row, &lanes).unwrap();
        let got = leaf(dtype, &row_biased[1..], &prepared_biased[1..]);
        assert!(same(got, want), "{dtype:?}: {got:e} != {want:e}");
        assert!(got.is_finite(), "{dtype:?}: extremes overflowed: {got:e}");

        // A non-finite weight scale is not this leaf's rejection decision, and the
        // scalar prepared dot does not check it either: both must return the same
        // non-finite result rather than one of them normalizing it.
        row[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        let want = dot_row(dtype, &row, &lanes).unwrap();
        let got = leaf(dtype, &row, &prepared);
        assert!(
            !want.is_finite() && !got.is_finite(),
            "{dtype:?}: {got:e} / {want:e}"
        );
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{dtype:?} inf scale: {got:e} != {want:e}"
        );
    }
}

fn expert(dtype: DType, weights: &[u8], prepared: &[u8]) -> f32 {
    // Safety: AVX2 is present on this host and the slices carry whole blocks.
    unsafe {
        match dtype {
            DType::IQ4NL => iq4_nl_expert(weights, prepared),
            DType::IQ4XS => iq4_xs_expert(weights, prepared),
            other => panic!("no IQ4 expert leaf for {other:?}"),
        }
    }
}

/// The expert's arithmetic written out from the packed bytes: one exact integer
/// sum per 32-lane group, then that group's scale, in row order. Scalar and
/// independent of the vector nibble order, sign handling and magnitudes, so a
/// transcription error there cannot cancel.
fn integer_reading(dtype: DType, weights: &[u8], prepared: &[u8]) -> f32 {
    let code =
        |byte: u8, plane: usize| i32::from(CODEBOOK[usize::from((byte >> (4 * plane)) & 15)]);
    let mut sum = 0.0_f32;
    match dtype {
        DType::IQ4NL => {
            for (w, x) in weights
                .chunks_exact(IQ4_NL_BYTES)
                .zip(prepared.chunks_exact(Q8_0_BYTES))
            {
                let scale = half(w) * half(x);
                let mut lanes = 0_i32;
                for plane in 0..2 {
                    for lane in 0..16 {
                        lanes +=
                            code(w[2 + lane], plane) * i32::from(x[2 + 16 * plane + lane] as i8);
                    }
                }
                sum += scale * lanes as f32;
            }
        }
        DType::IQ4XS => {
            for (w, x) in weights
                .chunks_exact(IQ4_XS_BYTES)
                .zip(prepared.chunks_exact(Q8_K_BYTES))
            {
                let d = half(w);
                let high = u16::from_le_bytes([w[2], w[3]]);
                let activation = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
                for group in 0..IQ4_XS_GROUPS {
                    let low = (w[4 + group / 2] >> (4 * (group % 2))) & 0x0f;
                    let scale = i16::from(low) | (((high >> (2 * group)) & 3) as i16) << 4;
                    let group_scale = (d * f32::from(scale - 32)) * activation;
                    let mut lanes = 0_i32;
                    for plane in 0..2 {
                        for lane in 0..16 {
                            lanes += code(w[8 + 16 * group + lane], plane)
                                * i32::from(x[4 + 32 * group + 16 * plane + lane] as i8);
                        }
                    }
                    sum += group_scale * lanes as f32;
                }
            }
        }
        other => panic!("no IQ4 integer reading for {other:?}"),
    }
    sum
}

/// One deterministic simulated plane: `rows` packed rows of the same width
/// against one prepared operand, the encoder's own bytes for a fixed
/// activation, so the plane is the operands production actually supplies. The
/// rows keep the packed fixture's per-block scales and add a distinct first
/// block scale per row.
fn expert_plane(dtype: DType, seed: usize, rows: usize) -> Vec<(f32, f32)> {
    let (weight_block, prepared_block) = block_bytes(dtype);
    let blocks = [1, 2, 5][seed % 3];
    let width = blocks * dtype.block().0;
    let weights: Vec<u8> = (0..rows)
        .flat_map(|row| {
            let mut bytes = packed_row(dtype, blocks);
            let scale = 0x2c00u16.wrapping_add((seed as u16 * 97).wrapping_add(row as u16 * 13));
            bytes[..2].copy_from_slice(&scale.to_le_bytes());
            bytes
        })
        .collect();
    let x: Vec<f32> = (0..width)
        .map(|lane| {
            let t = (lane * 29 + seed * 7) as f32;
            (t * 0.013).sin() * (1.0 + (lane % 11) as f32) * 0.5
        })
        .collect();
    let prepared = prepare_projection_input(dtype, &x).unwrap();
    let bytes = prepared.prepared_bytes().unwrap();
    assert_eq!(bytes.len(), blocks * prepared_block);
    weights
        .chunks_exact(blocks * weight_block)
        .map(|row| {
            let got = expert(dtype, row, bytes);
            if is_x86_feature_detected!("f16c") {
                // Safety: the test admitted AVX2 and F16C, and row and
                // activation each carry complete blocks of the stated dtype.
                let fast = unsafe {
                    match dtype {
                        DType::IQ4NL => iq4_nl_expert_f16c(row, bytes),
                        DType::IQ4XS => iq4_xs_expert_f16c(row, bytes),
                        _ => unreachable!(),
                    }
                };
                assert_eq!(fast.to_bits(), got.to_bits());
            }
            (leaf(dtype, row, bytes), got)
        })
        .collect()
}

#[test]
fn expert_planes_track_the_ordered_leaves_within_relative_l2() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let (mut error, mut norm, mut worst, mut seen) = (0.0_f64, 0.0_f64, 0.0_f64, 0);
    for dtype in [DType::IQ4NL, DType::IQ4XS] {
        for seed in 0..15 {
            for &(want, got) in &expert_plane(dtype, seed, 4 + seed % 5) {
                assert!(
                    got.is_finite() && want.is_finite(),
                    "{dtype:?}: {got:e} / {want:e}"
                );
                error += (f64::from(got) - f64::from(want)).powi(2);
                norm += f64::from(want).powi(2);
                worst = worst.max(f64::from((got - want).abs()) / f64::from(want.abs()));
                seen += 1;
            }
        }
    }
    assert!(norm > 0.0);
    let rel_l2 = (error / norm).sqrt();
    assert!(rel_l2 <= 1e-5, "expert rel-L2 {rel_l2:e} over {seen} rows");
    println!("expert: rows={seen} rel_l2={rel_l2:e} max_row_rel={worst:e}");
}

#[test]
fn expert_matches_an_independent_integer_reading() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // The codebook is the signed operand, so its magnitude must survive
    // negation, and it bounds a `vpmaddubsw` pair together with the largest
    // unsigned quant magnitude, 128, inside i16.
    let largest = CODEBOOK
        .iter()
        .map(|code| code.unsigned_abs())
        .max()
        .unwrap();
    assert_eq!(largest, 127);
    assert!(2 * i32::from(largest) * 128 <= i32::from(i16::MAX));

    for dtype in [DType::IQ4NL, DType::IQ4XS] {
        let (bytes, prepared_bytes) = block_bytes(dtype);
        for seed in 0..12 {
            let blocks = 1 + seed % 5;
            let weights = packed_row(dtype, blocks);
            let prepared = prepared_blocks(dtype, blocks);
            let got = expert(dtype, &weights, &prepared);
            let want = integer_reading(dtype, &weights, &prepared);
            assert!(
                got.is_finite() && want.is_finite(),
                "{dtype:?}: {got:e} / {want:e}"
            );
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{dtype:?} seed {seed}: {got:e} != {want:e}"
            );
        }
        // Both signed extremes of the codebook and of the prepared quant: -128,
        // which only the unsigned magnitude operand can carry, and 127.
        // Three blocks, not four: the alternating scales and code planes would
        // cancel exactly over an even count.
        let mut weights = vec![0u8; 3 * bytes];
        let mut prepared = vec![0u8; 3 * prepared_bytes];
        for (block, data) in weights.chunks_exact_mut(bytes).enumerate() {
            data[..2].copy_from_slice(&[0x00, if block % 2 == 0 { 0x3c } else { 0xbc }]);
            for quant in &mut data[2..] {
                *quant = if block % 3 == 0 { 0x0f } else { 0xf0 };
            }
        }
        for (block, data) in prepared.chunks_exact_mut(prepared_bytes).enumerate() {
            // A unit activation scale, so the extremes reach a nonzero result.
            match dtype {
                DType::IQ4NL => data[..2].copy_from_slice(&0x3c00u16.to_le_bytes()),
                _ => data[..4].copy_from_slice(&1.0_f32.to_le_bytes()),
            }
            let quants = match dtype {
                DType::IQ4NL => data[2..].as_mut(),
                _ => data[4..4 + 256].as_mut(),
            };
            for (lane, quant) in quants.iter_mut().enumerate() {
                *quant = if (lane + block) % 2 == 0 { 0x80 } else { 0x7f };
            }
        }
        // The fixture has to carry both extremes, or the check proves nothing.
        assert!(weights.contains(&0x0f) && weights.contains(&0xf0));
        assert!(prepared.contains(&0x80));
        let got = expert(dtype, &weights, &prepared);
        let want = integer_reading(dtype, &weights, &prepared);
        assert!(got.is_finite() && got != 0.0, "{dtype:?}: {got:e}");
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{dtype:?} extremes: {got:e} != {want:e}"
        );
    }
}

struct Case {
    label: String,
    dtype: DType,
    width: usize,
    rows: usize,
    stride: usize,
    planes: usize,
    dir: PathBuf,
}

fn fixtures(value: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    for path in value.split(':').filter(|p| !p.is_empty()) {
        let path = Path::new(path);
        let text = fs::read_to_string(path).unwrap();
        let dir = path.parent().unwrap().to_path_buf();
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split('\t').collect();
            let dtype = match f[1] {
                "IQ4NL" | "IQ4_NL" => DType::IQ4NL,
                "IQ4XS" | "IQ4_XS" => DType::IQ4XS,
                _ => continue,
            };
            cases.push(Case {
                label: f[0].into(),
                dtype,
                width: f[2].parse().unwrap(),
                rows: f[3].parse().unwrap(),
                stride: f[4].parse().unwrap(),
                planes: f[5].parse().unwrap(),
                dir: dir.clone(),
            });
        }
    }
    assert!(!cases.is_empty(), "no IQ4 case in {value}");
    cases
}

fn floats(path: &Path) -> Vec<f32> {
    fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// One plane: the leaf against the unchanged scalar prepared dot on the same
/// operand bytes, then against the pinned GCC result the capture recorded.
fn check_plane(case: &Case, plane: usize, weights: &[u8], x: &[f32], want: &[f32]) {
    let prepared = prepare_projection_input(case.dtype, x).unwrap();
    let bytes = prepared.prepared_bytes().unwrap();
    let (weight_block, prepared_block) = block_bytes(case.dtype);
    assert_eq!(
        bytes.len(),
        case.width / case.dtype.block().0 * prepared_block
    );
    assert_eq!(
        case.width / case.dtype.block().0 * weight_block,
        case.stride
    );
    let lanes = prepared_lanes(case.dtype, bytes);
    let (mut equal, mut max_rel, mut exact_zero) = (0usize, 0.0f64, 0usize);
    for (row, index) in weights.chunks_exact(case.stride).zip(0..case.rows) {
        let scalar = prepared.dot_row_scalar(row).unwrap();
        // The prepared path's own lanes are what the leaf receives; pin the
        // identity so a transcription error in `prepared_lanes` cannot hide.
        let raw = dot_row(case.dtype, row, &lanes).unwrap();
        assert!(
            same(raw, scalar),
            "{}: prepared lanes differ at row {index} of plane {plane}: {raw:e} != {scalar:e}",
            case.label
        );
        let got = leaf(case.dtype, row, bytes);
        assert_eq!(prepared.dot_row(row).unwrap().to_bits(), got.to_bits());
        assert!(
            got.is_finite() && scalar.is_finite(),
            "{}: non-finite row {index} of plane {plane}",
            case.label
        );
        equal += usize::from(got.to_bits() == scalar.to_bits());
        if scalar == 0.0 {
            exact_zero += usize::from(got == 0.0);
        } else {
            max_rel = max_rel.max(f64::from((got - scalar).abs()) / f64::from(scalar.abs()));
        }
        assert!(
            got.to_bits() == scalar.to_bits(),
            "{}: row {index} of plane {plane}: {got:e} != {scalar:e}",
            case.label
        );
    }
    // Pinned GCC result: ||ours - reference||_2 / ||reference||_2 over the plane.
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (row, reference) in weights.chunks_exact(case.stride).zip(want) {
        let got = f64::from(leaf(case.dtype, row, bytes));
        num += (got - f64::from(*reference)).powi(2);
        den += f64::from(*reference).powi(2);
    }
    let rel_l2 = (num / den.max(f64::MIN_POSITIVE)).sqrt();
    assert!(
        rel_l2 <= 1e-5,
        "{}: plane {plane} GCC rel-L2 {rel_l2:e}",
        case.label
    );
    println!(
        "{} plane {plane}: rows={} bit_equal={equal} max_row_rel={max_rel:e} \
         exact_zero={exact_zero} gcc_rel_l2={rel_l2:e} prepared_bytes={}",
        case.label,
        case.rows,
        bytes.len()
    );
}

#[test]
#[ignore = "needs the authenticated operator captures; set DAFLASH_IQ4_CASES"]
fn real_anchor_rows_match_scalar_and_the_pinned_gcc_result() {
    let value =
        env::var("DAFLASH_IQ4_CASES").expect("set DAFLASH_IQ4_CASES to cases.tsv[:cases.tsv]");
    assert!(is_x86_feature_detected!("avx2"));
    for case in fixtures(&value) {
        assert_eq!(case.dtype.row_bytes(case.width as u64), Some(case.stride));
        let read = |kind: &str| {
            let path = case.dir.join(format!("{}.{kind}.bin", case.label));
            let bytes = fs::read(&path).unwrap();
            println!(
                "{} {kind}: {} sha256={:x}",
                case.label,
                path.display(),
                Sha256::digest(&bytes)
            );
            bytes
        };
        let weights = read("w");
        let x = floats(&case.dir.join(format!("{}.x.bin", case.label)));
        let want = floats(&case.dir.join(format!("{}.y.bin", case.label)));
        assert_eq!(weights.len(), case.stride * case.rows * case.planes);
        assert_eq!(x.len(), case.width * case.planes);
        assert_eq!(want.len(), case.rows * case.planes);
        for plane in 0..case.planes {
            let rows =
                &weights[plane * case.rows * case.stride..(plane + 1) * case.rows * case.stride];
            check_plane(
                &case,
                plane,
                rows,
                &x[plane * case.width..(plane + 1) * case.width],
                &want[plane * case.rows..(plane + 1) * case.rows],
            );
        }
    }
}

/// Fixed alternating A/B over the same real rows and the same prepared bytes.
#[test]
#[ignore = "absolute timing: requires taskset -c 2 and DAFLASH_IQ4_CASES"]
fn report_alternating_row_throughput() {
    const ROWS: usize = 256;
    const REPLICATES: usize = 24;
    assert!(is_x86_feature_detected!("avx2"));
    let cpu = singleton_cpu();
    assert_eq!(cpu, Some(2), "run under taskset -c 2");
    println!(
        "cpu={cpu:?} load={} cases={}",
        fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim(),
        env::var("DAFLASH_IQ4_CASES").is_ok()
    );
    for case in fixtures(&env::var("DAFLASH_IQ4_CASES").expect("set DAFLASH_IQ4_CASES")) {
        let weights = fs::read(case.dir.join(format!("{}.w.bin", case.label))).unwrap();
        let x = floats(&case.dir.join(format!("{}.x.bin", case.label)));
        let prepared = prepare_projection_input(case.dtype, &x[..case.width]).unwrap();
        let bytes = prepared.prepared_bytes().unwrap();
        let lanes = prepared_lanes(case.dtype, bytes);
        let rows: Vec<&[u8]> = weights.chunks_exact(case.stride).take(ROWS).collect();
        let bytes_per_row = case.stride as f64;
        // Warm both arms once so the first measurement is not a page-fault count.
        for &row in &rows {
            black_box(prepared.dot_row_scalar(row).unwrap());
            black_box(leaf(case.dtype, row, bytes));
        }
        let (mut bare, mut production, mut leaf_ns) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..REPLICATES {
            let start = Instant::now();
            for &row in &rows {
                black_box(dot_row(case.dtype, row, &lanes).unwrap());
            }
            bare += start.elapsed().as_secs_f64();
            let start = Instant::now();
            for &row in &rows {
                black_box(prepared.dot_row_scalar(row).unwrap());
            }
            production += start.elapsed().as_secs_f64();
            let start = Instant::now();
            for &row in &rows {
                black_box(leaf(case.dtype, row, bytes));
            }
            leaf_ns += start.elapsed().as_secs_f64();
        }
        let gbs = |seconds: f64| ROWS as f64 * bytes_per_row * REPLICATES as f64 / seconds / 1e9;
        println!(
            "{} {:?} width={} stride={} rows={ROWS} reps={REPLICATES}\n  \
             bare_scalar_row   {:8.2} ns/row {:6.3} GB/s\n  \
             production_scalar {:8.2} ns/row {:6.3} GB/s\n  \
             simd_leaf         {:8.2} ns/row {:6.3} GB/s\n  \
             ratio vs bare={:.2}x vs production={:.2}x",
            case.label,
            case.dtype,
            case.width,
            case.stride,
            bare / (ROWS * REPLICATES) as f64 * 1e9,
            gbs(bare),
            production / (ROWS * REPLICATES) as f64 * 1e9,
            gbs(production),
            leaf_ns / (ROWS * REPLICATES) as f64 * 1e9,
            gbs(leaf_ns),
            bare / leaf_ns,
            production / leaf_ns,
        );
    }
}

fn singleton_cpu() -> Option<usize> {
    use std::mem::{size_of, zeroed};
    // Safety: an all-zero cpu_set_t is empty; the pointer and size describe that
    // whole initialized C object, and sched_getcpu takes no arguments.
    unsafe {
        let mut set: libc::cpu_set_t = zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0
            || libc::CPU_COUNT(&set) != 1
        {
            return None;
        }
        let cpu = usize::try_from(libc::sched_getcpu()).ok()?;
        (cpu < libc::CPU_SETSIZE as usize && libc::CPU_ISSET(cpu, &set)).then_some(cpu)
    }
}
