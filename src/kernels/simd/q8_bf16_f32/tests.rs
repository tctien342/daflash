use super::*;
use crate::kernels::{PreparedInput, prepare_projection_input};
use crate::manifest::DType;
use std::time::Instant;

fn encoded<'a>(prepared: &'a PreparedInput<'_>) -> &'a [u8] {
    prepared
        .prepared_bytes()
        .expect("quantized preparation owns its bytes")
}

fn rel_l2(actual: &[f32], reference: &[f32]) -> f64 {
    let (mut numerator, mut denominator) = (0.0f64, 0.0f64);
    for (&actual, &reference) in actual.iter().zip(reference) {
        let difference = f64::from(actual) - f64::from(reference);
        numerator += difference * difference;
        denominator += f64::from(reference) * f64::from(reference);
    }
    (numerator / denominator).sqrt()
}

// ---- Q8_0 ------------------------------------------------------------------

/// Pack one Q8_0 block from a binary16 scale and 32 signed quants.
fn q8_0_block(scale: u16, quants: impl Fn(usize) -> i8) -> [u8; Q8_0_BYTES] {
    let mut block = [0u8; Q8_0_BYTES];
    block[..2].copy_from_slice(&scale.to_le_bytes());
    for (lane, quant) in block[2..].iter_mut().enumerate() {
        *quant = quants(lane) as u8;
    }
    block
}

#[test]
fn q8_0_matches_scalar_on_signed_extrema_and_all_scale_shapes() {
    if super::super::select(DType::Q8_0).is_none() {
        return;
    }
    // Scales: 1/4, -1/2, a subnormal, and 1/8. Quants include both extrema and
    // a weight of -128, which the pinned integer tricks must still multiply
    // exactly against prepared quants (<= 127 in magnitude).
    let scales = [0x3400u16, 0xb800, 0x0001, 0x2000];
    let weights: Vec<u8> = scales
        .iter()
        .enumerate()
        .flat_map(|(block, &scale)| {
            q8_0_block(scale, |lane| {
                let magnitude = if lane % 5 == 0 {
                    127
                } else {
                    (lane * 37 % 127) as i8
                };
                match (lane + block) % 4 {
                    0 => -128,
                    1 => magnitude,
                    2 => -magnitude,
                    _ => 0,
                }
            })
        })
        .collect();
    // Push both activation extrema and a zero block through the real encoder.
    let mut input: Vec<f32> = (0..128)
        .map(|lane| match lane % 32 {
            0 => 8.0,
            1 => -8.0,
            2 => 1.0 / 1024.0,
            3 => 0.0,
            _ => ((lane % 17) as f32 - 8.0) * 0.0625,
        })
        .collect();
    input[96..].fill(0.0);
    let prepared = prepare_projection_input(DType::Q8_0, &input).unwrap();

    // Deliberately unaligned row start.
    let mut unaligned = vec![0u8; weights.len() + 1];
    unaligned[1..].copy_from_slice(&weights);
    let packed = &unaligned[1..];
    let scalar = prepared.dot_row_scalar(packed).unwrap();
    let leaf = unsafe { q8_0(packed, encoded(&prepared)) };
    assert!(scalar.is_finite() && leaf.is_finite());
    assert_eq!(leaf.to_bits(), scalar.to_bits());
}

// ---- BF16 ------------------------------------------------------------------

#[test]
fn bf16_matches_scalar_including_tail_and_subnormal_lanes() {
    if super::super::select(DType::BF16).is_none() {
        return;
    }
    // 1,012 lanes is not a multiple of the 8-lane vector group, so the ordered
    // tail loop runs too.
    let width = 1_012;
    let weights: Vec<u8> = (0..width)
        .flat_map(|lane| {
            let bits: u16 = match lane % 9 {
                0 => 0x0001, // subnormal
                1 => 0x8000, // -0.0
                2 => 0x4f00, // large finite, keeps the row sum finite
                3 => 0,
                _ => 0x3f80 | ((lane * 2654435761u32 as usize).wrapping_mul(37) as u16 & 0x7f),
            };
            bits.to_le_bytes()
        })
        .collect();
    let input: Vec<f32> = (0..width)
        .map(|lane| (((lane * 13) % 61) as f32 - 30.0) * 0.03125)
        .collect();
    let prepared = prepare_projection_input(DType::BF16, &input).unwrap();
    let mut unaligned = vec![0u8; weights.len() + 1];
    unaligned[1..].copy_from_slice(&weights);
    let packed = &unaligned[1..];
    let scalar = prepared.dot_row_scalar(packed).unwrap();
    let leaf = unsafe { bf16(packed, encoded(&prepared)) };
    assert!(scalar.is_finite() && leaf.is_finite());
    assert_eq!(leaf.to_bits(), scalar.to_bits());
}

// ---- F32 -------------------------------------------------------------------

#[test]
fn f32_matches_scalar_lane_tree_and_scalar_tail() {
    if super::super::select(DType::F32).is_none() {
        return;
    }
    // Every width is a multiple of the 32-lane step except 40, whose eight
    // leftover lanes take the scalar remainder in row order.
    for width in [32, 64, 40, 96, 2_560] {
        let input: Vec<f32> = (0..width)
            .map(|lane| {
                let lane = lane as u32;
                let sign = u32::from((lane * 3) % 5 < 2) * 0x8000_0000;
                f32::from_bits(
                    sign | 0x3f00_0000 | (lane.wrapping_mul(2_654_435_761) % 0x0080_0000),
                )
            })
            .collect();
        let weights: Vec<u8> = (0..width)
            .flat_map(|lane| {
                let lane = lane as u32;
                let sign = u32::from((lane * 7).is_multiple_of(4)) * 0x8000_0000;
                let value = f32::from_bits(
                    sign | 0x4000_0000 | ((lane.wrapping_mul(40_503) + 12_345) % 0x0080_0000),
                );
                value.to_le_bytes()
            })
            .collect();
        let prepared = prepare_projection_input(DType::F32, &input).unwrap();
        let mut unaligned = vec![0u8; weights.len() + 1];
        unaligned[1..].copy_from_slice(&weights);
        let packed = &unaligned[1..];
        let scalar = prepared.dot_row_scalar(packed).unwrap();
        let leaf = unsafe { f32(packed, &input) };
        assert!(scalar.is_finite() && leaf.is_finite(), "width {width}");
        assert_eq!(leaf.to_bits(), scalar.to_bits(), "width {width}");
    }
}

// ---- Real pack fixtures and the quiet alternating microbenchmark -----------

/// Extract time for the pinned reference fixtures (`extract.py` in this
/// leaf's artifacts directory); absent unless a run provides it.
fn cases() -> std::path::PathBuf {
    std::path::PathBuf::from(
        std::env::var_os("DAFLASH_Q8BF16_F32_CASES").expect("set DAFLASH_Q8BF16_F32_CASES"),
    )
}

fn read_f32(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// `label\tdtype\twidth\trows` per extracted case.
fn case_table() -> Vec<(String, DType, usize, usize)> {
    let text = std::fs::read_to_string(cases().join("cases.tsv")).unwrap();
    text.lines()
        .skip(1)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let dtype = match fields[1] {
                "Q8_0" => DType::Q8_0,
                "BF16" => DType::BF16,
                "F32" => DType::F32,
                other => panic!("unexpected dtype {other}"),
            };
            (
                fields[0].to_string(),
                dtype,
                fields[2].parse().unwrap(),
                fields[3].parse().unwrap(),
            )
        })
        .collect()
}

/// Leaf against the M4 scalar and the pinned GCC `mul_mat` result on the real
/// packed rows and activations of the original pack.
#[test]
#[ignore = "needs the extracted pack fixtures on disk"]
fn real_pack_rows_match_scalar_and_gcc_reference() {
    assert!(
        super::super::select(DType::Q8_0).is_some(),
        "requires AVX2+FMA"
    );
    let root = cases();
    for (label, dtype, width, rows) in case_table() {
        let weights = std::fs::read(root.join(format!("{label}.w.bin"))).unwrap();
        let input = read_f32(&root.join(format!("{label}.x.bin")));
        let reference = read_f32(&root.join(format!("{label}.y.bin")));
        assert_eq!(input.len(), width, "{label}");
        assert_eq!(reference.len(), rows, "{label}");
        let row_bytes = dtype.row_bytes(width as u64).unwrap();
        assert_eq!(weights.len(), row_bytes * rows, "{label}");
        let prepared = prepare_projection_input(dtype, &input).unwrap();
        let bytes = prepared.prepared_bytes();

        let (mut scalar, mut leaf) = (Vec::new(), Vec::new());
        for row in weights.chunks_exact(row_bytes) {
            scalar.push(prepared.dot_row_scalar(row).unwrap());
            let value = match (dtype, bytes) {
                (DType::F32, _) => unsafe { f32(row, &input) },
                (_, Some(bytes)) if dtype == DType::Q8_0 => unsafe { q8_0(row, bytes) },
                (_, Some(bytes)) => unsafe { bf16(row, bytes) },
                (_, None) => panic!("{label}: no prepared bytes"),
            };
            assert_eq!(prepared.dot_row(row).unwrap().to_bits(), value.to_bits());
            leaf.push(value);
        }
        assert!(
            scalar.iter().chain(&leaf).all(|value| value.is_finite()),
            "{label}"
        );
        let exact = leaf
            .iter()
            .zip(&scalar)
            .filter(|(leaf, scalar)| leaf.to_bits() == scalar.to_bits())
            .count();
        assert_eq!(
            exact, rows,
            "{label}: {exact}/{rows} rows bit-equal to scalar"
        );
        assert!(
            reference.iter().all(|value| value.is_finite()),
            "{label} reference"
        );
        assert!(rel_l2(&leaf, &reference) <= 1e-5, "{label} GCC rel-L2");
        println!(
            "{label:<22} {dtype:?} {width}x{rows}: {exact}/{rows} rows bit-equal to scalar, \
             rel-L2 vs GCC {:.4e} (scalar {:.4e})",
            rel_l2(&leaf, &reference),
            rel_l2(&scalar, &reference),
        );
    }
}

/// Quiet alternating A/B on the singleton CPU: one prepared input, the same
/// packed rows, scalar then leaf per pass, packed decimal GB/s each side.
#[test]
#[ignore = "timing run; pin with taskset and hold the timing lease"]
fn microbenchmark_scalar_against_leaf() {
    assert!(
        super::super::select(DType::Q8_0).is_some(),
        "requires AVX2+FMA"
    );
    let root = cases();
    let load = std::fs::read_to_string("/proc/loadavg").unwrap();
    let scale = std::fs::read_to_string("/sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq")
        .unwrap_or_else(|_| "unknown".into());
    println!("cpu5 scaling_cur_freq {scale} loadavg {load}");
    // Fixed, predeclared replicate count and pass order.
    const PASSES: usize = 40;
    for (label, dtype, width, rows) in case_table() {
        let weights = std::fs::read(root.join(format!("{label}.w.bin"))).unwrap();
        let input = read_f32(&root.join(format!("{label}.x.bin")));
        let row_bytes = dtype.row_bytes(width as u64).unwrap();
        let prepared = prepare_projection_input(dtype, &input).unwrap();
        let bytes = prepared.prepared_bytes();
        let rows: Vec<&[u8]> = weights.chunks_exact(row_bytes).take(rows).collect();
        let packed_bytes = (row_bytes * rows.len()) as f64;
        let mut scalar_ns = 0u128;
        let mut leaf_ns = 0u128;
        let mut sink = 0.0f32;
        for pass in 0..PASSES {
            let scalar_turn = pass % 2 == 0;
            let started = Instant::now();
            if scalar_turn {
                for row in &rows {
                    sink += prepared.dot_row_scalar(row).unwrap();
                }
                scalar_ns += started.elapsed().as_nanos();
            } else {
                for row in &rows {
                    let value = match dtype {
                        DType::F32 => unsafe { f32(row, &input) },
                        DType::Q8_0 => unsafe { q8_0(row, bytes.unwrap()) },
                        _ => unsafe { bf16(row, bytes.unwrap()) },
                    };
                    sink += value;
                }
                leaf_ns += started.elapsed().as_nanos();
            }
        }
        std::hint::black_box(sink);
        // Half of the passes time each side. The scalar side includes its
        // public row check and value selection; the leaf side is the bare leaf.
        let passes = (PASSES / 2) as f64;
        let scalar_gbs = packed_bytes * passes / scalar_ns as f64;
        let leaf_gbs = packed_bytes * passes / leaf_ns as f64;
        println!(
            "{label:<22} {dtype:?} {width}x{} rows, {:.2} MB/pass: scalar {scalar_gbs:.4} GB/s \
             ({scalar_ns} ns), leaf {leaf_gbs:.4} GB/s ({leaf_ns} ns), ratio {:.3}",
            rows.len(),
            packed_bytes / 1e6,
            leaf_gbs / scalar_gbs,
        );
    }
}
