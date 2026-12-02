//! Leaf checks for the Q6_K × Q8_K AVX2 dot. The scalar prepared row dot is
//! the local oracle; the pinned-package cases are anchored on the reference's
//! own recorded outputs.

use super::*;
use crate::kernels::prepare_projection_input;
use std::hint::black_box;

/// Widths of the four Q6_K operator cases replayed in `/tmp/dev02-opcoverage`.
const CASES: [(&str, usize, usize); 4] = [
    ("L3_attn_k", 2560, 512),
    ("L3_attn_v", 2560, 512),
    ("L3_attn_q", 2560, 12288),
    ("L3_attn_output", 6144, 2560),
];

fn leaf_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

fn q8k_bytes<'a>(prepared: &'a crate::kernels::PreparedInput<'_>) -> &'a [u8] {
    prepared.prepared_bytes().expect("Q8_K blocks")
}

/// A deterministic Q6_K block: arbitrary codes in every plane, the given group
/// scales and binary16 block scale, with no padding assumptions.
fn pattern_block(seed: usize, scales: [i8; 16], d_bits: u16) -> [u8; Q6_K_BYTES] {
    let mut w = [0u8; Q6_K_BYTES];
    for (j, byte) in w.iter_mut().enumerate() {
        *byte = (j * 73 + (j / 3) * 17 + 19 + seed * 107) as u8;
    }
    w[192..208].copy_from_slice(&scales.map(|s| s as u8));
    w[208..].copy_from_slice(&d_bits.to_le_bytes());
    w
}

/// A block whose 256 codes all equal `code`.
fn uniform_block(code: u8, scales: [i8; 16], d_bits: u16) -> [u8; Q6_K_BYTES] {
    let mut w = [0u8; Q6_K_BYTES];
    w[..128].fill((code & 15) | ((code & 15) << 4));
    w[128..192].fill((code >> 4) * 0x55);
    w[192..208].copy_from_slice(&scales.map(|s| s as u8));
    w[208..].copy_from_slice(&d_bits.to_le_bytes());
    w
}

fn activation(width: usize) -> Vec<f32> {
    (0..width)
        .map(|i| ((((i % 256) * 17 + (i / 29)) as i32 % 255) - 127) as f32 / 8.0)
        .collect()
}

/// Both routes over the same row: the leaf must reproduce the prepared scalar
/// lane result bit for bit, unaligned rows included.
fn assert_matches_scalar(weights: &[u8], prepared: &crate::kernels::PreparedInput<'_>) {
    let bytes = q8k_bytes(prepared);
    let row_bytes = weights.len();
    for (index, row) in weights.chunks_exact(row_bytes).enumerate() {
        let scalar = prepared.dot_row_scalar(row).unwrap();
        // Safety: the test host was checked for avx2+fma and `weights` holds
        // whole Q6_K blocks matching the prepared activation.
        let simd = unsafe { q6_k(row, bytes) };
        assert!(scalar.is_finite(), "row {index} is not finite");
        assert_eq!(
            simd.to_bits(),
            scalar.to_bits(),
            "row {index}: leaf {simd} != scalar {scalar}"
        );
    }
}

#[test]
fn reproduces_the_prepared_scalar_lane_dot_on_unaligned_rows() {
    if !leaf_available() {
        return;
    }
    let scales = [
        -128, -127, -79, -47, -19, -5, -1, 0, 1, 2, 7, 21, 46, 81, 109, 127,
    ];
    for (blocks, d_bits) in [(1, 0x3400u16), (2, 0xb800), (5, 0x2000), (10, 0x1234)] {
        let mut source = Vec::new();
        for seed in 0..blocks {
            source.extend(pattern_block(seed, scales, d_bits));
        }
        // Odd offsets prove the leaf never presumes vector alignment.
        for offset in [0, 1, 3, 17] {
            let width = blocks * 256;
            let input = activation(width);
            let prepared = prepare_projection_input(DType::Q6K, &input).unwrap();
            let mut row = vec![0u8; offset + source.len()];
            row[offset..].copy_from_slice(&source);
            assert_matches_scalar(&row[offset..], &prepared);
        }
    }
}

#[test]
fn keeps_signed_extrema_zero_blocks_and_zero_activations_exact() {
    if !leaf_available() {
        return;
    }
    let mut source = Vec::new();
    for code in [0, 63, 32] {
        source.extend(uniform_block(code, [-128; 16], 0x3c00));
        source.extend(uniform_block(code, [127; 16], 0x0000));
    }
    let lanes = source.len() / Q6_K_BYTES * 256;
    // Block-dominant extremes, then an all-zero activation whose every product
    // and every group sum is zero, as a whole row and block by block.
    for magnitude in [127.0f32, -127.0, 0.0] {
        let values = vec![magnitude; lanes];
        let prepared = prepare_projection_input(DType::Q6K, &values).unwrap();
        assert_matches_scalar(&source, &prepared);
        let single = vec![magnitude; 256];
        let one_block = prepare_projection_input(DType::Q6K, &single).unwrap();
        for block in source.chunks_exact(Q6_K_BYTES) {
            assert_matches_scalar(block, &one_block);
        }
        if magnitude == 0.0 {
            let bytes = q8k_bytes(&prepared);
            // Safety: checked host features and exact blocks.
            assert_eq!(unsafe { q6_k(&source, bytes) }.to_bits(), 0.0f32.to_bits());
        }
    }
}

#[test]
fn rejects_partial_blocks_and_mismatched_input() {
    if !leaf_available() {
        return;
    }
    let values = activation(256);
    let prepared = prepare_projection_input(DType::Q6K, &values).unwrap();
    let bytes = q8k_bytes(&prepared);
    let block = pattern_block(0, [1; 16], 0x3400);
    let rejection = |weights: &[u8], input: &[u8]| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        // Safety: only the length check can fail on this host.
        let result = std::panic::catch_unwind(|| unsafe { q6_k(weights, input) });
        std::panic::set_hook(previous);
        result.is_err()
    };
    assert!(!rejection(&block, bytes));
    assert!(rejection(&block[..209], bytes));
    assert!(rejection(&block, &bytes[..291]));
    assert!(rejection(&block, &bytes[..0]));
    assert!(rejection(&[block, block].concat(), bytes));
}

#[test]
#[ignore = "requires the pinned package operator cases in /tmp/dev02-opcoverage"]
fn matches_the_pinned_reference_on_packed_qsa_rows() {
    assert!(super::super::select(DType::Q6K).is_some(), "requires AVX2+FMA");
    let root = std::env::var_os("DAFLASH_Q6K_CASES")
        .expect("set DAFLASH_Q6K_CASES to the operator-case directory");
    let root = std::path::PathBuf::from(root);
    for (label, width, rows) in CASES {
        let read = |suffix: &str| {
            std::fs::read(root.join(format!("{label}.{suffix}.bin")))
                .unwrap_or_else(|error| panic!("{label}.{suffix}.bin: {error}"))
        };
        let (weights, inputs, expected) = (read("w"), read("x"), read("y"));
        assert_eq!(
            weights.len(),
            rows * width / 256 * Q6_K_BYTES,
            "{label} rows"
        );
        assert_eq!(inputs.len(), width * 4, "{label} width");
        assert_eq!(expected.len(), rows * 4, "{label} output");
        let values: Vec<f32> = inputs
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let prepared = prepare_projection_input(DType::Q6K, &values).unwrap();
        let bytes = q8k_bytes(&prepared);
        let row_bytes = width / 256 * Q6_K_BYTES;
        let (mut exact, mut error, mut reference) = (0usize, 0.0f64, 0.0f64);
        for (index, row) in weights.chunks_exact(row_bytes).enumerate() {
            let scalar = prepared.dot_row_scalar(row).unwrap();
            // Safety: checked host features, exact blocks, prepared bytes.
            let simd = unsafe { q6_k(row, bytes) };
            assert_eq!(prepared.dot_row(row).unwrap().to_bits(), simd.to_bits());
            assert!(
                simd.is_finite() && scalar.is_finite(),
                "{label} row {index}"
            );
            assert_eq!(simd.to_bits(), scalar.to_bits(), "{label} row {index}");
            let pinned = f32::from_le_bytes(expected[4 * index..4 * index + 4].try_into().unwrap());
            assert!(pinned.is_finite(), "{label} pinned row {index}");
            let delta = f64::from(simd) - f64::from(pinned);
            error += delta * delta;
            reference += f64::from(pinned) * f64::from(pinned);
            exact += usize::from(simd.to_bits() == pinned.to_bits());
        }
        let rel_l2 = (error / reference).sqrt();
        println!(
            "{label}: {rows} rows x {width} lanes, bit-equal to scalar {rows}/{rows}, \
             bit-equal to pinned {exact}/{rows}, rel-L2 vs pinned {rel_l2:.3e}"
        );
        assert!(rel_l2 <= 1e-5, "{label} rel-L2 {rel_l2:.3e} over 1e-5");
    }
}

/// Alternating scalar/leaf passes over the same real rows and activations on
/// one held CPU. Absolute numbers are only meaningful on a quiet host; the
/// ratio is the claim.
#[test]
#[ignore = "singleton CPU microbenchmark; run on the leased benchmark CPU"]
fn alternating_scalar_and_simd_over_real_rows() {
    if !leaf_available() {
        panic!("the benchmark requires avx2+fma");
    }
    let cpu = std::env::var("DAFLASH_Q6K_BENCH_CPU")
        .ok()
        .and_then(|cpu| cpu.parse().ok())
        .unwrap_or(4usize);
    assert_eq!(singleton_cpu(), Some(cpu), "bind to CPU {cpu}");
    let root = std::path::PathBuf::from(
        std::env::var_os("DAFLASH_Q6K_CASES")
            .expect("set DAFLASH_Q6K_CASES to the operator-case directory"),
    );
    let label = std::env::var("DAFLASH_Q6K_BENCH_CASE").unwrap_or_else(|_| "L3_attn_k".into());
    let (width, rows) = CASES
        .iter()
        .find(|case| case.0 == label)
        .map(|case| (case.1, case.2))
        .expect("known case label");
    let weights = std::fs::read(root.join(format!("{label}.w.bin"))).unwrap();
    let inputs = std::fs::read(root.join(format!("{label}.x.bin"))).unwrap();
    let values: Vec<f32> = inputs
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let prepared = prepare_projection_input(DType::Q6K, &values).unwrap();
    let bytes = q8k_bytes(&prepared);
    let row_bytes = width / 256 * Q6_K_BYTES;
    let rows: Vec<&[u8]> = weights.chunks_exact(row_bytes).take(rows).collect();
    let packed = (rows.len() * row_bytes) as f64;

    const REPS: usize = 32;
    let mut sink = 0.0f32;
    let mut scalar_ns = Vec::with_capacity(REPS / 2);
    let mut simd_ns = Vec::with_capacity(REPS / 2);
    // Warm once per route so first-touch and code paging stay out of the runs.
    for row in &rows {
        sink = black_box(sink + prepared.dot_row_scalar(black_box(row)).unwrap());
        // Safety: checked host features, exact blocks, prepared bytes.
        sink = black_box(sink + unsafe { q6_k(black_box(row), bytes) });
    }
    for rep in 0..REPS {
        let scalar_route = rep % 2 == 0;
        let start = std::time::Instant::now();
        if scalar_route {
            for row in &rows {
                sink = black_box(sink + prepared.dot_row_scalar(black_box(row)).unwrap());
            }
        } else {
            for row in &rows {
                // Safety: as above; the same row and prepared activation.
                sink = black_box(sink + unsafe { q6_k(black_box(row), black_box(bytes)) });
            }
        }
        let elapsed = start.elapsed().as_secs_f64() * 1e9;
        if scalar_route {
            scalar_ns.push(elapsed);
        } else {
            simd_ns.push(elapsed);
        }
    }
    let stats = |mut ns: Vec<f64>| {
        ns.sort_by(f64::total_cmp);
        let median = ns[ns.len() / 2];
        (median, ns[0], ns[ns.len() - 1])
    };
    let (scalar_median, scalar_min, scalar_max) = stats(scalar_ns);
    let (simd_median, simd_min, simd_max) = stats(simd_ns);
    let gbs = |ns: f64| packed / (ns * 1e-9) / 1e9;
    println!(
        "case={label} rows={} row_bytes={row_bytes} bytes={packed:.0} reps={REPS} cpu={cpu} \
         loadavg={:?}",
        rows.len(),
        std::fs::read_to_string("/proc/loadavg")
            .unwrap()
            .split_whitespace()
            .take(3)
            .collect::<Vec<_>>()
    );
    println!(
        "scalar: median {scalar_median:.1} ns ({:.3} GB/s), min {scalar_min:.1}, max {scalar_max:.1}",
        gbs(scalar_median)
    );
    println!(
        "simd:   median {simd_median:.1} ns ({:.3} GB/s), min {simd_min:.1}, max {simd_max:.1}",
        gbs(simd_median)
    );
    println!(
        "ratio:  scalar/simd {:.2}x (median), {:.2}x (best A/B)",
        scalar_median / simd_median,
        scalar_min / simd_min
    );
    assert!(sink.is_finite());
}

/// The CPU this process is confined to, when that set holds exactly one entry.
fn singleton_cpu() -> Option<usize> {
    // Safety: an all-zero cpu_set_t is empty; the pointer and size describe it.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) } != 0
    {
        return None;
    }
    if unsafe { libc::CPU_COUNT(&set) } != 1 {
        return None;
    }
    usize::try_from(unsafe { libc::sched_getcpu() }).ok()
}
