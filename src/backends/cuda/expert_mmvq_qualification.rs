//! KER-01 supplement to #111: new scalar shapes not present in the L0 replay.
use super::{CASES, DOWN_BLOCKS, Decode, GATE_BLOCKS, Q8_BYTES, allocate, check};
use crate::{kernels::decode_row, manifest::DType, pack::QfnPack};
use std::{ffi::c_void, fs, os::unix::fs::MetadataExt, path::PathBuf, ptr};

fn half(at: &[u8]) -> f64 {
    let mut value = [0.0];
    decode_row(DType::F16, &at[..2], &mut value).unwrap();
    f64::from(value[0])
}

fn dot(dtype: DType, row: &[u8], weight: &[f32], y: &[u8]) -> f64 {
    y.chunks_exact(Q8_BYTES)
        .zip(weight.chunks_exact(32))
        .enumerate()
        .map(|(i, (q, w))| {
            let (d, codes) = (half(q), &q[4..]);
            if dtype != DType::IQ2S {
                return d * w
                    .iter()
                    .zip(codes)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b as i8))
                    .sum::<f64>();
            }
            // Recover signed grid integers independently from the packed-row
            // decoder. MMVQ truncates the two half-group scale terms together.
            let b = &row[(i / 8) * 82..];
            let s = b[74 + i % 8];
            let dw = half(b);
            if dw == 0.0 {
                return 0.0;
            }
            let lo = i64::from(s & 15);
            let hi = i64::from(s >> 4);
            let sum = |range: std::ops::Range<usize>, ls: i64| {
                let scale = dw * (ls as f64 + 0.5) * 0.25;
                range
                    .map(|j| (f64::from(w[j]) / scale).round() as i64 * i64::from(codes[j] as i8))
                    .sum::<i64>()
            };
            let (a, b) = (sum(0..16, lo), sum(16..32, hi));
            dw * d * ((a * lo + b * hi + (a + b) / 2) / 4) as f64
        })
        .sum()
}

fn signed_operand(width: usize, variant: usize) -> Vec<f32> {
    (0..width)
        .map(|i| {
            if variant == 0 {
                0.0
            } else if i % 32 == 0 {
                if (i / 32).is_multiple_of(2) {
                    127.0 / 32.0
                } else {
                    -127.0 / 32.0
                }
            } else {
                (((i * 43 + i / 32 + variant * 29) % 253) as i32 - 126) as f32 / 32.0
            }
        })
        .collect()
}

fn prepared_ok(src: &[f32], y: &[u8], variant: usize) -> bool {
    for (x, bytes) in src.chunks_exact(32).zip(y.chunks_exact(Q8_BYTES)) {
        let expected_d = if variant == 0 { 0.0 } else { 1.0 / 32.0 };
        if half(bytes) != expected_d
            || half(&bytes[2..]) != x.iter().map(|&v| f64::from(v)).sum::<f64>()
            || !x
                .iter()
                .zip(&bytes[4..])
                .all(|(&a, &b)| a == f32::from(b as i8) / 32.0)
        {
            return false;
        }
    }
    y[src.len() / 32 * Q8_BYTES..].iter().all(|&b| b == 0)
}

#[test]
#[ignore = "requires an owner-guarded foreground SM120 lease and authenticated pack"]
fn mmvq_adoption_missing_shapes_sm120() {
    assert!(!std::env::var("DAFLASH_GPU_LEASE").unwrap().is_empty());
    let fd: u32 = std::env::var("DAFLASH_LEASE_FD").unwrap().parse().unwrap();
    assert!(fd >= 3);
    let inherited = fs::metadata(format!("/proc/self/fd/{fd}")).unwrap();
    let expected = fs::metadata(std::env::var("DAFLASH_GPU1_LEASE_LOCK").unwrap()).unwrap();
    assert_eq!(
        (inherited.dev(), inherited.ino()),
        (expected.dev(), expected.ino())
    );
    let uuid = std::env::var("DAFLASH_MMVQ_TEST_UUID").unwrap();
    assert_eq!(uuid.len(), 32);
    let id = std::array::from_fn(|i| u8::from_str_radix(&uuid[i * 2..i * 2 + 2], 16).unwrap());
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let image = path("DAFLASH_EXPERT_MMVQ_DIR");
    // SAFETY: the guarded operator verifies the original shards before opening
    // this witness and retains their immutable storage through the full lease.
    let pack =
        unsafe { QfnPack::open_trusted_file_backed(&path("DAFLASH_MMVQ_TEST_PACK"), 88 << 30) }
            .unwrap();
    let owner = super::super::MixerContext::open(id).unwrap();
    let driver = owner.driver();
    // SAFETY: private fixture owner and a verified lease, no nested contexts;
    // every span belongs to this context and stays live through its terminal sync.
    let result = unsafe {
        super::super::scoped(&driver, owner.raw(), || {
            let handle = Decode::open(&driver, &image)?;
            let mut stream = ptr::null_mut();
            check(
                (driver.stream_create)(&mut stream, 1),
                "open MMVQ test stream",
            )?;
            if stream.is_null() {
                return Err("null MMVQ test stream".into());
            }
            let plane = allocate(&driver, 2_000_000)?;
            let out = allocate(&driver, 2560 * 4)?;
            let mut summary = Vec::new();
            for (name, index) in [
                ("blk.8.ffn_gate_exps.weight", 0),
                ("blk.2.ffn_gate_shexp.weight", 4),
                ("blk.8.ffn_down_exps.weight", 5),
                ("blk.10.ffn_down_exps.weight", 5),
            ] {
                let (dtype, width, rows) = CASES[index];
                let view = pack.tensor(name).ok_or("missing adoption tensor")?;
                if view.info().dtype != dtype {
                    return Err("wrong MMVQ fixture dtype".into());
                }
                let row_bytes = dtype.row_bytes(width as u64).ok_or("MMVQ row geometry")?;
                let matrix = view
                    .bytes()
                    .get(..row_bytes * rows)
                    .ok_or("short MMVQ weight span")?;
                let down = width == 640;
                let (encoded, pad) = if down {
                    (handle.down_y, DOWN_BLOCKS)
                } else {
                    (handle.gate_y, GATE_BLOCKS)
                };
                check(
                    (driver.memcpy_h_to_d)(plane, matrix.as_ptr().cast(), matrix.len()),
                    "upload real MMVQ plane",
                )?;
                let mut worst = 0.0f64;
                for variant in 0..3 {
                    let x = signed_operand(width, variant);
                    check(
                        (driver.memcpy_h_to_d)(handle.raw, x.as_ptr().cast(), width * 4),
                        "upload test F32",
                    )?;
                    check((driver.ctx_synchronize)(), "settle test H2D")?;
                    handle.quantize(
                        &driver,
                        stream,
                        handle.raw,
                        encoded,
                        width,
                        pad as usize * 32,
                        1,
                    )?;
                    handle
                        .project(dtype, down)?
                        .enqueue(&driver, stream, plane, encoded, out)?;
                    check((driver.stream_sync)(stream), "settle MMVQ oracle")?;
                    let mut y = vec![0; pad as usize * Q8_BYTES];
                    let mut actual = vec![0.0f32; rows];
                    check(
                        (driver.memcpy_d_to_h)(y.as_mut_ptr().cast::<c_void>(), encoded, y.len()),
                        "read Q8_1",
                    )?;
                    check(
                        (driver.memcpy_d_to_h)(actual.as_mut_ptr().cast(), out, rows * 4),
                        "read MMVQ output",
                    )?;
                    if !prepared_ok(&x, &y, variant) {
                        return Err(format!("Q8_1 independent encode differs for {name}"));
                    }
                    let mut w = vec![0.0f32; width];
                    let (mut err, mut norm) = (0.0, 0.0);
                    for (row, &got) in matrix.chunks_exact(row_bytes).zip(&actual) {
                        decode_row(dtype, row, &mut w).map_err(|e| e.to_string())?;
                        let want = dot(dtype, row, &w, &y);
                        err += (f64::from(got) - want).powi(2);
                        norm += want.powi(2);
                    }
                    let rel = if norm == 0.0 && err == 0.0 {
                        0.0
                    } else {
                        (err / norm).sqrt()
                    };
                    if !rel.is_finite() || rel > 1e-5 {
                        return Err(format!("MMVQ same-prepared oracle failed {name}: {rel}"));
                    }
                    worst = worst.max(rel);
                }
                summary.push(format!("mmvq_adoption_oracle uuid={uuid} dtype={dtype:?} shape={width}x{rows} vectors=3 worst_rel_l2={worst:.8e} exact_zero=true"));
            }
            Ok(summary)
        })
    };
    let summary = result.unwrap_or_else(|e| {
        // No teardown is attempted after an indeterminate Driver boundary.
        eprintln!("MMVQ admission witness refused: {e}");
        std::process::exit(1);
    });
    super::super::MixerContext::release(owner).unwrap();
    for line in summary {
        println!("{line}");
    }
}
