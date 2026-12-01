//! DEV-02: a packed matvec reuses one prepared activation per call.
use std::{fs, sync::atomic::AtomicU64};

use sha2::{Digest, Sha256};

use super::Packed;

#[cfg(target_os = "linux")]
use super::Binding;
#[cfg(target_os = "linux")]
use crate::cpu::numa::CpuExecution;
use crate::{
    kernels::{ActivationError, dot_row, prepare_projection_input},
    loader::VerifiedShard,
    manifest::DType,
};

const WIDTH: usize = 32;
const ROWS: usize = 2;
const Q8_0_ROW: usize = 34;
const F16_ROW: usize = 64;

fn input() -> Vec<f32> {
    // Not representable in a Q8_0 block, so a raw row dot must differ.
    (0..WIDTH)
        .map(|i| (((i * 17 + 5) % 23) as i32 - 11) as f32 * 0.0137)
        .collect()
}

fn q8_0_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(ROWS * Q8_0_ROW);
    for row in 0..ROWS {
        bytes.extend_from_slice(&[0x00, [0x2c, 0xb0][row]]);
        for lane in 0..WIDTH {
            bytes.push((lane * 37 + row * 53 + 11) as u8);
        }
    }
    bytes
}

fn f16_bytes() -> Vec<u8> {
    (0..ROWS * WIDTH)
        .flat_map(|i| (0x3800u16.wrapping_add((i * 0x11) as u16)).to_le_bytes())
        .collect()
}

// One synthetic tensor per dtype, written through the real verified shard.
#[derive(Default)]
struct Gguf {
    header: Vec<u8>,
    bytes: Vec<u8>,
    count: u64,
}

impl Gguf {
    fn tensor(&mut self, name: &str, shape: &[u64], dtype: DType, data: &[u8]) {
        self.count += 1;
        self.bytes.resize(self.bytes.len().next_multiple_of(32), 0);
        self.header.extend((name.len() as u64).to_le_bytes());
        self.header.extend(name.bytes());
        self.header.extend((shape.len() as u32).to_le_bytes());
        for &dim in shape {
            self.header.extend(dim.to_le_bytes());
        }
        self.header.extend((dtype as u32).to_le_bytes());
        self.header.extend((self.bytes.len() as u64).to_le_bytes());
        self.bytes.extend(data);
    }

    fn open(self) -> VerifiedShard {
        let mut file = b"GGUF\x03\0\0\0".to_vec();
        file.extend(self.count.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend(self.header);
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(self.bytes);
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "daflash-packed-mv-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::write(&path, &file).unwrap();
        let opened = VerifiedShard::open(&path, file.len() as u64, Sha256::digest(&file).into());
        fs::remove_file(&path).unwrap();
        opened.unwrap()
    }
}

#[test]
fn packed_matvec_reuses_one_prepared_activation_and_falls_back_for_f16() {
    let mut fixture = Gguf::default();
    fixture.tensor(
        "q8_0.weight",
        &[WIDTH as u64, ROWS as u64],
        DType::Q8_0,
        &q8_0_bytes(),
    );
    fixture.tensor(
        "f16.weight",
        &[WIDTH as u64, ROWS as u64],
        DType::F16,
        &f16_bytes(),
    );
    let shard = fixture.open();
    let source = |name: &str| shard.tensor(name);
    let x = input();

    let q8_0 = Packed::load(&source, "q8_0.weight", &[WIDTH, ROWS]).unwrap();
    let prepared = prepare_projection_input(DType::Q8_0, &x).unwrap();
    let rows = q8_0_bytes();
    let observed = q8_0.mv_plane(0, &x).unwrap();
    let mut raw_mismatches = 0;
    for (row, &value) in rows.chunks_exact(Q8_0_ROW).zip(&observed) {
        assert_eq!(
            value.to_bits(),
            prepared.dot_row(row).unwrap().to_bits(),
            "packed row must use the prepared activation"
        );
        if dot_row(DType::Q8_0, row, &x).unwrap().to_bits() != value.to_bits() {
            raw_mismatches += 1;
        }
    }
    assert!(raw_mismatches > 0, "a raw row dot must disagree");

    let f16 = Packed::load(&source, "f16.weight", &[WIDTH, ROWS]).unwrap();
    assert_eq!(
        prepare_projection_input(DType::F16, &x).unwrap_err(),
        ActivationError::UnsupportedWeightDtype { dtype: DType::F16 }
    );
    let observed = f16.mv_plane(0, &x).unwrap();
    for (row, &value) in f16_bytes().chunks_exact(F16_ROW).zip(&observed) {
        assert_eq!(
            value.to_bits(),
            dot_row(DType::F16, row, &x).unwrap().to_bits(),
            "F16 keeps the plain row dot"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn pooled_prepared_and_raw_planes_are_bit_identical() {
    use std::sync::Arc;
    let cpus = crate::cpu::numa::allowed_cpus().unwrap();
    if cpus.len() < 2 {
        return;
    }
    let workers = Arc::new(CpuExecution::single_node(&cpus[..2]).unwrap());
    let many_rows = 1951;
    let plane_count = 2;
    let x = input();
    let mut fixture = Gguf::default();
    let shape = [WIDTH as u64, many_rows as u64, plane_count as u64];
    // Repeat two distinct row values, then invert row order on alternate planes.
    for (name, dtype, row_bytes, pair) in [
        ("q8_0.weight", DType::Q8_0, Q8_0_ROW, q8_0_bytes()),
        ("f16.weight", DType::F16, F16_ROW, f16_bytes()),
    ] {
        let data: Vec<_> = (0..many_rows * plane_count)
            .flat_map(|i| {
                let offset = (i % 2) * row_bytes;
                pair[offset..offset + row_bytes].iter().copied()
            })
            .collect();
        fixture.tensor(name, &shape, dtype, &data);
    }
    let shard = fixture.open();
    let source = |name: &str| shard.tensor(name);
    for name in ["q8_0.weight", "f16.weight"] {
        let shape = [WIDTH, many_rows, plane_count];
        let serial = Packed::load(&source, name, &shape).unwrap();
        let pooled = Packed::bind(
            Binding {
                source: &source,
                execution: Some(&workers),
                homes: None,
            },
            name,
            &shape,
        )
        .unwrap();
        assert_eq!(workers.row_tasks(many_rows, pooled.stride).len(), 2);
        for plane in 0..plane_count {
            let want = serial.mv_plane(plane, &x).unwrap();
            let got = pooled.mv_plane(plane, &x).unwrap();
            assert!(
                want.iter()
                    .zip(&got)
                    .all(|(l, r)| l.to_bits() == r.to_bits())
            );
            assert_eq!(want.len(), got.len());
        }
        assert!(pooled.mv_plane(plane_count, &x).is_err());
        assert!(pooled.mv_plane(0, &x[..WIDTH - 1]).is_err());
    }
}
