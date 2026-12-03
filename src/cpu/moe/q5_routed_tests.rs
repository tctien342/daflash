//! One real routed-down call per arm, using the post-SiLU operand of Expert::run.

use std::{cell::OnceCell, fs, io::Write, path::Path};

use sha2::{Digest, Sha256};

use super::{Binding, Moe};
use crate::{
    kernels::q5_linked::{
        PreTouchReason, Q5DownOutcome, Q5DownPolicy, q5_execution_counts, with_held_worker,
    },
    loader::{TensorView, VerifiedShard},
    manifest::DType,
};

const WIDTH: usize = 2560;
const HIDDEN: usize = 640;
const PLANES: usize = 2;
const MARK: usize = 31;
const ROW_BYTES: usize = 440;
const PLANE_BYTES: usize = WIDTH * ROW_BYTES;
const BLOCK_BYTES: usize = 22;
const DOWN: &str = "blk.0.ffn_down_exps.weight";
const SCALE_WORDS: [u16; 6] = [0x2000, 0x2400, 0x2800, 0xa000, 0xa400, 0xa800];

#[derive(Debug, PartialEq, Eq)]
enum Branch {
    Scalar(PreTouchReason),
    Avx2(usize),
}

struct Capture {
    plane: usize,
    branch: Branch,
    input: [u32; HIDDEN],
    output: Vec<u32>,
}

#[derive(Default)]
pub(super) struct DownWitness {
    captured: Option<Capture>,
}

impl DownWitness {
    pub(super) fn offer(&mut self, plane: usize, input: &[f32], outcome: &Q5DownOutcome) {
        assert!(self.captured.is_none(), "expected one routed-down call");
        assert_eq!(plane, 1, "the real router must pick the nonzero plane");
        let actual: &[f32; HIDDEN] = input.try_into().expect("actual post-SiLU extent");
        let branch = match outcome {
            Q5DownOutcome::Completed { leaf_rows, .. } => Branch::Avx2(*leaf_rows),
            Q5DownOutcome::Declined(reason) => Branch::Scalar(*reason),
        };
        self.captured = Some(Capture {
            plane,
            branch,
            input: actual.map(f32::to_bits),
            output: Vec::new(),
        });
    }

    pub(super) fn output(&mut self, output: &[f32]) {
        let capture = self.captured.as_mut().expect("common offer was recorded");
        assert!(capture.output.is_empty(), "duplicate routed output");
        capture.output = output.iter().map(|x| x.to_bits()).collect();
    }
}

fn packed_plane(bank: &TensorView, plane: usize) -> &[u8] {
    assert!(plane < PLANES);
    &bank.bytes()[plane * PLANE_BYTES..(plane + 1) * PLANE_BYTES]
}

fn gate(lane: usize) -> f32 {
    if lane % 59 == 0 {
        return 0.0;
    }
    let magnitude = ((lane % 23) + 1) as f32 * 0.0625;
    if lane % 2 == 0 { magnitude } else { -magnitude }
}

fn up(lane: usize) -> f32 {
    if lane % 47 == 0 {
        return 0.0;
    }
    ((lane % 41) as i32 - 20) as f32 * 0.125
}

fn block(plane: usize, row: usize, b: usize) -> [u8; BLOCK_BYTES] {
    let mut bytes = [0; BLOCK_BYTES];
    let scale = SCALE_WORDS[(plane + row + 5 * b) % SCALE_WORDS.len()];
    bytes[..2].copy_from_slice(&scale.to_le_bytes());
    let mut highs = 0u32;
    for lane in 0..32 {
        // Mix both halves, plane, row, and block; no constant final block.
        let key = (((plane * WIDTH + row) * 20 + b) * 32 + lane) as u32;
        let a = (key ^ (key >> 13)).wrapping_mul(0x9e37_79b1);
        let q = ((a ^ (a >> 11)) >> 19) as u8 & 31;
        highs |= u32::from(q >> 4) << lane;
        bytes[6 + lane % 16] |= (q & 15) << (4 * (lane / 16));
    }
    bytes[2..6].copy_from_slice(&highs.to_le_bytes());
    bytes
}

// This oracle knows the wire format, but not the generator's nibble formula,
// the Native decoder, Scalar visit_block, or the half-conversion routine.
fn ordered(row: &[u8], x: &[u32]) -> f32 {
    assert_eq!(row.len() % BLOCK_BYTES, 0);
    assert_eq!(row.len() / BLOCK_BYTES * 32, x.len());
    let mut sum = 0.0f32;
    for (block, lanes) in row.chunks_exact(BLOCK_BYTES).zip(x.chunks_exact(32)) {
        let half = u16::from_le_bytes([block[0], block[1]]);
        let exponent = i32::from((half >> 10) & 31);
        assert!((1..31).contains(&exponent));
        let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
        let scale = sign * (1.0 + f32::from(half & 1023) / 1024.0) * 2.0f32.powi(exponent - 15);
        for (j, &word) in lanes.iter().enumerate() {
            let byte = block[6 + (j & 15)];
            let lo = if j < 16 { byte % 16 } else { byte / 16 };
            let hi = (block[2 + j / 8] >> (j % 8)) % 2;
            let w = (i32::from(lo) + 16 * i32::from(hi) - 16) as f32 * scale;
            let product = w * f32::from_bits(word);
            sum += product;
        }
    }
    sum
}

fn check_post_silu(words: &[u32; HIDDEN]) {
    let mut distinct = std::collections::BTreeSet::new();
    for (i, &word) in words.iter().enumerate() {
        let g = f64::from(gate(i));
        let u = f64::from(up(i));
        let expected = u * g / (1.0 + (-g).exp());
        let actual = f64::from(f32::from_bits(word));
        assert!(actual.is_finite());
        if expected == 0.0 {
            assert_eq!(actual, 0.0, "zero at lane {i}");
        } else {
            assert!(actual != 0.0 && actual.signum() == expected.signum());
            assert!(
                (actual - expected).abs() <= 1e-7 + 3e-7 * expected.abs(),
                "lane {i}: {actual} vs {expected}"
            );
        }
        distinct.insert(word);
    }
    assert!(distinct.len() > 128);
    assert_ne!(words[HIDDEN - 1] & 0x7fff_ffff, 0);
}

fn row_at(bytes: &[u8], row: usize) -> &[u8] {
    &bytes[row * ROW_BYTES..(row + 1) * ROW_BYTES]
}

fn oracle(bank: &TensorView, words: &[u32; HIDDEN]) -> Vec<u32> {
    let selected = packed_plane(bank, 1);
    let expected: Vec<u32> = selected
        .chunks_exact(ROW_BYTES)
        .map(|r| ordered(r, words).to_bits())
        .collect();
    assert_eq!(expected.len(), WIDTH);
    assert!(expected.iter().all(|&x| f32::from_bits(x).is_finite()));
    let wrong_plane = packed_plane(bank, 0);
    for row in [0, 17, 1279, WIDTH - 1] {
        let full = row_at(selected, row);
        assert_ne!(
            expected[row],
            ordered(row_at(wrong_plane, row), words).to_bits()
        );
        assert_ne!(
            expected[row],
            ordered(row_at(selected, (row + 1) % WIDTH), words).to_bits()
        );
        assert_ne!(
            expected[row],
            ordered(&full[..ROW_BYTES - BLOCK_BYTES], &words[..HIDDEN - 32]).to_bits()
        );
    }
    expected
}

#[derive(Default)]
struct Gguf {
    header: Vec<u8>,
    bytes: Vec<u8>,
    count: u64,
}

impl Gguf {
    fn tensor(&mut self, suffix: &str, shape: &[usize], dtype: DType) {
        self.count += 1;
        self.bytes.resize(self.bytes.len().next_multiple_of(32), 0);
        let name = format!("blk.0.ffn_{suffix}.weight");
        self.header.extend((name.len() as u64).to_le_bytes());
        self.header.extend(name.bytes());
        self.header.extend((shape.len() as u32).to_le_bytes());
        for &n in shape {
            self.header.extend((n as u64).to_le_bytes());
        }
        self.header.extend((dtype as u32).to_le_bytes());
        self.header.extend((self.bytes.len() as u64).to_le_bytes());
    }

    fn finish(self) -> Vec<u8> {
        let mut file = b"GGUF\x03\0\0\0".to_vec();
        file.extend(self.count.to_le_bytes());
        file.extend(0u64.to_le_bytes()); // no metadata, default 32 B alignment
        file.extend(self.header);
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(self.bytes);
        file
    }
}

fn generated_bytes() -> Vec<u8> {
    let mut f = Gguf::default();
    f.tensor("gate_inp", &[WIDTH, PLANES], DType::F32);
    for value in [-2.0f32, 2.0] {
        let start = f.bytes.len();
        f.bytes.resize(start + WIDTH * 4, 0);
        f.bytes[start + 4 * MARK..start + 4 * (MARK + 1)].copy_from_slice(&value.to_le_bytes());
    }
    for (name, pattern) in [("gate_exps", gate as fn(usize) -> f32), ("up_exps", up)] {
        f.tensor(name, &[WIDTH, HIDDEN, PLANES], DType::F32);
        for plane in 0..PLANES {
            for lane in 0..HIDDEN {
                let start = f.bytes.len();
                f.bytes.resize(start + WIDTH * 4, 0);
                let value = if plane == 1 { pattern(lane) } else { 0.375 };
                f.bytes[start + 4 * MARK..start + 4 * (MARK + 1)]
                    .copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    f.tensor("down_exps", &[HIDDEN, WIDTH, PLANES], DType::Q5_0);
    for plane in 0..PLANES {
        for row in 0..WIDTH {
            for b in 0..20 {
                f.bytes.extend(block(plane, row, b));
            }
        }
    }
    for (name, shape) in [
        ("gate_inp_shexp", &[WIDTH][..]),
        ("gate_shexp", &[WIDTH, 1][..]),
        ("up_shexp", &[WIDTH, 1][..]),
        ("down_shexp", &[1, WIDTH][..]),
    ] {
        f.tensor(name, shape, DType::F32);
        f.bytes
            .resize(f.bytes.len() + shape.iter().product::<usize>() * 4, 0);
    }
    f.finish()
}

fn write_new(path: &Path, bytes: &[u8]) {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
}

fn dump(dir: &Path, name: &str, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_new(&dir.join(name), &bytes);
    eprintln!(
        "{name} elements={} sha256={:x}",
        words.len(),
        Sha256::digest(&bytes)
    );
}

#[test]
fn hybrid_mixed_hits_and_misses_preserve_rank_on_shared_pool() {
    use std::sync::Arc;

    let root = std::env::temp_dir();
    let dir = root.join(format!("daflash-hybrid-miss-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _remove = Remove(dir.clone());
    let bytes = generated_bytes();
    let path = dir.join("weights.gguf");
    let hash = Sha256::digest(&bytes).into();
    write_new(&path, &bytes);
    let shard = VerifiedShard::open(&path, bytes.len() as u64, hash).unwrap();
    let source = |name: &str| shard.tensor(name);
    let cpu = Moe::load(Binding::serial(&source), 0, WIDTH, HIDDEN, 1, PLANES, 1).unwrap();
    let mut x = vec![0.0; WIDTH];
    x[MARK] = 1.0;
    let jobs = [
        (Some(1), 0.5, None),
        (Some(0), 0.3, Some(vec![0.125; WIDTH])),
        (Some(1), 0.2, None),
        (None, 0.2, None),
    ];
    let mut expected = jobs.clone();
    cpu.fill_gpu_misses(&x, &mut expected).unwrap();
    assert_eq!(expected[1], jobs[1]);
    assert_eq!(expected[0].2, expected[2].2);
    let cpus = super::super::numa::allowed_cpus().unwrap();
    for workers in 1..=cpus.len().min(2) {
        let execution = Arc::new(super::CpuExecution::single_node(&cpus[..workers]).unwrap());
        let binding = Binding {
            source: &source,
            execution: Some(&execution),
            homes: None,
        };
        let pooled = Moe::load(binding, 0, WIDTH, HIDDEN, 1, PLANES, 1).unwrap();
        let mut actual = jobs.clone();
        pooled.fill_gpu_misses(&x, &mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
#[ignore = "requires an externally held singleton x86-64 Linux test process and private evidence directory"]
fn q5_routed_down_uses_live_post_silu_on_held_worker() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("DAFLASH_Q5_EVIDENCE_DIR").expect("private output directory"),
    );
    let cpu: i32 = std::env::var("DAFLASH_Q5_HELD_CPU")
        .expect("taskset CPU")
        .parse()
        .unwrap();
    assert!((0..libc::CPU_SETSIZE as i32).contains(&cpu));
    // SAFETY: a zeroed cpu_set_t represents an empty mask; C initializes the
    // advertised extent; cpu was range-checked above.
    let singleton = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        assert_eq!(
            libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set),
            0
        );
        libc::CPU_COUNT(&set) == 1 && libc::CPU_ISSET(cpu as usize, &set)
    };
    assert!(
        singleton,
        "pin the process that runs this test, not a scout process"
    );

    let bytes = generated_bytes();
    assert!(bytes.len() < 32 << 20);
    let hash: [u8; 32] = Sha256::digest(&bytes).into();
    let path = dir.join("synthetic-moe.gguf");
    write_new(&path, &bytes);
    let shard = VerifiedShard::open(&path, bytes.len() as u64, hash).unwrap();
    drop(bytes);
    assert_eq!(shard.index().tensors.len(), 8);
    let bound = OnceCell::new();
    let source = |name: &str| {
        let view = shard.tensor(name)?;
        if name == DOWN {
            // The oracle retains this exact verified view. The real offer
            // borrows from Expert::down and never reads this fixture clone.
            assert!(bound.set(view.clone()).is_ok());
        }
        Some(view)
    };
    let moe = Moe::load(Binding::serial(&source), 0, WIDTH, HIDDEN, 1, PLANES, 1).unwrap();
    let bank = bound.get().unwrap();
    assert_eq!(bank.info().name, DOWN);
    assert_eq!(bank.info().dtype, DType::Q5_0);
    assert_eq!(bank.info().shape, [640, 2560, 2]);
    assert_eq!(bank.info().dtype.row_bytes(HIDDEN as u64), Some(ROW_BYTES));
    assert_eq!(bank.bytes().len(), 2 * PLANE_BYTES);
    let mut x = [0f32; WIDTH];
    x[MARK] = 1.0;

    // SAFETY: the runner launched the process under taskset and keeps that
    // singleton through completion. The test and donor never mutate affinity;
    // the proof is borrowed locally and used synchronously on this same thread.
    let (held, masked, absent) = unsafe {
        with_held_worker(cpu as usize, |maybe_proof| {
            let proof = maybe_proof.expect("held worker did not qualify for actual ordered AVX2");
            let run = |label, policy: Q5DownPolicy<'_>, expected, counts| {
                let mut witness = DownWitness::default();
                let before = q5_execution_counts();
                let output = moe.run_inner(&x, &policy, Some(&mut witness)).unwrap();
                let after = q5_execution_counts();
                let measured = (
                    after.offer_entries - before.offer_entries,
                    after.executor_entries - before.executor_entries,
                    after.leaf_entries - before.leaf_entries,
                );
                assert_eq!(measured, counts, "{label} offer/executor/leaf counts");
                let captured = witness.captured.unwrap();
                assert_eq!(captured.branch, expected);
                assert_eq!(captured.plane, 1);
                // Real top-1 renormalizes to 1, and the shared expert adds zero.
                assert!(
                    output
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(captured.output.iter().copied())
                );
                eprintln!(
                    "{label}: plane=1 {:?} offer/executor/leaf={measured:?}",
                    captured.branch
                );
                captured
            };
            (
                run(
                    "held",
                    Q5DownPolicy::for_fixture(Some(proof), false),
                    Branch::Avx2(WIDTH),
                    (1, 1, WIDTH),
                ),
                run(
                    "masked",
                    Q5DownPolicy::for_fixture(Some(proof), true),
                    Branch::Scalar(PreTouchReason::Masked),
                    (1, 0, 0),
                ),
                run(
                    "absent",
                    Q5DownPolicy::portable(),
                    Branch::Scalar(PreTouchReason::NoProof),
                    (1, 0, 0),
                ),
            )
        })
    };
    assert_eq!(held.input, masked.input);
    assert_eq!(held.input, absent.input);
    check_post_silu(&held.input);
    let expected = oracle(bank, &held.input);
    for (label, observed) in [
        ("held", &held.output),
        ("masked", &masked.output),
        ("absent", &absent.output),
    ] {
        assert_eq!(observed.len(), WIDTH);
        for (row, (&got, &want)) in observed.iter().zip(&expected).enumerate() {
            assert_eq!(got, want, "{label} Q5 ordered output row {row}");
        }
    }
    eprintln!(
        "cpu={cpu} plane=1 rows={WIDTH} row_bytes={ROW_BYTES} plane_bytes={PLANE_BYTES} controls=4/4 wrong-plane+next-row+omit-tail"
    );
    eprintln!(
        "bank_sha256={:x} selected_plane_sha256={:x}",
        Sha256::digest(bank.bytes()),
        Sha256::digest(packed_plane(bank, 1))
    );
    dump(&dir, "held-input.f32le", &held.input);
    dump(&dir, "masked-input.f32le", &masked.input);
    dump(&dir, "absent-input.f32le", &absent.input);
    dump(&dir, "held-output.f32le", &held.output);
    dump(&dir, "masked-output.f32le", &masked.output);
    dump(&dir, "absent-output.f32le", &absent.output);
    dump(&dir, "ordered-oracle.f32le", &expected);
}
