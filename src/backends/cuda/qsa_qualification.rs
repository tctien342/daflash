//! Real-SM120 QSA qualification against independently sealed operands.

use super::q5_plane::{QsaDevice, QsaKernel, discover};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const Q_WORDS: usize = 24 * 256;
const KV_WORDS: usize = 2 * 256;
const KV_BYTES: usize = 2 * KV_WORDS * size_of::<f32>();
const PAGE: usize = 16;
const SAMPLES: usize = 31;

struct Case {
    query: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    selected: Vec<usize>,
    reference: Vec<f32>,
}

fn words(path: &Path) -> Vec<u32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(4));
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

impl Case {
    fn load(dir: &Path) -> Self {
        let floats = |file| {
            words(&dir.join(file))
                .into_iter()
                .map(f32::from_bits)
                .collect::<Vec<_>>()
        };
        let result = Self {
            query: floats("q.f32le"),
            keys: floats("k.f32le"),
            values: floats("v.f32le"),
            selected: words(&dir.join("selected.u32le"))
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            reference: floats("context.f32le"),
        };
        assert_eq!(result.query.len(), Q_WORDS);
        assert_eq!(result.reference.len(), Q_WORDS);
        assert_eq!(result.keys.len(), result.values.len());
        assert!(result.keys.len().is_multiple_of(KV_WORDS));
        let visible = result.tokens();
        assert!(result.selected.windows(2).all(|w| w[0] < w[1]));
        assert!(result.selected.iter().all(|&id| id < visible));
        assert_eq!(
            result.selected.len(),
            (visible / 4).min(512) * 4 + visible % 4
        );
        assert!(
            result
                .query
                .iter()
                .chain(&result.keys)
                .chain(&result.values)
                .chain(&result.reference)
                .all(|f| f.is_finite())
        );
        result
    }

    fn tokens(&self) -> usize {
        self.keys.len() / KV_WORDS
    }

    fn kv(&self, pos: usize) -> (&[f32], &[f32]) {
        let span = pos * KV_WORDS..(pos + 1) * KV_WORDS;
        (&self.keys[span.clone()], &self.values[span])
    }
}

fn dense_prefix(visible: usize) -> Vec<usize> {
    let full = visible / 4 * 4;
    (0..full.min(2048)).chain(full..visible).collect()
}

fn compare(got: &[f32], expected: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let mut norm = 0.0;
    let mut delta = 0.0;
    let mut max_abs = 0.0_f64;
    for (&g, &r) in got.iter().zip(expected) {
        assert!(g.is_finite() && r.is_finite());
        let (g, r) = (f64::from(g), f64::from(r));
        norm += r * r;
        delta += (g - r) * (g - r);
        max_abs = max_abs.max((g - r).abs());
    }
    let relative = if norm == 0.0 {
        assert_eq!(delta, 0.0);
        0.0
    } else {
        (delta / norm).sqrt()
    };
    assert!(relative <= 1e-5, "rel-L2={relative}, max_abs={max_abs}");
    (relative, max_abs)
}

fn prepare_prefix(device: &mut QsaDevice, case: &Case, end: usize) {
    for pos in 0..end {
        let (k, v) = case.kv(pos);
        device
            .prepare(pos, &case.query, k, v, &dense_prefix(pos + 1))
            .unwrap();
        assert_eq!(device.committed(), pos, "prepare must not publish");
        device.commit(pos);
        assert_eq!(device.committed(), pos + 1);
    }
}

fn run_case(cubin: &Path, uuid: [u8; 16], path: &Path, kernel: QsaKernel) {
    let name = path.file_name().unwrap().to_str().unwrap();
    let case = Case::load(path);
    let pos = case.tokens() - 1;
    let mut device = QsaDevice::open(cubin, uuid, case.tokens(), kernel).unwrap();
    prepare_prefix(&mut device, &case, pos);
    let (k, v) = case.kv(pos);
    let got = device
        .prepare(pos, &case.query, k, v, &case.selected)
        .unwrap();
    let (rel, max_abs) = compare(&got, &case.reference);
    if name.starts_with("gcc-") {
        let authentic: Vec<_> = words(&path.join("trace-pregate.f32le"))
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let (rel, max_abs) = compare(&got, &authentic);
        println!("qsa_gcc case={name} preset={kernel:?} rel_l2={rel:.10e} max_abs={max_abs:.10e}");
    }
    assert_eq!(device.committed(), pos);

    let before = device.stats();
    let mut nanos = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let repeated = device
            .prepare(pos, &case.query, k, v, &case.selected)
            .unwrap();
        nanos.push(start.elapsed().as_nanos());
        assert_eq!(repeated, got, "repeats must be deterministic");
    }
    let after = device.stats();
    assert_eq!(
        (after.kv_h2d_bytes - before.kv_h2d_bytes) as usize,
        SAMPLES * KV_BYTES
    );
    assert_eq!((after.launches - before.launches) as usize, SAMPLES);
    assert_eq!(device.committed(), pos);
    device.commit(pos);
    assert_eq!(device.committed(), case.tokens());
    assert!(
        device
            .prepare(pos, &case.query, k, v, &case.selected)
            .is_err()
    );
    assert_eq!(device.committed(), case.tokens());
    nanos.sort_unstable();
    println!(
        "qsa_fixture case={name} preset={kernel:?} visible={} selected={} rel_l2={rel:.10e} max_abs={max_abs:.10e} samples={SAMPLES} prepare_median_ns={} prepare_min_ns={} prepare_max_ns={} h2d_bytes_per_prepare={} d2h_bytes_per_prepare={} kv_h2d_bytes_per_prepare={KV_BYTES} kv_capacity_bytes={} scratch_bytes={}",
        case.tokens(),
        case.selected.len(),
        nanos[SAMPLES / 2],
        nanos[0],
        nanos[SAMPLES - 1],
        (after.h2d_bytes - before.h2d_bytes) / SAMPLES as u64,
        (after.d2h_bytes - before.d2h_bytes) / SAMPLES as u64,
        after.kv_capacity_bytes,
        after.scratch_bytes
    );
    device.close().unwrap();
}

fn run_rollback(cubin: &Path, uuid: [u8; 16], path: &Path, kernel: QsaKernel) {
    let case = Case::load(path);
    assert!(case.tokens() > PAGE + 1);
    // The next query includes PAGE, so stale bytes from the abandoned step
    // would affect its read even if the retry itself passed.
    let pair = |abandon: bool| {
        let mut device = QsaDevice::open(cubin, uuid, case.tokens(), kernel).unwrap();
        prepare_prefix(&mut device, &case, PAGE);
        if abandon {
            let abandoned_k = [0.375; KV_WORDS];
            let abandoned_v = [-13.0; KV_WORDS];
            device
                .prepare(
                    PAGE,
                    &case.query,
                    &abandoned_k,
                    &abandoned_v,
                    &dense_prefix(PAGE + 1),
                )
                .unwrap();
            assert_eq!(device.committed(), PAGE);
            assert!(
                device
                    .prepare(
                        PAGE + 1,
                        &case.query,
                        &abandoned_k,
                        &abandoned_v,
                        &dense_prefix(PAGE + 2)
                    )
                    .is_err()
            );
            assert_eq!(device.committed(), PAGE);
        }
        let rows = prepare_suffix(&mut device, &case, PAGE);
        device.close().unwrap();
        rows
    };
    let clean = pair(false);
    let retried = pair(true);
    assert_eq!(
        clean, retried,
        "abandoned row must not affect retry or later readers"
    );
    let (rel, max_abs) = compare(retried.last().unwrap(), &case.reference);
    println!(
        "qsa_rollback preset={kernel:?} abandoned_position={PAGE} committed={} rel_l2={rel:.10e} max_abs={max_abs:.10e}",
        case.tokens()
    );
}

fn run_poison(cubin: &Path, uuid: [u8; 16], dir: &Path, kernel: QsaKernel) {
    let floats = |file| {
        words(&dir.join(file))
            .into_iter()
            .map(f32::from_bits)
            .collect::<Vec<_>>()
    };
    let case = Case {
        query: floats("q.f32le"),
        keys: floats("k.f32le"),
        values: floats("v.f32le"),
        selected: words(&dir.join("selected.u32le"))
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        reference: Vec::new(),
    };
    let pos = case.tokens() - 1;
    let mut device = QsaDevice::open(cubin, uuid, case.tokens(), kernel).unwrap();
    prepare_prefix(&mut device, &case, pos);
    let (k, v) = case.kv(pos);
    let before = device.stats();
    assert!(case.selected.contains(&(pos + 1)));
    assert!(
        device
            .prepare(pos, &case.query, k, v, &case.selected)
            .is_err()
    );
    assert_eq!(device.committed(), pos);
    assert_eq!(
        device.stats(),
        before,
        "a future descriptor cannot stage or launch"
    );
    device
        .prepare(pos, &case.query, k, v, &dense_prefix(pos + 1))
        .unwrap();
    device.commit(pos);
    assert_eq!(device.committed(), pos + 1);
    device.close().unwrap();
    println!("qsa_rejection preset={kernel:?} reason=future_cell before_staging=true");
}

/// Exercise one shared workspace with a different K/V history per layer.
#[test]
#[ignore = "requires one leased SM120 and verified twelve-layer QSA fixtures"]
fn qfn_all_qsa_sm120() {
    let env = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let cubin = env("DAFLASH_QSA_CUBIN");
    let root = env("DAFLASH_QSA_ALL_FIXTURES");
    let uuids = discover().unwrap();
    let &[uuid] = uuids.as_slice() else {
        panic!("select one leased SM120");
    };
    let layers: Vec<_> = (3..48).step_by(4).collect();
    let cases: Vec<_> = layers
        .iter()
        .map(|layer| {
            [8, 9].map(|pos| {
                let folder = root.join(format!("gcc-l{layer}-p{pos}"));
                let oracle: Vec<_> = words(&folder.join("trace-pregate.f32le"))
                    .into_iter()
                    .map(f32::from_bits)
                    .collect();
                (Case::load(&folder), oracle)
            })
        })
        .collect();
    for [(p8, _), (p9, _)] in &cases {
        assert_eq!(p8.tokens(), 9);
        assert_eq!(p9.tokens(), 10);
        assert_eq!(p8.keys, p9.keys[..9 * KV_WORDS]);
        assert_eq!(p8.values, p9.values[..9 * KV_WORDS]);
        assert_eq!(p8.selected, (0..9).collect::<Vec<_>>());
        assert_eq!(p9.selected, (0..10).collect::<Vec<_>>());
    }
    for kernel in [QsaKernel::Ordinary, QsaKernel::Online] {
        // Reserve two pages, so the first ten logical cells are not at the
        // start of the physical arena. Exercise cross-layer interference.
        let mut device = QsaDevice::open_layers(&cubin, uuid, 2 * PAGE, kernel, &layers).unwrap();
        let mut retry_count = 0;
        for pos in 0..10 {
            for (i, (&layer, witness)) in layers.iter().zip(&cases).enumerate() {
                let reference = if pos == 9 { &witness[1] } else { &witness[0] };
                let (case, oracle) = reference;
                let (k, v) = case.kv(pos);
                let ids = dense_prefix(pos + 1);
                assert!(!device.ready(pos));
                if pos == 8 && i == 0 {
                    let junk = [4.0; KV_WORDS];
                    device
                        .prepare_layer(layer, pos, &case.query, k, &junk, &ids)
                        .unwrap();
                    assert!(!device.ready(pos));
                    let before = device.stats();
                    assert!(
                        device
                            .prepare_layer(layer, pos + 1, &case.query, k, v, &ids)
                            .is_err()
                    );
                    assert_eq!(before, device.stats());
                    retry_count += 1;
                }
                let y = device
                    .prepare_layer(layer, pos, &case.query, k, v, &ids)
                    .unwrap();
                if pos >= 8 {
                    assert_eq!(ids, case.selected);
                    let (f64_rel, _) = compare(&y, &case.reference);
                    let (gcc_rel, _) = compare(&y, oracle);
                    println!(
                        "qsa_all layer={layer} pos={pos} preset={kernel:?} f64_rel_l2={f64_rel:.10e} gcc_rel_l2={gcc_rel:.10e}"
                    );
                }
                assert_eq!(device.committed(), pos);
            }
            assert!(device.ready(pos));
            device.commit(pos);
            assert_eq!(device.committed(), pos + 1);
            assert!(!device.ready(pos));
        }
        let counts = device.stats();
        let launches = layers.len() * 10 + retry_count;
        assert_eq!(counts.launches, launches as u64);
        assert_eq!(counts.kv_h2d_bytes, (launches * KV_BYTES) as u64);
        assert_eq!(
            counts.kv_capacity_bytes,
            (layers.len() * 2 * PAGE * KV_BYTES) as u64
        );
        device.close().unwrap();
        println!(
            "qsa_all complete preset={kernel:?} layers=12 frontier=10 launches={launches} retry=true"
        );
    }
}

fn prepare_suffix(device: &mut QsaDevice, case: &Case, first: usize) -> Vec<Vec<f32>> {
    (first..case.tokens())
        .map(|pos| {
            let (k, v) = case.kv(pos);
            let selected = if pos + 1 == case.tokens() {
                case.selected.clone()
            } else {
                dense_prefix(pos + 1)
            };
            let row = device.prepare(pos, &case.query, k, v, &selected).unwrap();
            assert_eq!(device.committed(), pos);
            device.commit(pos);
            assert_eq!(device.committed(), pos + 1);
            row
        })
        .collect()
}

#[test]
#[ignore = "requires a leased SM120 card, trusted cubin and verified G1/synthetic fixtures"]
fn qfn_layer3_qsa_sm120() {
    let cubin = PathBuf::from(std::env::var_os("DAFLASH_QSA_CUBIN").unwrap());
    let fixtures = PathBuf::from(std::env::var_os("DAFLASH_QSA_FIXTURES").unwrap());
    let uuids = discover().unwrap();
    let &[uuid] = uuids.as_slice() else {
        panic!("select exactly one leased SM120");
    };
    let mut cases: Vec<_> = fs::read_dir(&fixtures)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir() && p.join("context.f32le").is_file())
        .collect();
    cases.sort();
    let names: Vec<_> = cases
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    for case in [
        "gcc-p8",
        "gcc-p9",
        "synthetic-visible-1",
        "synthetic-visible-3",
        "synthetic-visible-4",
        "synthetic-visible-5",
    ] {
        assert!(names.contains(&case), "missing {case}");
    }
    let loaded: Vec<_> = cases.iter().map(|p| Case::load(p)).collect();
    assert!(
        loaded
            .iter()
            .any(|c| c.tokens() >= 2052 && c.selected.windows(2).any(|w| w[0] + 1 < w[1]))
    );
    let index = loaded
        .iter()
        .zip(&names)
        .position(|(case, name)| {
            name.starts_with("synthetic-") && case.tokens() >= PAGE + 2 && case.tokens() < 100
        })
        .expect("missing rollback fixture");
    for (i, path) in cases.iter().enumerate() {
        let pair = if i % 2 == 0 {
            [QsaKernel::Ordinary, QsaKernel::Online]
        } else {
            [QsaKernel::Online, QsaKernel::Ordinary]
        };
        for kernel in pair {
            run_case(&cubin, uuid, path, kernel);
        }
    }
    for kernel in [QsaKernel::Ordinary, QsaKernel::Online] {
        run_rollback(&cubin, uuid, &cases[index], kernel);
        run_poison(&cubin, uuid, &fixtures.join("synthetic-poison"), kernel);
    }
}
