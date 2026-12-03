//! Ignored, lease-held test on the original pinned pack and GCC/F32 p8/p9 trace.
//! All reads of device state are test-only.

use super::*;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

#[derive(Clone, Copy)]
struct Row<'a> {
    name: &'a str,
    op: &'a str,
    shape: [&'a str; 4],
    offset: u64,
    words: usize,
    src: [&'a str; 2],
}

struct Trace<'a> {
    rows: BTreeMap<usize, Vec<Row<'a>>>,
    data: File,
}

impl<'a> Trace<'a> {
    fn new(index: &'a str, root: &Path) -> Self {
        let mut rows = BTreeMap::<usize, Vec<Row>>::new();
        for line in index.lines().skip(1) {
            let c: Vec<_> = line.split('\t').collect();
            let p = c[15].parse().unwrap_or(usize::MAX);
            if !(8..=9).contains(&p) || c[12] != "1" {
                continue;
            }
            let words = c[9].parse::<usize>().unwrap();
            assert_eq!(c[11].parse::<usize>().unwrap(), words * 4);
            rows.entry(p).or_default().push(Row {
                name: c[1],
                op: c[3],
                shape: [c[5], c[6], c[7], c[8]],
                offset: c[10].parse().unwrap(),
                words,
                src: [c[13], c[14]],
            });
        }
        Self {
            rows,
            data: File::open(root.join("acts.f32le")).unwrap(),
        }
    }

    fn find(&self, p: usize, mut predicate: impl FnMut(Row) -> bool) -> Row<'a> {
        let mut rows = self.rows[&p].iter().copied().filter(|r| predicate(*r));
        let row = rows.next().expect("required oracle row");
        assert!(
            rows.next().is_none(),
            "ambiguous oracle row {} at {p}",
            row.name
        );
        row
    }

    fn read(&mut self, row: Row) -> Vec<f32> {
        let mut data = vec![0u8; row.words * 4];
        self.data.seek(SeekFrom::Start(row.offset)).unwrap();
        self.data.read_exact(&mut data).unwrap();
        let result: Vec<_> = data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert!(result.iter().all(|&v| v.is_finite()), "{}", row.name);
        result
    }

    fn named(&mut self, p: usize, name: &str, expected_len: usize) -> Vec<f32> {
        let row = self.find(p, |r| r.name == name);
        assert_eq!(row.words, expected_len, "{name}");
        self.read(row)
    }

    fn projection_input(&mut self, pos: usize, layer: usize) -> Vec<f32> {
        // Only qkv's actual parent matters. Both HC mixers have the same
        // ggml callback name; the attention mixer precedes its projection.
        let weight = format!("blk.{layer}.attn_qkv.weight");
        let mul = self.find(pos, |r| r.op == "MUL_MAT" && r.src[0] == weight);
        let parent = self.rows[&pos]
            .iter()
            .rev()
            .find(|r| r.offset < mul.offset && r.name == mul.src[1])
            .copied()
            .unwrap();
        assert_eq!(parent.words, INPUT, "p{pos} mixer row");
        self.read(parent)
    }

    fn bank(&mut self, pos: usize, layer: usize) -> Vec<f32> {
        let name = format!("state_predelta-{layer}");
        let state = self.find(pos, |r| r.name == name);
        assert_eq!(state.shape, ["128", "128", "48", "1"]);
        assert!(state.src[0].starts_with(&format!("cache_s_l{layer} (")));
        let state = self.read(state);
        let mut bank = vec![0.0; MATRIX];
        // ggml: i fastest, then j, then head. CUDA: j fastest, then head, then i.
        for i in 0..WIDTH {
            for h in 0..HEADS {
                for j in 0..WIDTH {
                    bank[(i * HEADS + h) * WIDTH + j] = state[(h * WIDTH + j) * WIDTH + i];
                }
            }
        }
        let name = format!("conv_state_at-{layer}");
        let hist = self.find(pos, |r| {
            r.name == name && r.src[0].starts_with(&format!("cache_r_l{layer} ("))
        });
        assert_eq!(hist.shape, ["3", "10240", "1", "1"]);
        bank.extend(self.read(hist));
        bank
    }
}

fn equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn close(layer: usize, stage: &str, actual: &[f32], reference: &[f32]) {
    assert_eq!(actual.len(), reference.len());
    let (mut norm, mut err) = (0.0f64, 0.0f64);
    for (lane, (&a, &b)) in actual.iter().zip(reference).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "L{layer} {stage} lane {lane}: {a} vs {b}"
        );
        let b = f64::from(b);
        norm += b * b;
        err += (f64::from(a) - b).powi(2);
    }
    let rel = if err == 0.0 { 0.0 } else { (err / norm).sqrt() };
    println!("gdn_operator layer={layer} stage={stage} rel_l2={rel:.10e}");
    assert!(rel <= 1e-5, "layer {layer} {stage}: {rel:.10e}");
}

unsafe fn put(d: Driver, dest: CUdeviceptr, x: &[f32]) -> Result<(), String> {
    // SAFETY: caller provides current context and valid destination span.
    check(
        unsafe { (d.memcpy_h_to_d)(dest, x.as_ptr().cast(), size_of_val(x)) },
        "fixture upload",
    )
}

unsafe fn get(d: Driver, src: CUdeviceptr, len: usize) -> Result<Vec<f32>, String> {
    let mut data = vec![0.0; len];
    // SAFETY: caller provides current context and valid source span. Sync to read a stable row.
    unsafe {
        check((d.ctx_synchronize)(), "fixture sync")?;
        check(
            (d.memcpy_d_to_h)(data.as_mut_ptr().cast(), src, len * 4),
            "fixture download",
        )?;
    }
    Ok(data)
}

#[test]
fn gdn_device_frontier_discards_partial_and_complete_successors_on_restart() {
    let mut f = Frontier { pos: 8, staged: 0 };
    assert!(!f.admits(9, 0));
    assert!(!f.admits(8, 1));
    assert!(f.admits(8, 0));
    f.staged = 1;
    assert!(!f.complete(8, 2));
    assert!(f.admits(8, 0));
    f.staged = 2;
    assert!(f.complete(8, 2));
    assert!(f.admits(8, 0));
    assert!(!f.complete(8, 2));
    assert_eq!(f.pos, 8);
}

/// GDN-only operator gate. Run layer0 before the all-layer fixture.
#[test]
#[ignore = "requires one leased SM120 and verified original pack"]
fn qfn_gdn_sm120() {
    let env_path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let root = env_path("DAFLASH_GDN_ORACLE");
    let index = std::fs::read_to_string(root.join("index.tsv")).unwrap();
    let mut trace = Trace::new(&index, &root);
    // SAFETY: operator runs with the original read-only pack; open_file_backed
    // verifies the file bytes and metadata, under the same trusted mmap policy as eval.
    let pack =
        unsafe { QfnPack::open_file_backed(&env_path("DAFLASH_GDN_PACK"), 88 << 30) }.unwrap();
    let uuids = discover().unwrap();
    let [uuid] = uuids.as_slice() else {
        panic!("exactly one visible SM120 required");
    };
    let cubin = env_path("DAFLASH_GDN_CUBIN");
    check_layers(&cubin, *uuid, &pack, &mut trace, false);
    if std::env::var("DAFLASH_GDN_LAYERS").as_deref() == Ok("all") {
        check_layers(&cubin, *uuid, &pack, &mut trace, true);
    }
}

fn check_layers(cubin: &Path, uuid: [u8; 16], pack: &QfnPack, trace: &mut Trace, all: bool) {
    let mut device = GdnDevice::open(cubin, uuid, pack, all).unwrap();
    let d = device.driver;
    let context = device.context;
    device.frontier.pos = 8; // test-only seeded committed frontier
    let layers = device.layers.clone();
    for layer in layers.iter().copied() {
        let i = layer.index;
        let row =
            |tr: &mut Trace, p: usize, base: &str, len| tr.named(p, &format!("{base}-{i}"), len);
        let x = trace.projection_input(8, i);
        let prior = trace.bank(8, i);
        let successor = trace.bank(9, i);
        assert!(prior[..MATRIX].iter().any(|x| *x != 0.0));
        assert!(prior[MATRIX..].chunks_exact(3).any(|w| w[0] != w[2]));
        assert!(!equal(&prior, &successor));
        let s = device.scratch;
        // SAFETY: seed distinct banks at an explicitly chosen test position.
        unsafe { scoped(&d, context, || put(d, layer.bank[0], &prior)) }.unwrap();
        let qkv = row(trace, 8, "linear_attn_qkv_mixed", CHANNELS);
        let z = row(trace, 8, "z", VALUE);
        let alpha = row(trace, 8, "alpha", HEADS);
        let beta = row(trace, 8, "beta", HEADS);
        let gated = row(trace, 8, "final_output", VALUE);
        let raw_readout = row(trace, 8, "attn_output", VALUE);
        let conv = row(trace, 8, "conv_output_silu", CHANNELS);
        let output = row(trace, 8, "linear_attn_out", INPUT);
        // SAFETY: every test transfer uses the same fixed extents allocated by
        // admit. Both computations use the production kernels and launch order.
        unsafe {
            scoped(&d, context, || {
                put(d, s.x, &x)?;
                check((d.mem_set_d32)(s.bad, 0, 1), "fixture status")?;
                device.project_inputs(layer)?;
                for (stage, buf, reference) in [
                    ("qkv", s.qkv, &qkv),
                    ("z", s.z, &z),
                    ("alpha", s.alpha, &alpha),
                    ("beta", s.beta, &beta),
                ] {
                    close(i, stage, &get(d, buf, reference.len())?, reference);
                    put(d, buf, reference)?;
                }
                device.recurrence(layer)?;
                for (stage, buf, expected) in [
                    ("q", s.activated, row(trace, 8, "q_conv_predelta", 2048)),
                    (
                        "k",
                        s.activated + 2048 * 4,
                        row(trace, 8, "k_conv_predelta", 2048),
                    ),
                    ("v", s.activated + 4096 * 4, conv[4096..].to_vec()),
                ] {
                    close(i, stage, &get(d, buf, expected.len())?, &expected);
                }
                close(i, "readout", &get(d, s.readout, VALUE)?, &raw_readout);
                close(i, "gated", &get(d, s.gated, VALUE)?, &gated);
                let pending = get(d, layer.bank[1], BANK)?;
                close(
                    i,
                    "successor_state",
                    &pending[..MATRIX],
                    &successor[..MATRIX],
                );
                assert!(
                    equal(&pending[MATRIX..], &successor[MATRIX..]),
                    "L{i} p9 oracle history"
                );
                assert!(
                    equal(&get(d, layer.bank[0], BANK)?, &prior),
                    "L{i} committed bank was changed"
                );
                put(d, s.gated, &gated)?;
                device.project_out(layer.weights[4])?;
                let mut y = [0.0; INPUT];
                device.settle(&mut y)?;
                close(i, "out", &y, &output);
                Ok(())
            })
        }
        .unwrap();
    }

    // Abort an otherwise valid token after every layer has staged a successor,
    // as if the CPU head had refused it. No bank swap and a clean retry.
    let step = |device: &mut GdnDevice, trace: &mut Trace| -> Vec<Vec<f32>> {
        layers
            .iter()
            .map(|l| {
                device
                    .prepare(8, l.index, &trace.projection_input(8, l.index))
                    .unwrap()
            })
            .collect()
    };
    let clean = step(&mut device, trace);
    assert!(device.ready(8));
    for l in &layers {
        let x = trace.bank(8, l.index);
        // SAFETY: pinned bank is still the committed one at p8.
        let got = unsafe { scoped(&d, context, || get(d, l.bank[0], BANK)) }.unwrap();
        assert!(equal(&got, &x), "L{} leaked a staged append", l.index);
    }
    // Overwrite at least one private bank with different valid operands before
    // retrying the abandoned token. This also invalidates its ready predicate.
    device
        .prepare(8, layers[0].index, &vec![0.0; INPUT])
        .unwrap();
    assert_eq!(device.committed(), 8);
    let retried = step(&mut device, trace);
    assert!(clean.iter().zip(&retried).all(|(a, b)| equal(a, b)));
    assert_eq!(device.committed(), 8);
    assert!(device.ready(8));
    device.commit(8);
    assert_eq!(device.committed(), 9);
    assert!(!device.ready(8) && !device.ready(9));
    for l in &layers {
        let reference = trace.bank(9, l.index);
        // SAFETY: now the other bank is committed; no mutation until next prepare.
        let got = unsafe { scoped(&d, context, || get(d, l.bank[device.committed() % 2], BANK)) }
            .unwrap();
        close(
            l.index,
            "p9_from_real_projection_state",
            &got[..MATRIX],
            &reference[..MATRIX],
        );
        close(
            l.index,
            "p9_from_real_projection_history",
            &got[MATRIX..],
            &reference[MATRIX..],
        );
    }
    device.close().unwrap();
    println!(
        "gdn_operator complete layers={} frontier=9 rollback=true",
        layers.len()
    );
}

/// The chunk transaction gate: one chunk publishes what its prepares publish.
///
/// Two real adjacent prompt positions of the traced pack are staged twice from
/// the same p8 oracle bank. The first session runs them through the per-token
/// path (`prepare_prefill` twice), the second through one `prefill_chunk` of two
/// rows; a third runs them as two chunks of one row each, which is the
/// continuation a schedule sees across chunk boundaries. Every output row and
/// the whole successor bank must match bit for bit, because both paths run the
/// same resident entries on the same operands: a difference is the chunk
/// projection cut changing the arithmetic, not a tolerance question.
///
/// The session also covers the admission guards: a wrong epsilon, an
/// out-of-reach position and a row of the wrong width are refused before any
/// bank moves, and a refusal leaves the same position retryable.
#[test]
#[ignore = "requires one leased SM120, the original pack and a cubin with the chunk cut"]
fn qfn_gdn_prefill_chunk_sm120() {
    let env_path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let root = env_path("DAFLASH_GDN_ORACLE");
    let index = std::fs::read_to_string(root.join("index.tsv")).unwrap();
    let mut trace = Trace::new(&index, &root);
    // SAFETY: as the operator gate above; the pack stays read-only and verified.
    let pack =
        unsafe { QfnPack::open_file_backed(&env_path("DAFLASH_GDN_PACK"), 88 << 30) }.unwrap();
    let uuids = discover().unwrap();
    let [uuid] = uuids.as_slice() else {
        panic!("exactly one visible SM120 required");
    };
    let cubin = env_path("DAFLASH_GDN_CUBIN");
    let mut device = GdnDevice::open(&cubin, *uuid, &pack, false).unwrap();
    let layer = device.layers[0];
    let i = layer.index;
    let prior = trace.bank(8, i);
    assert!(prior[..MATRIX].iter().any(|x| *x != 0.0));
    let x8 = trace.projection_input(8, i);
    let x9 = trace.projection_input(9, i);
    assert!(!equal(&x8, &x9), "two traced positions supply the chunk");
    let eps = device.eps;
    let first = 8;
    let (d, context) = (device.driver, device.context);

    // The token-wise reference: the same two positions, one prepare each.
    device.begin_prefill().unwrap();
    // SAFETY: test-only cursor seeding, as the operator fixture seeds the
    // frontier; both positions are real traced prompt positions.
    unsafe { scoped(&d, context, || put(d, layer.bank[0], &prior)) }.unwrap();
    device.prefill.as_mut().unwrap().cursors.fill(first);
    let tokens: Vec<Vec<f32>> = [&x8, &x9]
        .into_iter()
        .enumerate()
        .map(|(at, x)| device.prepare_prefill(first + at, i, x).unwrap())
        .collect();
    let expected = banks(&device);
    assert!(device.prefill_ready(first + 1));
    assert_eq!(device.committed(), first + 2);
    device.close().unwrap();

    // One chunk of two rows, then the same two rows as two chunks of one: the
    // bank alternation has to carry the state across the boundary either way.
    for (split, chunked) in [(2usize, vec![2usize]), (1, vec![1, 1])] {
        let mut device = GdnDevice::open(&cubin, *uuid, &pack, false).unwrap();
        let layer = device.layers[0];
        let (d, context) = (device.driver, device.context);
        // SAFETY: the second session seeds the identical committed bank.
        unsafe { scoped(&d, context, || put(d, layer.bank[0], &prior)) }.unwrap();
        device.reserve_prefill(split).unwrap();
        device
            .reserve_prefill(split)
            .expect_err("one reservation per session");
        device.begin_prefill().unwrap();
        device.prefill.as_mut().unwrap().cursors.fill(first);
        // A wrong epsilon, an unreachable position and a short row are refused
        // before any bank moves, so each leaves the session able to retry.
        let operands = [x8.as_slice(), x9.as_slice()];
        let mut staged = 0;
        for size in chunked {
            let rows = &operands[staged..staged + size];
            let short = vec![0.0f32; INPUT - 1];
            let error = device
                .prefill_chunk(i, first + staged, &[short.as_slice()], eps)
                .expect_err("a short row is not a chunk input");
            assert!(error.contains("expected 2560"), "{error}");
            let error = device
                .prefill_chunk(i, first + staged, rows, eps * 2.0)
                .expect_err("the resident norms take the device epsilon");
            assert!(error.contains("epsilon"), "{error}");
            device
                .prefill_chunk(i, first + staged + 1, rows, eps)
                .expect_err("a skipped position is not staged");
            assert_eq!(device.committed(), first + staged);
            let y = device.prefill_chunk(i, first + staged, rows, eps).unwrap();
            assert_eq!(y.len(), size);
            for (at, row) in y.iter().enumerate() {
                assert!(
                    equal(row, &tokens[staged + at]),
                    "L{i} p{} chunk row {at}",
                    first + staged + at
                );
            }
            staged += size;
        }
        assert!(device.prefill_ready(first + 1));
        assert_eq!(device.committed(), first + 2);
        let got = banks(&device);
        assert!(
            got.iter().zip(&expected).all(|(a, b)| equal(a, b)),
            "L{i} chunk successors differ from the token path"
        );
        device.close().unwrap();
    }
    println!("gdn_prefill_chunk complete layer={i} first={first} rows=2 split=[2][1,1]");
}

/// Both banks of every managed layer, as they stand after a settled chunk.
///
/// A chunk of `rows` positions from `first` leaves its successor in
/// `bank[(first + rows) % 2]` and the position before it in the other bank, so
/// reading both covers the alternation as well as the state it carries.
fn banks(device: &GdnDevice) -> Vec<Vec<f32>> {
    let d = device.driver;
    let context = device.context;
    device
        .layers
        .iter()
        .flat_map(|layer| {
            // SAFETY: no mutation is queued while this reads a settled bank.
            unsafe {
                scoped(&d, context, || {
                    Ok([get(d, layer.bank[0], BANK)?, get(d, layer.bank[1], BANK)?])
                })
            }
            .unwrap()
        })
        .collect()
}
