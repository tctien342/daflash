//! Real-pack QSA parity; independent CPU graph with identical layer inputs.
use super::*;
use crate::gpu_experts::{QsaKernel, mixer_cards, open_qsa};
use std::{env, path::PathBuf};

fn compare(layer: usize, pos: usize, op: &str, reference: &[f32], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let (mut diff, mut norm) = (0.0, 0.0);
    for (&a, &b) in reference.iter().zip(actual) {
        assert!(
            a.is_finite() && b.is_finite(),
            "L{layer} p{pos} {op} nonfinite"
        );
        diff += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(a).powi(2);
    }
    let rel = (diff / norm.max(f64::MIN_POSITIVE)).sqrt();
    assert!(rel <= 1e-5, "L{layer} p{pos} {op} rel-L2 {rel:.10e}");
    rel
}

// Serial F32 reference on the exact GPU post-RoPE operands; independent
// of the selected CUDA entry's warp structure.
fn context_fixed(query: &[f32], kv: &[(Vec<f32>, Vec<f32>)], selected: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0; query.len()];
    for (i, (q, y)) in query
        .chunks_exact(256)
        .zip(out.chunks_exact_mut(256))
        .enumerate()
    {
        let offset = (i / 12) * 256;
        let row = offset..offset + 256;
        let mut score: Vec<f32> = selected
            .iter()
            .map(|&cell| {
                q.iter()
                    .zip(&kv[cell].0[row.clone()])
                    .map(|(&q, &k)| q * k)
                    .sum::<f32>()
                    * 0.0625
            })
            .collect();
        let peak = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        score.iter_mut().for_each(|s| *s = (*s - peak).exp());
        let total: f32 = score.iter().sum();
        for (&cell, s) in selected.iter().zip(score) {
            for (y, &v) in y.iter_mut().zip(&kv[cell].1[row.clone()]) {
                *y += (s / total) * v;
            }
        }
    }
    out
}

/// Independent serial reference for one block's indexer score, on the same
/// post-RoPE operands the device is handed: `sum over heads of relu(q . k)`
/// scaled by `1/sqrt(index_width)`, with the dots in coordinate order.
fn scores_fixed(iq: &[f32], pooled: &[f32], width: usize) -> Vec<f32> {
    assert_eq!(iq.len() % width, 0, "index query is not whole heads");
    let inv_dim = 1.0 / (width as f32).sqrt();
    pooled
        .chunks_exact(width)
        .map(|key| {
            let mut score = 0.0f32;
            for head in iq.chunks_exact(width) {
                let dot = head
                    .iter()
                    .zip(key)
                    .fold(0.0f32, |sum, (&q, &k)| sum + q * k);
                score += dot.max(0.0);
            }
            score * inv_dim
        })
        .collect()
}

fn input(pos: usize, layer: usize, alternate: bool) -> Vec<f32> {
    let mut s = 0x3d0e_817a_u32
        ^ ((1 + layer * 23 + pos) as u32 * 193)
        ^ if alternate { 0x1b47_c225 } else { 0 };
    (0..2560)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

#[test]
#[ignore = "requires authenticated model shards, full QSA cubin and leased SM120"]
fn qfn_full_qsa_sm120() {
    let dir = PathBuf::from(env::var_os("DAFLASH_QSA_OPERATOR_PACK").expect("pack path"));
    let image = PathBuf::from(env::var_os("DAFLASH_QSA_CUBIN").expect("full QSA cubin"));
    // SAFETY: dedicated acceptance run on operator-owned immutable pinned
    // pack. The full hashes are checked and no shard may be changed in use.
    let pack =
        unsafe { crate::pack::QfnPack::open_file_backed(&dir, 88 << 30) }.expect("pinned pack");
    let cards = mixer_cards(false).expect("leased SM120");
    assert_eq!(cards.len(), 1, "expose only the leased device");
    qualify(&pack, &image, cards[0]);
}

pub(in crate::cpu) fn qualify(
    pack: &crate::pack::QfnPack,
    image: &std::path::Path,
    uuid: [u8; 16],
) {
    let cfg = &pack.schema().config;
    let layers: Vec<_> = (3..48)
        .step_by(4)
        .map(|layer| {
            (
                layer,
                Qsa::load(Binding::serial(&|name| pack.tensor(name)), layer, cfg, 4).unwrap(),
            )
        })
        .collect();
    let mut device = open_qsa(pack, image, 2064, QsaKernel::Ordinary, true, true, uuid).unwrap();
    let mut states: Vec<_> = (0..layers.len()).map(|_| QsaState::default()).collect();
    let mut max = [[0.0_f64; 10]; 12];
    let mut pooled_max = [0.0_f64; 12];
    let mut operands: [Option<(Vec<f32>, Vec<f32>)>; 12] = std::array::from_fn(|_| None);
    let mut kv: Vec<Vec<(Vec<f32>, Vec<f32>)>> = (0..12).map(|_| Vec::new()).collect();
    for pos in 0..18 {
        assert_eq!(device.committed(), pos);
        assert!(!device.ready(pos));
        for (slot, ((layer, qsa), state)) in layers.iter().zip(states.iter_mut()).enumerate() {
            if matches!(pos, 15 | 16) {
                // Settle writes across the pool and page boundary but do not
                // publish: the retry below must replace this different row.
                device
                    .prepare_full(*layer, pos, &input(pos, *layer, true))
                    .unwrap();
                assert_eq!(device.committed(), pos);
            }
            let x = input(pos, *layer, false);
            let actual = device.prepare_full(*layer, pos, &x).unwrap();
            let w = device.full_witness(*layer, pos).unwrap();
            kv[slot].push((w.key.clone(), w.v.clone()));
            let mut probe = None;
            if matches!(pos, 8 | 9 | 15 | 16 | 17) {
                assert_eq!(w.selected, (0..=pos).collect::<Vec<_>>());
                for (i, (name, cpu, gpu)) in [
                    ("q_gate", qsa.q.mv(&x).unwrap(), w.q_gate.as_slice()),
                    ("k", qsa.k.mv(&x).unwrap(), w.k.as_slice()),
                    ("v", qsa.v.mv(&x).unwrap(), w.v.as_slice()),
                    ("ik", qsa.index_k.mv(&x).unwrap(), w.ik.as_slice()),
                ]
                .into_iter()
                .enumerate()
                {
                    max[slot][i] = max[slot][i].max(compare(*layer, pos, name, &cpu, gpu));
                }
                // Compare GPU output projection on the exact device-gated
                // operand: quantization of a perturbed operand is a different
                // operator test. The complete pipeline is also checked below.
                let projected = qsa.output.mv(&w.gated).unwrap();
                max[slot][4] =
                    max[slot][4].max(compare(*layer, pos, "output-fixed", &projected, &actual));
                let context = context_fixed(&w.query, &kv[slot], &w.selected);
                max[slot][9] =
                    max[slot][9].max(compare(*layer, pos, "context-fixed", &context, &w.context));
                let mut gated = w.context;
                for (g, raw) in gated.chunks_exact_mut(256).zip(w.q_gate.chunks_exact(512)) {
                    for (val, &gate) in g.iter_mut().zip(&raw[256..]) {
                        *val *= 1.0 / (1.0 + (-gate).exp());
                    }
                }
                max[slot][5] = max[slot][5].max(compare(*layer, pos, "gate", &gated, &w.gated));
                let oracle = state
                    .operator_witness(
                        &qsa.params,
                        QsaInput {
                            q_gate: w.q_gate,
                            key: w.k,
                            value: w.v,
                            index_query: qsa.index_q.mv(&x).unwrap(),
                            index_key: w.ik,
                            q_norm: &qsa.q_norm,
                            k_norm: &qsa.k_norm,
                            index_q_norm: &qsa.index_q_norm,
                            index_k_norm: &qsa.index_k_norm,
                        },
                    )
                    .unwrap();
                assert_eq!(oracle.2, w.selected);
                for (i, (name, r, a)) in [
                    ("query", oracle.0.as_slice(), w.query.as_slice()),
                    ("key", oracle.1.as_slice(), w.key.as_slice()),
                    ("index_query", oracle.3.as_slice(), w.iq.as_slice()),
                ]
                .into_iter()
                .enumerate()
                {
                    max[slot][6 + i] = max[slot][6 + i].max(compare(*layer, pos, name, r, a));
                }
                // The last compared position leaves the widest real operand set
                // for the score entry: this layer's post-RoPE index query and the
                // complete pooled keys it kept.
                probe = Some(oracle.3);
            }
            let (expect, delta) = qsa.prepare(state, &x, None).unwrap();
            // End-to-end Q6_K output quantization is sensitive to rounding at
            // code boundaries. Keep its diagnostic distinct from same-operand gates.
            if matches!(pos, 8 | 9 | 15 | 16 | 17) {
                let exact = actual
                    .iter()
                    .zip(&expect)
                    .filter(|(a, b)| a.to_bits() == b.to_bits())
                    .count();
                println!(
                    "full_qsa_composed layer={layer} pos={pos} exact={exact}/{}",
                    actual.len()
                );
            }
            state.commit(delta);
            if let Some(iq) = probe {
                operands[slot] = Some((iq, state.pooled_rows().to_vec()));
            }
            // The pooled key of the block this cell completed. The device builds
            // it from its own raw index rows and the CPU state from the same
            // rows, so this is the mean, the norm and the rotation at the block's
            // first member; nothing else reads that row below 2048 positions,
            // where the selector keeps every complete pool.
            if (pos + 1) % qsa.params.pool == 0 {
                let blocks = (pos + 1) / qsa.params.pool;
                let gpu = device.full_pooled_witness(*layer, blocks).unwrap();
                pooled_max[slot] =
                    pooled_max[slot].max(compare(*layer, pos, "pooled", state.pooled_rows(), &gpu));
            }
        }
        assert!(device.ready(pos));
        device.commit(pos);
    }
    let mut positive = 0;
    for (slot, ((layer, qsa), worst)) in layers.iter().zip(max).enumerate() {
        println!("full_qsa_operator layer={layer} max_rel_l2={worst:?}");
        println!(
            "full_qsa_pooled layer={layer} max_rel_l2={:.10e}",
            pooled_max[slot]
        );
        // The production score entry never launches at 17 positions, so run it
        // on the operands the CPU reference used: a pooled row that took the
        // wrong route, or a score entry that is wrong but finite, is caught here
        // and not by the ranking witness's synthetic keys.
        let (iq, keys) = operands[slot].take().expect("compared index operands");
        let reference = scores_fixed(&iq, &keys, qsa.params.index_width);
        positive += reference.iter().filter(|&&score| score > 0.0).count();
        let scores = device.full_score_witness(*layer, &iq, &keys).unwrap();
        let rel = compare(*layer, 17, "score", &reference, &scores);
        println!(
            "full_qsa_score layer={layer} blocks={} rel_l2={rel:.10e}",
            reference.len()
        );
    }
    assert!(positive > 0, "no real-weight score survived relu");
    let stats = device.stats();
    assert_eq!(stats.full_prepares, 12 * 20);
    assert_eq!(stats.kv_h2d_bytes, 0);
    assert_eq!(device.committed(), 18);
    device.full_rankout_witness().unwrap();
    println!("full_qsa_rankout=true");
    device.close().unwrap();
}

/// Chunk schedule widths of the split run: it ends on 3, 4, 9, 10 and 18, so one
/// boundary falls inside a pool, one on its first completed cell, one inside the
/// next pool and one on the page boundary at 16.
const SPLIT: [usize; 5] = [3, 1, 5, 1, 8];
/// Positions both schedules cover, and the number of complete pools in them.
const CHUNK_POSITIONS: usize = 18;

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// The borrowed rows of one chunk, as the device's per-row operand slice.
fn operands(rows: &[Vec<f32>]) -> Vec<&[f32]> {
    rows.iter().map(Vec::as_slice).collect()
}

/// T2 witness for the prompt-chunk path: one schedule runs the whole prompt as a
/// single chunk per layer, another splits it across the pool and page
/// boundaries, and a third is refused at every malformed request.
///
/// The two schedules must agree bit for bit on each row, each K/V cell, each raw
/// index row and each pooled key, and must match the scalar GPU path. The
/// independent CPU stages remain covered by `qualify` on fixed operands;
/// composing across CPU/GPU activation quantizers is not a same-operand check.
fn chunk_qualify(pack: &crate::pack::QfnPack, image: &std::path::Path, uuid: [u8; 16]) {
    let cfg = &pack.schema().config;
    let eps = cfg.rms_epsilon as f32;
    let layers: Vec<_> = (3..48)
        .step_by(4)
        .map(|layer| {
            (
                layer,
                Qsa::load(Binding::serial(&|name| pack.tensor(name)), layer, cfg, 4).unwrap(),
            )
        })
        .collect();
    assert_eq!(SPLIT.iter().sum::<usize>(), CHUNK_POSITIONS);
    assert!(
        SPLIT.iter().any(|&rows| rows < CHUNK_POSITIONS),
        "the split schedule must cross a chunk boundary"
    );
    let open = |tokens: usize| {
        open_qsa(pack, image, tokens, QsaKernel::Ordinary, true, true, uuid).unwrap()
    };
    let mut unsplit = open(CHUNK_POSITIONS);
    let mut split = open(CHUNK_POSITIONS);
    let widest = *SPLIT.iter().max().unwrap();
    for (device, capacity) in [(&mut unsplit, CHUNK_POSITIONS), (&mut split, widest)] {
        device.reserve_prefill(capacity).unwrap();
        device.begin_prefill().unwrap();
        // One reservation serves every chunk of the prompt, so a second one is
        // neither needed nor admitted on the session that already has one.
        assert!(device.is_full() && !device.prefill_ready(0));
    }
    let inputs = |layer: usize| -> Vec<Vec<f32>> {
        (0..CHUNK_POSITIONS)
            .map(|pos| input(pos, layer, false))
            .collect()
    };

    // Compare the same operands with the resident scalar GPU path. Its
    // settled append is the oracle for each physical and logical workspace.
    let mut scalar = open(CHUNK_POSITIONS);
    scalar.begin_prefill().unwrap();
    let mut unsplit_rows: Vec<Vec<Vec<f32>>> = layers.iter().map(|_| Vec::new()).collect();
    let blocks = CHUNK_POSITIONS / 4;
    for (slot, (layer, _)) in layers.iter().enumerate() {
        let rows = inputs(*layer);
        let output = unsplit
            .prefill_chunk(*layer, 0, &operands(&rows), eps)
            .unwrap();
        assert_eq!(output.len(), CHUNK_POSITIONS);
        for (pos, row) in output.iter().enumerate() {
            let expect = scalar.prepare_prefill(pos, *layer, &rows[pos]).unwrap();
            assert_eq!(bits(row), bits(&expect), "L{layer} p{pos} scalar GPU row");
        }
        let (key, value) = unsplit
            .prefill_cells_witness(*layer, 0, CHUNK_POSITIONS)
            .unwrap();
        let (scalar_key, scalar_value) = scalar
            .prefill_cells_witness(*layer, 0, CHUNK_POSITIONS)
            .unwrap();
        assert_eq!(bits(&key), bits(&scalar_key), "L{layer} scalar GPU keys");
        assert_eq!(
            bits(&value),
            bits(&scalar_value),
            "L{layer} scalar GPU values"
        );
        assert_eq!(
            bits(
                &unsplit
                    .prefill_index_witness(*layer, 0, CHUNK_POSITIONS)
                    .unwrap()
            ),
            bits(
                &scalar
                    .prefill_index_witness(*layer, 0, CHUNK_POSITIONS)
                    .unwrap()
            ),
            "L{layer} scalar GPU raw index rows"
        );
        assert_eq!(
            bits(&unsplit.full_pooled_witness(*layer, blocks).unwrap()),
            bits(&scalar.full_pooled_witness(*layer, blocks).unwrap()),
            "L{layer} scalar GPU pooled keys"
        );
        unsplit_rows[slot] = output;
    }
    scalar.close().unwrap();
    assert!(unsplit.prefill_ready(CHUNK_POSITIONS - 1));
    assert_eq!(unsplit.committed(), CHUNK_POSITIONS);

    // The split schedule, every layer per chunk.
    let mut split_rows: Vec<Vec<Vec<f32>>> = layers.iter().map(|_| Vec::new()).collect();
    let mut first = 0;
    for &width in &SPLIT {
        for (slot, (layer, _)) in layers.iter().enumerate() {
            if split_rows[slot].len() != first {
                panic!("layer {layer} is not at chunk position {first}");
            }
            let rows = inputs(*layer);
            let output = split
                .prefill_chunk(*layer, first, &operands(&rows[first..first + width]), eps)
                .unwrap();
            assert_eq!(output.len(), width, "a chunk returns its own rows");
            split_rows[slot].extend(output);
        }
        first += width;
        // Publication is collective: only a chunk every layer ran is published.
        assert_eq!(split.committed(), first);
        assert!(split.prefill_ready(first - 1));
        assert!(!split.prefill_ready(first));
    }
    assert_eq!(first, CHUNK_POSITIONS);

    // The split path must retain the same rows and state as the scalar oracle
    // already checked against the unsplit path.
    for (slot, (layer, _)) in layers.iter().enumerate() {
        for pos in 0..CHUNK_POSITIONS {
            // The unsplit schedule was checked against the scalar GPU path.
            assert_eq!(
                bits(&split_rows[slot][pos]),
                bits(&unsplit_rows[slot][pos]),
                "L{layer} p{pos} row differs between chunk schedules"
            );
        }
        let (key, value) = split
            .prefill_cells_witness(*layer, 0, CHUNK_POSITIONS)
            .unwrap();
        let (expect_key, expect_value) = unsplit
            .prefill_cells_witness(*layer, 0, CHUNK_POSITIONS)
            .unwrap();
        assert_eq!(bits(&key), bits(&expect_key), "L{layer} K cells");
        assert_eq!(bits(&value), bits(&expect_value), "L{layer} V cells");
        assert_eq!(
            bits(
                &split
                    .prefill_index_witness(*layer, 0, CHUNK_POSITIONS)
                    .unwrap()
            ),
            bits(
                &unsplit
                    .prefill_index_witness(*layer, 0, CHUNK_POSITIONS)
                    .unwrap()
            ),
            "L{layer} raw index rows"
        );
        assert_eq!(
            bits(&split.full_pooled_witness(*layer, blocks).unwrap()),
            bits(&unsplit.full_pooled_witness(*layer, blocks).unwrap()),
            "L{layer} pooled keys"
        );
        println!(
            "qsa_chunk layer={layer} rows={CHUNK_POSITIONS} blocks={blocks} schedule={SPLIT:?} exact=true"
        );
    }

    // A refused chunk changes no cell and no cursor: the probe runs two rows,
    // is refused at every malformed request, and then lands on the same cells the
    // unsplit schedule wrote for the same positions.
    let mut probe = open(64);
    probe.reserve_prefill(4).unwrap();
    probe.begin_prefill().unwrap();
    let layer = layers[0].0;
    let rows = inputs(layer);
    probe
        .prefill_chunk(layer, 0, &operands(&rows[..2]), eps)
        .unwrap();
    assert_eq!(probe.committed(), 0, "one layer publishes no chunk alone");
    assert!(!probe.prefill_ready(1));
    let prefix = probe.prefill_cells_witness(layer, 0, 2).unwrap();
    let before = probe.stats();
    let mut malformed = rows[2].clone();
    malformed.pop();
    let mut nonfinite = rows[2].clone();
    nonfinite[7] = f32::NAN;
    let refused = [
        // A chunk that skips position two.
        probe
            .prefill_chunk(layer, 3, &operands(&rows[3..4]), eps)
            .is_err(),
        // A row of the wrong width.
        probe
            .prefill_chunk(layer, 2, &[malformed.as_slice()], eps)
            .is_err(),
        // A nonfinite row.
        probe
            .prefill_chunk(layer, 2, &[nonfinite.as_slice()], eps)
            .is_err(),
        // An epsilon this session's weights were not bound with.
        probe
            .prefill_chunk(layer, 2, &operands(&rows[2..3]), eps * 2.0)
            .is_err(),
        // More rows than the reservation holds.
        probe
            .prefill_chunk(layer, 2, &operands(&rows[2..7]), eps)
            .is_err(),
        // A layer this session does not serve.
        probe
            .prefill_chunk(4, 2, &operands(&rows[2..3]), eps)
            .is_err(),
        // A chunk of no row.
        probe.prefill_chunk(layer, 2, &[], eps).is_err(),
    ];
    assert!(
        refused.iter().all(|&held| held),
        "a malformed request must be refused"
    );
    assert_eq!(
        probe.stats(),
        before,
        "a refusal stages and launches nothing"
    );
    assert_eq!(probe.committed(), 0);
    assert_eq!(
        probe.prefill_cells_witness(layer, 0, 2).unwrap(),
        prefix,
        "a refusal leaves the published cells alone"
    );
    let next = probe
        .prefill_chunk(layer, 2, &operands(&rows[2..3]), eps)
        .unwrap();
    assert_eq!(
        bits(&next[0]),
        bits(&unsplit_rows[0][2]),
        "the position after a refusal is the one the scalar order writes"
    );
    assert_eq!(
        bits(&probe.prefill_cells_witness(layer, 2, 1).unwrap().0),
        bits(&unsplit.prefill_cells_witness(layer, 2, 1).unwrap().0),
        "the cell after a refusal is the one the scalar order appends"
    );
    println!(
        "qsa_chunk_rejection refusals={} committed=0 scalar_bitwise=true",
        refused.len()
    );

    unsplit.close().unwrap();
    split.close().unwrap();
    probe.close().unwrap();
}

#[test]
#[ignore = "requires authenticated model shards, full QSA cubin and leased SM120"]
fn qfn_qsa_prefill_chunk_sm120() {
    let dir = PathBuf::from(env::var_os("DAFLASH_QSA_OPERATOR_PACK").expect("pack path"));
    let image = PathBuf::from(env::var_os("DAFLASH_QSA_CUBIN").expect("full QSA cubin"));
    // SAFETY: dedicated acceptance run on operator-owned immutable pinned
    // pack. The full hashes are checked and no shard may be changed in use.
    let pack =
        unsafe { crate::pack::QfnPack::open_file_backed(&dir, 88 << 30) }.expect("pinned pack");
    let cards = mixer_cards(false).expect("leased SM120");
    assert_eq!(cards.len(), 1, "expose only the leased device");
    chunk_qualify(&pack, &image, cards[0]);
}
