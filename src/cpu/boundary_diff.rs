//! DEV-02 / KER-04: compare selected boundaries of one reduced QfnCpu step offline.
//!
//! The test-linked recorder is caller-owned and never observes a release step. A result
//! identifies the first *captured* boundary outside tolerance, not the first faulty op.

use super::{Attention, QfnCpu, tests};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Embedding,
    LayerResidual(usize),
    PleResidual(usize),
    HeadInput,
    Logits,
}

const SCHEMA: [(Stage, usize); 7] = [
    (Stage::Embedding, 32),
    (Stage::LayerResidual(0), 32),
    (Stage::PleResidual(1), 32),
    (Stage::LayerResidual(1), 32),
    (Stage::LayerResidual(3), 32),
    (Stage::HeadInput, 16),
    (Stage::Logits, 3),
];
const ABS_TOL: f64 = 1e-4;
const REL_TOL: f64 = 2e-4;
const PLE_LANE: usize = 0;
const PLE_DELTA: f32 = 0.125;

#[derive(Clone)]
struct Row {
    stage: Stage,
    values: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Capture {
    rows: Vec<Row>,
    perturb_ple: bool,
}

impl Capture {
    pub(super) fn record(&mut self, stage: Stage, values: &[f32]) {
        let Some((_, width)) = SCHEMA.iter().find(|&&(s, _)| s == stage) else {
            return; // Other layer residuals are outside this diagnostic's scope.
        };
        assert!(
            self.rows.len() < SCHEMA.len(),
            "too many captured boundaries"
        );
        assert_eq!(values.len(), *width, "unexpected width at {stage:?}");
        self.rows.push(Row {
            stage,
            values: values.to_vec(),
        });
    }

    pub(super) fn after_ple(&mut self, layer: usize, residual: &mut [f32]) {
        let stage = Stage::PleResidual(layer);
        if self.perturb_ple && stage == Stage::PleResidual(1) {
            // This residual feeds the next real operator; do not only edit the saved row.
            residual[PLE_LANE] += PLE_DELTA;
        }
        self.record(stage, residual);
    }
}

#[derive(Debug, PartialEq)]
struct Divergence {
    stage: Stage,
    lane: usize,
    reference: f32,
    candidate: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TraceIssue {
    Count(usize),
    Stage { index: usize, actual: Stage },
    Width { stage: Stage, actual: usize },
    NonFinite { stage: Stage, lane: usize },
}

#[derive(Debug, PartialEq, Eq)]
enum InvalidTrace {
    Reference(TraceIssue),
    Candidate(TraceIssue),
}

fn validate(rows: &[Row]) -> Result<(), TraceIssue> {
    if rows.len() != SCHEMA.len() {
        return Err(TraceIssue::Count(rows.len()));
    }
    for (index, (row, (stage, width))) in rows.iter().zip(SCHEMA).enumerate() {
        if row.stage != stage {
            return Err(TraceIssue::Stage {
                index,
                actual: row.stage,
            });
        }
        if row.values.len() != width {
            return Err(TraceIssue::Width {
                stage,
                actual: row.values.len(),
            });
        }
        if let Some(lane) = row.values.iter().position(|x| !x.is_finite()) {
            return Err(TraceIssue::NonFinite { stage, lane });
        }
    }
    Ok(())
}

fn compare(reference: &[Row], candidate: &[Row]) -> Result<Option<Divergence>, InvalidTrace> {
    // A malformed later row must not masquerade as a valid earlier divergence.
    validate(reference).map_err(InvalidTrace::Reference)?;
    validate(candidate).map_err(InvalidTrace::Candidate)?;
    for (a, b) in reference.iter().zip(candidate) {
        for (lane, (&reference, &candidate)) in a.values.iter().zip(&b.values).enumerate() {
            // Widen before subtraction so two large finite f32 values cannot overflow.
            let error = (f64::from(candidate) - f64::from(reference)).abs();
            if error > ABS_TOL + REL_TOL * f64::from(reference).abs() {
                return Ok(Some(Divergence {
                    stage: a.stage,
                    lane,
                    reference,
                    candidate,
                }));
            }
        }
    }
    Ok(None)
}

const TOKENS: [u32; 6] = [0, 2, 0, 2, 1, 0];
const CAPTURE_AT: usize = 3;

fn with_fixture<R>(run: impl FnOnce([QfnCpu<'_>; 2]) -> R) -> R {
    let mut cfg = tests::fixture_config();
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 2,
    };
    cfg.context_length = TOKENS.len() as u64;
    let shard = tests::fixture_weights(&cfg);
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    // Each executor has independent state, but reads the same mapped weights.
    run(std::array::from_fn(|_| {
        QfnCpu::bind(&cfg, native.info(), &source).unwrap()
    }))
}

fn observe(cpu: &mut QfnCpu<'_>, perturb_ple: bool) -> (Capture, Vec<f32>) {
    assert_eq!(cpu.position(), CAPTURE_AT as u64);
    let mut capture = Capture {
        perturb_ple,
        ..Capture::default()
    };
    let pending = cpu
        .prepare_graph_step(TOKENS[CAPTURE_AT], Some(&mut capture))
        .unwrap();
    (capture, cpu.commit_step(pending))
}

fn observed_rows(perturb_second: bool) -> [Vec<Row>; 2] {
    with_fixture(|[reference, candidate]| {
        let run = |mut cpu: QfnCpu<'_>, perturb| {
            for &id in &TOKENS[..CAPTURE_AT] {
                cpu.step(id).unwrap();
            }
            observe(&mut cpu, perturb).0.rows
        };
        [run(reference, false), run(candidate, perturb_second)]
    })
}

#[test]
fn unchanged_control_matches_independent_trace_and_ordinary_step() {
    let [reference, candidate] = observed_rows(false);
    assert_eq!(compare(&reference, &candidate), Ok(None));

    with_fixture(|[mut traced, mut ordinary]| {
        let frontier = |cpu: &QfnCpu<'_>| {
            let super::LayerState::Qsa(qsa) = &cpu.frontier.layers[3] else {
                panic!("fixture QSA layer missing");
            };
            (
                cpu.position(),
                cpu.committed_state_bytes(),
                qsa.logical_f32_lengths(),
            )
        };
        // Check the committed frontier and two ordinary continuation steps.
        for (pos, id) in TOKENS.into_iter().enumerate() {
            let expected = ordinary.step(id).unwrap();
            let output = if pos == CAPTURE_AT {
                let (trace, row) = observe(&mut traced, false);
                assert_eq!(trace.rows.last().unwrap().values, expected);
                row
            } else {
                traced.step(id).unwrap()
            };
            assert!(
                output
                    .into_iter()
                    .map(f32::to_bits)
                    .eq(expected.into_iter().map(f32::to_bits))
            );
            assert_eq!(frontier(&traced), frontier(&ordinary));
            assert_eq!(traced.position(), pos as u64 + 1);
            if pos == CAPTURE_AT {
                assert_eq!(frontier(&traced).2, [8, 8, 4, 0]); // Pool completion.
            }
        }
    });
}

#[test]
fn seeded_ple_perturbation_reports_first_captured_boundary() {
    let [reference, candidate] = observed_rows(true);
    let first = compare(&reference, &candidate).unwrap().unwrap();
    assert_eq!((first.stage, first.lane), (Stage::PleResidual(1), PLE_LANE));
    assert_eq!(first.candidate, first.reference + PLE_DELTA);
    for (a, b) in reference[..2].iter().zip(&candidate) {
        assert!(
            a.values
                .iter()
                .map(|x| x.to_bits())
                .eq(b.values.iter().map(|x| x.to_bits()))
        );
    }
    assert_eq!(reference[2].values[1..], candidate[2].values[1..]);
    assert_ne!(reference[3].values, candidate[3].values); // The next real layer saw the change.
    println!("position {CAPTURE_AT}: first captured divergence {first:?}");
}

#[test]
fn rejects_shifted_and_missing_identities() {
    let [mut reference, mut candidate] = observed_rows(false);
    candidate.swap(1, 2); // Same widths: positional value-only comparison is insufficient.
    assert_eq!(
        compare(&reference, &candidate),
        Err(InvalidTrace::Candidate(TraceIssue::Stage {
            index: 1,
            actual: Stage::PleResidual(1),
        }))
    );
    candidate.swap(1, 2);
    candidate[2].stage = Stage::LayerResidual(0); // Duplicate identity at the same width.
    assert_eq!(
        compare(&reference, &candidate),
        Err(InvalidTrace::Candidate(TraceIssue::Stage {
            index: 2,
            actual: Stage::LayerResidual(0),
        }))
    );
    candidate.remove(2);
    assert_eq!(
        compare(&reference, &candidate),
        Err(InvalidTrace::Candidate(TraceIssue::Count(6)))
    );
    reference.remove(2); // Agreement between incomplete traces is not success.
    assert_eq!(
        compare(&reference, &candidate),
        Err(InvalidTrace::Reference(TraceIssue::Count(6)))
    );
}

#[test]
fn rejects_bad_width_and_non_finite_even_after_an_early_difference() {
    let [mut reference, mut candidate] = observed_rows(true);
    let last = candidate.last_mut().unwrap();
    let value = last.values.pop().unwrap();
    let bad_width = InvalidTrace::Candidate(TraceIssue::Width {
        stage: Stage::Logits,
        actual: 2,
    });
    assert_eq!(compare(&reference, &candidate), Err(bad_width));
    candidate.last_mut().unwrap().values.push(value);
    candidate.last_mut().unwrap().values[2] = f32::NAN;
    let bad_value = TraceIssue::NonFinite {
        stage: Stage::Logits,
        lane: 2,
    };
    assert_eq!(
        compare(&reference, &candidate),
        Err(InvalidTrace::Candidate(bad_value))
    );
    reference.last_mut().unwrap().values[2] = f32::INFINITY;
    assert_eq!(
        compare(&reference, &candidate),
        Err(InvalidTrace::Reference(bad_value))
    );
}

#[test]
fn uses_fixed_absolute_floor_and_reference_relative_tolerance() {
    // Hand-built rows exercise the comparator only, not the graph or numeric parity.
    let mut reference: Vec<_> = SCHEMA
        .into_iter()
        .map(|(stage, width)| Row {
            stage,
            values: vec![0.0; width],
        })
        .collect();
    reference[0].values[1] = -10.0;
    let mut candidate = reference.clone();
    candidate[0].values[..2].copy_from_slice(&[0.000_09, -9.998]);
    assert_eq!(compare(&reference, &candidate), Ok(None));
    candidate[0].values[1] = -9.997;
    assert_eq!(compare(&reference, &candidate).unwrap().unwrap().lane, 1);
    candidate[0].values[0] = 0.000_11;
    assert_eq!(compare(&reference, &candidate).unwrap().unwrap().lane, 0);
}
