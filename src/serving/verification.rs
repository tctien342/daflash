//! DEC-02/03/05, SLT-03/04: charged, slot-local greedy materialization fixture.

use super::session::{OwnedCpuSession, reduced::ReducedAdmission};
use crate::{
    cpu::{greedy, next_step_state_bytes, tests as fixtures},
    decode::{Candidate, Extra, GreedyRow, Limits, Proposal, Window, verify_greedy},
    model::Attention,
    scheduler::CpuByteBudget,
    slots::{SlotCancelled, SlotEvent, SlotPool, SlotWriter, SubmitError},
};
use std::{
    sync::{
        Arc,
        mpsc::{RecvTimeoutError, sync_channel},
    },
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);
const PROMPT: [u32; 3] = [0, 2, 0];
const OUTPUT_LIMIT: usize = 2;
const VOCAB: usize = 3;

#[derive(Debug, PartialEq, Eq)]
struct Materialized {
    id: u32,
    position: u64,
    next_logits: [u32; VOCAB],
}

impl Materialized {
    fn new(id: u32, cpu: &OwnedCpuSession, logits: &[f32]) -> Self {
        let logits: &[f32; VOCAB] = logits.try_into().unwrap();
        Self {
            id,
            position: cpu.position(),
            next_logits: logits.map(f32::to_bits),
        }
    }
}

#[derive(Debug)]
enum End {
    Length(usize),
    Detached,
}

type Writer = SlotWriter<Materialized, End>;

fn materialize(
    slot: &mut Writer,
    mut cpu: OwnedCpuSession,
    id: u32,
    usage: &mut usize,
    before_publish: impl FnOnce(u64),
) -> Result<OwnedCpuSession, SlotCancelled> {
    let logits = slot.step(|| cpu.step(id))?.unwrap();
    let delta = Materialized::new(id, &cpu, &logits);
    before_publish(delta.position);
    // `cpu` and its permit remain unique. Commit enqueues, not ACKs. If the
    // enqueue fails, drop the advanced graph rather than returning it for retry.
    slot.commit(delta)?;
    *usage += 1;
    Ok(cpu)
}

fn bind_and_prefill(slot: &mut Writer, admission: ReducedAdmission) -> (OwnedCpuSession, Vec<f32>) {
    let mut cpu = slot.step(|| admission.bind()).unwrap().unwrap();
    let row = PROMPT
        .into_iter()
        .map(|id| slot.step(|| cpu.step(id)).unwrap().unwrap())
        .last()
        .unwrap();
    (cpu, row)
}

#[test]
fn accepted_prefix_and_correction_publish_only_after_materialization() {
    verify_window(false);
}

#[test]
fn detach_after_target_step_discards_correction_and_owner() {
    verify_window(true);
}

fn verify_window(detach: bool) {
    let mut cfg = fixtures::fixture_config();
    cfg.context_length = 8;
    cfg.qsa.indexer_top_k = 3;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 3,
    };
    assert_eq!(cfg.vocab_size, VOCAB as u64);
    let weights = Arc::new(fixtures::fixture_weights(&cfg));
    let required = std::array::from_fn::<_, { PROMPT.len() + OUTPUT_LIMIT }, _>(|pos| {
        next_step_state_bytes(&cfg, pos as u64).unwrap()
    });
    let peak = |num_steps| *required[..num_steps].iter().max().unwrap();
    let output_peak = peak(PROMPT.len() + OUTPUT_LIMIT);
    let branch_peak = peak(PROMPT.len() + 1);
    let both_prefilled_and_branch_stepped = peak(PROMPT.len()) + branch_peak;
    assert!(output_peak > branch_peak);

    // Independent target-only execution. Neither the verifier nor the slot's
    // materializer gets to supply the reference decisions or successor rows.
    let replay_budget = CpuByteBudget::new(output_peak);
    let mut replay = ReducedAdmission::reserve(cfg, weights.clone(), &replay_budget)
        .unwrap()
        .bind()
        .unwrap();
    let mut row = PROMPT
        .into_iter()
        .map(|id| replay.step(id).unwrap())
        .last()
        .unwrap();
    let expected: [Materialized; OUTPUT_LIMIT] = std::array::from_fn(|_| {
        let id = greedy(&row).unwrap();
        row = replay.step(id).unwrap();
        Materialized::new(id, &replay, &row)
    });
    assert_eq!(replay_budget.used_bytes(), output_peak);
    drop(replay);
    assert_eq!(replay_budget.used_bytes(), 0);
    let wrong = (0..VOCAB as u32)
        .find(|&id| expected.iter().all(|step| step.id != id))
        .unwrap();
    let draft = [expected[0].id, wrong]; // Teacher-forced IDs, not a drafter.
    let context = cfg.context_length as usize;

    let budget = CpuByteBudget::new(both_prefilled_and_branch_stepped);
    let live = ReducedAdmission::reserve(cfg, weights.clone(), &budget).unwrap();
    let pool = SlotPool::new(1, 1);
    let (prepared, at_publish) = sync_channel(1);
    let (allow_publish, publish_gate) = sync_channel(1);
    let (finished, outcome) = sync_channel(1);
    let mut receiver = pool
        .try_submit({
            let budget = budget.clone();
            move |slot| {
                let (cpu, row0) = bind_and_prefill(slot, live);
                // Rebind and replay into separate charged storage; do not copy
                // the live frontier. Only row 1 needs a proposed ID consumed.
                let branch = ReducedAdmission::reserve(cfg, weights, &budget).unwrap();
                let (mut branch, branch_row0) = bind_and_prefill(slot, branch);
                assert_eq!(row0, branch_row0);
                let row1 = slot.step(|| branch.step(draft[0])).unwrap().unwrap();
                assert_eq!(budget.used_bytes(), both_prefilled_and_branch_stepped);
                drop(branch);
                assert_ne!(row0, row1);
                let rows = [&row0, &row1];
                let proposals: [_; OUTPUT_LIMIT] = std::array::from_fn(|i| Proposal {
                    id: draft[i],
                    row: GreedyRow {
                        logits: rows[i],
                        allowed: None,
                    },
                });
                let candidate = verify_greedy(
                    Window {
                        vocab: VOCAB,
                        limits: Limits {
                            context: context - cpu.position() as usize,
                            output: OUTPUT_LIMIT,
                            credit: OUTPUT_LIMIT, // Token-window limit, not channel credit.
                            phase: OUTPUT_LIMIT,
                        },
                        eos: &[],
                        phase_boundary: None,
                    },
                    &proposals,
                    None,
                )
                .unwrap();
                let Candidate {
                    accepted: 1,
                    extra: Some(Extra::Correction(correction)),
                    stop: None,
                } = candidate
                else {
                    panic!("expected one accepted token and a correction: {candidate:?}");
                };
                let mut usage = 0;
                let cpu = materialize(slot, cpu, draft[0], &mut usage, |_| {}).unwrap();
                let result = materialize(slot, cpu, correction, &mut usage, |position| {
                    // This is a test-only signal after the CPU step retires,
                    // not a slot event or an exported continuation.
                    prepared.try_send(position).unwrap();
                    publish_gate.recv_timeout(WAIT).unwrap();
                });
                let end = match result {
                    Ok(cpu) => {
                        drop(cpu);
                        End::Length(usage)
                    }
                    Err(SlotCancelled) => {
                        assert_eq!(
                            slot.step::<()>(|| panic!("detached epoch granted more work")),
                            Err(SlotCancelled)
                        );
                        End::Detached
                    }
                };
                finished.try_send((usage, budget.used_bytes())).unwrap();
                end
            }
        })
        .unwrap();

    let [first, second] = expected;
    let SlotEvent::Delta(actual) = receiver.recv_timeout(WAIT).unwrap() else {
        panic!("expected accepted prefix before the terminal");
    };
    assert_eq!(actual, first);
    // A delivery still occupies the single credit until ACK.
    assert_eq!(budget.used_bytes(), branch_peak);
    receiver.ack();
    assert_eq!(at_publish.recv_timeout(WAIT).unwrap(), second.position);
    assert_eq!(budget.used_bytes(), output_peak);
    assert!(matches!(
        receiver.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Timeout)
    ));
    if detach {
        receiver.cancel();
        assert!(matches!(
            pool.try_submit(|_| End::Detached),
            Err(SubmitError::Full)
        ));
    }
    allow_publish.try_send(()).unwrap();
    assert_eq!(
        outcome.recv_timeout(WAIT).unwrap(),
        (if detach { 1 } else { 2 }, 0)
    );
    if !detach {
        let SlotEvent::Delta(actual) = receiver.recv_timeout(WAIT).unwrap() else {
            panic!("expected target correction before the terminal");
        };
        assert_eq!(actual, second);
        assert!(matches!(
            receiver.recv_timeout(Duration::ZERO),
            Err(RecvTimeoutError::Timeout)
        ));
        receiver.ack();
        assert!(matches!(
            receiver.recv_timeout(WAIT),
            Ok(SlotEvent::End(End::Length(OUTPUT_LIMIT)))
        ));
        receiver.ack();
    }
    assert!(matches!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    ));
}
