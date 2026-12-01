//! Same-actor live CPU handoff on one engine ledger (SCH-03/06, SLT-03/04, CAC-03/04).
use super::{CpuError, QfnCpu, greedy, next_step_state_bytes, tests};
use crate::{
    loader::VerifiedShard,
    model::{Attention, QfnConfig},
    scheduler::{CpuByteAdmissionError, CpuByteBudget},
    serving::session::{OwnedCpuSession, SessionError, reduced::ReducedAdmission},
    slots::{SlotEvent, SlotPool},
};
use std::{
    sync::{Arc, mpsc::sync_channel},
    thread,
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);
const PREFIX: [u32; 4] = [0, 2, 0, 2];
const SUFFIX_PROMPT: u32 = 0;
const DECODE_STEPS: usize = 3;

pub(crate) fn bind_reduced<'a>(
    cfg: &'a QfnConfig,
    shard: &VerifiedShard,
) -> Result<QfnCpu<'a>, CpuError> {
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").expect("fixture PLE table");
    QfnCpu::bind(cfg, native.info(), &source)
}

fn config() -> QfnConfig {
    let mut cfg = tests::fixture_config();
    cfg.context_length = (PREFIX.len() + 1 + DECODE_STEPS) as u64;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 4,
    };
    cfg.qsa.indexer_top_k = 4;
    cfg
}

#[test]
fn charged_cpu_handoff_keeps_bytes_without_a_slot_and_resumes_bitwise() {
    let cfg = config();
    let costs: Vec<_> = (0..cfg.context_length)
        .map(|pos| next_step_state_bytes(&cfg, pos).unwrap())
        .collect();
    // The peak dips on the step after completing the first pool. The charge must not shrink.
    assert_eq!(costs, [6564, 6588, 6612, 6644, 6636, 6660, 6684, 6716]);
    let first = costs[0];
    let parked = costs[PREFIX.len() - 1];
    let cap = *costs.iter().max().unwrap();
    let budget = CpuByteBudget::new(cap);
    let pool = SlotPool::<(), ()>::new(1, 1);
    let (pass_session, receive_session) = sync_channel::<OwnedCpuSession>(1);
    let mut source_slot = {
        let source_cfg = config();
        let source_weights = Arc::new(tests::fixture_weights(&source_cfg));
        let weak_source = Arc::downgrade(&source_weights);
        let admission = ReducedAdmission::reserve(source_cfg, source_weights, &budget).unwrap();
        assert_eq!(budget.used_bytes(), first);
        pool.try_submit(move |slot| {
            let owned = admission
                .with_bound(|mut cpu| {
                    for id in PREFIX {
                        slot.step(|| cpu.step(id)).unwrap().unwrap();
                    }
                    assert_eq!(cpu.position(), PREFIX.len() as u64);
                    cpu.into_owned()
                })
                .unwrap();
            // Send only the active backend and its reservation, not prompt/output/logits.
            assert!(weak_source.upgrade().is_none());
            pass_session.send(owned).unwrap();
        })
        .unwrap()
    };
    let owned = receive_session.recv_timeout(WAIT).expect("source handoff");
    assert_eq!(source_slot.recv_timeout(WAIT).unwrap(), SlotEvent::End(()));
    source_slot.ack();

    let (ready, worker_ready) = sync_channel(1);
    let (advance, can_advance) = sync_channel(1);
    let (checked, growth_checked) = sync_channel(1);
    let (retry, can_retry) = sync_channel(1);
    let worker = thread::spawn({
        let budget = budget.clone();
        move || {
            let mut cpu = owned;
            assert_eq!(cpu.position(), PREFIX.len() as u64);
            // GDN: 47 × 16 floats; PLE: 3 × 32 floats + 2 IDs; QSA: 16 KV + 2 pooled floats.
            assert_eq!(cpu.committed_state_bytes(), 4 * (47 * 16 + 3 * 32 + 2 + 18));
            ready.send(()).unwrap();
            can_advance
                .recv_timeout(WAIT)
                .expect("advance retained session");
            let mut logits = cpu.step(SUFFIX_PROMPT).unwrap();
            let id = greedy(&logits).unwrap();
            let before = cpu.committed_state_bytes();
            assert_eq!(cpu.position(), PREFIX.len() as u64 + 1);
            assert!(
                matches!(cpu.step(id), Err(SessionError::Budget(CpuByteAdmissionError::Full {
                additional_bytes, available_bytes: 0,
            })) if additional_bytes == costs[PREFIX.len() + 1] - parked)
            );
            assert_eq!(cpu.position(), PREFIX.len() as u64 + 1);
            assert_eq!(cpu.committed_state_bytes(), before);
            assert_eq!(budget.used_bytes(), cap);
            checked.send(()).unwrap();
            can_retry.recv_timeout(WAIT).expect("release peer pressure");
            assert_eq!(
                budget.used_bytes(),
                parked,
                "the lower-peak step did not shrink the charge"
            );
            let mut observed = vec![(SUFFIX_PROMPT, logits.clone())];
            let mut high = parked;
            for _ in 0..DECODE_STEPS {
                high = high.max(costs[cpu.position() as usize]);
                let id = greedy(&logits).unwrap();
                logits = cpu.step(id).unwrap();
                assert_eq!(budget.used_bytes(), high);
                observed.push((id, logits.clone()));
            }
            assert_eq!(cpu.position(), cfg.context_length);
            drop(cpu);
            observed
        }
    });

    worker_ready
        .recv_timeout(WAIT)
        .expect("fresh unscoped worker has the session");
    let mut spare = pool
        .try_submit(|_| ())
        .expect("slot is free while the new worker holds state");
    assert_eq!(spare.recv_timeout(WAIT).unwrap(), SlotEvent::End(()));
    spare.ack();
    assert_eq!(budget.used_bytes(), parked);
    let control_weights = Arc::new(tests::fixture_weights(&cfg));
    assert!(matches!(
        ReducedAdmission::reserve(cfg, Arc::clone(&control_weights), &budget),
        Err(SessionError::Budget(CpuByteAdmissionError::Full { additional_bytes, available_bytes }))
            if additional_bytes == first && available_bytes == cap - parked
    ));
    let competing_charge = budget.try_reserve(cap - parked).unwrap();
    advance.send(()).unwrap();
    growth_checked
        .recv_timeout(WAIT)
        .expect("growth denial checked");
    drop(competing_charge);
    retry.send(()).unwrap();
    let observed = worker.join().unwrap();
    assert_eq!(budget.used_bytes(), 0);
    let readmitted = ReducedAdmission::reserve(cfg, Arc::clone(&control_weights), &budget).unwrap();
    assert_eq!(budget.used_bytes(), first);
    drop(readmitted);
    assert_eq!(budget.used_bytes(), 0);

    let mut control = bind_reduced(&cfg, &control_weights).unwrap();
    for id in PREFIX {
        control.step(id).unwrap();
    }
    let mut expected_id = SUFFIX_PROMPT;
    for (id, actual) in observed {
        assert_eq!(id, expected_id);
        let expected = control.step(id).unwrap();
        assert_eq!(actual.len(), cfg.vocab_size as usize);
        for (j, (a, b)) in actual.into_iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "position {}, logit {j}",
                control.position()
            );
        }
        expected_id = greedy(&expected).unwrap();
    }
}

#[test]
fn charged_cpu_unwind_and_failed_bind_release_first_charge() {
    let cfg = config();
    let first = next_step_state_bytes(&cfg, 0).unwrap();
    let budget = CpuByteBudget::new(first);
    let weights = Arc::new(tests::fixture_weights(&cfg));
    let mut larger = cfg;
    larger.qsa.indexer_key_width += 1;
    assert!(matches!(
        ReducedAdmission::reserve(larger, Arc::clone(&weights), &budget),
        Err(SessionError::Budget(CpuByteAdmissionError::TooLarge { required_bytes, limit_bytes }))
            if required_bytes == first + 4 && limit_bytes == first
    ));
    assert_eq!(budget.used_bytes(), 0);
    let mut wrong = cfg;
    wrong.vocab_size += 1; // Same byte projection, but the bound GGUF has the wrong head shape.
    let failed = ReducedAdmission::reserve(wrong, Arc::clone(&weights), &budget)
        .unwrap()
        .bind();
    assert!(failed.is_err());
    assert_eq!(
        budget.used_bytes(),
        first,
        "charge follows the failed result through drain"
    );
    drop(failed);
    assert_eq!(budget.used_bytes(), 0);

    let admission = ReducedAdmission::reserve(cfg, weights, &budget).unwrap();
    let pool = SlotPool::<(), ()>::new(1, 1);
    let mut failed = pool
        .try_submit(move |slot| {
            let mut cpu = slot.step(|| admission.bind()).unwrap().unwrap();
            slot.step(|| {
                cpu.step(PREFIX[0]).unwrap();
                assert_eq!(cpu.position(), 1);
                panic!("fixture unwind inside a granted step");
            })
            .unwrap();
        })
        .unwrap();
    assert_eq!(
        failed.recv_timeout(WAIT),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    );
    assert_eq!(budget.used_bytes(), 0);
}
