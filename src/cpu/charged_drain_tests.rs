//! Local M2 acceptance for SLT-01/02/04, SCH-03/06 and DEV-02.
use super::{
    QfnCpu, greedy, next_step_state_bytes,
    tests::{fixture_config, fixture_weights},
};
use crate::{
    loader::VerifiedShard,
    model::{Attention, QfnConfig},
    scheduler::{CpuByteAdmissionError, CpuByteBudget},
    serving::session::reduced::ReducedAdmission,
    slots::{SlotCancelled, SlotEvent, SlotPool, SubmitError},
};
use std::{
    panic::{catch_unwind, resume_unwind},
    sync::{
        Arc,
        mpsc::{RecvTimeoutError, sync_channel},
    },
    thread,
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);
const PROMPT: [u32; 2] = [0, 1]; // In-vocabulary IDs, consumed by the real fixture graph.
const DECODE_STEPS: usize = 2;

// The test uses slot deltas to observe raw steps, not to emulate wire output.
#[derive(Clone, Debug)]
struct StepOutput {
    id: u32,
    position: u64,
    held_bytes: usize,
    logits: Vec<f32>,
}

#[test]
fn cancelled_charged_prefill_drains_before_clean_readmission() {
    // Pool shutdown and worker reaping can join. Keep them off the test thread
    // so even a drain regression cannot block the test's failure indefinitely.
    let (finished, outcome) = sync_channel(1);
    drop(thread::spawn(move || {
        let _ = finished.try_send(catch_unwind(drain_and_readmit));
    }));
    if let Err(panic) = outcome
        .recv_timeout(Duration::from_secs(30))
        .expect("charged drain scenario or pool cleanup did not finish")
    {
        resume_unwind(panic);
    }
}

fn drain_and_readmit() {
    let mut cfg = fixture_config();
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 2,
    };
    let weights = Arc::new(fixture_weights(&cfg));
    let steps = PROMPT.len() + DECODE_STEPS;
    let first = next_step_state_bytes(&cfg, 0).unwrap();
    let limit = (0..steps as u64)
        .map(|pos| next_step_state_bytes(&cfg, pos).unwrap())
        .max()
        .unwrap();
    let budget = CpuByteBudget::new(limit);
    let pool = SlotPool::<StepOutput, ()>::new(2, 1);
    let admission = ReducedAdmission::reserve(cfg, Arc::clone(&weights), &budget).unwrap();

    let (granted, in_step) = sync_channel(1);
    let (run_step, step_gate) = sync_channel(1);
    let (retired, step_retired) = sync_channel(1);
    let (drop_state, drain_gate) = sync_channel(1);
    let (drained, state_drained) = sync_channel(1);
    let mut cancelled = pool
        .try_submit({
            let budget = budget.clone();
            move |slot| {
                let mut cpu = slot.step(|| admission.bind()).unwrap().unwrap();
                assert_eq!(cpu.position(), 0);
                let mut late_output = None;
                let completion = slot.step(|| {
                    // Entry proves reserve granted this synchronous prefill step.
                    // Cancel while this closure is held BEFORE the CPU call, not
                    // during a kernel or at a wire-disconnect boundary.
                    granted.try_send(()).unwrap();
                    step_gate.recv_timeout(WAIT).expect("run granted prefill");
                    let id = 1; // Different in-vocabulary prefix from the retry.
                    let logits = cpu.step(id).unwrap();
                    let output = StepOutput {
                        id,
                        position: cpu.position(),
                        held_bytes: budget.used_bytes(),
                        logits,
                    };
                    late_output = Some(output.clone());
                    output
                });
                assert!(matches!(completion, Err(SlotCancelled)));
                // The CPU did commit internally. Slot cancellation is not rollback.
                assert_eq!(cpu.position(), 1);
                assert_eq!(
                    slot.step::<()>(|| panic!("cancelled slot granted a second step")),
                    Err(SlotCancelled)
                );
                assert_eq!(slot.commit(late_output.unwrap()), Err(SlotCancelled));

                // Step has returned, but the job still owns the advanced state
                // and the permit. Hold both until the controller checks admission.
                retired.try_send(()).unwrap();
                drain_gate.recv_timeout(WAIT).expect("drain CPU state");
                drop(cpu);
                drained.try_send(()).unwrap();
            }
        })
        .unwrap();

    let check_bytes_still_held = || {
        assert_eq!(budget.used_bytes(), first);
        assert_eq!(
            budget.try_reserve(first).unwrap_err(),
            CpuByteAdmissionError::Full {
                additional_bytes: first,
                available_bytes: limit - first,
            }
        );
    };

    in_step.recv_timeout(WAIT).expect("first prefill grant");
    cancelled.cancel();
    // Admit a no-CPU job to prove a second slot is available even though a
    // request needing the same initial bytes is now denied.
    check_bytes_still_held();
    let mut spare = pool.try_submit(|_| ()).expect("spare slot available");
    assert!(matches!(pool.try_submit(|_| ()), Err(SubmitError::Full)));
    run_step.try_send(()).unwrap();
    step_retired.recv_timeout(WAIT).expect("retired CPU step");
    assert!(matches!(pool.try_submit(|_| ()), Err(SubmitError::Full)));
    assert!(matches!(spare.recv_timeout(WAIT), Ok(SlotEvent::End(()))));
    spare.ack(); // Free a slot while the old job still holds the advanced state.
    check_bytes_still_held();
    assert!(matches!(
        cancelled.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    ));

    drop_state.try_send(()).unwrap();
    state_drained
        .recv_timeout(WAIT)
        .expect("released CPU state and permit");
    assert_eq!(budget.used_bytes(), 0);

    // The notification is after state/permit teardown, not after SlotWriter
    // drop. The spare slot makes readmission deterministic without polling for
    // reuse of the original slot generation.
    let admission = ReducedAdmission::reserve(cfg, Arc::clone(&weights), &budget).unwrap();
    let mut fresh = pool
        .try_submit({
            let budget = budget.clone();
            move |slot| {
                let mut cpu = slot.step(|| admission.bind()).unwrap().unwrap();
                assert_eq!(cpu.position(), 0);
                let mut next_id = None;
                for input in PROMPT.into_iter().map(Some).chain([None; DECODE_STEPS]) {
                    let id = input.or(next_id).expect("fixture greedy decision");
                    let logits = slot.step(|| cpu.step(id)).unwrap().unwrap();
                    next_id = greedy(&logits);
                    slot.commit(StepOutput {
                        id,
                        position: cpu.position(),
                        held_bytes: budget.used_bytes(),
                        logits,
                    })
                    .unwrap();
                }
                // CPU state drops before the permit, also on unwind.
            }
        })
        .unwrap();

    let mut control = bind_fixture(&cfg, &weights);
    let mut next_id = None;
    let mut high_water = first;
    let mut grew_in_decode = false;
    for input in PROMPT.into_iter().map(Some).chain([None; DECODE_STEPS]) {
        let required = next_step_state_bytes(&cfg, control.position()).unwrap();
        grew_in_decode |= input.is_none() && required > high_water;
        high_water = high_water.max(required);
        let id = input.or(next_id).expect("control greedy decision");
        let expected = control.step(id).unwrap();
        next_id = greedy(&expected);
        let SlotEvent::Delta(actual) = fresh.recv_timeout(WAIT).expect("fresh step output") else {
            panic!("fresh worker ended before all steps");
        };
        assert_eq!(actual.id, id);
        assert_eq!(actual.position, control.position());
        assert_eq!(actual.held_bytes, high_water);
        assert_eq!(
            actual
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "logits at position {}",
            actual.position
        );
        fresh.ack();
    }
    assert!(grew_in_decode, "fixture did not exercise decode growth");
    assert!(matches!(fresh.recv_timeout(WAIT), Ok(SlotEvent::End(()))));
    assert_eq!(budget.used_bytes(), 0);
    fresh.ack();
}

fn bind_fixture<'a>(cfg: &'a QfnConfig, weights: &VerifiedShard) -> QfnCpu<'a> {
    let source = |name: &str| weights.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    QfnCpu::bind(cfg, native.info(), &source).unwrap()
}
