//! Local same-request continuation on the real ratio-three reduced target (SCH-05, SLT-03/04).
use super::{Prefill, Progress};
use crate::{
    cpu::{
        charged_session_tests::bind_reduced,
        greedy, next_step_state_bytes,
        tests::{fixture_config, fixture_weights},
    },
    model::{Attention, QfnConfig},
    request::{ChatEnd, Delta},
    scheduler::{CpuByteAdmissionError, CpuByteBudget},
    serving::session::reduced::ReducedAdmission,
    slots::{SlotEvent, SlotPool, SlotWriter, SubmitError},
};
use std::{
    cell::RefCell,
    num::NonZeroUsize,
    sync::{
        Arc,
        mpsc::{RecvTimeoutError, sync_channel},
    },
    thread,
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);
const PROMPT: [u32; 6] = [0, 2, 0, 2, 2, 0];

fn config() -> QfnConfig {
    let mut cfg = fixture_config();
    cfg.context_length = 9; // Same geometry as the CPU ownership fixture.
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 3,
    };
    cfg.qsa.indexer_top_k = 3;
    cfg
}

fn quantum(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn peak(cfg: &QfnConfig, position: u64) -> usize {
    (0..position)
        .map(|pos| next_step_state_bytes(cfg, pos).unwrap())
        .max()
        .unwrap()
}

fn pending(progress: Progress) -> Prefill {
    let Progress::Pending(cursor) = progress else {
        panic!("chunk finished prefill prematurely");
    };
    cursor
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (j, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "logit {j}");
    }
}

/// Workers end and release the slot before the next chunk. Carry fixture data out of
/// band so there is no prompt delta or success/usage event in the real output contract.
fn on_slot<T: Send + 'static>(
    pool: &SlotPool<Delta, ()>,
    run: impl FnOnce(&mut SlotWriter<Delta, ()>) -> T + Send + 'static,
) -> T {
    let (tx, rx) = sync_channel(1);
    let mut events = pool
        .try_submit(move |slot| tx.try_send(run(slot)).expect("fixture result"))
        .unwrap();
    assert_eq!(events.recv_timeout(WAIT), Ok(SlotEvent::End(())));
    events.ack();
    rx.recv_timeout(WAIT).unwrap()
}

fn split_at_four(admission: ReducedAdmission) -> Prefill {
    on_slot(&SlotPool::new(1, 1), move |slot| {
        let cpu = slot.step(|| admission.bind()).unwrap().unwrap();
        pending(
            Prefill::new(PROMPT.to_vec(), cpu)
                .unwrap()
                .advance(slot, quantum(4))
                .unwrap(),
        )
    })
}

#[test]
fn prefill_continuation_moves_across_pool_workers_and_matches_independent_control() {
    let cfg = config();
    // Independent snapshot and uninterrupted control; no serving cursor or charge.
    let control_weights = fixture_weights(&cfg);
    let mut control = bind_reduced(&cfg, &control_weights).unwrap();
    let mut expected = Vec::new();
    for id in PROMPT {
        expected = control.step(id).unwrap();
    }
    assert_eq!(control.position(), 6);
    assert_eq!(expected.len(), cfg.vocab_size as usize);
    let expected_id = greedy(&expected).unwrap();
    let expected_next = control.step(expected_id).unwrap();

    for quanta in [&[4][..], &[1, 2, 2][..]] {
        let pool = SlotPool::<Delta, ()>::new(1, 1);
        let budget = CpuByteBudget::new(peak(&cfg, 7));
        let admission =
            ReducedAdmission::reserve(cfg, Arc::new(fixture_weights(&cfg)), &budget).unwrap();
        assert_eq!(budget.used_bytes(), peak(&cfg, 1));
        let prompt = PROMPT.to_vec();
        let prompt_address = prompt.as_ptr().addr();
        let first = quanta[0];
        let (mut cursor, mut worker) = on_slot(&pool, move |slot| {
            let cpu = slot.step(|| admission.bind()).unwrap().unwrap();
            let cursor = Prefill::new(prompt, cpu).unwrap();
            (
                pending(cursor.advance(slot, quantum(first)).unwrap()),
                thread::current().id(),
            )
        });

        let check_pending = |cursor: &Prefill, pos| {
            assert_eq!(cursor.cpu.position(), pos);
            let pool_rows = pos / 3;
            let tail_rows = pos % 3;
            // GDN + PLE + QSA (K/V, complete pools, raw tail) at the yielded frontier.
            assert_eq!(
                cursor.cpu.committed_state_bytes() as u64,
                4 * (47 * 16 + 3 * 32 + 2 + 4 * pos + 2 * (pool_rows + tail_rows))
            );
            assert_eq!(cursor.prompt.as_ptr().addr(), prompt_address);
            assert_eq!(cursor.prompt, PROMPT);
            assert_eq!(budget.used_bytes(), peak(&cfg, pos));
        };
        let mut pos = first as u64;
        check_pending(&cursor, pos);
        for &next in &quanta[1..] {
            (cursor, worker) = on_slot(&pool, move |slot| {
                let current = thread::current().id();
                assert_ne!(current, worker);
                (
                    pending(cursor.advance(slot, quantum(next)).unwrap()),
                    current,
                )
            });
            pos += next as u64;
            check_pending(&cursor, pos);
        }

        let (logits, id, next) = on_slot(&pool, move |slot| {
            assert_ne!(thread::current().id(), worker);
            // Deliberately exceed the remaining length to exercise the bound.
            let Progress::Complete { mut cpu, logits } =
                cursor.advance(slot, NonZeroUsize::MAX).unwrap()
            else {
                panic!("prefill did not finish");
            };
            assert_eq!(cpu.position(), 6);
            let id = greedy(&logits).unwrap();
            let next = slot.step(|| cpu.step(id)).unwrap().unwrap();
            assert_eq!(cpu.position(), 7);
            (logits, id, next)
        });
        assert_bits(&logits, &expected);
        assert_eq!(id, expected_id);
        assert_bits(&next, &expected_next);
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn prefill_continuation_peer_denial_destroys_cursor_without_success() {
    let cfg = config();
    let held = peak(&cfg, 4);
    let required = next_step_state_bytes(&cfg, 4).unwrap();
    let peer_bytes = peak(&cfg, 1);
    let budget = CpuByteBudget::new(held + peer_bytes);
    assert!(held < required && required <= budget.limit_bytes());

    let admission =
        ReducedAdmission::reserve(cfg, Arc::new(fixture_weights(&cfg)), &budget).unwrap();
    let cursor = split_at_four(admission);
    assert_eq!(budget.used_bytes(), held);

    let peer = ReducedAdmission::reserve(cfg, Arc::new(fixture_weights(&cfg)), &budget)
        .unwrap()
        .bind()
        .unwrap();
    assert_eq!(budget.used_bytes(), budget.limit_bytes());
    let jobs = SlotPool::<Delta, ChatEnd>::new(1, 1);
    let (trace, positions) = sync_channel(2);
    let mut events = jobs
        .try_submit(move |slot| {
            observe_steps(move |phase, position| trace.try_send((phase, position)).unwrap());
            let Err(error) = cursor.advance(slot, quantum(2)) else {
                panic!("denied cursor produced progress");
            };
            ChatEnd::Failed(error)
        })
        .unwrap();
    let expected = CpuByteAdmissionError::Full {
        additional_bytes: required - held,
        available_bytes: 0,
    };
    // The first event is a failure, not a prompt delta or a Finished carrying usage.
    // The wire binding's engine_failure_has_no_success_terminal_or_usage fixture
    // checks this same terminal contract in both SSE and buffered responses.
    assert_eq!(
        events.recv_timeout(WAIT),
        Ok(SlotEvent::End(ChatEnd::Failed(expected.to_string())))
    );
    events.ack();
    assert_eq!(
        events.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(positions.recv_timeout(WAIT), Ok((StepPhase::Before, 4)));
    assert_eq!(positions.recv_timeout(WAIT), Ok((StepPhase::After, 4)));
    assert_eq!(budget.used_bytes(), peer_bytes);
    drop(peer);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn prefill_continuation_detached_grant_commits_but_cannot_return_progress() {
    let cfg = config();
    let held = peak(&cfg, 4);
    let budget = CpuByteBudget::new(peak(&cfg, 6));
    let admission =
        ReducedAdmission::reserve(cfg, Arc::new(fixture_weights(&cfg)), &budget).unwrap();
    let cursor = split_at_four(admission);

    let pool = SlotPool::<Delta, ChatEnd>::new(1, 1);
    let (trace, positions) = sync_channel(2);
    let (run, released) = sync_channel(1);
    let (returned, outcome) = sync_channel(1);
    let mut events = pool
        .try_submit(move |slot| {
            observe_steps(move |phase, position| {
                trace.try_send((phase, position)).unwrap();
                // Fixture-only gates on either side of the real operation, inside its grant.
                released.recv_timeout(WAIT).unwrap();
            });
            let Err(error) = cursor.advance(slot, quantum(2)) else {
                panic!("detached cursor produced progress");
            };
            returned.try_send(error.clone()).unwrap();
            ChatEnd::Failed(error)
        })
        .unwrap();

    assert_eq!(positions.recv_timeout(WAIT), Ok((StepPhase::Before, 4)));
    events.cancel();
    assert_eq!(
        events.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Disconnected)
    );
    assert!(matches!(
        pool.try_submit(|_| unreachable!()),
        Err(SubmitError::Full)
    ));
    assert_eq!(budget.used_bytes(), held);
    run.try_send(()).unwrap();
    assert_eq!(positions.recv_timeout(WAIT), Ok((StepPhase::After, 5)));
    assert_eq!(budget.used_bytes(), peak(&cfg, 5));
    assert!(matches!(
        pool.try_submit(|_| unreachable!()),
        Err(SubmitError::Full)
    ));
    run.try_send(()).unwrap();
    assert_eq!(
        outcome.recv_timeout(WAIT).unwrap(),
        crate::slots::SlotCancelled.to_string()
    );
    assert_eq!(
        events.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Disconnected)
    );
    drop(pool);
    assert_eq!(
        positions.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn prefill_continuation_validates_entry_and_finishes_a_single_token() {
    let cfg = config();
    let weights = Arc::new(fixture_weights(&cfg));
    let budget = CpuByteBudget::new(peak(&cfg, 2));
    let pool = SlotPool::<Delta, ()>::new(1, 1);
    let admission = ReducedAdmission::reserve(cfg, Arc::clone(&weights), &budget).unwrap();
    on_slot(&pool, move |slot| {
        let cpu = slot.step(|| admission.bind()).unwrap().unwrap();
        assert!(Prefill::new(Vec::new(), cpu).is_err());
    });
    assert_eq!(budget.used_bytes(), 0);

    let admission = ReducedAdmission::reserve(cfg, Arc::clone(&weights), &budget).unwrap();
    let logits = on_slot(&pool, move |slot| {
        let cpu = slot.step(|| admission.bind()).unwrap().unwrap();
        let cursor = Prefill::new(vec![PROMPT[0]], cpu).unwrap();
        let Progress::Complete { cpu, logits } = cursor.advance(slot, NonZeroUsize::MAX).unwrap()
        else {
            panic!("one prompt token must finish in one step");
        };
        assert_eq!(cpu.position(), 1);
        assert!(Prefill::new(vec![PROMPT[0]], cpu).is_err());
        logits
    });
    let mut control = bind_reduced(&cfg, &weights).unwrap();
    assert_bits(&logits, &control.step(PROMPT[0]).unwrap());
    assert_eq!(budget.used_bytes(), 0);
}

pub(in crate::serving) fn observe_steps(observe: impl FnMut(StepPhase, u64) + 'static) {
    STEP_OBSERVER.with_borrow_mut(|observer| {
        assert!(observer.replace(Box::new(observe)).is_none());
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serving) enum StepPhase {
    Before,
    After,
}

type Observer = Box<dyn FnMut(StepPhase, u64)>;
thread_local! {
    static STEP_OBSERVER: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

pub(super) fn step_position(phase: StepPhase, position: u64) {
    STEP_OBSERVER.with_borrow_mut(|observer| {
        if let Some(observe) = observer {
            observe(phase, position);
        }
    });
}
