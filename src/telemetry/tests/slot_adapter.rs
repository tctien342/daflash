//! Gated test observer; no insertion into the production channel/worker.
use super::*;
use crate::{
    cpu::{
        greedy,
        tests::{fixture_config, fixture_weights},
    },
    scheduler::CpuByteBudget,
    serving::session::reduced::ReducedAdmission,
    slots::{SlotCancelled, SlotEvent, SlotPool, SubmitError},
};
use std::{
    sync::{
        Arc, Mutex,
        mpsc::{RecvTimeoutError, channel},
    },
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);

struct Observer(Arc<Mutex<Journal>>);

impl Observer {
    fn new(lease: Lease) -> Self {
        let mut journal = journal(24);
        record(
            &mut journal,
            [Event::WorkerReady(lease.worker), Event::Open(lease)],
        );
        Self(Arc::new(Mutex::new(journal)))
    }

    fn fork(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    fn record(&self, event: Event) {
        self.0.lock().unwrap().record(event);
    }

    fn finish(
        &self,
        attempt: Attempt,
        result: &Result<Result<Vec<f32>, crate::serving::session::SessionError>, SlotCancelled>,
    ) {
        self.record(Event::Finish(
            attempt,
            match result {
                Ok(Ok(_)) => Completion::Accepted,
                Ok(Err(_)) => Completion::Failed,
                Err(_) => Completion::Rejected,
            },
        ));
    }

    fn seal(self) -> Capture {
        Arc::into_inner(self.0)
            .expect("worker joined")
            .into_inner()
            .unwrap()
            .seal()
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Delta {
    id: Seq,
    token: u32,
}

fn reduced() -> (ReducedAdmission, CpuByteBudget) {
    let cfg = fixture_config();
    let weights = Arc::new(fixture_weights(&cfg));
    let budget = CpuByteBudget::new(1 << 20);
    (
        ReducedAdmission::reserve(cfg, weights, &budget).unwrap(),
        budget,
    )
}

#[test]
fn real_slot_keeps_compute_publication_and_local_ack_separate() {
    let lease = lease(0, 1, 0, 1); // Adapter identity; slots' Owner/Step are private.
    let log = Observer::new(lease);
    let worker_log = log.fork();
    let (admission, budget) = reduced();
    let pool = SlotPool::<Delta, ()>::new(1, 4);
    let (published, written) = channel();
    let mut receiver = pool
        .try_submit(move |slot| {
            let mut cpu = slot.step(|| admission.bind()).unwrap().unwrap();
            // Prefill and graph bind are outside this output-only journal.
            let mut row = slot.step(|| cpu.step(0)).unwrap().unwrap();
            for seq in 1..=2 {
                let attempt = attempt(lease, seq);
                let token = greedy(&row).unwrap();
                let step = slot.step(|| {
                    worker_log.record(Event::Start(attempt));
                    cpu.step(token)
                });
                worker_log.finish(attempt, &step);
                row = step.unwrap().unwrap();
                assert_eq!(cpu.position(), seq + 1);
                let id = n(seq);
                slot.commit(Delta { id, token }).unwrap();
                worker_log.record(Event::Publish { attempt, id });
            }
            let failed = attempt(lease, 3);
            let step = slot.step(|| {
                worker_log.record(Event::Start(failed));
                cpu.step(u32::MAX) // Real target rejection, not a stand-in return value.
            });
            worker_log.finish(failed, &step);
            assert!(step.unwrap().is_err());
            assert_eq!(cpu.position(), 3);
            // The consumer observes after the writer recorded publication.
            published.send(()).unwrap();
        })
        .unwrap();
    written.recv_timeout(WAIT).unwrap();

    let mut delivered = None;
    for expected in [n(1), n(2)] {
        let SlotEvent::Delta(delta) = receiver.recv_timeout(WAIT).unwrap() else {
            panic!("expected a delta before End");
        };
        assert_eq!(delta.id, expected);
        assert!(delta.token < 3);
        log.record(Event::Dequeue {
            lease,
            id: delta.id,
        });
        if expected == n(1) {
            // Local delivery into a one-item collector, then a void ack call.
            delivered = Some(delta);
            receiver.ack();
            log.record(Event::AckCalled {
                lease,
                id: expected,
            });
        }
    }
    assert_eq!(delivered.unwrap().id, n(1));
    // The second item still holds the delivery credit; End cannot pass it.
    assert_eq!(
        receiver.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Timeout)
    );
    receiver.cancel();
    log.record(Event::Cancel(lease));
    assert_eq!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    drop(pool);
    log.record(Event::Retire(lease));
    assert_eq!(budget.used_bytes(), 0);
    let report = replay(&log.seal()).unwrap();
    assert_eq!(
        report[&lease],
        Frontier {
            computed: 2,
            last_accepted: Some(n(2)),
            published: 2,
            dequeued: 2,
            ack_called: 1,
            failed_attempts: 1,
            detached: true,
            retired: true,
            ..Default::default()
        }
    );
}

#[test]
fn real_cancel_fences_private_compute_and_publication_before_drain() {
    for cancel_after_compute in [false, true] {
        let lease = lease(0, 1, 0, 1);
        let attempt = attempt(lease, 1);
        let log = Observer::new(lease);
        let worker_log = log.fork();
        let (admission, budget) = reduced();
        let pool = SlotPool::<Delta, ()>::new(1, 2);
        let (at_gate, reached) = channel();
        let (release, gate) = channel();
        let (checked, checks_done) = channel();
        let mut receiver = pool
            .try_submit(move |slot| {
                let mut cpu = slot.step(|| admission.bind()).unwrap().unwrap();
                let row = slot.step(|| cpu.step(0)).unwrap().unwrap();
                let token = greedy(&row).unwrap();
                let hold = || {
                    at_gate.send(()).unwrap();
                    gate.recv_timeout(WAIT).unwrap();
                };
                let step = slot.step(|| {
                    worker_log.record(Event::Start(attempt));
                    if !cancel_after_compute {
                        hold();
                    }
                    cpu.step(token)
                });
                assert_eq!(cpu.position(), 2); // The private graph advanced either way.
                worker_log.finish(attempt, &step);
                if cancel_after_compute {
                    assert!(matches!(step, Ok(Ok(_))));
                    hold();
                } else {
                    assert!(matches!(step, Err(SlotCancelled)));
                }
                assert_eq!(slot.commit(Delta { id: n(1), token }), Err(SlotCancelled));
                assert_eq!(
                    slot.step::<()>(|| panic!("later grant after cancellation")),
                    Err(SlotCancelled)
                );
                checked.send(()).unwrap();
            })
            .unwrap();

        reached.recv_timeout(WAIT).unwrap();
        receiver.cancel();
        log.record(Event::Cancel(lease));
        assert!(matches!(pool.try_submit(|_| ()), Err(SubmitError::Full)));
        assert_eq!(
            receiver.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
        release.send(()).unwrap();
        // The pool ignores the join result, so prove worker assertions ran.
        checks_done.recv_timeout(WAIT).unwrap();
        drop(pool); // Join confirms retirement rather than inferring it from detach.
        log.record(Event::Retire(lease));
        assert_eq!(budget.used_bytes(), 0);
        let capture = log.seal();
        let report = replay(&capture).unwrap();
        assert_eq!(
            report[&lease],
            Frontier {
                computed: usize::from(cancel_after_compute),
                last_accepted: cancel_after_compute.then_some(n(1)),
                rejected_callbacks: usize::from(!cancel_after_compute),
                detached: true,
                retired: true,
                ..Default::default()
            }
        );
    }
}
