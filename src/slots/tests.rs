use super::{
    InvalidActiveLimit, JoinOutcome, SlotCancelled, SlotEvent, SlotPool, SlotReceiver, SubmitError,
};
use crate::scheduler::CpuByteBudget;
use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(5);
const SHORT: Duration = Duration::from_millis(20);

#[test]
fn cancel_during_prefill_drains_before_reuse_and_rejects_stale_completion() {
    let pool = SlotPool::<u32, u32>::new(1, 2);
    let (reserved, is_reserved) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let (finished_step, result) = mpsc::channel();
    let receiver = pool
        .try_submit(move |writer| {
            let old_step = writer.step(|| {
                reserved.send(()).unwrap();
                gate.recv_timeout(WAIT).unwrap();
                7
            });
            let later_step = writer.step(|| 8);
            let late_commit = writer.commit(7);
            finished_step
                .send((old_step, later_step, late_commit))
                .unwrap();
            7
        })
        .unwrap();
    is_reserved.recv_timeout(WAIT).unwrap();
    let channel = receiver.channel.clone();
    let owner = receiver.owner;
    drop(receiver);
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    release.send(()).unwrap();
    assert_eq!(
        result.recv_timeout(WAIT),
        Ok((Err(SlotCancelled), Err(SlotCancelled), Err(SlotCancelled)))
    );
    assert!(channel.wait_drained(WAIT));

    let mut next = pool
        .try_submit(|writer| {
            writer.commit(18).unwrap();
            19
        })
        .unwrap();
    assert_eq!(owner.slot, next.owner.slot);
    assert_ne!(owner, next.owner);
    assert_eq!(
        channel.publish(owner, SlotEvent::Delta(7)),
        Err(SlotCancelled)
    );
    assert_eq!(receive(&mut next), SlotEvent::Delta(18));
    assert_eq!(receive(&mut next), SlotEvent::End(19));
    assert_eq!(next.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
}

#[test]
fn stale_and_duplicate_step_receipts_do_not_replace_the_current_reservation() {
    use super::channel::Channel;
    let channel = Channel::<u32, u32>::new(0, 1);
    let old = channel.claim().unwrap();
    let late = channel.reserve(old).unwrap();
    channel.cancel(Some(old));
    assert!(channel.claim().is_none());
    assert_eq!(channel.complete(late), Err(SlotCancelled));
    channel.worker_done(old);

    let new = channel.claim().unwrap();
    let first = channel.reserve(new).unwrap();
    assert_eq!(channel.complete(late), Err(SlotCancelled));
    channel.cancel(Some(old));
    channel.complete(first).unwrap();
    let second = channel.reserve(new).unwrap();
    assert_eq!(channel.complete(first), Err(SlotCancelled));
    channel.complete(second).unwrap();
}

#[test]
fn held_credit_blocks_work_and_receiver_drop_wakes_producer() {
    let pool = SlotPool::<u32, ()>::new(1, 1);
    let (attempted, attempt) = mpsc::channel();
    let (issued, work) = mpsc::channel();
    let (finished, result) = mpsc::channel();
    let mut receiver = pool
        .try_submit(move |writer| {
            writer.commit(1).unwrap();
            attempted.send(()).unwrap();
            writer.step(|| issued.send(()).unwrap()).unwrap();
            writer.commit(2).unwrap();
            finished.send(writer.commit(3)).unwrap();
        })
        .unwrap();
    let channel = receiver.channel.clone();
    assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(1)));
    attempt.recv_timeout(WAIT).unwrap();
    assert_eq!(work.recv_timeout(SHORT), Err(RecvTimeoutError::Timeout));
    assert_eq!(receiver.recv_timeout(SHORT), Err(RecvTimeoutError::Timeout));
    receiver.ack();
    work.recv_timeout(WAIT).unwrap();
    assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(2)));
    assert_eq!(result.recv_timeout(SHORT), Err(RecvTimeoutError::Timeout));
    drop(receiver);
    assert_eq!(result.recv_timeout(WAIT), Ok(Err(SlotCancelled)));
    assert!(channel.wait_drained(WAIT));
    let mut next = pool.try_submit(|_| ()).unwrap();
    assert_eq!(receive(&mut next), SlotEvent::End(()));
}

#[test]
fn end_is_delivered_once_through_the_channel() {
    let pool = SlotPool::<u32, &str>::new(1, 1);
    let mut receiver = pool
        .try_submit(|writer| {
            writer.commit(42).unwrap();
            "length"
        })
        .unwrap();
    assert_eq!(receive(&mut receiver), SlotEvent::Delta(42));
    assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::End("length")));
    assert!(matches!(
        pool.try_submit(|_| "stop"),
        Err(SubmitError::Full)
    ));
    receiver.ack();
    let mut next = pool.try_submit(|_| "stop").unwrap();
    receiver.cancel(); // Cannot detach the new generation.
    assert_eq!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(receive(&mut next), SlotEvent::End("stop"));
    assert_eq!(next.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
}

#[test]
fn four_slots_progress_independently_and_the_fifth_is_rejected() {
    let pool = SlotPool::<(u32, u32), u32>::default();
    // A produces more than the FIFO can hold without a consumer.
    let a_steps = super::DEFAULT_OUTPUT_CAP as u32 + 1;
    let mut receivers = (1..=4)
        .map(|id| {
            pool.try_submit(move |writer| {
                let len = if id == 1 { a_steps } else { id };
                for step in 1..=len {
                    writer.step(|| ()).unwrap();
                    writer.commit((id, step)).unwrap();
                }
                id
            })
            .unwrap()
        })
        .collect::<Vec<_>>();
    assert!(matches!(pool.try_submit(|_| 5), Err(SubmitError::Full)));

    // Consume B, C, and D while A is still holding output.
    for (i, receiver) in receivers.iter_mut().enumerate().skip(1) {
        let id = i as u32 + 1;
        for step in 1..=id {
            assert_eq!(receive(receiver), SlotEvent::Delta((id, step)));
        }
        assert_eq!(receive(receiver), SlotEvent::End(id));
    }
    let mut fifth = pool.try_submit(|_| 5).unwrap();
    assert_eq!(receive(&mut fifth), SlotEvent::End(5));
    for step in 1..=a_steps {
        assert_eq!(receive(&mut receivers[0]), SlotEvent::Delta((1, step)));
    }
    assert_eq!(receive(&mut receivers[0]), SlotEvent::End(1));
}

#[test]
fn concurrent_admission_honors_a_nondefault_cap() {
    let pool = SlotPool::<(), usize>::new(2, 1);
    let start = Barrier::new(5);
    let mut admitted = thread::scope(|scope| {
        let attempts = (0..5)
            .map(|id| {
                let (pool, start) = (&pool, &start);
                scope.spawn(move || {
                    start.wait();
                    (id, pool.try_submit(move |_| id))
                })
            })
            .collect::<Vec<_>>();
        attempts
            .into_iter()
            .filter_map(|attempt| match attempt.join().unwrap() {
                (id, Ok(receiver)) => Some((id, receiver)),
                (_, Err(SubmitError::Full)) => None,
                (_, Err(err)) => panic!("{err}"),
            })
            .collect::<Vec<_>>()
    });
    assert_eq!(admitted.len(), 2);
    for (id, receiver) in &mut admitted {
        assert_eq!(receive(receiver), SlotEvent::End(*id));
    }
}

#[test]
fn invalid_active_limits_preserve_the_limit_and_attached_work() {
    let pool = SlotPool::<u32, u32>::new(3, 1);
    assert_eq!(pool.active_limit(), 3);
    pool.set_active_limit(1).unwrap();
    let mut current = pool
        .try_submit(|writer| {
            writer.commit(42).unwrap();
            43
        })
        .unwrap();
    assert_eq!(current.recv_timeout(WAIT), Ok(SlotEvent::Delta(42)));
    for requested in [0, 4, usize::MAX] {
        assert_eq!(
            pool.set_active_limit(requested),
            Err(InvalidActiveLimit {
                requested,
                capacity: 3,
            })
        );
        assert_eq!(pool.active_limit(), 1);
        assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    }
    current.ack();
    assert_eq!(receive(&mut current), SlotEvent::End(43));
}

#[test]
fn shrink_counts_a_high_slot_through_terminal_ack_without_changing_its_credit() {
    let pool = SlotPool::<u32, u32>::new(3, 1);
    let mut low = pool.try_submit(|_| 1).unwrap();
    let mut middle = pool.try_submit(|_| 2).unwrap();
    let (attempted, attempt) = mpsc::channel();
    let (issued, work) = mpsc::channel();
    let mut high = pool
        .try_submit(move |writer| {
            writer.commit(10).unwrap();
            attempted.send(()).unwrap();
            let delta = writer.step(|| {
                issued.send(()).unwrap();
                11
            });
            writer.commit(delta.unwrap()).unwrap();
            12
        })
        .unwrap();
    assert_eq!(high.owner.slot, 2);
    assert_eq!(high.recv_timeout(WAIT), Ok(SlotEvent::Delta(10)));
    attempt.recv_timeout(WAIT).unwrap();

    pool.set_active_limit(1).unwrap();
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    assert_eq!(receive(&mut low), SlotEvent::End(1));
    assert_eq!(receive(&mut middle), SlotEvent::End(2));
    // Only the slot outside the first `limit` entries is still occupied.
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    assert_eq!(work.recv_timeout(SHORT), Err(RecvTimeoutError::Timeout));
    high.ack();
    work.recv_timeout(WAIT).unwrap();
    assert_eq!(receive(&mut high), SlotEvent::Delta(11));
    assert!(high.channel.wait_drained(WAIT));
    // A queued End still occupies the slot, as does a delivered but unacked End.
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    assert_eq!(high.recv_timeout(WAIT), Ok(SlotEvent::End(12)));
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    high.ack();
    let mut next = pool.try_submit(|_| 99).unwrap();
    assert_eq!(receive(&mut next), SlotEvent::End(99));
}

#[test]
fn resized_limit_counts_cancelled_work_until_drain_and_ignores_stale_owner() {
    let pool = SlotPool::<u32, u32>::new(3, 2);
    let (reserved, is_reserved) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let (finished, result) = mpsc::channel();
    let mut cancelled = pool
        .try_submit(move |writer| {
            let step = writer.step(|| {
                reserved.send(()).unwrap();
                gate.recv_timeout(WAIT).unwrap();
                7
            });
            finished.send((step, writer.commit(7))).unwrap();
            7
        })
        .unwrap();
    is_reserved.recv_timeout(WAIT).unwrap();
    let old = cancelled.owner;
    pool.set_active_limit(1).unwrap();
    cancelled.cancel();
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));

    pool.set_active_limit(2).unwrap();
    let mut peer = pool.try_submit(|_| 8).unwrap();
    assert_ne!(peer.owner.slot, old.slot);
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    release.send(()).unwrap();
    assert_eq!(
        result.recv_timeout(WAIT),
        Ok((Err(SlotCancelled), Err(SlotCancelled)))
    );
    assert!(cancelled.channel.wait_drained(WAIT));

    let mut next = pool
        .try_submit(|writer| {
            writer.commit(18).unwrap();
            19
        })
        .unwrap();
    assert_eq!(old.slot, next.owner.slot);
    assert_ne!(old, next.owner);
    cancelled.cancel();
    assert_eq!(
        cancelled.channel.publish(old, SlotEvent::Delta(7)),
        Err(SlotCancelled)
    );
    assert_eq!(receive(&mut peer), SlotEvent::End(8));
    assert_eq!(receive(&mut next), SlotEvent::Delta(18));
    assert_eq!(receive(&mut next), SlotEvent::End(19));
}

#[test]
fn concurrent_claims_respect_lowered_and_raised_limits() {
    let pool = SlotPool::<(), usize>::new(6, 1);
    pool.set_active_limit(2).unwrap();
    let mut admitted = concurrent_submissions(&pool, None);
    assert_eq!(admitted.len(), 2);

    pool.set_active_limit(4).unwrap();
    let more = concurrent_submissions(&pool, None);
    assert_eq!(more.len(), 2); // The first two are still attached.
    admitted.extend(more);

    pool.set_active_limit(1).unwrap();
    assert!(concurrent_submissions(&pool, None).is_empty());
    for (id, receiver) in &mut admitted {
        assert_eq!(receive(receiver), SlotEvent::End(*id));
    }
    let mut after_drain = concurrent_submissions(&pool, None);
    assert_eq!(after_drain.len(), 1);
    let (id, receiver) = &mut after_drain[0];
    assert_eq!(receive(receiver), SlotEvent::End(*id));
}

#[test]
fn claims_racing_a_shrink_respect_the_old_limit_and_block_afterward() {
    let pool = SlotPool::<(), usize>::new(6, 1);
    pool.set_active_limit(3).unwrap();
    let mut admitted = concurrent_submissions(&pool, Some(1));
    assert!((1..=3).contains(&admitted.len()));
    assert_eq!(pool.active_limit(), 1);
    for (id, receiver) in &mut admitted {
        // A claim before the shrink can survive, but none may follow while
        // there is still at least one attached job.
        assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
        assert_eq!(receive(receiver), SlotEvent::End(*id));
    }
    let mut next = pool.try_submit(|_| 99).unwrap();
    assert_eq!(receive(&mut next), SlotEvent::End(99));
}

fn concurrent_submissions(
    pool: &SlotPool<(), usize>,
    shrink: Option<usize>,
) -> Vec<(usize, SlotReceiver<(), usize>)> {
    thread::scope(|scope| {
        let attempts = (0..8)
            .map(|id| {
                let (go, start) = mpsc::channel();
                let (report, result) = mpsc::channel();
                scope.spawn(move || {
                    start.recv_timeout(WAIT).unwrap();
                    report.send((id, pool.try_submit(move |_| id))).unwrap();
                });
                (go, result)
            })
            .collect::<Vec<_>>();
        for (go, _) in &attempts {
            go.send(()).unwrap();
        }
        if let Some(limit) = shrink {
            pool.set_active_limit(limit).unwrap();
        }
        // Keep successful receivers attached through all attempts.
        attempts
            .into_iter()
            .filter_map(|(_, result)| match result.recv_timeout(WAIT).unwrap() {
                (id, Ok(receiver)) => Some((id, receiver)),
                (_, Err(SubmitError::Full)) => None,
                (_, Err(err)) => panic!("{err}"),
            })
            .collect()
    })
}

#[test]
fn worker_panic_closes_without_an_end() {
    let pool = SlotPool::<(), ()>::new(1, 1);
    let mut receiver = pool
        .try_submit(|writer| {
            writer.commit(()).unwrap();
            let _ = writer.step(|| panic!("fixture CPU panic"));
        })
        .unwrap();
    assert_eq!(receive(&mut receiver), SlotEvent::Delta(()));
    assert_eq!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    let mut next = pool.try_submit(|_| ()).unwrap();
    assert_eq!(receive(&mut next), SlotEvent::End(()));
}

#[test]
fn caught_cpu_panic_cannot_publish_or_issue_more_work() {
    let pool = SlotPool::<(), ()>::new(1, 1);
    let (reported, outcome) = mpsc::channel();
    let mut receiver = pool
        .try_submit(move |writer| {
            let failed = catch_unwind(AssertUnwindSafe(|| {
                let _ = writer.step(|| panic!("caught CPU panic"));
            }));
            let next_step = writer.step(|| ());
            let late_commit = writer.commit(());
            reported
                .send((failed.is_err(), next_step, late_commit))
                .unwrap();
        })
        .unwrap();
    assert_eq!(
        outcome.recv_timeout(WAIT),
        Ok((true, Err(SlotCancelled), Err(SlotCancelled)))
    );
    assert_eq!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    let mut next = pool.try_submit(|_| ()).unwrap();
    assert_eq!(receive(&mut next), SlotEvent::End(()));
}

#[test]
fn shutdown_wakes_a_credit_waiter_and_joins_it() {
    let pool = SlotPool::<u32, ()>::new(1, 1);
    let (escaped, woke) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let mut receiver = pool
        .try_submit(move |writer| {
            writer.commit(1).unwrap();
            escaped.send(writer.commit(2)).unwrap();
            gate.recv_timeout(WAIT).unwrap();
        })
        .unwrap();
    assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(1)));

    thread::scope(|scope| {
        let (joined, shutdown) = mpsc::channel();
        scope.spawn(move || {
            drop(pool);
            joined.send(()).unwrap();
        });
        let publication = woke.recv_timeout(WAIT);
        let before_release = shutdown.recv_timeout(SHORT);
        // Also unblock the fixture on assertion failure.
        receiver.cancel();
        release.send(()).unwrap();
        assert_eq!(publication, Ok(Err(SlotCancelled)));
        assert_eq!(before_release, Err(RecvTimeoutError::Timeout));
        assert_eq!(shutdown.recv_timeout(WAIT), Ok(()));
    });
    assert_eq!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
}

#[test]
fn owning_shutdown_cancels_all_before_joining_a_charged_step() {
    let pool = SlotPool::<u32, u32>::new(2, 1);
    let budget = CpuByteBudget::new(16);
    let permit = budget.try_reserve(16).unwrap();
    let (reserved, saw_reservation) = mpsc::channel();
    let (release_step, step_gate) = mpsc::channel();
    let (late, saw_late) = mpsc::channel();
    let (release_job, job_gate) = mpsc::channel();
    let mut first = pool
        .try_submit(move |writer| {
            let step = writer.step(|| {
                reserved.send(()).unwrap();
                step_gate.recv_timeout(WAIT).unwrap();
                7
            });
            let next_step = writer.step(|| 8);
            let commit = writer.commit(7);
            late.send((step, next_step, commit)).unwrap();
            job_gate.recv_timeout(WAIT).unwrap();
            drop(permit);
            7
        })
        .unwrap();
    let (release_peer, peer_gate) = mpsc::channel();
    let mut peer = pool
        .try_submit(move |_| {
            peer_gate.recv_timeout(WAIT).unwrap();
            9
        })
        .unwrap();
    saw_reservation.recv_timeout(WAIT).unwrap();
    assert_eq!((first.owner.slot, peer.owner.slot), (0, 1));
    let shutdown = thread::spawn(move || pool.shutdown_for_test());

    assert_eq!(
        first.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    // Slot 0 cannot yet return. A cancel-then-join loop would leave slot 1 attached.
    assert_eq!(peer.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    assert!(!first.channel.is_reusable());
    assert_eq!(budget.used_bytes(), 16);
    assert!(budget.try_reserve(1).is_err());
    assert!(!shutdown.is_finished());

    release_step.send(()).unwrap();
    assert_eq!(
        saw_late.recv_timeout(WAIT),
        Ok((Err(SlotCancelled), Err(SlotCancelled), Err(SlotCancelled)))
    );
    assert_eq!(budget.used_bytes(), 16);
    assert!(!shutdown.is_finished());
    release_job.send(()).unwrap();
    release_peer.send(()).unwrap();
    assert_eq!(
        shutdown.join().unwrap(),
        [(0, JoinOutcome::Joined), (1, JoinOutcome::Joined)]
    );
    assert_eq!(budget.used_bytes(), 0);
    assert!(first.channel.is_reusable());
    assert_eq!(
        first.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(peer.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
}

#[test]
fn owning_shutdown_reports_panic_and_joins_peer() {
    let pool = SlotPool::<(), ()>::new(2, 1);
    let (release_panic, panic_gate) = mpsc::channel();
    let mut panicking = pool
        .try_submit(move |_| {
            panic_gate.recv_timeout(WAIT).unwrap();
            panic!("fixture shutdown panic");
        })
        .unwrap();
    let (release_peer, peer_gate) = mpsc::channel();
    let (peer_done, peer_finished) = mpsc::channel();
    let mut peer = pool
        .try_submit(move |_| {
            peer_gate.recv_timeout(WAIT).unwrap();
            peer_done.send(()).unwrap();
        })
        .unwrap();
    let shutdown = thread::spawn(move || pool.shutdown_for_test());
    assert_eq!(
        panicking.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(peer.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    release_panic.send(()).unwrap();
    assert!(panicking.channel.wait_drained(WAIT));
    assert!(!shutdown.is_finished());
    release_peer.send(()).unwrap();
    assert_eq!(
        shutdown.join().unwrap(),
        [(0, JoinOutcome::Panicked), (1, JoinOutcome::Joined)]
    );
    assert_eq!(peer_finished.try_recv(), Ok(()));
    assert!(peer.channel.is_reusable());
}

#[test]
fn shutdown_joins_peer_before_disposing_panicked_worker_payload() {
    #[derive(Debug, PartialEq, Eq)]
    struct Disposal {
        peer_joined: bool,
    }

    struct PanicsOnDrop(Arc<AtomicBool>);

    impl Drop for PanicsOnDrop {
        fn drop(&mut self) {
            panic_any(Disposal {
                peer_joined: self.0.load(Ordering::Relaxed),
            });
        }
    }

    let mut pool = SlotPool::<(), ()>::new(2, 1);
    let peer_joined = Arc::new(AtomicBool::new(false));
    let marker = Arc::clone(&peer_joined);
    let (release_panic, panic_gate) = mpsc::channel();
    let first = pool
        .try_submit(move |_| {
            panic_gate.recv().unwrap();
            panic_any(PanicsOnDrop(marker));
        })
        .unwrap();
    let mut peer = pool.try_submit(|_| ()).unwrap();
    assert_eq!((first.owner.slot, peer.owner.slot), (0, 1));
    // Exiting the job is not evidence that the helper joined its handle.
    assert_eq!(receive(&mut peer), SlotEvent::End(()));
    assert!(!peer_joined.load(Ordering::Relaxed));
    release_panic.send(()).unwrap();

    let unwind = catch_unwind(AssertUnwindSafe(|| {
        pool.cancel_all_and_join(|slot, outcome| {
            if slot == peer.owner.slot && outcome == JoinOutcome::Joined {
                // The shared helper emits Joined only after join() returns Ok.
                peer_joined.store(true, Ordering::Relaxed);
            }
        });
    }))
    .expect_err("panic payload destructor did not unwind shutdown");
    let receipt = unwind.downcast::<Disposal>().expect("unexpected unwind");
    assert_eq!(*receipt, Disposal { peer_joined: true });
}

#[test]
fn owning_shutdown_reports_replacement_not_a_reaped_panic() {
    let pool = SlotPool::<(), ()>::new(1, 1);
    let mut old = pool
        .try_submit(|_| panic!("fixture panic before replacement"))
        .unwrap();
    assert_eq!(old.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    let mut replacement = pool.try_submit(|_| ()).unwrap();
    assert_eq!(old.owner.slot, replacement.owner.slot);
    assert_ne!(old.owner, replacement.owner);
    assert_eq!(receive(&mut replacement), SlotEvent::End(()));
    assert_eq!(pool.shutdown_for_test(), [(0, JoinOutcome::Joined)]);
}

#[test]
fn owning_shutdown_reports_panic_of_replacement_handle() {
    let pool = SlotPool::<(), ()>::new(1, 1);
    let mut old = pool.try_submit(|_| ()).unwrap();
    assert_eq!(receive(&mut old), SlotEvent::End(()));
    // The next launch reaps the old handle before installing the new one.
    let mut replacement = pool
        .try_submit(|_| panic!("fixture panic after replacement"))
        .unwrap();
    assert_eq!(old.owner.slot, replacement.owner.slot);
    assert_ne!(old.owner, replacement.owner);
    assert_eq!(
        replacement.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(pool.shutdown_for_test(), [(0, JoinOutcome::Panicked)]);
}

#[test]
fn owning_shutdown_from_last_arc_skips_self_and_joins_peer() {
    let pool = Arc::new(SlotPool::<(), ()>::new(2, 1));
    let owned_by_worker = Arc::clone(&pool);
    let (start, start_gate) = mpsc::channel();
    let (report, saw_report) = mpsc::channel();
    let (release_self, self_gate) = mpsc::channel();
    let (late, saw_late) = mpsc::channel();
    let mut current = pool
        .try_submit(move |writer| {
            start_gate.recv_timeout(WAIT).unwrap();
            let owner = Arc::try_unwrap(owned_by_worker)
                .ok()
                .expect("worker owns the last pool Arc");
            report.send(owner.shutdown_for_test()).unwrap();
            self_gate.recv_timeout(WAIT).unwrap();
            late.send(writer.commit(())).unwrap();
        })
        .unwrap();
    let (release_peer, peer_gate) = mpsc::channel();
    let mut peer = pool
        .try_submit(move |_| peer_gate.recv_timeout(WAIT).unwrap())
        .unwrap();
    drop(pool);
    start.send(()).unwrap();

    assert_eq!(
        current.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(peer.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    assert_eq!(saw_report.try_recv(), Err(mpsc::TryRecvError::Empty));
    release_peer.send(()).unwrap();
    assert_eq!(
        saw_report.recv_timeout(WAIT).unwrap(),
        [(0, JoinOutcome::SkippedSelf), (1, JoinOutcome::Joined)]
    );
    assert!(peer.channel.is_reusable());
    assert!(!current.channel.is_reusable());
    release_self.send(()).unwrap();
    assert_eq!(saw_late.recv_timeout(WAIT), Ok(Err(SlotCancelled)));
    assert!(current.channel.wait_drained(WAIT));
    assert_eq!(
        current.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
}

fn receive<D, E>(receiver: &mut SlotReceiver<D, E>) -> SlotEvent<D, E> {
    let event = receiver.recv_timeout(WAIT).unwrap();
    receiver.ack();
    event
}
