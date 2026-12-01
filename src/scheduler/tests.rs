use super::{CpuByteAdmissionError, CpuByteBudget};
use crate::slots::{SlotCancelled, SlotEvent, SlotPool, SubmitError};
use std::sync::Barrier;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(5);

#[test]
fn distinguishes_impossible_size_from_temporary_contention() {
    let budget = CpuByteBudget::new(10);
    let first = budget.try_reserve(6).unwrap();
    assert_eq!(budget.limit_bytes(), 10);
    assert_eq!(
        budget.try_reserve(11).unwrap_err(),
        CpuByteAdmissionError::TooLarge {
            required_bytes: 11,
            limit_bytes: 10,
        }
    );
    assert_eq!(
        budget.try_reserve(5).unwrap_err(),
        CpuByteAdmissionError::Full {
            additional_bytes: 5,
            available_bytes: 4,
        }
    );
    assert_eq!(budget.used_bytes(), 6);
    drop(first);
    let second = budget.try_reserve(5).unwrap();
    assert_eq!(budget.used_bytes(), 5);
    drop(second);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn rejected_growth_is_atomic_and_smaller_steps_keep_the_high_water_mark() {
    let budget = CpuByteBudget::new(10);
    let mut first = budget.try_reserve(6).unwrap();
    let second = budget.try_reserve(3).unwrap();
    assert_eq!(
        first.try_grow_to(11),
        Err(CpuByteAdmissionError::TooLarge {
            required_bytes: 11,
            limit_bytes: 10,
        })
    );
    assert_eq!(
        first.try_grow_to(10),
        Err(CpuByteAdmissionError::Full {
            additional_bytes: 4,
            available_bytes: 1,
        })
    );
    assert_eq!(budget.used_bytes(), 9);
    first.try_grow_to(7).unwrap();
    first.try_grow_to(4).unwrap();
    assert_eq!(budget.used_bytes(), 10);
    drop(first);
    assert_eq!(budget.used_bytes(), 3);
    drop(second);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn byte_arithmetic_handles_zero_and_usize_max() {
    let disabled = CpuByteBudget::new(0);
    let empty = disabled.try_reserve(0).unwrap();
    assert_eq!(
        disabled.try_reserve(1).unwrap_err(),
        CpuByteAdmissionError::TooLarge {
            required_bytes: 1,
            limit_bytes: 0,
        }
    );
    drop(empty);
    assert_eq!(disabled.used_bytes(), 0);

    let budget = CpuByteBudget::new(usize::MAX);
    let mut first = budget.try_reserve(usize::MAX - 1).unwrap();
    let last = budget.try_reserve(1).unwrap();
    assert_eq!(
        first.try_grow_to(usize::MAX),
        Err(CpuByteAdmissionError::Full {
            additional_bytes: 1,
            available_bytes: 0,
        })
    );
    drop(last);
    first.try_grow_to(usize::MAX).unwrap();
    assert_eq!(budget.used_bytes(), usize::MAX);
    drop(first);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn concurrent_growth_never_double_spends_the_shared_bytes() {
    let budget = CpuByteBudget::new(10);
    let both_ready = Barrier::new(2);
    let outcomes = thread::scope(|scope| {
        let attempts = [
            budget.try_reserve(4).unwrap(),
            budget.try_reserve(4).unwrap(),
        ]
        .map(|mut reservation| {
            let ready = &both_ready;
            scope.spawn(move || {
                ready.wait();
                let outcome = reservation.try_grow_to(6);
                (reservation, outcome)
            })
        });
        attempts.map(|attempt| attempt.join().unwrap())
    });
    let denied = Err(CpuByteAdmissionError::Full {
        additional_bytes: 2,
        available_bytes: 0,
    });
    assert!(matches!(
        (outcomes[0].1, outcomes[1].1),
        (Ok(()), Err(_)) | (Err(_), Ok(()))
    ));
    assert!(outcomes.iter().any(|(_, outcome)| *outcome == denied));
    assert_eq!(budget.used_bytes(), 10);
    drop(outcomes);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn dropping_prefill_receiver_keeps_bytes_charged_until_step_drains() {
    // Two slots, but enough state bytes for only one request's prefill.
    let budget = CpuByteBudget::new(10);
    let pool = SlotPool::<(), Result<(), SlotCancelled>>::new(2, 1);
    let reservation = budget.try_reserve(6).unwrap();
    let (entered, in_step) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let (drained, completion) = mpsc::channel();
    let receiver = pool
        .try_submit(move |writer| {
            let result = writer.step(|| {
                entered.send(()).unwrap();
                gate.recv_timeout(WAIT).unwrap();
            });
            drop(reservation);
            drained.send(result).unwrap();
            result
        })
        .unwrap();

    in_step.recv_timeout(WAIT).unwrap();
    let full = CpuByteAdmissionError::Full {
        additional_bytes: 6,
        available_bytes: 4,
    };
    assert_eq!(budget.try_reserve(6).unwrap_err(), full);
    drop(receiver);
    assert_eq!(budget.try_reserve(6).unwrap_err(), full);
    release.send(()).unwrap();
    assert_eq!(completion.recv_timeout(WAIT).unwrap(), Err(SlotCancelled));

    // Re-admit after the reader returns. The new worker can grow for a subsequent
    // step, and release its bytes on completion, even before End is acknowledged.
    let mut next = budget.try_reserve(6).unwrap();
    let worker_budget = budget.clone();
    let mut receiver = pool
        .try_submit(move |writer| {
            writer.step(|| assert_eq!(worker_budget.used_bytes(), 6))?;
            next.try_grow_to(9).unwrap();
            writer.step(|| assert_eq!(worker_budget.used_bytes(), 9))?;
            drop(next);
            Ok(())
        })
        .unwrap();
    assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::End(Ok(()))));
    assert_eq!(budget.used_bytes(), 0);
    receiver.ack();
}

#[test]
fn slot_full_drops_an_unstarted_jobs_reservation() {
    let budget = CpuByteBudget::new(10);
    let pool = SlotPool::<(), ()>::new(1, 1);
    let first = budget.try_reserve(4).unwrap();
    let (release, gate) = mpsc::channel();
    let receiver = pool
        .try_submit(move |_| {
            gate.recv_timeout(WAIT).unwrap();
            drop(first);
        })
        .unwrap();
    let unused = budget.try_reserve(6).unwrap();
    assert!(matches!(
        pool.try_submit(move |_| drop(unused)),
        Err(SubmitError::Full)
    ));
    assert_eq!(budget.used_bytes(), 4);
    release.send(()).unwrap();
    drop(receiver);
    drop(pool);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn worker_unwind_returns_its_reservation() {
    let budget = CpuByteBudget::new(10);
    let pool = SlotPool::<(), ()>::new(1, 1);
    let reservation = budget.try_reserve(10).unwrap();
    let mut receiver = pool
        .try_submit(move |writer| {
            let _reservation = reservation;
            let _ = writer.step(|| panic!("fixture CPU step panicked"));
        })
        .unwrap();
    assert_eq!(
        receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(budget.used_bytes(), 0);
}
