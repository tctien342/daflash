use super::*;
use crate::{
    cpu::tests::{fixture_config, fixture_weights},
    request::StartError,
    slots::{SlotCancelled, SlotEvent},
};
use std::{
    num::NonZeroU64,
    sync::{Mutex, mpsc::sync_channel},
    time::Duration,
};

const WATCHDOG: Duration = Duration::from_secs(5);
const WAIT_TICKS: u64 = 5;
type TestEngine = Engine<(u32, u64, Vec<f32>), bool>;
type TestStart<'a> = ClaimedStart<'a, (u32, u64, Vec<f32>), bool>;

fn fixture(slots: usize, charges: usize) -> TestEngine {
    let cfg = fixture_config();
    let weights = Arc::new(fixture_weights(&cfg));
    let charge = next_step_state_bytes(&cfg, 0).unwrap();
    Engine::new(cfg, weights, slots, charge * charges)
}

fn lane<'a>(engine: &'a TestEngine, clock: &'a AtomicU64) -> Lane<'a, (u32, u64, Vec<f32>), bool> {
    Lane::new(
        engine,
        Limits {
            count: 2,
            bytes: 256,
            wait_ticks: NonZeroU64::new(WAIT_TICKS).unwrap(),
        },
        clock,
    )
}

fn claim(result: Transition<'_, (u32, u64, Vec<f32>), bool>) -> TestStart<'_> {
    let Attempt::Claimed(start) = result.attempt else {
        panic!("expected real epoch and precharge")
    };
    start
}

fn wait(result: Transition<'_, (u32, u64, Vec<f32>), bool>) -> (OfferSeq, u64) {
    let Attempt::Waiting(id, revision) = result.attempt else {
        panic!("expected a validated pending request")
    };
    (id, revision)
}

fn run(
    cpu: OwnedCpuSession,
    prompt: Box<[u32]>,
    slot: &mut SlotWriter<(u32, u64, Vec<f32>), bool>,
) -> bool {
    let mut cpu = cpu;
    for id in prompt {
        let Ok(Ok(logits)) = slot.step(|| cpu.step(id)) else {
            return false;
        };
        if slot.commit((id, cpu.position(), logits)).is_err() {
            return false;
        }
    }
    true
}

#[test]
fn waiter_has_no_cpu_charge_and_reuses_only_after_real_drain() {
    let engine = fixture(1, 1);
    let clock = AtomicU64::new(0);
    let mut lane = lane(&engine, &clock);
    let (granted, in_step) = sync_channel(1);
    let (step, hold_step) = sync_channel(1);
    let (retired, step_retired) = sync_channel(1);
    let (drain, hold_drain) = sync_channel(1);
    let mut old = claim(lane.offer(&[2]))
        .launch(
            move |mut cpu, _, slot| {
                let late = slot.step(|| {
                    granted.send(()).unwrap();
                    hold_step.recv_timeout(WATCHDOG).unwrap();
                    cpu.step(2).unwrap()
                });
                assert_eq!(late, Err(SlotCancelled));
                assert_eq!(cpu.position(), 1);
                assert_eq!(
                    slot.step(|| panic!("detached worker granted a new step")),
                    Err(SlotCancelled)
                );
                retired.send(()).unwrap();
                hold_drain.recv_timeout(WATCHDOG).unwrap();
                drop(cpu);
                false
            },
            false,
        )
        .unwrap();
    in_step.recv_timeout(WATCHDOG).unwrap();
    assert!(matches!(
        lane.offer(&[u32::MAX]).attempt,
        Attempt::Rejected(Decline::Invalid)
    ));
    let (first, seen) = wait(lane.offer(&[0]));
    let (second, _) = wait(lane.offer(&[1]));
    assert_eq!(lane.gate.len(), 2);
    assert!(lane.gate.queued_bytes() > 0);
    assert_eq!(engine.budget.used_bytes(), engine.first_bytes);
    old.cancel();
    assert_eq!(engine.reuse.revision(), Some(seen));
    step.send(()).unwrap();
    step_retired.recv_timeout(WATCHDOG).unwrap();
    assert_eq!(engine.budget.used_bytes(), engine.first_bytes);
    assert_eq!(engine.reuse.revision(), Some(seen));
    assert_eq!(wait(lane.advance(first)).0, first);
    drain.send(()).unwrap();
    let released = engine
        .reuse
        .wait_after(seen, WATCHDOG)
        .expect("reusable notice after detach and actual drain");
    assert_eq!(engine.budget.used_bytes(), 0);
    assert_eq!(wait(lane.advance(second)).0, second);
    assert!(matches!(
        lane.offer(&[2]).attempt,
        Attempt::Rejected(Decline::Policy(Reject::QueueFull))
    ));

    let first = claim(lane.advance(first));
    assert_eq!(engine.budget.used_bytes(), engine.first_bytes);
    let mut receiver = first.launch(run, false).unwrap();
    let SlotEvent::Delta((id, position, row)) = receiver.recv_timeout(WATCHDOG).unwrap() else {
        panic!("committed CPU step")
    };
    assert_eq!((id, position), (0, 1));
    assert!(!row.is_empty() && row.iter().all(|x| x.is_finite()));
    receiver.ack();
    assert_eq!(receiver.recv_timeout(WATCHDOG), Ok(SlotEvent::End(true)));
    // Worker returned and charge refunded, but consumer still owns its End credit.
    assert_eq!(engine.budget.used_bytes(), 0);
    assert_eq!(engine.reuse.revision(), Some(released));
    assert_eq!(wait(lane.advance(second)).0, second);
    receiver.ack();
    // The event was published before registering the wait. A revision check must still see it.
    assert!(engine.reuse.wait_after(released, Duration::ZERO).is_some());
    let second = claim(lane.advance(second));
    assert_eq!(engine.budget.used_bytes(), engine.first_bytes);
    let mut receiver = second.launch(run, false).unwrap();
    let SlotEvent::Delta((id, position, second_row)) = receiver.recv_timeout(WATCHDOG).unwrap()
    else {
        panic!("committed CPU step")
    };
    assert_eq!((id, position), (1, 1));
    assert_ne!(
        row, second_row,
        "distinct input must be observable in real CPU logits"
    );
    receiver.ack();
    assert_eq!(receiver.recv_timeout(WATCHDOG), Ok(SlotEvent::End(true)));
    receiver.ack();
    assert_eq!(
        (
            lane.gate.len(),
            lane.gate.queued_bytes(),
            engine.budget.used_bytes()
        ),
        (0, 0, 0)
    );
}

#[test]
fn expiry_cancel_abandon_failure_and_close_refund_once() {
    let engine = fixture(1, 1);
    let clock = AtomicU64::new(0);
    let mut lane = lane(&engine, &clock);
    let active = claim(lane.offer(&[2]));
    let (expires, seen) = wait(lane.offer(&[0]));
    clock.store(1, Ordering::SeqCst);
    let (next, _) = wait(lane.offer(&[1]));
    drop(active);
    let released = engine.reuse.wait_after(seen, Duration::ZERO).unwrap();
    clock.store(WAIT_TICKS, Ordering::SeqCst);
    assert!(matches!(
        lane.advance(expires).attempt,
        Attempt::Rejected(Decline::Policy(Reject::Expired))
    ));
    assert!(!lane.cancel(expires));
    assert_eq!(engine.budget.used_bytes(), 0);
    assert_eq!(engine.reuse.revision(), Some(released));

    let won = claim(lane.advance(next)); // Before its own deadline.
    assert!(!lane.cancel(next), "the ticket cannot revoke a moved grant");
    assert_eq!(engine.budget.used_bytes(), engine.first_bytes);
    let (withdraw, _) = wait(lane.offer(&[0]));
    let (peer, _) = wait(lane.offer(&[2]));
    assert!(lane.cancel(withdraw));
    assert!(!lane.cancel(withdraw));
    drop(won); // Cancel at grant-before-launch; refund must precede reusable notice.
    assert!(engine.reuse.wait_after(released, Duration::ZERO).is_some());
    let peer = claim(lane.advance(peer));
    assert_eq!(engine.budget.used_bytes(), engine.first_bytes);
    let mut failed = peer
        .launch(
            |mut cpu, _, slot| {
                assert!(slot.step(|| cpu.step(u32::MAX)).unwrap().is_err());
                assert_eq!(cpu.position(), 0);
                false
            },
            false,
        )
        .unwrap();
    assert_eq!(failed.recv_timeout(WATCHDOG), Ok(SlotEvent::End(false)));
    assert_eq!(engine.budget.used_bytes(), 0);
    let (queued_on_end, _) = wait(lane.offer(&[1]));
    lane.close();
    assert!(!lane.cancel(queued_on_end));
    assert!(matches!(
        lane.advance(queued_on_end).attempt,
        Attempt::Rejected(Decline::Policy(Reject::Stopped))
    ));
    failed.ack();
    assert_eq!(
        (
            lane.gate.len(),
            lane.gate.queued_bytes(),
            engine.budget.used_bytes()
        ),
        (0, 0, 0)
    );
}

#[test]
fn a_coalesced_notice_preserves_fifo_even_with_a_free_second_slot() {
    let engine = fixture(2, 2);
    let clock = AtomicU64::new(0);
    let mut lane = lane(&engine, &clock);
    let mut a = claim(lane.offer(&[2])).launch(run, false).unwrap();
    let mut b = claim(lane.offer(&[2])).launch(run, false).unwrap();
    let (first, seen) = wait(lane.offer(&[0]));
    let (second, _) = wait(lane.offer(&[1]));
    for receiver in [&mut a, &mut b] {
        assert!(matches!(
            receiver.recv_timeout(WATCHDOG),
            Ok(SlotEvent::Delta(_))
        ));
        receiver.ack();
        assert_eq!(receiver.recv_timeout(WATCHDOG), Ok(SlotEvent::End(true)));
        receiver.ack();
    }
    let revision = engine.reuse.wait_after(seen, Duration::ZERO).unwrap();
    assert_eq!(revision, seen + 2);
    assert_eq!(lane.head(), Some(first));
    let a = claim(lane.advance(first));
    let (newcomer, _) = wait(lane.offer(&[2])); // Room in both the pool and FIFO, but no bypass.
    assert_eq!(wait(lane.advance(newcomer)).0, newcomer);
    assert_eq!(lane.head(), Some(second));
    let b = claim(lane.advance(second)); // Same revision, no additional hint required.
    assert_eq!(engine.budget.used_bytes(), 2 * engine.first_bytes);
    assert_eq!(engine.reuse.revision(), Some(revision));
    assert!(lane.cancel(newcomer));
    drop((a, b));
    assert_eq!(engine.budget.used_bytes(), 0);
}

#[test]
fn opportunistic_expiry_is_reported_once_before_reusing_queue_bytes() {
    let engine = fixture(1, 1);
    let clock = AtomicU64::new(0);
    let mut lane = Lane::new(
        &engine,
        Limits {
            count: 1,
            bytes: engine.prepare(&[0]).unwrap().bytes,
            wait_ticks: NonZeroU64::new(WAIT_TICKS).unwrap(),
        },
        &clock,
    );
    let active = claim(lane.offer(&[2]));
    let (old, _) = wait(lane.offer(&[0]));
    clock.store(WAIT_TICKS, Ordering::SeqCst);
    let outcome = lane.offer(&[1]);
    assert_eq!(outcome.expired, [old]);
    let (new, _) = wait(outcome);
    assert_ne!(old, new);
    assert!(lane.advance(old).expired.is_empty());
    assert!(!lane.cancel(old));
    drop(active);
    drop(claim(lane.advance(new)));
    assert_eq!(
        (lane.gate.queued_bytes(), engine.budget.used_bytes()),
        (0, 0)
    );
}

#[test]
fn reduced_constructor_refuses_foreign_or_short_precharge_without_recharging() {
    let engine = fixture(1, 1);
    let foreign = CpuByteBudget::new(engine.first_bytes);
    for (budget, bytes) in [
        (&foreign, engine.first_bytes),
        (&engine.budget, engine.first_bytes - 1),
    ] {
        let permit = budget.try_reserve(bytes).unwrap();
        assert!(
            ReducedAdmission::from_precharge(
                engine.cfg,
                Arc::clone(&engine.weights),
                &engine.budget,
                permit
            )
            .is_none()
        );
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn pool_rechecks_deadline_before_debit_and_busy_bytes_do_not_queue() {
    let engine = fixture(1, 1);
    let clock = AtomicU64::new(0);
    let mut lane = lane(&engine, &clock);
    let active = claim(lane.offer(&[0]));
    let (id, seen) = wait(lane.offer(&[1]));
    drop(active);
    let revision = engine.reuse.wait_after(seen, Duration::ZERO).unwrap();
    let mut retired = Retired::new();
    // The gate saw a live head. Advance the virtual clock right before the
    // typed pool decision, independently of the earlier queue expiry check.
    let outcome =
        lane.gate
            .advance_deferred(id, WAIT_TICKS - 1, revision, &mut retired, |_, deadline| {
                clock.store(WAIT_TICKS, Ordering::SeqCst);
                engine.probe(&clock, deadline)
            });
    assert!(matches!(outcome, Decision::Rejected(Reject::Expired)));
    drop(retired);
    assert_eq!(engine.budget.used_bytes(), 0);
    assert_eq!(engine.reuse.revision(), Some(revision));

    let held = engine.budget.try_reserve(engine.first_bytes).unwrap();
    assert!(matches!(
        lane.offer(&[0]).attempt,
        Attempt::Rejected(Decline::Policy(Reject::ByteBusy))
    ));
    assert_eq!(lane.gate.len(), 0);
    assert_eq!(engine.reuse.revision(), Some(revision));
    drop(held);
    drop(claim(lane.offer(&[0])));
    assert_eq!(engine.budget.used_bytes(), 0);
}

#[test]
fn q0_uses_the_existing_byte_first_path_and_refunds_on_slot_full() {
    let engine = fixture(1, 1);
    let mut blocker = engine.pool.try_submit(|_| true).unwrap();
    assert_eq!(blocker.recv_timeout(WATCHDOG), Ok(SlotEvent::End(true)));
    let held = engine.budget.try_reserve(engine.first_bytes).unwrap();
    let start = |budget| {
        super::super::submit_immediate(
            &engine.pool,
            || ReducedAdmission::reserve(engine.cfg, Arc::clone(&engine.weights), budget),
            |_, _| panic!("full slot starts no job"),
        )
    };
    assert!(matches!(
        start(&engine.budget),
        Err(StartError::StateBusy(_))
    ));
    let too_small = CpuByteBudget::new(engine.first_bytes - 1);
    assert!(matches!(
        start(&too_small),
        Err(StartError::StateTooLarge(_))
    ));
    drop(held);
    assert!(matches!(start(&engine.budget), Err(StartError::Full)));
    assert_eq!(engine.budget.used_bytes(), 0);
    blocker.ack();
}

#[test]
fn arbitrary_retired_input_drop_runs_after_unlock_with_charge_held() {
    struct Payload<'a> {
        serial: &'a Mutex<()>,
        budget: &'a CpuByteBudget,
    }
    impl Drop for Payload<'_> {
        fn drop(&mut self) {
            assert!(
                self.serial.try_lock().is_ok(),
                "retirement must not run Drop under arbitration lock"
            );
            assert_eq!(
                self.budget.used_bytes(),
                9,
                "payload must still be covered during Drop"
            );
        }
    }
    let serial = Mutex::new(());
    let pending = CpuByteBudget::new(9); // Separate from CPU state accounting.
    let mut gate = Gate::new(Limits {
        count: 1,
        bytes: 9,
        wait_ticks: NonZeroU64::new(1).unwrap(),
    });
    let mut retired = Retired::new();
    let id = {
        let _serialized = serial.lock().unwrap();
        let decision = gate.offer_deferred(
            ChargedInput {
                payload: (
                    Payload {
                        serial: &serial,
                        budget: &pending,
                    },
                    pending.try_reserve(9).unwrap(),
                ),
                bytes: 9,
            },
            0,
            0,
            &mut retired,
            |_, _| Probe::<()>::NoSlot,
        );
        let Decision::Waiting(id) = decision else {
            panic!("expected waiter")
        };
        assert!(gate.cancel_deferred(id, &mut retired));
        assert_eq!(pending.used_bytes(), 9);
        id
    };
    drop(retired);
    assert_eq!(pending.used_bytes(), 0);
    assert!(!gate.cancel_deferred(id, &mut Retired::new()));
}
