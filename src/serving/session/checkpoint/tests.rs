use super::*;
use crate::{
    cpu::{
        CpuCheckpointCounters, CpuError, checkpoint_cpu_counters, greedy,
        tests::{fixture_config, fixture_weights},
        with_checkpoint_copy_hook,
    },
    loader::VerifiedShard,
    model::{Attention, QfnConfig},
    profiles::{OperatorPolicy, RouteCapabilities},
    scheduler::CpuByteAdmissionError,
    serving::session::reduced::ReducedAdmission,
    slots::{SlotEvent, SlotPool, SubmitError},
};
use std::{sync::mpsc::sync_channel, time::Duration};

const WAIT: Duration = Duration::from_secs(5);
const PREFIX: [u32; 5] = [0, 2, 0, 2, 2];
const A: [u32; 2] = [0, 2];
const B: [u32; 2] = [2, 0];
const STATE: usize = 3504;
const SOURCE: usize = 6644 + 12;
const SEAL: usize = STATE + 12 + 5 * 4;
const RESTORE: usize = 6676 + 12;
const FIRST_STEP: usize = 6676 + 2 * 12;
const P8_STEP: usize = 6700 + 2 * 12;
const CAP: usize = 50_000;
type Bits = [u32; 3];

struct Fixture {
    cfg: QfnConfig,
    weights: Arc<VerifiedShard>,
}

impl Fixture {
    fn new() -> Self {
        let mut cfg = fixture_config();
        cfg.context_length = 9;
        cfg.layers[3] = Attention::Qsa {
            compression_ratio: 3,
        };
        cfg.qsa.indexer_top_k = 3;
        let weights = Arc::new(fixture_weights(&cfg));
        Self { cfg, weights }
    }

    fn bind(&self, slot: &mut SlotWriter<(), ()>, budget: &CpuByteBudget) -> OwnedCpuSession {
        let admission = ReducedAdmission::reserve(self.cfg, Arc::clone(&self.weights), budget)
            .expect("initial admission");
        slot.step(|| admission.bind()).unwrap().unwrap()
    }

    fn replay(&self, slot: &mut SlotWriter<(), ()>, suffix: [u32; 2]) -> ([Bits; 4], u32) {
        let ledger = CpuByteBudget::new(CAP);
        let mut cpu = self.bind(slot, &ledger);
        let mut rows = [[0; 3]; 4];
        for (i, id) in PREFIX.into_iter().chain(suffix).enumerate() {
            let row = slot
                .step(|| cpu.step(id).map(|row| bits(&row)))
                .unwrap()
                .unwrap();
            assert_eq!(cpu.position(), (i + 1) as u64);
            if let Some(p) = i.checked_sub(4) {
                rows[p] = row;
            }
        }
        let id = greedy(&rows[2].map(f32::from_bits)).unwrap();
        rows[3] = slot
            .step(|| cpu.step(id).map(|row| bits(&row)))
            .unwrap()
            .unwrap();
        assert_eq!(cpu.position(), 8);
        drop(cpu);
        assert_eq!(ledger.used_bytes(), 0);
        (rows, id)
    }
}

fn profile(limit: usize) -> ResolvedProfile {
    OperatorPolicy::new(
        "reduced",
        9,
        RouteCapabilities {
            base_context_limit: 9,
            rope_scales: vec![RopeScale::X1],
            qualified_aliases: Vec::new(),
        },
    )
    .unwrap()
    .resolve("reduced", Some(limit), None)
    .unwrap()
}

fn request<'a>(
    owner: &'a Owner,
    budget: &'a CpuByteBudget,
    generation: &'a CpuGeneration,
) -> ForkRequest<'a> {
    ForkRequest {
        owner,
        budget,
        generation,
        schema: crate::cpu::CpuStateSchema::TypedV1.version(),
        profile: profile(9),
        prefix: &PREFIX,
        continuation: 3,
    }
}

fn bits(row: &[f32]) -> Bits {
    <&[f32; 3]>::try_from(row).unwrap().map(f32::to_bits)
}

fn no_steps(before: &CpuCheckpointCounters, after: &CpuCheckpointCounters) {
    assert_eq!(after.step_attempts, before.step_attempts);
    assert_eq!(after.step_prepares, before.step_prepares);
    assert_eq!(after.step_commits, before.step_commits);
}

fn no_copy(before: &CpuCheckpointCounters) {
    let after = checkpoint_cpu_counters();
    no_steps(before, &after);
    assert_eq!(after.copy_attempts, before.copy_attempts);
    assert_eq!(after.copy_allocations, before.copy_allocations);
    assert_eq!(after.copied_buffers, before.copied_buffers);
}

fn run(run: impl FnOnce(&mut SlotWriter<(), ()>) + Send + 'static) {
    let pool = SlotPool::new(1, 1);
    let mut receiver = pool.try_submit(run).unwrap();
    assert_eq!(receiver.recv_timeout(WAIT).unwrap(), SlotEvent::End(()));
    receiver.ack();
}

fn source_row(source: &Source<'_>) -> Bits {
    let row = source.decision.as_ref().unwrap();
    assert!(row.tag.matches(source.request.generation, 5));
    assert_eq!(source.cpu.position(), 5);
    assert_eq!(source.cpu.committed_state_bytes(), STATE);
    bits(&row.row)
}

#[test]
fn private_checkpoint_restores_twice_without_replaying_and_matches_p5_to_p8() {
    run(|slot| {
        let fixture = Fixture::new();
        let oracle_a = fixture.replay(slot, A);
        let oracle_b = fixture.replay(slot, B);
        let budget = CpuByteBudget::new(CAP);
        let cpu = fixture.bind(slot, &budget);
        let generation = cpu.cpu.checkpoint_generation();
        let owner = Owner::issue();
        let req = request(&owner, &budget, &generation);
        let mut source = Source::new(cpu, req).unwrap();
        let before = checkpoint_cpu_counters();
        source.prefill(slot).unwrap();
        let after = checkpoint_cpu_counters();
        assert_eq!(after.step_attempts - before.step_attempts, 5);
        assert_eq!(after.step_prepares - before.step_prepares, 5);
        assert_eq!(after.step_commits - before.step_commits, 5);
        assert_eq!(source_row(&source), oracle_a.0[0]);
        assert_eq!(oracle_a.0[0], oracle_b.0[0]);
        assert!(
            oracle_a.0[0]
                .iter()
                .all(|&word| f32::from_bits(word).is_finite())
        );
        // The historical p5 row was captured on arm64 macOS. The restore
        // contract on every target is bitwise equality with fresh local replay.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(oracle_a.0[0], [0xbc96_19fa, 0xbcce_a63e, 0x3d8a_a20a]);
        assert_eq!(budget.used_bytes(), SOURCE);

        let seal = source.seal(slot).unwrap();
        assert_eq!(budget.used_bytes(), SOURCE + SEAL);
        assert!(matches!(source.seal(slot), Err(Error::AlreadySealed)));
        drop(source);
        drop(fixture); // The seal's immutable graph lease retains the tensor backing.
        assert_eq!(budget.used_bytes(), SEAL);

        let before = checkpoint_cpu_counters();
        let mut a = seal.restore(slot, req).unwrap();
        let after_a = checkpoint_cpu_counters();
        no_steps(&before, &after_a);
        assert_eq!(after_a.copy_attempts - before.copy_attempts, 1);
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);
        let mut b = seal.restore(slot, req).unwrap();
        let after_b = checkpoint_cpu_counters();
        no_steps(&after_a, &after_b);
        assert_eq!(after_b.copy_attempts - after_a.copy_attempts, 1);
        assert_eq!(budget.used_bytes(), SEAL + 2 * RESTORE);
        for child in [&a, &b] {
            assert_eq!(child.position().unwrap(), 5);
            assert_eq!(child.cpu.as_ref().unwrap().committed_state_bytes(), STATE);
            assert_eq!(bits(child.row().unwrap()), oracle_a.0[0]);
        }

        for (i, (input_a, input_b)) in A.into_iter().zip(B).enumerate() {
            let before_b = bits(b.row().unwrap());
            a.step(slot, input_a).unwrap();
            assert_eq!(bits(a.row().unwrap()), oracle_a.0[i + 1]);
            assert_eq!(bits(b.row().unwrap()), before_b);
            assert_eq!(bits(seal.row(req).unwrap()), oracle_a.0[0]);
            b.step(slot, input_b).unwrap();
            let p = 6 + i as u64;
            assert_eq!(a.position().unwrap(), p);
            assert_eq!(b.position().unwrap(), p);
            assert_eq!(bits(b.row().unwrap()), oracle_b.0[i + 1]);
            assert_ne!(bits(a.row().unwrap()), bits(b.row().unwrap()));
            assert_eq!(budget.used_bytes(), SEAL + 2 * FIRST_STEP);
        }
        // An authorized child must remain usable when the immutable seal's last owner drops.
        drop(seal);
        assert_eq!(budget.used_bytes(), 2 * FIRST_STEP);
        for (i, (mut child, (oracle, expected_greedy))) in
            [(a, oracle_a), (b, oracle_b)].into_iter().enumerate()
        {
            let id = greedy(child.row().unwrap()).unwrap();
            assert_eq!(id, expected_greedy);
            child.step(slot, id).unwrap();
            assert_eq!(child.position().unwrap(), 8);
            assert_eq!(bits(child.row().unwrap()), oracle[3]);
            assert_eq!(budget.used_bytes(), (1 - i) * FIRST_STEP + P8_STEP);
            assert!(matches!(child.step(slot, id), Err(Error::Profile)));
        }
        let end = checkpoint_cpu_counters();
        assert_eq!(end.step_attempts - after_b.step_attempts, 6);
        assert_eq!(end.step_prepares - after_b.step_prepares, 6);
        assert_eq!(end.step_commits - after_b.step_commits, 6);
        assert_eq!(budget.used_bytes(), 0);
        println!("matched=5 restored=5 replayed=0 fresh=3 per child; producer=5 oracle=16");
        println!(
            "A bits p5–8: {:08x?}; B bits p5–8: {:08x?}",
            oracle_a.0, oracle_b.0
        );
    });
}

#[test]
fn private_checkpoint_identity_denials_do_not_read_or_copy_a_row() {
    run(|slot| {
        let fixture = Fixture::new();
        let budget = CpuByteBudget::new(CAP);
        let cpu = fixture.bind(slot, &budget);
        let generation = cpu.cpu.checkpoint_generation();
        let owner = Owner::issue();
        let req = request(&owner, &budget, &generation);
        let mut source = Source::new(cpu, req).unwrap();
        source.prefill(slot).unwrap();
        let expected = source_row(&source);
        let before = checkpoint_cpu_counters();
        source.decision.as_mut().unwrap().tag.position = 4;
        assert!(matches!(source.seal(slot), Err(Error::Decision)));
        no_copy(&before);
        assert_eq!(budget.used_bytes(), SOURCE);
        source.decision.as_mut().unwrap().tag.position = 5;
        let seal = source.seal(slot).unwrap();
        drop(source);

        let other_owner = Owner::issue();
        let other_ledger = CpuByteBudget::new(CAP);
        let other_cpu = fixture.bind(slot, &other_ledger);
        let other_generation = other_cpu.cpu.checkpoint_generation();
        drop(other_cpu);
        let wrong_prefix = [0, 2, 2, 2, 2]; // Same length and the same last two IDs.
        for (bad, expected_error) in [
            (
                ForkRequest {
                    owner: &other_owner,
                    ..req
                },
                Error::Owner,
            ),
            (
                ForkRequest {
                    budget: &other_ledger,
                    ..req
                },
                Error::Ledger,
            ),
            (
                ForkRequest {
                    generation: &other_generation,
                    ..req
                },
                Error::Generation,
            ),
            (ForkRequest { schema: 0, ..req }, Error::Schema),
            (
                ForkRequest {
                    profile: profile(8),
                    ..req
                },
                Error::Profile,
            ),
            (
                ForkRequest {
                    prefix: &wrong_prefix,
                    ..req
                },
                Error::Prefix,
            ),
            (
                ForkRequest {
                    continuation: 4,
                    ..req
                },
                Error::Profile,
            ),
        ] {
            let before = checkpoint_cpu_counters();
            let expected_error = std::mem::discriminant(&expected_error);
            assert_eq!(
                std::mem::discriminant(&seal.restore(slot, bad).err().unwrap()),
                expected_error
            );
            assert_eq!(
                std::mem::discriminant(&seal.row(bad).unwrap_err()),
                expected_error
            );
            no_copy(&before);
            assert_eq!(budget.used_bytes(), SEAL);
            assert_eq!(other_ledger.used_bytes(), 0);
            assert_eq!(bits(seal.row(req).unwrap()), expected);
        }
        let child = seal.restore(slot, req).unwrap();
        assert_eq!(bits(child.row().unwrap()), expected);
        assert_eq!(child.position().unwrap(), 5);
        drop(child);
        assert_eq!(budget.used_bytes(), SEAL);
        drop(seal);
        assert_eq!(budget.used_bytes(), 0);
    });
}

fn shortfall<T>(result: Result<T, Error>, required: usize) {
    assert!(matches!(result, Err(Error::Budget(
        CpuByteAdmissionError::Full { additional_bytes, available_bytes }
    )) if additional_bytes == required && available_bytes == required - 1));
}

#[test]
fn private_checkpoint_one_byte_denials_precede_copy_or_step() {
    run(|slot| {
        let fixture = Fixture::new();
        let budget = CpuByteBudget::new(CAP);
        let consume_except = |free| {
            budget
                .try_reserve(CAP - budget.used_bytes() - free)
                .unwrap()
        };
        let cpu = fixture.bind(slot, &budget);
        let generation = cpu.cpu.checkpoint_generation();
        let owner = Owner::issue();
        let req = request(&owner, &budget, &generation);
        let mut source = Source::new(cpu, req).unwrap();
        source.prefill(slot).unwrap();
        let expected = source_row(&source);
        let pressure = consume_except(SEAL - 1);
        let before = checkpoint_cpu_counters();
        shortfall(source.seal(slot), SEAL);
        no_copy(&before);
        assert_eq!(budget.used_bytes(), CAP - SEAL + 1);
        assert_eq!(source_row(&source), expected);
        drop(pressure);
        assert_eq!(budget.used_bytes(), SOURCE);
        let pressure = consume_except(SEAL);
        let seal = source.seal(slot).unwrap();
        assert_eq!(budget.used_bytes(), CAP);
        drop(pressure);
        assert_eq!(budget.used_bytes(), SOURCE + SEAL);
        drop(source);
        assert_eq!(budget.used_bytes(), SEAL);

        let pressure = consume_except(RESTORE - 1);
        let before = checkpoint_cpu_counters();
        shortfall(seal.restore(slot, req), RESTORE);
        no_copy(&before);
        assert_eq!(budget.used_bytes(), CAP - RESTORE + 1);
        assert_eq!(bits(seal.row(req).unwrap()), expected);
        drop(pressure);
        assert_eq!(budget.used_bytes(), SEAL);
        let pressure = consume_except(RESTORE);
        let mut child = seal.restore(slot, req).unwrap();
        assert_eq!(budget.used_bytes(), CAP);
        drop(pressure);
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);

        let pressure = consume_except(FIRST_STEP - RESTORE - 1);
        let before = checkpoint_cpu_counters();
        assert!(matches!(
            child.step(slot, 0),
            Err(Error::Checkpoint(CpuCheckpointError::Budget(
                CpuByteAdmissionError::Full {
                    additional_bytes: 12,
                    available_bytes: 11
                }
            )))
        ));
        no_copy(&before);
        assert_eq!(budget.used_bytes(), CAP - 11);
        assert_eq!(child.position().unwrap(), 5);
        assert_eq!(bits(child.row().unwrap()), expected);
        drop(pressure);
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);
        let pressure = consume_except(FIRST_STEP - RESTORE);
        let before = checkpoint_cpu_counters();
        assert!(matches!(
            child.step(slot, u32::MAX),
            Err(Error::Checkpoint(CpuCheckpointError::Cpu(
                CpuError::InvalidToken { .. }
            )))
        ));
        let after = checkpoint_cpu_counters();
        assert_eq!(after.step_attempts - before.step_attempts, 1);
        assert_eq!(after.step_commits, before.step_commits);
        assert_eq!(child.position().unwrap(), 5);
        assert_eq!(bits(child.row().unwrap()), expected);
        assert_eq!(budget.used_bytes(), CAP); // A legitimate reservation growth is monotone.
        child.step(slot, 0).unwrap();
        assert_eq!(child.position().unwrap(), 6);
        assert_eq!(budget.used_bytes(), CAP);
        drop(pressure);
        drop(child);
        assert_eq!(budget.used_bytes(), SEAL);
        assert_eq!(bits(seal.row(req).unwrap()), expected);
        drop(seal);
        assert_eq!(budget.used_bytes(), 0);
    });
}

#[test]
fn private_checkpoint_partial_copy_failure_and_panic_release_only_candidate() {
    run(|slot| {
        let fixture = Fixture::new();
        let budget = CpuByteBudget::new(CAP);
        let cpu = fixture.bind(slot, &budget);
        let owner = Arc::new(Owner::issue());
        let generation = cpu.cpu.checkpoint_generation();
        let req = request(&owner, &budget, &generation);
        let mut source = Source::new(cpu, req).unwrap();
        source.prefill(slot).unwrap();
        let expected = source_row(&source);

        let failed_copy = |required| {
            let ledger = budget.clone();
            move |_| {
                assert_eq!(ledger.used_bytes(), required);
                Err(CpuCheckpointError::Cpu(CpuError::Allocation))
            }
        };
        let before = checkpoint_cpu_counters();
        let failed = with_checkpoint_copy_hook(failed_copy(SOURCE + SEAL), || source.seal(slot));
        assert!(matches!(
            failed,
            Err(Error::Checkpoint(CpuCheckpointError::Cpu(
                CpuError::Allocation
            )))
        ));
        assert!(checkpoint_cpu_counters().copied_buffers > before.copied_buffers);
        assert_eq!(budget.used_bytes(), SOURCE);
        assert_eq!(source_row(&source), expected);
        let seal = Arc::new(source.seal(slot).unwrap());
        drop(source);

        let before = checkpoint_cpu_counters();
        let failed =
            with_checkpoint_copy_hook(failed_copy(SEAL + RESTORE), || seal.restore(slot, req));
        assert!(matches!(
            failed,
            Err(Error::Checkpoint(CpuCheckpointError::Cpu(
                CpuError::Allocation
            )))
        ));
        assert!(checkpoint_cpu_counters().copied_buffers > before.copied_buffers);
        assert_eq!(budget.used_bytes(), SEAL);
        assert_eq!(bits(seal.row(req).unwrap()), expected);

        let pool = SlotPool::new(1, 1);
        let (panic_ready, panic_observed) = sync_channel(1);
        let mut receiver = pool
            .try_submit({
                let seal = Arc::clone(&seal);
                let generation = generation.clone();
                let owner = Arc::clone(&owner);
                let budget = budget.clone();
                move |slot: &mut SlotWriter<(), ()>| {
                    let req = request(&owner, &budget, &generation);
                    with_checkpoint_copy_hook(
                        {
                            let ledger = budget.clone();
                            move |_| {
                                assert_eq!(ledger.used_bytes(), SEAL + RESTORE);
                                panic_ready.send(()).unwrap();
                                panic!("injected panic after destination buffer copy");
                            }
                        },
                        || drop(seal.restore(slot, req)),
                    );
                }
            })
            .unwrap();
        panic_observed.recv_timeout(WAIT).unwrap();
        assert_eq!(
            receiver.recv_timeout(WAIT),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        );
        drop(pool); // Join after unwind and payload/permit teardown.
        assert_eq!(budget.used_bytes(), SEAL);
        let child = seal.restore(slot, req).unwrap();
        assert_eq!(bits(child.row().unwrap()), expected);
        drop(seal);
        assert_eq!(budget.used_bytes(), RESTORE);
        drop(child);
        assert_eq!(budget.used_bytes(), 0);
    });
}

#[test]
fn private_checkpoint_detach_after_restore_keeps_charge_until_owner_discards_child() {
    run(|slot| {
        let fixture = Fixture::new();
        let budget = CpuByteBudget::new(CAP);
        let cpu = fixture.bind(slot, &budget);
        let generation = cpu.cpu.checkpoint_generation();
        let owner = Arc::new(Owner::issue());
        let req = request(&owner, &budget, &generation);
        let mut source = Source::new(cpu, req).unwrap();
        source.prefill(slot).unwrap();
        let expected = source_row(&source);
        let seal = Arc::new(source.seal(slot).unwrap());
        drop(source);
        let peer = seal.restore(slot, req).unwrap();
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);

        let pool = SlotPool::new(1, 1);
        let (owned, restore_retired) = sync_channel(1);
        let (resume, detached) = sync_channel(1);
        let (checked, cancellation_checked) = sync_channel(1);
        let mut receiver = pool
            .try_submit({
                let seal = Arc::clone(&seal);
                let generation = generation.clone();
                let owner = Arc::clone(&owner);
                let budget = budget.clone();
                move |slot: &mut SlotWriter<(), ()>| {
                    let req = request(&owner, &budget, &generation);
                    let mut child = seal.restore(slot, req).expect("retired restore");
                    assert_eq!(child.position().unwrap(), 5);
                    assert_eq!(bits(child.row().unwrap()), expected);
                    owned.send(()).unwrap(); // Only a synchronization marker leaves the owner.
                    detached.recv_timeout(WAIT).unwrap();

                    assert_eq!(budget.used_bytes(), SEAL + 2 * RESTORE);
                    let before = checkpoint_cpu_counters();
                    assert!(matches!(child.step(slot, 0), Err(Error::Cancelled)));
                    assert!(matches!(child.row(), Err(Error::Cancelled)));
                    assert_eq!(budget.used_bytes(), SEAL + RESTORE);
                    assert!(matches!(seal.restore(slot, req), Err(Error::Cancelled)));
                    assert!(slot.commit(()).is_err()); // A stale writer cannot publish a delta.
                    no_copy(&before);
                    checked.send(()).unwrap();
                }
            })
            .unwrap();
        restore_retired.recv_timeout(WAIT).unwrap();
        assert_eq!(budget.used_bytes(), SEAL + 2 * RESTORE);
        receiver.cancel();
        assert!(matches!(pool.try_submit(|_| ()), Err(SubmitError::Full)));
        assert_eq!(budget.used_bytes(), SEAL + 2 * RESTORE);
        resume.send(()).unwrap();
        cancellation_checked.recv_timeout(WAIT).unwrap();
        drop(pool); // Join the detached owner after its assertions and cleanup.
        assert_eq!(
            receiver.recv_timeout(WAIT),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        );
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);
        assert_eq!(peer.position().unwrap(), 5);
        assert_eq!(bits(peer.row().unwrap()), expected);
        assert_eq!(bits(seal.row(req).unwrap()), expected);
        drop(peer);
        assert_eq!(budget.used_bytes(), SEAL);
        let restored = seal.restore(slot, req).unwrap();
        assert_eq!(restored.position().unwrap(), 5);
        assert_eq!(bits(restored.row().unwrap()), expected);
        drop(restored);
        drop(seal);
        assert_eq!(budget.used_bytes(), 0);
    });
}

#[test]
fn private_checkpoint_cancel_during_grant_discards_tentative_child() {
    run(|slot| {
        let fixture = Fixture::new();
        let budget = CpuByteBudget::new(CAP);
        let cpu = fixture.bind(slot, &budget);
        let generation = cpu.cpu.checkpoint_generation();
        let owner = Arc::new(Owner::issue());
        let req = request(&owner, &budget, &generation);
        let mut source = Source::new(cpu, req).unwrap();
        source.prefill(slot).unwrap();
        let expected = source_row(&source);
        let seal = Arc::new(source.seal(slot).unwrap());
        drop(source);
        let existing = seal.restore(slot, req).unwrap();
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);

        let pool = SlotPool::new(1, 1);
        let (copied, prepared) = sync_channel(1);
        let (release, unblocked) = sync_channel(1);
        let (drained, completed) = sync_channel(1);
        let receiver = pool
            .try_submit({
                let seal = Arc::clone(&seal);
                let generation = generation.clone();
                let owner = Arc::clone(&owner);
                let budget = budget.clone();
                move |slot: &mut SlotWriter<(), ()>| {
                    let req = request(&owner, &budget, &generation);
                    let tentative = slot.step(|| {
                        // Same complete prepublication path as Seal::restore, held while the ticket is live.
                        let candidate = seal.prepare_restore(req).expect("fully copied child");
                        copied.send(()).unwrap();
                        unblocked.recv_timeout(WAIT).unwrap();
                        candidate
                    });
                    assert!(tentative.is_err());
                    assert_eq!(budget.used_bytes(), SEAL + RESTORE);
                    let before = checkpoint_cpu_counters();
                    assert!(matches!(seal.restore(slot, req), Err(Error::Cancelled)));
                    no_copy(&before);
                    drained.send(()).unwrap();
                }
            })
            .unwrap();
        prepared.recv_timeout(WAIT).unwrap();
        assert_eq!(budget.used_bytes(), SEAL + 2 * RESTORE);
        drop(receiver); // Detach wins before the copy grant retires.
        assert!(matches!(pool.try_submit(|_| ()), Err(SubmitError::Full)));
        assert_eq!(budget.used_bytes(), SEAL + 2 * RESTORE);
        release.send(()).unwrap();
        completed.recv_timeout(WAIT).unwrap();
        drop(pool);
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);
        assert_eq!(bits(existing.row().unwrap()), expected);
        assert_eq!(bits(seal.row(req).unwrap()), expected);
        let restored = seal.restore(slot, req).unwrap();
        assert_eq!(bits(restored.row().unwrap()), expected);
        drop(existing);
        assert_eq!(budget.used_bytes(), SEAL + RESTORE);
        drop(restored);
        assert_eq!(budget.used_bytes(), SEAL);
        drop(seal);
        assert_eq!(budget.used_bytes(), 0);
    });
}
