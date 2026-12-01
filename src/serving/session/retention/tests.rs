//! Acceptance on the real reduced Stage B graph, slot grants and CPU ledger.

use super::*;
use crate::{
    cpu::{
        CpuGeneration, CpuStateSchema, checkpoint_cpu_counters,
        tests::{fixture_config, fixture_weights},
    },
    loader::VerifiedShard,
    model::{Attention, QfnConfig},
    profiles::{OperatorPolicy, ResolvedProfile, RopeScale, RouteCapabilities},
    scheduler::CpuByteAdmissionError,
    serving::session::{OwnedCpuSession, checkpoint::Source, reduced::ReducedAdmission},
    slots::{SlotEvent, SlotPool},
};

const PREFIX: [u32; 5] = [0, 2, 0, 2, 2];
const SEAL: usize = 3_504 + 12 + 5 * 4;
const CHILD: usize = 6_676 + 12;
const CPU_LIMIT: usize = 50_000;
const TTL: Duration = Duration::from_secs(10);
const TICK: Duration = Duration::from_secs(1);

type Slot = SlotWriter<(), ()>;

struct Fixture {
    config: QfnConfig,
    weights: Arc<VerifiedShard>,
}

impl Fixture {
    fn new() -> Self {
        let mut config = fixture_config();
        config.context_length = 9;
        config.layers[3] = Attention::Qsa {
            compression_ratio: 3,
        };
        config.qsa.indexer_top_k = 3;
        let weights = Arc::new(fixture_weights(&config));
        Self { config, weights }
    }

    fn bind(&self, slot: &mut Slot, budget: &CpuByteBudget) -> OwnedCpuSession {
        let admission =
            ReducedAdmission::reserve(self.config, self.weights.clone(), budget).unwrap();
        slot.step(|| admission.bind()).unwrap().unwrap()
    }

    fn seal(
        &self,
        slot: &mut Slot,
        owner: &Owner,
        budget: &CpuByteBudget,
    ) -> (CpuGeneration, Seal) {
        self.seal_prefix(slot, owner, budget, &PREFIX)
    }

    fn seal_prefix(
        &self,
        slot: &mut Slot,
        owner: &Owner,
        budget: &CpuByteBudget,
        prefix: &[u32],
    ) -> (CpuGeneration, Seal) {
        let cpu = self.bind(slot, budget);
        let generation = cpu.cpu.checkpoint_generation();
        let mut source = Source::new(
            cpu,
            ForkRequest {
                prefix,
                ..request(owner, budget, &generation)
            },
        )
        .unwrap();
        source.prefill(slot).unwrap();
        let seal = source.seal(slot).unwrap();
        drop(source);
        (generation, seal)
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
        schema: CpuStateSchema::TypedV1.version(),
        profile: profile(9),
        prefix: &PREFIX,
        continuation: 3,
    }
}

fn run(f: impl FnOnce(&mut Slot) + Send + 'static) {
    let pool = SlotPool::new(1, 1);
    let mut rx = pool.try_submit(f).unwrap();
    // A restore or lookup is never itself a published delta.
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        SlotEvent::End(())
    );
    rx.ack();
}

fn bits(row: &[f32]) -> [u32; 3] {
    <&[f32; 3]>::try_from(row).unwrap().map(f32::to_bits)
}

#[test]
fn retention_scope_denies_before_lookup_and_uses_exact_stage_b_identity() {
    run(|slot| {
        let fixture = Fixture::new();
        let owner = Owner::issue();
        let impostor = Owner::issue();
        let budget = CpuByteBudget::new(CPU_LIMIT);
        let other_budget = CpuByteBudget::new(CPU_LIMIT);
        let (generation, seal) = fixture.seal(slot, &owner, &budget);
        let (_, foreign_owner_seal) = fixture.seal(slot, &impostor, &budget);
        let (foreign_graph, foreign_ledger_seal) = fixture.seal(slot, &owner, &other_budget);
        let req = request(&owner, &budget, &generation);
        let now = Instant::now();
        let mut store = Retention::new(&owner, &budget, 1, SEAL, TTL);
        store.publish(seal, now).unwrap();
        let before = checkpoint_cpu_counters();
        // A scope denial at the deadline must not even retire the existing entry. An impostor
        // uses the same slot, resolved model/profile, CPU graph, prefix and ledger as the owner.
        let deadline = now + TTL;
        let forged = ForkRequest {
            owner: &impostor,
            ..req
        };
        assert!(store.acquire(forged, deadline).is_none());
        assert_eq!(
            store.publish(foreign_owner_seal, deadline),
            Err(PublishError::Scope)
        );
        assert_eq!(
            store.publish(foreign_ledger_seal, deadline),
            Err(PublishError::Scope)
        );
        assert_eq!(checkpoint_cpu_counters(), before);
        assert_eq!(store.entries.len(), 1);
        assert!(matches!(store.entries[0].state, State::Live { .. }));
        assert_eq!(budget.used_bytes(), SEAL);
        assert_eq!(other_budget.used_bytes(), 0);

        // Use a second store epoch with timestamps in order; each mismatch is independent.
        store.expire(deadline);
        assert_eq!(budget.used_bytes(), 0);
        let (generation, seal) = fixture.seal(slot, &owner, &budget);
        store.publish(seal, deadline).unwrap();
        let req = request(&owner, &budget, &generation);
        let before = checkpoint_cpu_counters();
        for denied in [
            ForkRequest {
                budget: &other_budget,
                ..req
            },
            ForkRequest {
                generation: &foreign_graph,
                ..req
            },
            ForkRequest {
                schema: u32::MAX,
                ..req
            },
            ForkRequest {
                profile: profile(8),
                ..req
            },
            ForkRequest {
                prefix: &[0, 2, 2, 2, 2],
                ..req
            },
            ForkRequest {
                prefix: &PREFIX[..4],
                ..req
            },
            ForkRequest {
                continuation: 4,
                ..req
            },
        ] {
            assert!(store.acquire(denied, deadline).is_none());
        }
        assert!(store.acquire(req, deadline).is_some());
        assert_eq!(checkpoint_cpu_counters(), before);
        assert_eq!(budget.used_bytes(), SEAL);
        drop(store);
        assert_eq!(budget.used_bytes(), 0);
    });
}

#[test]
fn retention_expired_reader_restores_without_replay_and_keeps_its_charge() {
    run(|slot| {
        let fixture = Fixture::new();
        let owner = Owner::issue();
        let budget = CpuByteBudget::new(CPU_LIMIT);
        let oracle_budget = CpuByteBudget::new(CPU_LIMIT);
        let mut oracle = fixture.bind(slot, &oracle_budget);
        for id in PREFIX[..4].iter().copied() {
            slot.step(|| oracle.step(id).map(|_| ())).unwrap().unwrap();
        }
        let p5 = slot
            .step(|| oracle.step(PREFIX[4]).map(|row| bits(&row)))
            .unwrap()
            .unwrap();
        let p6 = slot
            .step(|| oracle.step(0).map(|row| bits(&row)))
            .unwrap()
            .unwrap();
        drop(oracle);
        assert_eq!(oracle_budget.used_bytes(), 0);

        let (generation, seal) = fixture.seal(slot, &owner, &budget);
        let req = ForkRequest {
            continuation: 1,
            ..request(&owner, &budget, &generation)
        };
        let now = Instant::now();
        let mut store = Retention::new(&owner, &budget, 1, SEAL, TTL);
        let before = checkpoint_cpu_counters();
        assert_eq!(budget.used_bytes(), SEAL);
        store.publish(seal, now).unwrap();
        let lease = store.acquire(req, now).unwrap();
        let other = store.acquire(req, now + TTL - TICK).unwrap();
        assert!(Rc::ptr_eq(&lease.seal, &other.seal));
        assert_eq!(checkpoint_cpu_counters(), before);
        assert_eq!(budget.used_bytes(), SEAL);
        assert!(store.acquire(req, now + TTL).is_none());
        store.expire(now + TTL);
        assert!(matches!(store.entries[0].state, State::Retired(_)));
        drop(other);
        drop(store); // Retirement and even teardown of the index cannot revoke the reader.
        assert_eq!(budget.used_bytes(), SEAL);

        // The denied child must not replace or borrow the immutable seal's charge.
        let blocker = budget.try_reserve(CPU_LIMIT - SEAL - CHILD + 1).unwrap();
        assert!(
            matches!(lease.restore(slot), Err(Error::Budget(CpuByteAdmissionError::Full {
            additional_bytes: CHILD, available_bytes,
        })) if available_bytes == CHILD - 1)
        );
        assert_eq!(checkpoint_cpu_counters(), before);
        assert_eq!(budget.used_bytes(), CPU_LIMIT - CHILD + 1);
        drop(blocker);
        assert_eq!(budget.used_bytes(), SEAL);
        let mut child = lease.restore(slot).unwrap();
        let after = checkpoint_cpu_counters();
        assert_eq!(after.step_attempts, before.step_attempts);
        assert_eq!(after.step_prepares, before.step_prepares);
        assert_eq!(after.step_commits, before.step_commits);
        assert_eq!(after.copy_attempts, before.copy_attempts + 1);
        assert!(after.copied_buffers > before.copied_buffers);
        assert_eq!(budget.used_bytes(), SEAL + CHILD);
        assert_eq!(child.position().unwrap(), 5);
        assert_eq!(bits(child.row().unwrap()), p5);
        drop(lease);
        assert_eq!(budget.used_bytes(), CHILD);
        child.step(slot, 0).unwrap();
        assert_eq!(child.position().unwrap(), 6);
        assert_eq!(bits(child.row().unwrap()), p6);
        assert!(matches!(child.step(slot, 0), Err(Error::Profile))); // Lease did not widen authority.
        assert_eq!(budget.used_bytes(), CHILD + 12);
        drop(child);
        assert_eq!(budget.used_bytes(), 0);
    });
}

#[test]
fn retention_evicts_oldest_unleased_seals_under_independent_entry_and_byte_caps() {
    run(|slot| {
        let fixture = Fixture::new();
        let owner = Owner::issue();
        let budget = CpuByteBudget::new(CPU_LIMIT);
        for (max_entries, max_bytes) in [(2, 3 * SEAL), (3, 2 * SEAL)] {
            let (old, a) = fixture.seal(slot, &owner, &budget);
            let (other, b) = fixture.seal(slot, &owner, &budget);
            let (new, c) = fixture.seal(slot, &owner, &budget);
            let now = Instant::now();
            let mut store = Retention::new(&owner, &budget, max_entries, max_bytes, TTL);
            let before = checkpoint_cpu_counters();
            store.publish(a, now).unwrap();
            store.publish(b, now + TICK).unwrap();
            assert!(
                store
                    .acquire(request(&owner, &budget, &old), now + TICK)
                    .is_some()
            );
            assert_eq!(budget.used_bytes(), 3 * SEAL);
            store.publish(c, now + TICK).unwrap();
            assert_eq!(checkpoint_cpu_counters(), before);
            assert_eq!(budget.used_bytes(), 2 * SEAL);
            assert!(
                store
                    .acquire(request(&owner, &budget, &old), now + TICK)
                    .is_none()
            );
            let peer = request(&owner, &budget, &other);
            let recent = request(&owner, &budget, &new);
            let pinned = store.acquire(peer, now + TICK).unwrap();
            assert!(store.acquire(recent, now + TICK).is_some());

            let (_, d) = fixture.seal(slot, &owner, &budget);
            store.publish(d, now + TICK).unwrap();
            assert!(store.acquire(recent, now + TICK).is_none());
            assert!(store.acquire(peer, now + TICK).is_some());
            assert_eq!(budget.used_bytes(), 2 * SEAL);
            store.expire(now + TTL + TICK);
            assert_eq!(budget.used_bytes(), SEAL);
            drop(pinned);
            assert_eq!(budget.used_bytes(), 0);
        }
        for (max_entries, max_bytes, ttl, err) in [
            (0, SEAL, TTL, PublishError::Capacity),
            (1, SEAL - 1, TTL, PublishError::Capacity),
            (1, SEAL, Duration::ZERO, PublishError::InvalidExpiry),
            (1, SEAL, Duration::MAX, PublishError::InvalidExpiry),
        ] {
            let mut store = Retention::new(&owner, &budget, max_entries, max_bytes, ttl);
            let (_, seal) = fixture.seal(slot, &owner, &budget);
            assert_eq!(store.publish(seal, Instant::now()), Err(err));
            assert!(store.entries.is_empty());
            assert_eq!(budget.used_bytes(), 0);
        }
    });
}

#[test]
fn retention_pinned_seals_keep_both_limits_until_last_reader_drops() {
    run(|slot| {
        let fixture = Fixture::new();
        let owner = Owner::issue();
        let budget = CpuByteBudget::new(CPU_LIMIT);
        for (max_entries, max_bytes) in [(1, 3 * SEAL), (3, SEAL)] {
            let now = Instant::now();
            let mut store = Retention::new(&owner, &budget, max_entries, max_bytes, TTL);
            let (old, seal) = fixture.seal(slot, &owner, &budget);
            let req = request(&owner, &budget, &old);
            store.publish(seal, now).unwrap();
            let first = store.acquire(req, now).unwrap();
            let last = store.acquire(req, now).unwrap();
            let (_, incoming) = fixture.seal(slot, &owner, &budget);
            assert_eq!(budget.used_bytes(), 2 * SEAL);
            assert_eq!(store.publish(incoming, now), Err(PublishError::Capacity));
            assert_eq!(budget.used_bytes(), SEAL);
            assert!(store.acquire(req, now).is_some());

            assert!(store.acquire(req, now + TTL).is_none());
            store.expire(now + TTL);
            drop(first);
            let (_, incoming) = fixture.seal(slot, &owner, &budget);
            assert_eq!(
                store.publish(incoming, now + TTL),
                Err(PublishError::Capacity)
            );
            assert_eq!(budget.used_bytes(), SEAL);
            drop(last);
            assert_eq!(budget.used_bytes(), 0);
            let (generation, incoming) = fixture.seal(slot, &owner, &budget);
            store.publish(incoming, now + TTL).unwrap();
            assert_eq!(store.entries.len(), 1); // Dead retirement record reaped on admission.
            assert_eq!(budget.used_bytes(), SEAL);
            assert!(
                store
                    .acquire(request(&owner, &budget, &generation), now + TTL)
                    .is_some()
            );
            drop(store);
            assert_eq!(budget.used_bytes(), 0);
        }
    });
}

#[test]
fn retention_infeasible_pressure_preserves_an_evictable_survivor() {
    run(|slot| {
        let fixture = Fixture::new();
        let owner = Owner::issue();
        let budget = CpuByteBudget::new(CPU_LIMIT);
        let now = Instant::now();
        let (old, a) = fixture.seal(slot, &owner, &budget);
        let (peer, b) = fixture.seal(slot, &owner, &budget);
        let mut store = Retention::new(&owner, &budget, 2, 2 * SEAL, TTL);
        let old_request = request(&owner, &budget, &old);
        let peer_request = request(&owner, &budget, &peer);
        store.publish(a, now).unwrap();
        let lease = store.acquire(old_request, now).unwrap();
        store.publish(b, now + TICK).unwrap();
        assert!(store.acquire(old_request, now + TTL).is_none());
        store.expire(now + TTL);

        let longer_prefix = [0, 2, 0, 2, 2, 0];
        let (_, incoming) = fixture.seal_prefix(slot, &owner, &budget, &longer_prefix);
        let larger_bytes = budget.used_bytes() - 2 * SEAL;
        assert!(larger_bytes > SEAL && larger_bytes <= 2 * SEAL);
        assert_eq!(
            store.publish(incoming, now + TTL),
            Err(PublishError::Capacity)
        );
        assert_eq!(budget.used_bytes(), 2 * SEAL);
        assert!(store.acquire(peer_request, now + TTL).is_some());

        drop(lease);
        assert_eq!(budget.used_bytes(), SEAL);
        let (new, incoming) = fixture.seal_prefix(slot, &owner, &budget, &longer_prefix);
        store.publish(incoming, now + TTL).unwrap();
        assert!(store.acquire(peer_request, now + TTL).is_none());
        assert!(
            store
                .acquire(
                    ForkRequest {
                        prefix: &longer_prefix,
                        ..request(&owner, &budget, &new)
                    },
                    now + TTL
                )
                .is_some()
        );
        assert_eq!(budget.used_bytes(), larger_bytes);
        drop(store);
        assert_eq!(budget.used_bytes(), 0);
    });
}
