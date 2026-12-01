//! Private, single-writer CPU waiting lane (SLT-01/03/04, SCH-01/03/06).
use super::session::{OwnedCpuSession, reduced::ReducedAdmission};
use crate::{
    cpu::next_step_state_bytes,
    loader::VerifiedShard,
    model::QfnConfig,
    scheduler::{
        CpuByteAdmissionError, CpuByteBudget, CpuByteReservation,
        admission::{ChargedInput, Decision, Gate, Limits, OfferSeq, Probe, Reject, Retired},
    },
    slots::{ClaimError, ReuseNotice, SlotClaim, SlotPool, SlotReceiver, SlotWriter, SubmitError},
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

mod tests;

struct PreparedPrompt(Box<[u32]>);

/// One fixed validated reduced route; no request handles reach the socket layer.
struct Engine<D, E> {
    cfg: QfnConfig,
    weights: Arc<VerifiedShard>,
    first_bytes: usize,
    budget: CpuByteBudget,
    pool: SlotPool<D, E>,
    reuse: Arc<ReuseNotice>,
}

impl<D, E> Engine<D, E> {
    fn new(cfg: QfnConfig, weights: Arc<VerifiedShard>, slots: usize, bytes: usize) -> Self {
        let mut pool = SlotPool::new(slots, 2);
        let reuse = pool.observe_reuse();
        Self {
            first_bytes: next_step_state_bytes(&cfg, 0).expect("checked route geometry"),
            cfg,
            weights,
            budget: CpuByteBudget::new(bytes),
            pool,
            reuse,
        }
    }

    fn prepare(&self, ids: &[u32]) -> Option<ChargedInput<PreparedPrompt>> {
        // A fixed one-token completion allowance in this fixture. Validate
        // before constructing a parked payload or assigning an ingress ID.
        let total = u64::try_from(ids.len().checked_add(1)?).ok()?;
        if ids.is_empty()
            || total > self.cfg.context_length
            || ids.iter().any(|&id| u64::from(id) >= self.cfg.vocab_size)
        {
            return None;
        }
        Some(ChargedInput {
            bytes: ChargedInput::<PreparedPrompt>::checked_bytes(size_of_val(ids))?,
            payload: PreparedPrompt(ids.into()),
        })
    }

    fn probe(&self, clock: &AtomicU64, deadline: Option<u64>) -> Probe<Claim<'_, D, E>> {
        match self.pool.try_claim_cpu(
            &self.budget,
            self.first_bytes,
            clock,
            deadline.expect("positive queue deadline"),
        ) {
            Ok((permit, lease)) => Probe::Claim(Claim { permit, lease }),
            Err(ClaimError::Expired) => Probe::Expired,
            Err(ClaimError::Full) => Probe::NoSlot,
            Err(ClaimError::Bytes(CpuByteAdmissionError::Full { .. })) => Probe::ByteBusy,
            Err(ClaimError::Bytes(CpuByteAdmissionError::TooLarge { .. })) => Probe::Unavailable,
        }
    }
}

// A single owner of the queue; no queue mutex, callbacks, or IO. The effects
// handed out by Gate are destroyed before any further transition or delivery.
struct Lane<'a, D, E> {
    engine: &'a Engine<D, E>,
    gate: Gate<PreparedPrompt>,
    clock: &'a AtomicU64,
}

impl<'a, D, E> Lane<'a, D, E> {
    fn new(engine: &'a Engine<D, E>, limits: Limits, clock: &'a AtomicU64) -> Self {
        assert!(limits.count > 0 && limits.bytes > 0);
        Self {
            engine,
            gate: Gate::new(limits),
            clock,
        }
    }

    fn offer(&mut self, ids: &[u32]) -> Transition<'a, D, E> {
        let input = match self.engine.prepare(ids) {
            Some(input) => input,
            None => return Transition::rejected(Decline::Invalid),
        };
        if self.engine.first_bytes > self.engine.budget.limit_bytes() {
            return Transition::rejected(Decline::TooLarge);
        }
        let Some(revision) = self.engine.reuse.revision() else {
            return Transition::rejected(Decline::Policy(Reject::Unavailable));
        };
        let now = self.clock.load(Ordering::SeqCst);
        let mut retired = Retired::new();
        self.gate.expire_deferred(now, &mut retired);
        let expired = finish_retirement(&mut self.gate, retired);
        let mut retired = Retired::new();
        let decision =
            self.gate
                .offer_deferred(input, now, revision, &mut retired, |_, deadline| {
                    self.engine.probe(self.clock, deadline)
                });
        drop(retired);
        self.transition(decision, revision, expired)
    }

    fn advance(&mut self, ticket: OfferSeq) -> Transition<'a, D, E> {
        // Snapshot before probing; wait_after compares against *this* revision.
        let Some(revision) = self.engine.reuse.revision() else {
            return Transition::rejected(Decline::Policy(Reject::Unavailable));
        };
        let now = self.clock.load(Ordering::SeqCst);
        let mut retired = Retired::new();
        let decision =
            self.gate
                .advance_deferred(ticket, now, revision, &mut retired, |_, deadline| {
                    self.engine.probe(self.clock, deadline)
                });
        let expired = finish_retirement(&mut self.gate, retired);
        self.transition(decision, revision, expired)
    }

    /// The driver tries the exposed head before waiting for another revision.
    /// One coalesced hint can cover more than one reusable slot.
    fn head(&self) -> Option<OfferSeq> {
        self.gate.head()
    }

    fn cancel(&mut self, ticket: OfferSeq) -> bool {
        let mut retired = Retired::new();
        self.gate.cancel_deferred(ticket, &mut retired)
        // Drop retired input before returning control to the driver.
    }

    fn close(&mut self) {
        let mut retired = Retired::new();
        self.gate.close_deferred(&mut retired);
    }

    fn transition(
        &self,
        decision: Decision<PreparedPrompt, Claim<'a, D, E>>,
        revision: u64,
        expired: Vec<OfferSeq>,
    ) -> Transition<'a, D, E> {
        let attempt = match decision {
            Decision::Waiting(ticket) => Attempt::Waiting(ticket, revision),
            Decision::Granted(prompt, claim) => Attempt::Claimed(ClaimedStart {
                prompt,
                claim,
                engine: self.engine,
            }),
            Decision::Rejected(reason) => Attempt::Rejected(Decline::Policy(reason)),
        };
        Transition { attempt, expired }
    }
}

fn finish_retirement<P>(gate: &mut Gate<P>, retired: Retired<P>) -> Vec<OfferSeq> {
    drop(retired);
    gate.drain_expired().collect()
}

#[derive(Debug, PartialEq, Eq)]
enum Decline {
    Invalid,
    TooLarge,
    Policy(Reject),
}

struct Transition<'a, D, E> {
    attempt: Attempt<'a, D, E>,
    // Expiry effects for other exact tickets, returned only after input drop.
    expired: Vec<OfferSeq>,
}

impl<D, E> Transition<'_, D, E> {
    fn rejected(reason: Decline) -> Self {
        Self {
            attempt: Attempt::Rejected(reason),
            expired: Vec::new(),
        }
    }
}

enum Attempt<'a, D, E> {
    Waiting(OfferSeq, u64),
    Claimed(ClaimedStart<'a, D, E>),
    Rejected(Decline),
}

// Drop order on abandonment is prompt, byte permit, epoch/reuse notice.
struct Claim<'a, D, E> {
    permit: CpuByteReservation,
    lease: SlotClaim<'a, D, E>,
}

struct ClaimedStart<'a, D, E> {
    prompt: PreparedPrompt,
    claim: Claim<'a, D, E>,
    engine: &'a Engine<D, E>,
}

impl<D: Send + 'static, E: Send + 'static> ClaimedStart<'_, D, E> {
    fn launch(
        self,
        run: impl FnOnce(OwnedCpuSession, Box<[u32]>, &mut SlotWriter<D, E>) -> E + Send + 'static,
        failure: E,
    ) -> Result<SlotReceiver<D, E>, SubmitError> {
        let Self {
            prompt,
            claim: Claim { permit, lease },
            engine,
        } = self;
        let admission = ReducedAdmission::from_precharge(
            engine.cfg,
            Arc::clone(&engine.weights),
            &engine.budget,
            permit,
        )
        .expect("the typed claim holds the fixed route's position-zero charge");
        lease.launch(move |slot| match slot.step(|| admission.bind()) {
            Ok(Ok(cpu)) => run(cpu, prompt.0, slot),
            _ => failure,
        })
    }
}
