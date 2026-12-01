//! Single-writer admission policy for validated requests (Task 1).
use std::{collections::VecDeque, num::NonZeroU64};

#[cfg(test)]
mod tests;

pub(crate) struct ChargedInput<P> {
    pub(crate) payload: P,
    /// Checked logical cost of retaining this input in the queue, not CPU state.
    pub(crate) bytes: usize,
}

/// Payloads unlinked by one transition. A retired record still owns its
/// logical input charge until it is destroyed outside the transition.
pub(crate) struct Retired<P>(Option<Vec<(ChargedInput<P>, bool)>>);

impl<P> Retired<P> {
    pub(crate) fn new() -> Self {
        Self(Some(Vec::new()))
    }

    fn push(&mut self, input: ChargedInput<P>, was_queued: bool) {
        if let Some(inputs) = &mut self.0 {
            inputs.push((input, was_queued));
        }
        // The original single-writer policy tests use Retired(None):
        // input drops synchronously, never behind an adapter's lock.
    }

    fn queued_bytes(&self) -> usize {
        self.0
            .iter()
            .flatten()
            .filter(|(_, queued)| *queued)
            .map(|(input, _)| input.bytes)
            .sum()
    }
}

impl<P> ChargedInput<P> {
    pub(crate) fn checked_bytes(payload_bytes: usize) -> Option<usize> {
        std::mem::size_of::<Entry<P>>().checked_add(payload_bytes)
    }
}

pub(crate) struct Limits {
    /// The caller validates this against its accepted-worker cap before construction.
    pub(crate) count: usize,
    pub(crate) bytes: usize,
    pub(crate) wait_ticks: NonZeroU64,
}

/// Exact identity within one gate lifetime, not a slot epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OfferSeq(u64);

pub(crate) enum Probe<G> {
    NoSlot,
    ByteBusy,
    Claim(G),
    Expired,
    Unavailable,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Decision<P, G> {
    Waiting(OfferSeq),
    Granted(P, G),
    Rejected(Reject),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reject {
    ImmediateFull,
    QueueFull,
    ByteBusy,
    Expired,
    Gone,
    Stopped,
    Unavailable,
}

struct Entry<P> {
    id: OfferSeq,
    valid_until: u64,
    last_probe: Option<u64>,
    input: ChargedInput<P>,
}

pub(crate) struct Gate<P> {
    limits: Limits,
    pending: VecDeque<Entry<P>>,
    expired: VecDeque<OfferSeq>,
    bytes: usize,
    last_id: u64,
    last_now: u64,
    stopped: bool,
}

impl<P> Gate<P> {
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            pending: VecDeque::with_capacity(limits.count),
            expired: VecDeque::with_capacity(limits.count),
            limits,
            bytes: 0,
            last_id: 0,
            last_now: 0,
            stopped: false,
        }
    }

    /// For an adapter, retire first so a new offer may spend the reclaimed
    /// bytes only after destruction has finished.
    pub(crate) fn expire_deferred(&mut self, now: u64, retired: &mut Retired<P>) {
        if !self.stopped && self.begin_timed_transition(now) {
            self.retire_expired(now, None, retired);
        }
    }

    /// Validation is the caller's job. NoSlot must not retain a lease or a
    /// charge. The checked ingress deadline also applies at the pool claim.
    pub(crate) fn offer_deferred<G>(
        &mut self,
        input: ChargedInput<P>,
        now: u64,
        revision: u64,
        retired: &mut Retired<P>,
        probe: impl FnOnce(&P, Option<u64>) -> Probe<G>,
    ) -> Decision<P, G> {
        use Decision::{Granted, Rejected, Waiting};
        let mut reject = |input, reason| {
            retired.push(input, false);
            Rejected(reason)
        };
        if self.stopped {
            return reject(input, Reject::Stopped);
        }
        // Only the wave-1 policy fixture exercises this branch. Serving's
        // disabled route continues to reserve bytes before trying a slot.
        if self.limits.count == 0 {
            return match probe(&input.payload, None) {
                Probe::Claim(grant) => Granted(input.payload, grant),
                outcome => reject(input, outcome.rejection()),
            };
        }
        if !self.begin_timed_transition(now) {
            return reject(input, Reject::Unavailable);
        }
        let Some(valid_until) = now.checked_add(self.limits.wait_ticks.get()) else {
            return reject(input, Reject::Unavailable);
        };
        let Some(seq) = self.last_id.checked_add(1) else {
            return reject(input, Reject::Unavailable);
        };
        self.last_id = seq;
        let id = OfferSeq(seq);

        self.retire_expired(now, None, retired);
        let mut reject = |input, reason| {
            retired.push(input, false);
            Rejected(reason)
        };
        let last_probe = if self.pending.is_empty() {
            match probe(&input.payload, Some(valid_until)) {
                Probe::NoSlot => Some(revision),
                Probe::Claim(grant) => return Granted(input.payload, grant),
                outcome => return reject(input, outcome.rejection()),
            }
        } else {
            None
        };

        // Include payloads retired earlier in this transition until dropped.
        let bytes = self.bytes.checked_add(input.bytes);
        if self.pending.len() == self.limits.count
            || bytes
                .and_then(|n| n.checked_add(retired.queued_bytes()))
                .is_none_or(|n| n > self.limits.bytes)
        {
            retired.push(input, false);
            return Rejected(Reject::QueueFull);
        }
        self.pending.push_back(Entry {
            id,
            valid_until,
            last_probe,
            input,
        });
        self.bytes = bytes.expect("checked live bytes");
        Waiting(id)
    }

    /// Expiry has priority over revision deduplication and claim.
    pub(crate) fn advance_deferred<G>(
        &mut self,
        id: OfferSeq,
        now: u64,
        revision: u64,
        retired: &mut Retired<P>,
        probe: impl FnOnce(&P, Option<u64>) -> Probe<G>,
    ) -> Decision<P, G> {
        use Decision::{Granted, Rejected, Waiting};
        if self.stopped {
            return Rejected(Reject::Stopped);
        }
        if !self.begin_timed_transition(now) {
            return Rejected(Reject::Unavailable);
        }
        if self.retire_expired(now, Some(id), retired) {
            return Rejected(Reject::Expired);
        }
        let Some(index) = self.index_of(id) else {
            return Rejected(Reject::Gone);
        };
        if index != 0 {
            return Waiting(id);
        }
        let head = &mut self.pending[0];
        if head.last_probe.is_some_and(|last| revision <= last) {
            return Waiting(id);
        }
        head.last_probe = Some(revision);
        let outcome = probe(&head.input.payload, Some(head.valid_until));
        if matches!(outcome, Probe::NoSlot) {
            return Waiting(id);
        }
        let input = self.unlink(0).input;
        match outcome {
            Probe::Claim(grant) => Granted(input.payload, grant),
            outcome => {
                retired.push(input, true);
                Rejected(outcome.rejection())
            }
        }
    }

    pub(crate) fn cancel_deferred(&mut self, id: OfferSeq, retired: &mut Retired<P>) -> bool {
        if let Some(index) = self.index_of(id) {
            retired.push(self.unlink(index).input, true);
            true
        } else {
            false
        }
    }

    pub(crate) fn close_deferred(&mut self, retired: &mut Retired<P>) {
        self.stopped = true;
        while !self.pending.is_empty() {
            retired.push(self.unlink(0).input, true);
        }
    }

    pub(crate) fn head(&self) -> Option<OfferSeq> {
        self.pending.front().map(|entry| entry.id)
    }

    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn queued_bytes(&self) -> usize {
        self.bytes
    }

    /// Drain all opportunistic expiry effects before the next timed transition.
    /// Dropping the iterator early leaves unread effects intact.
    pub(crate) fn drain_expired(&mut self) -> impl Iterator<Item = OfferSeq> + '_ {
        std::iter::from_fn(|| self.expired.pop_front())
    }

    fn begin_timed_transition(&mut self, now: u64) -> bool {
        // A timed transition can produce at most Q effects. Do not start a
        // second batch until the previous one is consumed.
        if !self.expired.is_empty() || now < self.last_now {
            return false;
        }
        self.last_now = now;
        true
    }

    fn index_of(&self, id: OfferSeq) -> Option<usize> {
        self.pending.iter().position(|entry| entry.id == id)
    }

    fn unlink(&mut self, index: usize) -> Entry<P> {
        let entry = self.pending.remove(index).expect("index of a live ticket");
        self.bytes -= entry.input.bytes;
        entry
    }

    fn retire_expired(
        &mut self,
        now: u64,
        caller: Option<OfferSeq>,
        retired: &mut Retired<P>,
    ) -> bool {
        // All entries use one fixed timeout and nondecreasing ingress ticks,
        // so the entire expired set forms a FIFO prefix (including ties).
        let mut caller_expired = false;
        while self
            .pending
            .front()
            .is_some_and(|head| now >= head.valid_until)
        {
            let entry = self.unlink(0);
            if Some(entry.id) == caller {
                caller_expired = true;
            } else {
                self.expired.push_back(entry.id);
            }
            retired.push(entry.input, true);
        }
        caller_expired
    }
}

impl<G> Probe<G> {
    fn rejection(self) -> Reject {
        match self {
            Self::NoSlot => Reject::ImmediateFull,
            Self::ByteBusy => Reject::ByteBusy,
            Self::Expired => Reject::Expired,
            Self::Unavailable => Reject::Unavailable,
            Self::Claim(_) => unreachable!("grant handled before rejection"),
        }
    }
}
