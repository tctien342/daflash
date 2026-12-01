//! Bounded, owner-scoped RAM retention for the Stage B worker (CAC-03/04/05, SLT-03).

#[cfg(test)]
mod tests;

use super::{Child, Error, ForkRequest, Owner, Seal};
use crate::{scheduler::CpuByteBudget, slots::SlotWriter};
use std::{
    collections::VecDeque,
    rc::{Rc, Weak},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug, PartialEq, Eq)]
pub(super) enum PublishError {
    Scope,
    InvalidExpiry,
    InvalidSeal,
    Capacity,
}

/// Account logical seal bytes (state, decision row and prefix), including retired readers.
/// No new CPU reservation: the existing seal owns its unique permit through final drop.
pub(super) struct Retention<'scope> {
    owner: &'scope Owner,
    budget: &'scope CpuByteBudget,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    entries: VecDeque<Entry>,
}

struct Entry {
    bytes: usize,
    state: State,
}

enum State {
    Live { seal: Rc<Seal>, expires: Instant },
    Retired(Weak<Seal>),
}

impl Entry {
    fn evictable(&self) -> bool {
        matches!(&self.state, State::Live { seal, .. } if Rc::strong_count(seal) == 1)
    }
}

impl<'scope> Retention<'scope> {
    pub(super) fn new(
        owner: &'scope Owner,
        budget: &'scope CpuByteBudget,
        max_entries: usize,
        max_bytes: usize,
        ttl: Duration,
    ) -> Self {
        Self {
            owner,
            budget,
            max_entries,
            max_bytes,
            ttl,
            entries: VecDeque::new(),
        }
    }

    // Consume a Stage B seal. There is no publish path for a raw row, caller-assigned key,
    // bare graph ID, or unowned permit. Rejection drops only the incoming seal and its charge
    // (plus any expiry cleanup on the capacity path).
    pub(super) fn publish(&mut self, seal: Seal, now: Instant) -> Result<(), PublishError> {
        if !Arc::ptr_eq(&self.owner.0, &seal.owner) || !seal.cpu.on_ledger(self.budget) {
            return Err(PublishError::Scope);
        }
        if self.ttl.is_zero() {
            return Err(PublishError::InvalidExpiry);
        }
        let expires = now
            .checked_add(self.ttl)
            .ok_or(PublishError::InvalidExpiry)?;
        let bytes = seal
            .cpu
            .layout()
            .and_then(|layout| layout.seal_bytes())
            .map_err(|_| PublishError::InvalidSeal)?;
        let headroom = self
            .max_bytes
            .checked_sub(bytes)
            .ok_or(PublishError::Capacity)?;
        if self.max_entries == 0 {
            return Err(PublishError::Capacity);
        }

        self.expire(now);
        // Plan before eviction. If live readers make it impossible to fit, don't lose any
        // still-discoverable entry. No count/byte addition of the proposed entry can overflow.
        let mut kept = self.entries.len();
        let mut used = self.entries.iter().map(|entry| entry.bytes).sum::<usize>();
        let mut evictions = 0;
        for entry in self.entries.iter().filter(|entry| entry.evictable()) {
            if kept < self.max_entries && used <= headroom {
                break;
            }
            kept -= 1;
            used -= entry.bytes;
            evictions += 1;
        }
        if kept >= self.max_entries || used > headroom {
            return Err(PublishError::Capacity);
        }

        self.entries.retain(|entry| {
            if evictions != 0 && entry.evictable() {
                evictions -= 1;
                false
            } else {
                true
            }
        });
        self.entries.push_back(Entry {
            bytes,
            state: State::Live {
                seal: Rc::new(seal),
                expires,
            },
        });
        Ok(())
    }

    // A wrong owner never probes the store. Acquisition does not run eviction or maintenance.
    // Stage B checks the exact provenance and continuation before returning an opaque lease.
    pub(super) fn acquire<'auth>(
        &self,
        request: ForkRequest<'auth>,
        now: Instant,
    ) -> Option<ReadLease<'auth>> {
        if !Arc::ptr_eq(&self.owner.0, &request.owner.0) {
            return None;
        }
        self.entries.iter().find_map(|entry| {
            let State::Live { seal, expires } = &entry.state else {
                return None;
            };
            if now >= *expires {
                return None;
            }
            seal.authorize(request).ok()?;
            Some(ReadLease {
                seal: Rc::clone(seal),
                request,
            })
        })
    }

    // An expiry removes lookup visibility at the deadline, not the reader's capability. The
    // weak tombstone counts against both caps until its last reader drops. Rc keeps the store
    // and its readers on the same worker: reaping cannot race the payload/permit destructor.
    pub(super) fn expire(&mut self, now: Instant) {
        self.entries.retain_mut(|entry| match &entry.state {
            State::Live { seal, expires } if now >= *expires => {
                if Rc::strong_count(seal) == 1 {
                    false
                } else {
                    entry.state = State::Retired(Rc::downgrade(seal));
                    true
                }
            }
            State::Live { .. } => true,
            State::Retired(seal) => seal.strong_count() != 0,
        });
    }
}

/// Pins one immutable seal and the exact authorized continuation, without exporting the seal
/// or a logits accessor. Restore still needs a retired slot grant and separately charged child.
pub(super) struct ReadLease<'auth> {
    seal: Rc<Seal>,
    request: ForkRequest<'auth>,
}

impl ReadLease<'_> {
    pub(super) fn restore<D, E>(&self, slot: &mut SlotWriter<D, E>) -> Result<Child, Error> {
        self.seal.restore(slot, self.request)
    }
}
