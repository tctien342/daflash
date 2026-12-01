//! Private CPU-admission fixture seam; never linked by the release caller.
use super::{Arc, Mutex, SlotClaim, SlotPool};
use crate::scheduler::{CpuByteAdmissionError, CpuByteBudget, CpuByteReservation};
use std::{
    sync::{
        Condvar,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

/// Pool-wide, coalesced reusable-slot hints. No per-offer registrations.
pub(crate) struct ReuseNotice {
    revision: Mutex<Option<u64>>,
    changed: Condvar,
}

impl ReuseNotice {
    pub(crate) fn revision(&self) -> Option<u64> {
        *self.revision.lock().unwrap()
    }

    pub(super) fn publish(&self) {
        {
            let mut revision = self.revision.lock().unwrap();
            *revision = revision.and_then(|r| r.checked_add(1));
        }
        self.changed.notify_all();
    }

    pub(crate) fn wait_after(&self, seen: u64, timeout: Duration) -> Option<u64> {
        let (revision, _) = self
            .changed
            .wait_timeout_while(self.revision.lock().unwrap(), timeout, |r| *r == Some(seen))
            .unwrap();
        revision.filter(|&r| r > seen)
    }
}

pub(crate) enum ClaimError {
    Full,
    Expired,
    Bytes(CpuByteAdmissionError),
}

impl<D, E> SlotPool<D, E> {
    pub(crate) fn observe_reuse(&mut self) -> Arc<ReuseNotice> {
        let notice = Arc::new(ReuseNotice {
            revision: Mutex::new(Some(0)),
            changed: Condvar::new(),
        });
        for entry in &mut self.state.get_mut().unwrap().entries {
            Arc::get_mut(&mut entry.channel)
                .expect("install on a new pool")
                .notice = Some(Arc::clone(&notice));
        }
        notice
    }

    pub(crate) fn try_claim_cpu(
        &self,
        budget: &CpuByteBudget,
        bytes: usize,
        clock: &AtomicU64,
        deadline: u64,
    ) -> Result<(CpuByteReservation, SlotClaim<'_, D, E>), ClaimError> {
        let state = self.state.lock().unwrap();
        let index = state.candidate();
        // The claim decision is sampled after acquiring the pool and scanning
        // channels. No capacity wait, user callback, bind, or drop follows
        // under this lock. No channel guard overlaps the byte ledger.
        if clock.load(Ordering::SeqCst) >= deadline {
            return Err(ClaimError::Expired);
        }
        let index = index.ok_or(ClaimError::Full)?;
        let permit = budget.try_reserve(bytes).map_err(ClaimError::Bytes)?;
        let claim = state.claim(self, index);
        Ok((permit, claim))
    }
}
