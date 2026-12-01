//! Test-only observation of the real CPU budget (SCH-03/06, OPS-01/02).
//!
//! The ledger mutex serializes each mutation, fact or drop, and owner cut.
//! The collector receives immutable values only. This is not an async mailbox.

use super::{CpuByteBudget, Ledger};
use std::mem;
use std::sync::Arc;

const CAPACITY: usize = 2;

/// Opaque identity issued once per observed budget.
#[derive(Clone, Debug)]
pub(crate) struct SourceId(Arc<()>);

impl PartialEq for SourceId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for SourceId {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lifecycle {
    Open,
    Closed,
}

/// The finalized disposition boundary, independent of consumer drain progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObservationHead {
    source: SourceId,
    seq: u64,
    dropped: u64,
    lifecycle: Lifecycle,
}

impl ObservationHead {
    pub(crate) fn source(&self) -> &SourceId {
        &self.source
    }

    pub(crate) fn seq(&self) -> u64 {
        self.seq
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.dropped
    }

    pub(crate) fn lifecycle(&self) -> Lifecycle {
        self.lifecycle
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BudgetFact {
    seq: u64,
    used_bytes: usize,
}

impl BudgetFact {
    pub(crate) fn seq(self) -> u64 {
        self.seq
    }

    pub(crate) fn used_bytes(self) -> usize {
        self.used_bytes
    }
}

pub(crate) struct BudgetDrain {
    head: ObservationHead,
    facts: [Option<BudgetFact>; CAPACITY],
}

impl BudgetDrain {
    pub(crate) fn head(&self) -> &ObservationHead {
        &self.head
    }

    pub(crate) fn facts(&self) -> impl Iterator<Item = BudgetFact> + '_ {
        self.facts.iter().flatten().copied()
    }
}

pub(crate) struct BudgetCut {
    head: ObservationHead,
    used_bytes: usize,
    limit_bytes: usize,
}

impl BudgetCut {
    pub(crate) fn head(&self) -> &ObservationHead {
        &self.head
    }

    pub(crate) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub(crate) fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }
}

/// Runtime-private producer state protected by the existing budget mutex.
#[derive(Debug)]
pub(super) struct Observation {
    head: ObservationHead,
    facts: [Option<BudgetFact>; CAPACITY],
    len: usize,
}

impl Observation {
    fn new(source: SourceId) -> Self {
        Self {
            head: ObservationHead {
                source,
                seq: 0,
                dropped: 0,
                lifecycle: Lifecycle::Open,
            },
            facts: [None; CAPACITY],
            len: 0,
        }
    }

    /// Called under the ledger mutex after a successful nonzero mutation.
    pub(super) fn record(&mut self, used_bytes: usize) {
        if self.head.lifecycle == Lifecycle::Closed {
            return;
        }
        let Some(seq) = self.head.seq.checked_add(1) else {
            // A real mutation can still proceed. Never issue an ambiguous head.
            self.head.lifecycle = Lifecycle::Closed;
            return;
        };
        if self.len == CAPACITY {
            // There is at most one drop per sequence, so this cannot overflow.
            self.head.dropped += 1;
        } else {
            self.facts[self.len] = Some(BudgetFact { seq, used_bytes });
            self.len += 1;
        }
        self.head.seq = seq;
    }
}

/// The fixture's unique handle to drain, capture and close one observation.
/// Collectors never receive it. Calls take the original ledger mutex only.
pub(crate) struct BudgetObservationOwner {
    ledger: Arc<Ledger>,
}

impl CpuByteBudget {
    pub(crate) fn new_observed_for_test(limit: usize) -> (Self, BudgetObservationOwner, SourceId) {
        let source = SourceId(Arc::new(()));
        let mut budget = Self::new(limit);
        let ledger = Arc::get_mut(&mut budget.ledger).expect("new budget is unshared");
        ledger.state.get_mut().unwrap().observation = Some(Observation::new(source.clone()));
        let owner = BudgetObservationOwner {
            ledger: Arc::clone(&budget.ledger),
        };
        (budget, owner, source)
    }
}

impl BudgetObservationOwner {
    pub(crate) fn drain(&mut self) -> BudgetDrain {
        let mut state = self.ledger.state.lock().unwrap();
        let observation = state.observation.as_mut().expect("registered owner");
        let facts = mem::take(&mut observation.facts);
        observation.len = 0;
        BudgetDrain {
            head: observation.head.clone(),
            facts,
        }
    }

    pub(crate) fn head(&self) -> ObservationHead {
        let state = self.ledger.state.lock().unwrap();
        state
            .observation
            .as_ref()
            .expect("registered owner")
            .head
            .clone()
    }

    pub(crate) fn cut(&self) -> Option<BudgetCut> {
        let state = self.ledger.state.lock().unwrap();
        let observation = state.observation.as_ref().expect("registered owner");
        (observation.head.lifecycle == Lifecycle::Open).then(|| BudgetCut {
            head: observation.head.clone(),
            used_bytes: state.used_bytes,
            limit_bytes: self.ledger.limit_bytes,
        })
    }

    pub(crate) fn close(&mut self) -> ObservationHead {
        let mut state = self.ledger.state.lock().unwrap();
        let observation = state.observation.as_mut().expect("registered owner");
        observation.head.lifecycle = Lifecycle::Closed;
        observation.head.clone()
    }
}
