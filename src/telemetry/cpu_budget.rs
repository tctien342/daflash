//! OPS-01/02 test-only collector for the real CPU budget owner's sealed values.
//! The fixture orders drain, capture and validation explicitly; it does not
//! implement or qualify a concurrent mailbox or a live gauge.

use crate::scheduler::budget_observation::{
    BudgetCut, BudgetDrain, Lifecycle, ObservationHead, SourceId,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gauge {
    used: usize,
    limit: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum View {
    Unavailable,
    Stale(Gauge),
    Observed(Gauge),
}

#[derive(Debug, PartialEq, Eq)]
enum Reject {
    Foreign,
    InconsistentDrain,
    Closed,
    UnmatchedCut,
}

struct Collector {
    source: SourceId,
    covered: Option<ObservationHead>,
    last_gauge: Option<Gauge>,
    current: bool,
    closed_seen: bool,
}

impl Collector {
    fn new(source: SourceId) -> Self {
        Self {
            source,
            covered: None,
            last_gauge: None,
            current: false,
            closed_seen: false,
        }
    }

    fn drain(&mut self, batch: &BudgetDrain) -> Result<(), Reject> {
        let head = batch.head();
        if head.source() != &self.source {
            return Err(Reject::Foreign);
        }
        let previous_seq = self.covered.as_ref().map_or(0, ObservationHead::seq);
        let previous_drops = self.covered.as_ref().map_or(0, ObservationHead::dropped);
        if head.seq() < previous_seq
            || head.dropped() < previous_drops
            || (self.closed_seen && head.lifecycle() == Lifecycle::Open)
            || self.covered.as_ref().is_some_and(|previous| {
                previous.lifecycle() == Lifecycle::Closed && previous != head
            })
        {
            return Err(Reject::InconsistentDrain);
        }

        let mut sequence = previous_seq;
        let mut accepted = 0;
        for fact in batch.facts() {
            if fact.seq() <= sequence || fact.seq() > head.seq() {
                return Err(Reject::InconsistentDrain);
            }
            sequence = fact.seq();
            accepted += 1;
        }
        // IDs are strictly ordered, so the unrepresented part of this exact
        // finalized prefix counts all gaps, including a dropped tail.
        let span = head.seq() - previous_seq;
        if span.checked_sub(accepted) != Some(head.dropped() - previous_drops) {
            return Err(Reject::InconsistentDrain);
        }

        if self.covered.as_ref() != Some(head) {
            self.current = false;
        }
        self.closed_seen |= head.lifecycle() == Lifecycle::Closed;
        self.covered = Some(head.clone());
        Ok(())
    }

    fn reconcile(&mut self, cut: &BudgetCut, witness: &ObservationHead) -> Result<(), Reject> {
        if cut.head().source() != &self.source || witness.source() != &self.source {
            return Err(Reject::Foreign);
        }
        if self.closed_seen || witness.lifecycle() == Lifecycle::Closed {
            self.closed_seen = true;
            self.current = false;
            return Err(Reject::Closed);
        }
        if self.covered.as_ref() != Some(witness) {
            self.current = false;
            return Err(Reject::UnmatchedCut);
        }
        if cut.head() != witness || cut.used_bytes() > cut.limit_bytes() {
            return Err(Reject::UnmatchedCut);
        }
        self.last_gauge = Some(Gauge {
            used: cut.used_bytes(),
            limit: cut.limit_bytes(),
        });
        self.current = true;
        Ok(())
    }

    fn view(&self) -> View {
        match self.last_gauge {
            Some(gauge) if self.current => View::Observed(gauge),
            Some(gauge) => View::Stale(gauge),
            None => View::Unavailable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::{CpuByteAdmissionError, CpuByteBudget};

    #[test]
    fn real_budget_refund_finalizes_tail_loss_and_recovers_at_exact_cut() {
        let (budget, mut owner, source) = CpuByteBudget::new_observed_for_test(128);
        let mut collector = Collector::new(source);
        assert_eq!(collector.view(), View::Unavailable);
        collector.drain(&owner.drain()).unwrap();
        collector
            .reconcile(&owner.cut().unwrap(), &owner.head())
            .unwrap();
        assert_eq!(
            collector.view(),
            View::Observed(Gauge {
                used: 0,
                limit: 128
            })
        );

        let mut permit = budget.try_reserve(32).unwrap();
        permit.try_grow_to(48).unwrap();
        let cut2 = owner.cut().unwrap();
        assert_eq!(cut2.head().seq(), 2);
        assert_eq!(cut2.head().dropped(), 0);
        assert_eq!(cut2.used_bytes(), 48);
        assert!(matches!(
            budget.try_reserve(81),
            Err(CpuByteAdmissionError::Full {
                additional_bytes: 81,
                available_bytes: 80,
            })
        ));
        permit.try_grow_to(48).unwrap();
        drop(budget.try_reserve(0).unwrap());
        assert!(owner.head() == *cut2.head());

        // Both cells are occupied. The real reservation still refunds 48 B.
        drop(permit);
        let batch = owner.drain();
        assert!(
            batch
                .facts()
                .map(|fact| (fact.seq(), fact.used_bytes()))
                .eq([(1, 32), (2, 48)])
        );
        assert_eq!(batch.head().seq(), 3);
        assert_eq!(batch.head().dropped(), 1);
        collector.drain(&batch).unwrap();
        assert_eq!(
            collector.view(),
            View::Stale(Gauge {
                used: 0,
                limit: 128
            })
        );
        assert_eq!(
            collector.reconcile(&cut2, &owner.head()),
            Err(Reject::UnmatchedCut)
        );
        assert_eq!(
            collector.view(),
            View::Stale(Gauge {
                used: 0,
                limit: 128
            })
        );

        let cut3 = owner.cut().unwrap();
        collector.reconcile(&cut3, &owner.head()).unwrap();
        assert_eq!(
            collector.view(),
            View::Observed(Gauge {
                used: 0,
                limit: 128
            })
        );
        assert_eq!(collector.covered.as_ref().unwrap().dropped(), 1);
    }

    #[test]
    fn closed_witness_invalidates_gauge_and_keeps_buffered_refund() {
        let (budget, mut owner, source) = CpuByteBudget::new_observed_for_test(128);
        let mut collector = Collector::new(source);
        let permit = budget.try_reserve(32).unwrap();
        collector.drain(&owner.drain()).unwrap();
        let prior_cut = owner.cut().unwrap();
        let prior_head = owner.head();
        collector.reconcile(&prior_cut, &prior_head).unwrap();
        assert_eq!(
            collector.view(),
            View::Observed(Gauge {
                used: 32,
                limit: 128
            })
        );

        let (stranger_budget, stranger, _) = CpuByteBudget::new_observed_for_test(128);
        let _stranger_permit = stranger_budget.try_reserve(32).unwrap();
        let foreign_cut = stranger.cut().unwrap();
        let fresh_head = owner.head();
        assert_eq!(foreign_cut.head().seq(), fresh_head.seq());
        assert_eq!(foreign_cut.head().dropped(), fresh_head.dropped());
        assert_eq!(foreign_cut.head().lifecycle(), fresh_head.lifecycle());
        assert_eq!(foreign_cut.used_bytes(), prior_cut.used_bytes());
        assert_eq!(foreign_cut.limit_bytes(), prior_cut.limit_bytes());
        assert_ne!(foreign_cut.head().source(), fresh_head.source());
        assert_eq!(
            collector.reconcile(&foreign_cut, &fresh_head),
            Err(Reject::Foreign)
        );
        assert_eq!(
            collector.view(),
            View::Observed(Gauge {
                used: 32,
                limit: 128
            })
        );
        collector.reconcile(&prior_cut, &fresh_head).unwrap();

        drop(permit);
        let cut = owner.cut().unwrap();
        let closed = owner.close();
        assert!(closed.lifecycle() == Lifecycle::Closed);
        assert_eq!(closed.seq(), cut.head().seq());
        assert_eq!(closed.dropped(), cut.head().dropped());
        assert_eq!(collector.reconcile(&cut, &closed), Err(Reject::Closed));
        assert_eq!(
            collector.reconcile(&prior_cut, &prior_head),
            Err(Reject::Closed)
        );
        assert_eq!(
            collector.view(),
            View::Stale(Gauge {
                used: 32,
                limit: 128
            })
        );

        let batch = owner.drain();
        assert!(batch.head() == &closed);
        assert!(
            batch
                .facts()
                .map(|fact| (fact.seq(), fact.used_bytes()))
                .eq([(2, 0)])
        );
        collector.drain(&batch).unwrap();
        assert_eq!(owner.drain().facts().count(), 0);
        assert!(owner.cut().is_none());

        let after_close = budget.try_reserve(64).unwrap();
        assert_eq!(budget.used_bytes(), 64);
        drop(after_close);
        assert_eq!(budget.used_bytes(), 0);
        assert!(owner.head() == closed);
        assert_eq!(owner.drain().facts().count(), 0);
        assert_eq!(
            collector.view(),
            View::Stale(Gauge {
                used: 32,
                limit: 128
            })
        );
    }
}
