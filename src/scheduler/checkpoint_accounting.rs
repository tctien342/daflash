//! Ledger identity and coverage for the internal CPU checkpoint proof (SCH-03).

use super::{Arc, CpuByteBudget, CpuByteReservation};

impl CpuByteReservation {
    /// Proves accounting only. This says nothing about ownership of any CPU frontier.
    pub(crate) fn covers(&self, budget: &CpuByteBudget, required_bytes: usize) -> bool {
        Arc::ptr_eq(&self.budget.ledger, &budget.ledger) && self.held_bytes >= required_bytes
    }
}
