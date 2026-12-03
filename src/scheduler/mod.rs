//! CPU sequence-state byte admission (SCH-03, SCH-06, SLT-01).

use std::fmt;
use std::sync::{Arc, Mutex};

pub(crate) mod ragged;

// Private policy and real-resource fixtures only: no production admission caller.
#[cfg(test)]
pub(crate) mod admission;
#[cfg(test)]
pub(crate) mod budget_observation;
#[cfg(test)]
mod checkpoint_accounting;
#[cfg(test)]
mod tests;

/// Denial of a reservation for the next CPU step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuByteAdmissionError {
    /// The total required by this step exceeds the engine's entire limit.
    TooLarge {
        required_bytes: usize,
        limit_bytes: usize,
    },
    /// The step could fit alone, but its extra bytes are not available now.
    Full {
        additional_bytes: usize,
        available_bytes: usize,
    },
}

impl fmt::Display for CpuByteAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "CPU step requires {required_bytes} sequence-state bytes, exceeding the engine limit of {limit_bytes}"
            ),
            Self::Full {
                additional_bytes,
                available_bytes,
            } => write!(
                f,
                "CPU sequence-state budget is full: need {additional_bytes} additional bytes, {available_bytes} available"
            ),
        }
    }
}

impl std::error::Error for CpuByteAdmissionError {}

/// One fixed sequence-state payload limit shared by an engine's CPU requests.
/// Cloning this handle shares the accounting, not the allowance.
#[derive(Clone, Debug)]
pub struct CpuByteBudget {
    ledger: Arc<Ledger>,
}

#[derive(Debug)]
struct Ledger {
    limit_bytes: usize,
    state: Mutex<LedgerState>,
}

#[derive(Debug, Default)]
struct LedgerState {
    used_bytes: usize,
    #[cfg(test)]
    observation: Option<budget_observation::Observation>,
}

impl Ledger {
    fn charge(
        &self,
        held_bytes: usize,
        required_bytes: usize,
    ) -> Result<(), CpuByteAdmissionError> {
        if required_bytes > self.limit_bytes {
            return Err(CpuByteAdmissionError::TooLarge {
                required_bytes,
                limit_bytes: self.limit_bytes,
            });
        }

        let additional_bytes = required_bytes - held_bytes;
        let mut state = self.state.lock().unwrap();
        let available_bytes = self.limit_bytes - state.used_bytes;
        if additional_bytes > available_bytes {
            return Err(CpuByteAdmissionError::Full {
                additional_bytes,
                available_bytes,
            });
        }
        state.used_bytes += additional_bytes;
        #[cfg(test)]
        state.observe_nonzero(additional_bytes);
        Ok(())
    }
}

#[cfg(test)]
impl LedgerState {
    fn observe_nonzero(&mut self, bytes: usize) {
        if bytes != 0
            && let Some(observation) = &mut self.observation
        {
            observation.record(self.used_bytes);
        }
    }
}

impl CpuByteBudget {
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            ledger: Arc::new(Ledger {
                limit_bytes,
                state: Mutex::new(LedgerState::default()),
            }),
        }
    }

    pub fn limit_bytes(&self) -> usize {
        self.ledger.limit_bytes
    }

    /// Snapshot of reserved payload, not allocator usage or resident memory.
    pub fn used_bytes(&self) -> usize {
        self.ledger.state.lock().unwrap().used_bytes
    }

    /// Charge the checked requirement for the first step before attempting to
    /// claim a slot. Denial does not wait for bytes or enqueue the request.
    pub fn try_reserve(
        &self,
        required_bytes: usize,
    ) -> Result<CpuByteReservation, CpuByteAdmissionError> {
        self.ledger.charge(0, required_bytes)?;
        Ok(CpuByteReservation {
            budget: self.clone(),
            held_bytes: required_bytes,
        })
    }
}

/// A unique charge owned by the slot job, not its receiver. Drop this only
/// after the charged state is destroyed and the final reader has drained.
#[derive(Debug)]
#[must_use = "dropping the reservation returns its bytes to the engine budget"]
pub struct CpuByteReservation {
    budget: CpuByteBudget,
    held_bytes: usize,
}

impl CpuByteReservation {
    /// Ensure this job holds at least the absolute checked byte requirement for
    /// its next step. Smaller requirements leave the high-water mark unchanged.
    /// On denial, the old charge remains intact. End the job instead of waiting
    /// or retrying while holding its existing bytes.
    pub fn try_grow_to(&mut self, required_bytes: usize) -> Result<(), CpuByteAdmissionError> {
        if required_bytes > self.held_bytes {
            self.budget.ledger.charge(self.held_bytes, required_bytes)?;
            self.held_bytes = required_bytes;
        }
        Ok(())
    }
}

impl Drop for CpuByteReservation {
    fn drop(&mut self) {
        let mut state = self.budget.ledger.state.lock().unwrap();
        state.used_bytes -= self.held_bytes;
        #[cfg(test)]
        state.observe_nonzero(self.held_bytes);
    }
}
