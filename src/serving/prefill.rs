//! Bounded target prefill for one request (SCH-05, SLT-03/04).
use std::num::NonZeroUsize;

use super::session::OwnedCpuSession;
use crate::slots::SlotWriter;

#[cfg(test)]
mod tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
pub(super) use tests::{StepPhase, observe_steps};

/// One original prompt and its uniquely charged graph. The graph's committed position
/// is the only frontier; no token IDs or logits leave an unfinished chunk.
pub(super) struct Prefill {
    prompt: Vec<u32>,
    cpu: OwnedCpuSession,
}

pub(super) enum Progress {
    Pending(Prefill),
    Complete {
        cpu: OwnedCpuSession,
        logits: Vec<f32>,
    },
}

impl Prefill {
    pub(super) fn new(prompt: Vec<u32>, cpu: OwnedCpuSession) -> Result<Self, String> {
        if prompt.is_empty() {
            return Err("cannot prefill an empty prompt".into());
        }
        if cpu.position() != 0 {
            return Err("prefill requires a fresh CPU session".into());
        }
        Ok(Self { prompt, cpu })
    }

    /// Consumes the cursor so neither completion nor a failed/canceled step can be resumed.
    /// Returning a pending cursor doesn't release or reschedule the request's slot.
    pub(super) fn advance<D, E>(
        mut self,
        slot: &mut SlotWriter<D, E>,
        quantum: NonZeroUsize,
    ) -> Result<Progress, String> {
        let start = usize::try_from(self.cpu.position())
            .map_err(|_| "CPU prefill position does not fit a prompt index")?;
        let remaining = self
            .prompt
            .get(start..)
            .filter(|ids| !ids.is_empty())
            .ok_or("CPU prefill position is past the prompt frontier")?;
        let count = quantum.get().min(remaining.len());

        for (offset, &id) in remaining[..count].iter().enumerate() {
            // Each token has its own grant. Even if the CPU commits a late step, the
            // slot retires that grant and drops its result before we destroy the session.
            let logits = slot
                .step(|| {
                    #[cfg(test)]
                    tests::step_position(tests::StepPhase::Before, self.cpu.position());
                    let result = self.cpu.step(id);
                    #[cfg(test)]
                    tests::step_position(tests::StepPhase::After, self.cpu.position());
                    result
                })
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            if offset == remaining.len() - 1 {
                return Ok(Progress::Complete {
                    cpu: self.cpu,
                    logits,
                });
            }
            // Drop intermediate logits at the end of this iteration.
        }

        Ok(Progress::Pending(self))
    }
}
