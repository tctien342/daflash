//! Bounded target prefill for one request (SCH-05, SLT-03/04).
use std::num::NonZeroUsize;

use super::{ChargedTarget, session::OwnedCpuSession};
use crate::slots::SlotWriter;

#[cfg(test)]
use super::{
    Writer,
    mod04_readiness::{ChargedMoe, RestoredMoeP2, SealedMoeP2},
};
#[cfg(test)]
use crate::scheduler::CpuByteBudget;

pub(super) mod media;

#[cfg(test)]
mod tests;
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
pub(super) use tests::{StepPhase, observe_steps};

/// One original prompt and its uniquely charged graph. The graph's committed position
/// is the only frontier; no token IDs or logits leave an unfinished chunk.
pub(super) struct Prefill<T = OwnedCpuSession> {
    prompt: Vec<u32>,
    cpu: T,
}

pub(super) enum Progress<T = OwnedCpuSession> {
    Pending(Prefill<T>),
    Complete { cpu: T, logits: Vec<f32> },
}

#[cfg(test)]
impl Prefill<ChargedMoe> {
    pub(super) fn seal_retained_p2(
        &self,
        slot: &mut Writer,
        retention: &CpuByteBudget,
    ) -> Result<SealedMoeP2, String> {
        self.cpu.seal_retained_p2(&self.prompt, slot, retention)
    }

    pub(super) fn from_retired_p2(
        prompt: Vec<u32>,
        prefix: &[u32; 2],
        retired: RestoredMoeP2,
    ) -> Result<Self, String> {
        let cpu = retired.into_session();
        if prompt.len() <= prefix.len() || !prompt.starts_with(prefix) || cpu.position() != 2 {
            return Err("retired child does not fit retained p2 prompt".into());
        }
        Ok(Self { prompt, cpu })
    }

    /// Only the original pending cursor can consume the retired child.
    pub(super) fn replace_p2(self, slot: &mut Writer) -> Result<Self, String> {
        let Self { prompt, cpu } = self;
        let child = cpu.restore_own_p2(&prompt, slot)?.into_session();
        Ok(Self { prompt, cpu: child })
    }
}

impl<T: ChargedTarget> Prefill<T> {
    pub(super) fn new(prompt: Vec<u32>, cpu: T) -> Result<Self, String> {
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
    ) -> Result<Progress<T>, String> {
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
            // Count only a successful grant still owned by the active slot.
            crate::telemetry::serving::fresh_prefill();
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
