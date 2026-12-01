//! Authorized in-process frontier copies for the internal worker proof (CAC-03/04, SLT-03, SCH-03).
//!
//! Nothing here mints authority from a request, slot, model name, or matching tokens. Only the
//! trusted harness can create an owner and supply the authorized rendered prefix and policy.

#[cfg(test)]
#[path = "retention/mod.rs"]
mod retention;
#[cfg(test)]
mod tests;

use super::{OwnedCpuSession, SessionError};
use crate::{
    cpu::{
        CpuCheckpoint, CpuCheckpointError, CpuCheckpointLayout, CpuGeneration, CpuStateSchema,
        RestoredCpu,
    },
    profiles::{ResolvedProfile, RopeScale},
    scheduler::{CpuByteBudget, CpuByteReservation},
    slots::SlotWriter,
};
use std::{fmt, mem::size_of, sync::Arc};

#[derive(Debug)]
enum Error {
    Owner,
    Ledger,
    Generation,
    Schema,
    Profile,
    Prefix,
    Frontier,
    Decision,
    Budget(crate::scheduler::CpuByteAdmissionError),
    AlreadySealed,
    Cancelled,
    Source(SessionError),
    Checkpoint(CpuCheckpointError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Budget(error) => error.fmt(f),
            Self::Source(error) => error.fmt(f),
            Self::Checkpoint(error) => write!(f, "CPU checkpoint: {error:?}"),
            error => write!(f, "private checkpoint denied: {error:?}"),
        }
    }
}

// Allocation identity, kept alive by the source authorization and the sealed capability.
struct Owner(Arc<()>);

impl Owner {
    fn issue() -> Self {
        Self(Arc::new(()))
    }
}

#[derive(Clone, Copy)]
struct ForkRequest<'a> {
    owner: &'a Owner,
    budget: &'a CpuByteBudget,
    generation: &'a CpuGeneration,
    schema: u32,
    profile: ResolvedProfile,
    prefix: &'a [u32],
    continuation: usize,
}

impl ForkRequest<'_> {
    fn end(self) -> Result<u64, Error> {
        if self.profile.rope_scale() != RopeScale::X1
            || self.profile.context_limit() as u64 > self.generation.native_context()
        {
            return Err(Error::Profile);
        }
        self.profile
            .check_budget(self.prefix.len(), self.continuation)
            .map_err(|_| Error::Profile)?;
        Ok((self.prefix.len() + self.continuation) as u64)
    }
}

struct DecisionTag {
    generation: CpuGeneration,
    position: u64,
}

impl DecisionTag {
    fn matches(&self, generation: &CpuGeneration, position: u64) -> bool {
        self.generation.same(generation) && self.position == position
    }
}

struct SourceDecision {
    tag: DecisionTag,
    row: Vec<f32>,
    permit: CpuByteReservation,
}

struct Source<'a> {
    request: ForkRequest<'a>,
    cpu: OwnedCpuSession,
    decision: Option<SourceDecision>,
    usable: bool,
    sealed: bool,
}

impl<'a> Source<'a> {
    fn new(cpu: OwnedCpuSession, request: ForkRequest<'a>) -> Result<Self, Error> {
        if cpu.position() != 0 || request.prefix.is_empty() {
            return Err(Error::Frontier);
        }
        if !cpu
            .permit
            .covers(request.budget, cpu.committed_state_bytes())
        {
            return Err(Error::Ledger);
        }
        if !cpu.cpu.checkpoint_generation().same(request.generation) {
            return Err(Error::Generation);
        }
        if request.schema != CpuStateSchema::TypedV1.version() {
            return Err(Error::Schema);
        }
        request.end()?;
        Ok(Self {
            request,
            cpu,
            decision: None,
            usable: true,
            sealed: false,
        })
    }

    // No caller-supplied decision/offset: the only IDs this source can run before seal are
    // precisely the authorized input, indexed by the actual committed position.
    fn prefill<D, E>(&mut self, slot: &mut SlotWriter<D, E>) -> Result<(), Error> {
        if !self.usable || self.cpu.position() != 0 {
            return Err(Error::Frontier);
        }
        self.usable = false; // A failed or detached source cannot later issue a seal.
        let (last, earlier) = self.request.prefix.split_last().ok_or(Error::Prefix)?;
        for &id in earlier {
            slot.step(|| self.cpu.step(id).map(|_| ()))
                .map_err(|_| Error::Cancelled)?
                .map_err(Error::Source)?;
        }
        let decision = slot
            .step(|| {
                let row_bytes = usize::try_from(self.request.generation.vocab_size())
                    .ok()
                    .and_then(|vocab| vocab.checked_mul(size_of::<f32>()))
                    .ok_or(Error::Decision)?;
                let permit = self
                    .request
                    .budget
                    .try_reserve(row_bytes)
                    .map_err(Error::Budget)?;
                let row = self.cpu.step(*last).map_err(Error::Source)?;
                let tag = DecisionTag {
                    generation: self.cpu.cpu.checkpoint_generation(),
                    position: self.cpu.position(),
                };
                Ok::<_, Error>(SourceDecision { tag, row, permit })
            })
            .map_err(|_| Error::Cancelled)??;
        self.decision = Some(decision);
        self.usable = true;
        Ok(())
    }

    fn seal<D, E>(&mut self, slot: &mut SlotWriter<D, E>) -> Result<Seal, Error> {
        if self.sealed {
            return Err(Error::AlreadySealed);
        }
        if !self.usable {
            return Err(Error::Frontier);
        }
        let result = slot.step(|| self.prepare_seal());
        match result {
            Ok(seal) => {
                self.sealed = seal.is_ok();
                seal
            }
            Err(_) => {
                self.usable = false;
                Err(Error::Cancelled)
            }
        }
    }

    fn prepare_seal(&self) -> Result<Seal, Error> {
        let req = self.request;
        let decision = self.decision.as_ref().ok_or(Error::Decision)?;
        let layout = self
            .cpu
            .cpu
            .checkpoint_layout()
            .map_err(Error::Checkpoint)?;
        if layout.schema.version() != req.schema {
            return Err(Error::Schema);
        }
        if layout.position != req.prefix.len() as u64 {
            return Err(Error::Frontier);
        }
        if !decision.tag.matches(req.generation, layout.position)
            || decision.row.len().checked_mul(size_of::<f32>()) != Some(layout.row_bytes)
            || !decision.permit.covers(req.budget, layout.row_bytes)
        {
            return Err(Error::Decision);
        }
        let end = req.end()?;
        let permit = req
            .budget
            .try_reserve(layout.seal_bytes().map_err(Error::Checkpoint)?)
            .map_err(Error::Budget)?;
        let cpu = self
            .cpu
            .cpu
            .try_seal(
                &self.cpu.permit,
                req.budget,
                permit,
                req.prefix,
                &decision.row,
            )
            .map_err(Error::Checkpoint)?;
        Ok(Seal {
            owner: Arc::clone(&req.owner.0),
            profile: req.profile,
            end,
            tag: DecisionTag {
                generation: req.generation.clone(),
                position: layout.position,
            },
            cpu,
        })
    }
}

// The opaque CPU owner keeps the immutable payload, exact prefix and row above one permit.
// Cloning an outer Arc<Seal> shares its last-reader lease, never just an uncharged row/state.
struct Seal {
    owner: Arc<()>,
    profile: ResolvedProfile,
    end: u64,
    tag: DecisionTag,
    cpu: CpuCheckpoint,
}

impl Seal {
    fn authorize(&self, request: ForkRequest<'_>) -> Result<CpuCheckpointLayout, Error> {
        if !Arc::ptr_eq(&self.owner, &request.owner.0) {
            return Err(Error::Owner);
        }
        if !self.cpu.on_ledger(request.budget) {
            return Err(Error::Ledger);
        }
        if !self.cpu.generation().same(request.generation) {
            return Err(Error::Generation);
        }
        let layout = self.cpu.layout().map_err(Error::Checkpoint)?;
        if layout.schema.version() != request.schema {
            return Err(Error::Schema);
        }
        if self.profile != request.profile {
            return Err(Error::Profile);
        }
        if request.end()? > self.end {
            return Err(Error::Profile);
        }
        if !self.tag.matches(request.generation, layout.position) {
            return Err(Error::Decision);
        }
        if request.prefix != self.cpu.prefix() || request.prefix.len() as u64 != layout.position {
            return Err(Error::Prefix);
        }
        Ok(layout)
    }

    fn row(&self, request: ForkRequest<'_>) -> Result<&[f32], Error> {
        self.authorize(request)?;
        Ok(self.cpu.row())
    }

    fn restore<D, E>(
        &self,
        slot: &mut SlotWriter<D, E>,
        request: ForkRequest<'_>,
    ) -> Result<Child, Error> {
        slot.step(|| self.prepare_restore(request))
            .map_err(|_| Error::Cancelled)?
    }

    fn prepare_restore(&self, request: ForkRequest<'_>) -> Result<Child, Error> {
        let layout = self.authorize(request)?;
        let end = request.end()?;
        let permit = request
            .budget
            .try_reserve(layout.restore_bytes().map_err(Error::Checkpoint)?)
            .map_err(Error::Budget)?;
        let cpu = self
            .cpu
            .try_restore(request.budget, permit)
            .map_err(Error::Checkpoint)?;
        Ok(Child {
            cpu: Some(cpu),
            end,
        })
    }
}

// Worker-local, writable continuation. Losing a grant invalidates the child, including a row
// privately committed just before the detach. Errors inside a retired grant leave it intact.
struct Child {
    cpu: Option<RestoredCpu>,
    end: u64,
}

impl Child {
    fn position(&self) -> Result<u64, Error> {
        Ok(self.cpu.as_ref().ok_or(Error::Cancelled)?.position())
    }

    fn row(&self) -> Result<&[f32], Error> {
        Ok(self.cpu.as_ref().ok_or(Error::Cancelled)?.row())
    }

    fn step<D, E>(&mut self, slot: &mut SlotWriter<D, E>, id: u32) -> Result<(), Error> {
        let cpu = self.cpu.as_mut().ok_or(Error::Cancelled)?;
        if cpu.position() >= self.end {
            return Err(Error::Profile);
        }
        match slot.step(|| cpu.step(id).map(|_| ()).map_err(Error::Checkpoint)) {
            Ok(result) => result,
            Err(_) => {
                self.cpu = None;
                Err(Error::Cancelled)
            }
        }
    }
}
