//! Direct, fully charged CPU frontier copies for the internal proof target.
//!
//! The trusted caller owns authorization, provenance and the slot grant. This module owns
//! geometry, copy/install, and the destination reservation through the last payload reader.
use std::sync::Arc;

use crate::{
    model::{Attention, QfnConfig},
    scheduler::{CpuByteAdmissionError, CpuByteBudget, CpuByteReservation},
};

use super::{
    BoundGraph, CpuConfig, CpuError, CpuStateBudgetError, Frontier, LayerState, QfnCpu, TokenMixer,
    next_step_state_bytes,
};

#[cfg(test)]
pub(super) mod instrumentation;
#[cfg(test)]
pub(crate) use instrumentation::{
    CpuCheckpointCounters, checkpoint_cpu_counters, with_checkpoint_copy_hook,
};
#[cfg(test)]
mod tests;

#[derive(Debug)]
pub(crate) enum CpuCheckpointError {
    Cpu(CpuError),
    Geometry(CpuStateBudgetError),
    Budget(CpuByteAdmissionError),
    InvalidFrontier,
    InvalidReservation,
}

impl std::fmt::Display for CpuCheckpointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu(e) => e.fmt(f),
            Self::Geometry(e) => e.fmt(f),
            Self::Budget(e) => e.fmt(f),
            Self::InvalidFrontier => f.write_str("invalid CPU checkpoint frontier"),
            Self::InvalidReservation => f.write_str("invalid CPU checkpoint reservation"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuStateSchema {
    TypedV1,
}

impl CpuStateSchema {
    pub(crate) fn version(self) -> u32 {
        match self {
            Self::TypedV1 => 1,
        }
    }
}

/// Only immutable operator/configuration leases, not a state lease or fork authority.
#[derive(Clone)]
pub(crate) struct CpuGeneration {
    graph: Arc<BoundGraph>,
    cfg: Arc<QfnConfig>,
}

impl CpuGeneration {
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.graph, &other.graph) && Arc::ptr_eq(&self.cfg, &other.cfg)
    }

    pub(crate) fn vocab_size(&self) -> u64 {
        self.cfg.vocab_size
    }

    pub(crate) fn native_context(&self) -> u64 {
        self.cfg.context_length
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuCheckpointLayout {
    pub(crate) schema: CpuStateSchema,
    pub(crate) position: u64,
    pub(crate) live_state_bytes: usize,
    pub(crate) next_step_state_bytes: usize,
    pub(crate) row_bytes: usize,
}

impl CpuCheckpointLayout {
    pub(crate) fn seal_bytes(&self) -> Result<usize, CpuCheckpointError> {
        let prefix_bytes = elements_bytes::<u32>(to_usize(self.position)?)?;
        add_bytes(
            add_bytes(self.live_state_bytes, self.row_bytes)?,
            prefix_bytes,
        )
    }

    pub(crate) fn restore_bytes(&self) -> Result<usize, CpuCheckpointError> {
        add_bytes(
            self.live_state_bytes.max(self.next_step_state_bytes),
            self.row_bytes,
        )
    }
}

/// A reusable immutable snapshot. Every variable-size payload drops before the reservation.
pub(crate) struct CpuCheckpoint {
    generation: CpuGeneration,
    frontier: Frontier,
    prefix: Vec<u32>,
    row: Vec<f32>,
    permit: CpuByteReservation,
}

/// One writable copy of the frontier. Do not expose the underlying executor or a movable row.
pub(crate) struct RestoredCpu {
    cpu: QfnCpu<'static>,
    row: Vec<f32>,
    permit: CpuByteReservation,
}

impl QfnCpu<'static> {
    pub(crate) fn checkpoint_generation(&self) -> CpuGeneration {
        let CpuConfig::Owned(cfg) = &self.cfg else {
            unreachable!("only owned executors participate in the checkpoint proof")
        };
        CpuGeneration {
            graph: self.graph.clone(),
            cfg: cfg.clone(),
        }
    }

    pub(crate) fn checkpoint_layout(&self) -> Result<CpuCheckpointLayout, CpuCheckpointError> {
        layout(&self.graph, self.cfg.as_ref(), &self.frontier)
    }

    /// Caller must have authenticated the prefix and obtained the actual row from this frontier.
    /// Neither a same-ledger reservation nor equality of geometry supplies that provenance.
    pub(crate) fn try_seal(
        &self,
        source: &CpuByteReservation,
        budget: &CpuByteBudget,
        permit: CpuByteReservation,
        prefix: &[u32],
        row: &[f32],
    ) -> Result<CpuCheckpoint, CpuCheckpointError> {
        let layout = self.checkpoint_layout()?;
        if !source.covers(budget, layout.live_state_bytes)
            || !permit.covers(budget, layout.seal_bytes()?)
        {
            return Err(CpuCheckpointError::InvalidReservation);
        }
        validate_boundary(self.cfg.as_ref(), &self.frontier, prefix, row)?;

        let mut copy = CopyBuffers::begin();
        Ok(CpuCheckpoint {
            generation: self.checkpoint_generation(),
            frontier: copy.frontier(&self.frontier)?,
            prefix: copy.buffer(prefix)?,
            row: copy.buffer(row)?,
            permit,
        })
    }
}

impl CpuCheckpoint {
    pub(crate) fn generation(&self) -> CpuGeneration {
        self.generation.clone()
    }

    pub(crate) fn layout(&self) -> Result<CpuCheckpointLayout, CpuCheckpointError> {
        layout(&self.generation.graph, &self.generation.cfg, &self.frontier)
    }

    pub(crate) fn on_ledger(&self, budget: &CpuByteBudget) -> bool {
        self.permit.covers(budget, 0)
    }

    pub(crate) fn prefix(&self) -> &[u32] {
        &self.prefix
    }

    pub(crate) fn row(&self) -> &[f32] {
        &self.row
    }

    /// No cold bind or token step. The installed state has its own buffers and reservation.
    pub(crate) fn try_restore(
        &self,
        budget: &CpuByteBudget,
        permit: CpuByteReservation,
    ) -> Result<RestoredCpu, CpuCheckpointError> {
        let layout = self.layout()?;
        if !self.permit.covers(budget, layout.seal_bytes()?)
            || !permit.covers(budget, layout.restore_bytes()?)
        {
            return Err(CpuCheckpointError::InvalidReservation);
        }
        validate_boundary(
            &self.generation.cfg,
            &self.frontier,
            &self.prefix,
            &self.row,
        )?;

        let mut copy = CopyBuffers::begin();
        Ok(RestoredCpu {
            cpu: QfnCpu {
                cfg: CpuConfig::Owned(self.generation.cfg.clone()),
                graph: self.generation.graph.clone(),
                frontier: copy.frontier(&self.frontier)?,
            },
            row: copy.buffer(&self.row)?,
            permit,
        })
    }
}

impl RestoredCpu {
    pub(crate) fn position(&self) -> u64 {
        self.cpu.position()
    }

    pub(crate) fn committed_state_bytes(&self) -> usize {
        self.cpu.committed_state_bytes()
    }

    pub(crate) fn row(&self) -> &[f32] {
        &self.row
    }

    pub(crate) fn step(&mut self, id: u32) -> Result<&[f32], CpuCheckpointError> {
        let next_state = self
            .cpu
            .next_step_state_bytes()
            .map_err(CpuCheckpointError::Geometry)?;
        // Both rows may be live at once. Keep the current row if the step fails at any point.
        let rows = add_bytes(
            size_of_val(self.row.as_slice()),
            row_bytes(self.cpu.cfg.as_ref())?,
        )?;
        self.permit
            .try_grow_to(add_bytes(next_state, rows)?)
            .map_err(CpuCheckpointError::Budget)?;
        self.row = self.cpu.step(id).map_err(CpuCheckpointError::Cpu)?;
        Ok(&self.row)
    }
}

fn layout(
    graph: &BoundGraph,
    cfg: &QfnConfig,
    frontier: &Frontier,
) -> Result<CpuCheckpointLayout, CpuCheckpointError> {
    let position = frontier.pos;
    if position == 0
        || frontier.media.is_some()
        || graph.layers.len() != cfg.layers.len()
        || frontier.layers.len() != cfg.layers.len()
    {
        return Err(CpuCheckpointError::InvalidFrontier);
    }
    let next_step_state_bytes =
        next_step_state_bytes(cfg, position).map_err(CpuCheckpointError::Geometry)?;
    let mut live_state_bytes = frontier.ple.logical_payload_bytes();
    for ((layer, state), kind) in graph.layers.iter().zip(&frontier.layers).zip(&cfg.layers) {
        match (&layer.mixer, state, kind) {
            (TokenMixer::Gdn(_), LayerState::Gdn(state), Attention::Gdn)
                if state.checkpoint_shape(&cfg.gdn) =>
            {
                live_state_bytes = add_bytes(
                    live_state_bytes,
                    elements_bytes::<f32>(state.logical_f32_len())?,
                )?;
            }
            (TokenMixer::Qsa(_), LayerState::Qsa(state), Attention::Qsa { compression_ratio })
                if state.checkpoint_shape(&cfg.qsa, position, *compression_ratio) =>
            {
                for len in state.logical_f32_lengths() {
                    live_state_bytes = add_bytes(live_state_bytes, elements_bytes::<f32>(len)?)?;
                }
            }
            _ => return Err(CpuCheckpointError::InvalidFrontier),
        }
    }
    Ok(CpuCheckpointLayout {
        schema: CpuStateSchema::TypedV1,
        position,
        live_state_bytes,
        next_step_state_bytes,
        row_bytes: row_bytes(cfg)?,
    })
}

fn validate_boundary(
    cfg: &QfnConfig,
    frontier: &Frontier,
    prefix: &[u32],
    row: &[f32],
) -> Result<(), CpuCheckpointError> {
    if prefix.len() as u64 != frontier.pos
        || row.len() as u64 != cfg.vocab_size
        || !prefix.iter().all(|&id| u64::from(id) < cfg.vocab_size)
        || !row.iter().all(|v| v.is_finite())
        || !frontier.ple.checkpoint_shape(cfg, prefix)
    {
        return Err(CpuCheckpointError::InvalidFrontier);
    }
    Ok(())
}

fn row_bytes(cfg: &QfnConfig) -> Result<usize, CpuCheckpointError> {
    elements_bytes::<f32>(to_usize(cfg.vocab_size)?)
}

const OVERFLOW: CpuCheckpointError = CpuCheckpointError::Geometry(CpuStateBudgetError::Overflow);

fn to_usize(n: u64) -> Result<usize, CpuCheckpointError> {
    usize::try_from(n).map_err(|_| OVERFLOW)
}

fn elements_bytes<T>(len: usize) -> Result<usize, CpuCheckpointError> {
    len.checked_mul(size_of::<T>()).ok_or(OVERFLOW)
}

fn add_bytes(a: usize, b: usize) -> Result<usize, CpuCheckpointError> {
    a.checked_add(b).ok_or(OVERFLOW)
}

/// Constructed only after boundary checks and destination charge. Drop every partial result
/// while the caller's destination permit is still in scope. Never copy spare capacity.
pub(super) struct CopyBuffers {
    #[cfg(test)]
    copied: usize,
}

impl CopyBuffers {
    fn begin() -> Self {
        #[cfg(test)]
        instrumentation::copy_attempt();
        Self {
            #[cfg(test)]
            copied: 0,
        }
    }

    fn frontier(&mut self, source: &Frontier) -> Result<Frontier, CpuCheckpointError> {
        let mut layers = self.reserve(source.layers.len())?;
        for state in &source.layers {
            layers.push(match state {
                LayerState::Gdn(state) => LayerState::Gdn(state.copy_checkpoint(self)?),
                LayerState::Qsa(state) => LayerState::Qsa(state.copy_checkpoint(self)?),
            });
        }
        Ok(Frontier {
            layers,
            ple: source.ple.copy_checkpoint(self)?,
            pos: source.pos,
            media: None,
        })
    }

    fn reserve<T>(&self, len: usize) -> Result<Vec<T>, CpuCheckpointError> {
        let mut dest = Vec::new();
        if len != 0 {
            #[cfg(test)]
            instrumentation::copy_allocation();
            dest.try_reserve_exact(len)
                .map_err(|_| CpuCheckpointError::Cpu(CpuError::Allocation))?;
        }
        Ok(dest)
    }

    pub(super) fn buffer<T: Copy>(&mut self, source: &[T]) -> Result<Vec<T>, CpuCheckpointError> {
        let mut dest = self.reserve(source.len())?;
        dest.extend_from_slice(source);
        #[cfg(test)]
        if !source.is_empty() {
            self.copied += 1;
            instrumentation::after_buffer(self.copied)?;
        }
        Ok(dest)
    }
}
