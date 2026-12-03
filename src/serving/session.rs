//! Move-only CPU sequence payload and its unique charge (SCH-03/06, SLT-03/04, CAC-03/04).
//!
//! This is an in-process move for the same actor at a completed CPU frontier. It has no slot,
//! request identity, tokenizer/output state or logits, and is not authorization to resume a new
//! request. Callers must separately own that actor and any slot. The internal checkpoint proof
//! has no release entry point and accepts no serialized or externally supplied state. The graph's internal history (including its
//! PLE predecessor IDs) is distinct from any published output.

#[cfg(test)]
mod checkpoint;

use std::{fmt, sync::Arc};

use crate::{
    cpu::{CpuError, CpuStateBudgetError, QfnCpu, next_step_state_bytes, numa::CpuExecution},
    model::QfnConfig,
    pack::QfnPack,
    scheduler::{CpuByteAdmissionError, CpuByteBudget, CpuByteReservation},
};

#[derive(Debug)]
pub(crate) enum SessionError {
    Geometry(CpuStateBudgetError),
    Budget(CpuByteAdmissionError),
    Cpu(CpuError),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(e) => e.fmt(f),
            Self::Budget(e) => e.fmt(f),
            Self::Cpu(e) => e.fmt(f),
        }
    }
}

// Only the owning module can pair a source's geometry with its CPU binder.
trait GraphSource {
    fn config(&self) -> &QfnConfig;
    fn bind(&self) -> Result<QfnCpu<'_>, CpuError>;
}

impl GraphSource for Arc<QfnPack> {
    fn config(&self) -> &QfnConfig {
        &self.schema().config
    }

    fn bind(&self) -> Result<QfnCpu<'_>, CpuError> {
        QfnCpu::new(self)
    }
}

/// The validated pack and, when the operator configured pools, the shared
/// execution every session on that route binds through. One binder, so a serial
/// route and a pooled one differ only in this value and nothing else chooses.
struct PackSource {
    pack: Arc<QfnPack>,
    execution: Option<Arc<CpuExecution>>,
}

impl GraphSource for PackSource {
    fn config(&self) -> &QfnConfig {
        &self.pack.schema().config
    }

    fn bind(&self) -> Result<QfnCpu<'_>, CpuError> {
        match &self.execution {
            Some(execution) => QfnCpu::with_execution(&self.pack, Arc::clone(execution)),
            None => QfnCpu::new(&self.pack),
        }
    }
}

/// Position-zero precharge for the exact validated pack, consumed on bind.
#[must_use = "dropping an unbound admission returns its charge"]
pub(super) struct CpuAdmission(Admission<PackSource>);

impl CpuAdmission {
    /// Reserve before submitting a job or constructing its graph.
    pub(super) fn reserve(
        pack: Arc<QfnPack>,
        execution: Option<Arc<CpuExecution>>,
        budget: &CpuByteBudget,
    ) -> Result<Self, SessionError> {
        Admission::reserve(PackSource { pack, execution }, budget).map(Self)
    }

    /// Bind inside the worker's synchronous slot gate (the startup canary needs no slot).
    /// Pack schema validation happened on open; the binder checks tensor binding here.
    pub(super) fn bind(self) -> Result<OwnedCpuSession, BindError> {
        self.0.bind()
    }
}

struct Admission<S> {
    source: S,
    first_step_bytes: usize,
    permit: CpuByteReservation,
}

impl<S: GraphSource> Admission<S> {
    fn reserve(source: S, budget: &CpuByteBudget) -> Result<Self, SessionError> {
        let first_step_bytes =
            next_step_state_bytes(source.config(), 0).map_err(SessionError::Geometry)?;
        let permit = budget
            .try_reserve(first_step_bytes)
            .map_err(SessionError::Budget)?;
        Ok(Self {
            source,
            first_step_bytes,
            permit,
        })
    }

    fn bind(self) -> Result<OwnedCpuSession, BindError> {
        self.with_bound(|session| session.into_owned())
    }

    fn with_bound<T>(self, run: impl FnOnce(ChargedCpu<'_>) -> T) -> Result<T, BindError> {
        let Self {
            source,
            first_step_bytes,
            permit,
        } = self;
        let cpu = match source.bind() {
            Ok(cpu) => ChargedCpu { cpu, permit },
            Err(error) => {
                return Err(BindError {
                    error,
                    _permit: permit,
                });
            }
        };
        debug_assert_eq!(cpu.position(), 0);
        debug_assert!(cpu.committed_state_bytes() <= first_step_bytes);
        Ok(run(cpu))
    }
}

/// On binding failure the partial graph is already gone. Keep the charge until the slot
/// retires and consumes or discards the synchronous bind result, just as on success.
#[derive(Debug)]
pub(crate) struct BindError {
    error: CpuError,
    _permit: CpuByteReservation,
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

/// An active graph and its move-only high-water charge. Fields drop in declaration order.
#[must_use = "dropping the session destroys its graph and returns its charge"]
pub(crate) struct ChargedCpu<'a> {
    cpu: QfnCpu<'a>,
    permit: CpuByteReservation,
}

/// Same charged executor with its configuration borrow removed, `Send + 'static`.
pub(crate) type OwnedCpuSession = ChargedCpu<'static>;

impl<'pack> ChargedCpu<'pack> {
    pub(crate) fn position(&self) -> u64 {
        self.cpu.position()
    }

    pub(crate) fn committed_state_bytes(&self) -> usize {
        self.cpu.committed_state_bytes()
    }

    /// Take the checked requirement for this graph and frontier before any CPU mutation. A
    /// denied growth leaves both unchanged. The graph checks token and context and commits only
    /// on success. In a slot, the caller must run this synchronously under `SlotWriter::step`.
    pub(crate) fn step(&mut self, id: u32) -> Result<Vec<f32>, SessionError> {
        self.loan_row()?.step(id).map_err(SessionError::Cpu)
    }

    pub(crate) fn step_image(
        &mut self,
        row: crate::cpu::ImageRow<'_>,
    ) -> Result<Vec<f32>, SessionError> {
        self.loan_row()?.step_image(row).map_err(SessionError::Cpu)
    }

    /// Grow before lending the graph, retaining the permit in the session.
    /// The caller holds its slot grant and joins all borrowers before retiring it.
    pub(super) fn loan_row(&mut self) -> Result<&mut QfnCpu<'pack>, SessionError> {
        let bytes = self
            .cpu
            .next_step_state_bytes()
            .map_err(SessionError::Geometry)?;
        self.permit
            .try_grow_to(bytes)
            .map_err(SessionError::Budget)?;
        Ok(&mut self.cpu)
    }

    /// Move the live frontier, tensor views and original reservation, with no ledger operation.
    /// No rebinding or replay: the graph keeps the already validated state and source. The
    /// graph is moved first, so even an unwind during conversion cannot drop the permit first.
    pub(crate) fn into_owned(self) -> OwnedCpuSession {
        ChargedCpu {
            cpu: self.cpu.into_owned(),
            permit: self.permit,
        }
    }
}

#[cfg(test)]
pub(crate) fn bind_disk_ple_for_test(
    pack: Arc<crate::pack::disk_ple::CachedDiskPlePack>,
    budget: &CpuByteBudget,
) -> Result<OwnedCpuSession, String> {
    Admission::reserve(pack, budget)
        .map_err(|e| e.to_string())?
        .bind()
        .map_err(|e| e.to_string())
}

#[cfg(test)]
impl GraphSource for Arc<crate::pack::disk_ple::CachedDiskPlePack> {
    fn config(&self) -> &QfnConfig {
        self.as_ref().config()
    }

    fn bind(&self) -> Result<QfnCpu<'_>, CpuError> {
        self.as_ref().bind()
    }
}

#[cfg(test)]
pub(crate) mod reduced {
    use super::*;
    use crate::{cpu::charged_session_tests::bind_reduced, loader::VerifiedShard};

    pub(crate) struct ReducedAdmission(Admission<ReducedSource>);

    struct ReducedSource(QfnConfig, Arc<VerifiedShard>);

    impl GraphSource for ReducedSource {
        fn config(&self) -> &QfnConfig {
            &self.0
        }

        fn bind(&self) -> Result<QfnCpu<'_>, CpuError> {
            bind_reduced(&self.0, &self.1)
        }
    }

    impl ReducedAdmission {
        /// Consume a checked p0 charge for this exact reduced source.
        pub(crate) fn from_precharge(
            cfg: QfnConfig,
            weights: Arc<VerifiedShard>,
            budget: &CpuByteBudget,
            permit: CpuByteReservation,
        ) -> Option<Self> {
            let first_step_bytes = next_step_state_bytes(&cfg, 0).ok()?;
            permit
                .covers(budget, first_step_bytes)
                .then_some(Self(Admission {
                    source: ReducedSource(cfg, weights),
                    first_step_bytes,
                    permit,
                }))
        }

        pub(crate) fn reserve(
            cfg: QfnConfig,
            weights: Arc<VerifiedShard>,
            budget: &CpuByteBudget,
        ) -> Result<Self, SessionError> {
            Admission::reserve(ReducedSource(cfg, weights), budget).map(Self)
        }

        pub(crate) fn with_bound<T>(
            self,
            run: impl FnOnce(ChargedCpu<'_>) -> T,
        ) -> Result<T, BindError> {
            self.0.with_bound(run)
        }

        pub(crate) fn bind(self) -> Result<OwnedCpuSession, BindError> {
            self.0.bind()
        }
    }
}
