//! MOD-04 / LOD-03 / DEV-05: private synthetic MoE binding for the shared CPU route.
//! No registry, wire entry point or public model selection is added here.

use super::{
    ChargedTarget, TargetText, Writer, generate_from_prefill,
    prefill::{Prefill, Progress},
    session::SessionError,
};
use crate::{
    cpu::mod04_moe::{BoundMoeV1, MoeError, MoeKvP2, MoeSession},
    loader::VerifiedRevision,
    model::{FamilyValidationError, OutputToken, validate_family},
    request::{ChatEnd, Delta},
    scheduler::{CpuByteAdmissionError, CpuByteBudget, CpuByteReservation},
    slots::{InstallProposal, InstallRefusal, SlotCancelled},
};
use std::{
    cell::RefCell,
    fmt,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

mod tests;

#[derive(Debug)]
pub(super) enum MoeReadyError {
    Family(FamilyValidationError),
    Bind(MoeError),
    Startup(String),
}

impl fmt::Display for MoeReadyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Family(error) => fmt::Display::fmt(error, f),
            Self::Bind(error) => fmt::Display::fmt(error, f),
            Self::Startup(error) => fmt::Display::fmt(error, f),
        }
    }
}

pub(super) fn bind(revision: VerifiedRevision) -> Result<BoundMoeV1, MoeReadyError> {
    let plan = validate_family(revision).map_err(MoeReadyError::Family)?;
    BoundMoeV1::bind(plan).map_err(MoeReadyError::Bind)
}

impl TargetText for BoundMoeV1 {
    fn select(&self, logits: &[f32]) -> Option<u32> {
        BoundMoeV1::select(self, logits)
    }

    fn classify(&self, id: u32) -> Option<OutputToken> {
        BoundMoeV1::classify(self, id)
    }

    fn text_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        BoundMoeV1::text_bytes(self, id)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| format!("MoE token {id} is not ordinary text"))
    }

    fn starts_in_reasoning(&self) -> bool {
        false
    }
}

pub(super) struct MoeAdmission {
    // Refused or unlaunched jobs drop the permit before their plan reference.
    permit: CpuByteReservation,
    model: Arc<BoundMoeV1>,
    budget: CpuByteBudget,
}

impl MoeAdmission {
    pub(super) fn reserve(
        model: Arc<BoundMoeV1>,
        budget: &CpuByteBudget,
    ) -> Result<Self, SessionError> {
        let permit = budget
            .try_reserve(model.first_step_state_bytes())
            .map_err(SessionError::Budget)?;
        Ok(Self {
            permit,
            model,
            budget: budget.clone(),
        })
    }

    pub(super) fn bind(self) -> ChargedMoe {
        let Self {
            permit,
            model,
            budget,
        } = self;
        let session = MoeSession::new(Arc::clone(&model));
        observe(|| Event::SessionBound(model.revision_id().into()));
        ChargedMoe {
            session,
            _destruction: None,
            permit,
            _guard: PlanGuard {
                model: Some(model),
                budget,
            },
        }
    }
}

pub(super) struct ChargedMoe {
    // State first, then the unique permit, then the retained plan guard.
    session: MoeSession,
    // Rust drops the actual session/Vec before this infallible marker, then
    // refunds the permit. Field drop order also applies during unwind.
    _destruction: Option<StorageDestroyed>,
    permit: CpuByteReservation,
    _guard: PlanGuard,
}

struct StorageDestroyed(Arc<AtomicBool>);

impl Drop for StorageDestroyed {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

const P2_PREFIX: [u32; 2] = [0, 1];
const P2_PROMPT: [u32; 5] = [0, 1, 2, 1, 3];
const P2_SOURCE_BYTES: usize = size_of::<[[f32; 4]; 2]>();
const P2_SEAL_BYTES: usize = P2_SOURCE_BYTES + size_of::<[u32; 2]>();
const P2_CHILD_BYTES: usize = P2_SOURCE_BYTES + size_of::<[f32; 4]>();

pub(super) fn continue_p2(
    cpu: ChargedMoe,
    model: &BoundMoeV1,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
) -> Result<crate::request::ChatEnd, String> {
    if prompt.as_slice() != P2_PROMPT || limit != 2 {
        return Err("B2.1 requires the canonical five-ID prompt and two-token limit".into());
    }
    let Progress::Pending(pending) =
        Prefill::new(prompt, cpu)?.advance(slot, NonZeroUsize::new(P2_PREFIX.len()).unwrap())?
    else {
        return Err("B2.1 requires a nonempty suffix after p2".into());
    };
    generate_from_prefill(pending.replace_p2(slot)?, model, limit, slot)
}

pub(super) struct SealedMoeP2 {
    kv: MoeKvP2,
    prefix: [u32; 2],
    permit: CpuByteReservation,
    // Keep the exact plan through payload and permit destruction.
    _model: Arc<BoundMoeV1>,
}

/// Constructed only when the original writer accepts the install retirement.
pub(super) struct RestoredMoeP2(ChargedMoe);

impl RestoredMoeP2 {
    pub(super) fn into_session(self) -> ChargedMoe {
        self.0
    }
}

impl ChargedMoe {
    pub(super) fn restore_own_p2(
        self,
        prompt: &[u32],
        slot: &mut Writer,
    ) -> Result<RestoredMoeP2, String> {
        let budget = &self._guard.budget;
        let model = self
            ._guard
            .model
            .as_ref()
            .expect("worker retains its bound plan");
        if self.position() != 2
            || prompt.len() <= P2_PREFIX.len()
            || !prompt.starts_with(&P2_PREFIX)
            || !self.permit.covers(budget, P2_SOURCE_BYTES)
            || self
                .session
                .next_step_state_bytes()
                .map_err(|e| e.to_string())?
                != P2_CHILD_BYTES
        {
            return Err("B2.1 requires the original charged p2 cursor".into());
        }
        observe(|| Event::P2Source {
            charged: budget.used_bytes(),
        });

        let seal = slot
            .step(|| {
                let permit = budget
                    .try_reserve(P2_SEAL_BYTES)
                    .map_err(|e| e.to_string())?;
                let kv = self.session.seal_p2().map_err(|e| e.to_string())?;
                Ok::<_, String>(SealedMoeP2 {
                    kv,
                    prefix: prompt[..2].try_into().expect("checked p2 prefix"),
                    permit,
                    _model: Arc::clone(model),
                })
            })
            .map_err(|e| e.to_string())??;
        observe(|| Event::P2Sealed {
            charged: budget.used_bytes(),
        });

        let accepted = slot.step(|| -> Result<ChargedMoe, String> {
            if !prompt.starts_with(&seal.prefix) || !seal.permit.covers(budget, P2_SEAL_BYTES) {
                return Err("B2.1 requires the original sealed prefix and ledger".into());
            }
            // `seal` was created from this exact worker and never leaves it;
            // the CPU also checks the sealed plan before allocating its copy.
            let permit = budget.try_reserve(P2_CHILD_BYTES).map_err(|error| {
                observe(|| Event::P2Denied {
                    error,
                    charged: budget.used_bytes(),
                    source_intact: self.session.kv_rows() == seal.kv.kv_rows(),
                });
                error.to_string()
            })?;
            observe(|| Event::P2CopyEntered);
            let session =
                MoeSession::restore_p2(Arc::clone(model), &seal.kv).map_err(|e| e.to_string())?;
            let child = ChargedMoe {
                session,
                _destruction: None,
                permit,
                _guard: PlanGuard {
                    model: Some(Arc::clone(model)),
                    budget: budget.clone(),
                },
            };
            observe(|| {
                let source = self.session.kv_rows();
                let immutable: &[[f32; 4]] = seal.kv.kv_rows();
                let restored = child.session.kv_rows();
                Event::P2PrivateCopy {
                    charged: budget.used_bytes(),
                    distinct: source.as_ptr() != immutable.as_ptr()
                        && source.as_ptr() != restored.as_ptr()
                        && immutable.as_ptr() != restored.as_ptr(),
                    equal: source == immutable && source == restored,
                    // Read-only fixture evidence, never an owned KV snapshot or input to restore.
                    row_bits: [restored[0].map(f32::to_bits), restored[1].map(f32::to_bits)],
                }
            });
            Ok(child)
        });
        observe(|| Event::P2Retirement(accepted.as_ref().map(|_| ()).map_err(|error| *error)));
        let child = accepted.map_err(|error| error.to_string())??;
        drop(self);
        drop(seal);
        observe(|| Event::P2Handoff {
            charged: child._guard.budget.used_bytes(),
        });
        Ok(RestoredMoeP2(child))
    }
}

// A one-entry index belonging to the admitted synthetic coordinator/plan.
// The entry ID is separate from the allocation of the seal and its permit.
pub(super) struct RetainedP2 {
    entry: Arc<()>,
    seal: Arc<SealedMoeP2>,
    returned: Option<Arc<AtomicBool>>,
}

impl RetainedP2 {
    pub(super) fn entry(&self) -> &Arc<()> {
        &self.entry
    }

    pub(super) fn matches(&self, model: &Arc<BoundMoeV1>, prompt: &[u32], limit: usize) -> bool {
        self.returned.is_none()
            && Arc::ptr_eq(model, &self.seal._model)
            // The published fixture key is metadata. Do not read the seal's
            // prefix bytes (part of its charged payload) until issuance.
            && prompt == P2_PROMPT
            && limit == 2
    }

    pub(super) fn checkout(&mut self) -> P2Checkout {
        assert!(self.returned.is_none(), "only one retained checkout");
        let returned = Arc::new(AtomicBool::new(false));
        self.returned = Some(returned.clone());
        P2Checkout {
            entry: self.entry.clone(),
            seal: Some(self.seal.clone()),
            returned,
        }
    }

    pub(super) fn returned(&mut self) -> bool {
        self.returned
            .as_ref()
            .is_some_and(|returned| returned.load(Ordering::Acquire))
    }
}

pub(super) struct P2Checkout {
    entry: Arc<()>,
    seal: Option<Arc<SealedMoeP2>>,
    returned: Arc<AtomicBool>,
}

impl Drop for P2Checkout {
    fn drop(&mut self) {
        // The acknowledgement is evidence that this sole loan has ended, not
        // that the coordinator has released its own backing or permit.
        drop(self.seal.take());
        self.returned.store(true, Ordering::Release);
    }
}

pub(super) fn retain_p2(
    cpu: ChargedMoe,
    prompt: Vec<u32>,
    slot: &mut Writer,
    retention: &CpuByteBudget,
) -> Result<(Prefill<ChargedMoe>, RetainedP2), String> {
    if prompt != P2_PROMPT {
        return Err("unrecognized retained p2 fixture prompt".into());
    }
    let Progress::Pending(cursor) =
        Prefill::new(prompt, cpu)?.advance(slot, NonZeroUsize::new(2).unwrap())?
    else {
        return Err("retained p2 requires a pending prompt".into());
    };
    let seal = cursor.seal_retained_p2(slot, retention)?;
    // Insert into the coordinator only after the sealing step retired.
    Ok((
        cursor,
        RetainedP2 {
            entry: Arc::new(()),
            seal: Arc::new(seal),
            returned: None,
        },
    ))
}

impl ChargedMoe {
    pub(super) fn seal_retained_p2(
        &self,
        prompt: &[u32],
        slot: &mut Writer,
        retention: &CpuByteBudget,
    ) -> Result<SealedMoeP2, String> {
        if self.position() != 2 || prompt != P2_PROMPT {
            return Err("retained seal requires the charged p2 frontier".into());
        }
        slot.step(|| {
            let permit = retention
                .try_reserve(P2_SEAL_BYTES)
                .map_err(|e| e.to_string())?;
            let kv = self.session.seal_p2().map_err(|e| e.to_string())?;
            let model = self
                ._guard
                .model
                .as_ref()
                .expect("charged graph holds plan");
            Ok(SealedMoeP2 {
                kv,
                prefix: P2_PREFIX,
                permit,
                _model: model.clone(),
            })
        })
        .map_err(|e| e.to_string())?
    }
}

pub(super) fn continue_retained_p2(
    admission: MoeAdmission,
    checkout: P2Checkout,
    stale: InstallProposal<Delta, ChatEnd>,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    let seal = checkout.seal.as_ref().expect("unique retained loan");
    let destroyed = Arc::new(AtomicBool::new(false));
    let outcome = slot.install_step(&checkout.entry, |turn| -> Result<ChargedMoe, String> {
        let rejected: Result<(), _> =
            turn.issue(stale, || panic!("stale grant reached private work"));
        if rejected != Err(InstallRefusal::StaleGrant) {
            return Err(format!("expected actual stale grant, got {rejected:?}"));
        }
        observe(|| Event::RetainedStale(admission.budget.used_bytes()));
        let current = turn.proposal();
        observe(|| Event::RetainedBeforeIssue);
        let issued = turn.issue(current, || {
            observe(|| Event::RetainedIssued);
            if !prompt.starts_with(&seal.prefix) {
                return Err("retained payload prefix does not match the admitted key".into());
            }
            let checked = seal
                .kv
                .precheck(&admission.model)
                .map_err(|e| e.to_string())?;
            observe(|| Event::RetainedPrechecked);
            let permit = admission
                .budget
                .try_reserve(P2_CHILD_BYTES)
                .map_err(|e| e.to_string())?;
            observe(|| Event::RetainedDebited(admission.budget.used_bytes()));
            let session = checked.materialize().map_err(|e| e.to_string())?;
            let child = ChargedMoe {
                session,
                _destruction: Some(StorageDestroyed(destroyed.clone())),
                permit,
                _guard: PlanGuard {
                    model: Some(admission.model.clone()),
                    budget: admission.budget.clone(),
                },
            };
            observe(|| Event::RetainedCopied {
                disjoint: child.session.kv_rows().as_ptr() != seal.kv.kv_rows().as_ptr(),
                equal: child.session.kv_rows() == seal.kv.kv_rows(),
            });
            Ok(child)
        });
        if let Err(refusal) = issued {
            observe(|| Event::RetainedRefused(refusal));
        }
        issued.map_err(|error| format!("retained install gate refused: {error:?}"))?
    });
    observe(|| Event::RetainedRetired(outcome.as_ref().map(|_| ()).map_err(|error| *error)));
    if outcome.is_err() {
        // A rejected step has already dropped a tentative result, if any.
        // The charged admission and checkout still own their separate bytes.
        observe(|| Event::RetainedRollback {
            storage_destroyed: destroyed.load(Ordering::Acquire),
            charged: admission.budget.used_bytes(),
        });
    }
    let child = outcome.map_err(|e| e.to_string())??;
    let prefill = Prefill::from_retired_p2(prompt, &seal.prefix, RestoredMoeP2(child))?;
    let model = admission.model.clone();
    // Keep the real byte-first p0 precharge until the checked cursor exists.
    let active = admission.budget.clone();
    drop(admission);
    observe(|| Event::RetainedHandoff(active.used_bytes()));
    let result = generate_from_prefill(prefill, model.as_ref(), limit, slot);
    drop(checkout);
    result
}

struct PlanGuard {
    model: Option<Arc<BoundMoeV1>>,
    budget: CpuByteBudget,
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        let model = self.model.take().expect("request plan guard holds a model");
        let revision = model.revision_id().to_owned();
        drop(model);
        observe(|| Event::GuardReleased {
            revision,
            charged: self.budget.used_bytes(),
        });
    }
}

#[derive(Debug)]
pub(super) enum MoeStepError {
    Cpu(MoeError),
    Budget(CpuByteAdmissionError),
}

impl fmt::Display for MoeStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu(error) => fmt::Display::fmt(error, f),
            Self::Budget(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl ChargedTarget for ChargedMoe {
    type Error = MoeStepError;

    fn position(&self) -> u64 {
        self.session.position()
    }

    fn step(&mut self, id: u32) -> Result<Vec<f32>, Self::Error> {
        let bytes = self
            .session
            .next_step_state_bytes()
            .map_err(MoeStepError::Cpu)?;
        if let Err(error) = self.permit.try_grow_to(bytes) {
            observe(|| Event::DebitDenied {
                position: self.session.position(),
                error,
            });
            return Err(MoeStepError::Budget(error));
        }
        observe(|| Event::MoeStepEntered {
            id,
            position: self.session.position(),
        });
        self.session.step(id).map_err(MoeStepError::Cpu)
    }

    fn kv_rows(&self) -> &[[f32; 4]] {
        self.session.kv_rows()
    }
}

/// B1 fixture observation at the actual synchronous transitions. Not a trace API.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Event {
    ModelBound(String),
    CanaryEntered,
    Ready {
        charged: usize,
    },
    ReserveEntered,
    Reserved(usize),
    Offer,
    SessionBound(String),
    MoeStepEntered {
        id: u32,
        position: u64,
    },
    DebitDenied {
        position: u64,
        error: CpuByteAdmissionError,
    },
    FeedbackRetired {
        id: u32,
        before: u64,
        after: u64,
        row: Vec<f32>,
        kv: Vec<[f32; 4]>,
    },
    BeforeCommit {
        id: u32,
        position: u64,
    },
    Commit {
        id: u32,
        outcome: Result<(), SlotCancelled>,
    },
    GuardReleased {
        revision: String,
        charged: usize,
    },
    P2Source {
        charged: usize,
    },
    P2Sealed {
        charged: usize,
    },
    P2Denied {
        error: CpuByteAdmissionError,
        charged: usize,
        source_intact: bool,
    },
    P2CopyEntered,
    P2PrivateCopy {
        charged: usize,
        distinct: bool,
        equal: bool,
        row_bits: [[u32; 4]; 2],
    },
    P2Retirement(Result<(), SlotCancelled>),
    P2Handoff {
        charged: usize,
    },
    RetainedStale(usize),
    RetainedBeforeIssue,
    RetainedIssued,
    RetainedPrechecked,
    RetainedDebited(usize),
    RetainedCopied {
        disjoint: bool,
        equal: bool,
    },
    RetainedRefused(InstallRefusal),
    RetainedRetired(Result<(), SlotCancelled>),
    RetainedRollback {
        storage_destroyed: bool,
        charged: usize,
    },
    RetainedHandoff(usize),
}

pub(super) type Observer = Arc<dyn Fn(Event) + Send + Sync>;

thread_local! {
    static OBSERVER: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

pub(super) fn observer() -> Option<Observer> {
    OBSERVER.with_borrow(Clone::clone)
}

pub(super) struct Installed(Option<Observer>);

pub(super) fn install(observer: Option<Observer>) -> Installed {
    Installed(OBSERVER.replace(observer))
}

impl Drop for Installed {
    fn drop(&mut self) {
        OBSERVER.replace(self.0.take());
    }
}

pub(super) fn observe(event: impl FnOnce() -> Event) {
    if let Some(observer) = observer() {
        observer(event());
    }
}
