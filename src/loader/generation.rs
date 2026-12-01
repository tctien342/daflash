//! Candidate-only generation publisher (MOD-03, LOD-03/04/05, PRO-01).

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use sha2::{Digest, Sha256};

use super::{TensorView, VerifiedShard, validate_splits};
use crate::{
    cpu::greedy,
    profiles::{
        OperatorPolicy, PolicyError, ProfileError, ResolvedProfile, RopeScale, RouteCapabilities,
    },
};

const MAX_SHARDS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Target,
    Draft,
}

/// The trusted role and exact ordered shard revision. Neither comes from GGUF metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity {
    role: Role,
    revision: [u8; 32],
}

struct ShardSpec<'a> {
    path: &'a Path,
    bytes: u64,
    digest: [u8; 32],
}

struct Manifest<'a> {
    role: Role,
    shards: &'a [ShardSpec<'a>],
}

impl Manifest<'_> {
    fn binding(&self) -> Result<(Identity, u64), Error> {
        if !(1..=MAX_SHARDS).contains(&self.shards.len()) {
            return Err(Error::ShardCount);
        }
        let mut hash = Sha256::new();
        hash.update(b"daflash ordered GGUF revision v1\0");
        hash.update((self.shards.len() as u64).to_le_bytes());
        let mut bytes = 0u64;
        for shard in self.shards {
            if !(24..=isize::MAX as u64).contains(&shard.bytes) {
                return Err(Error::ShardLength);
            }
            bytes = bytes
                .checked_add(shard.bytes)
                .ok_or(Error::WeightOverflow)?;
            hash.update(shard.bytes.to_le_bytes());
            hash.update(shard.digest);
        }
        Ok((
            Identity {
                role: self.role,
                revision: hash.finalize().into(),
            },
            bytes,
        ))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Error {
    WrongRole { expected: Role, supplied: Role },
    WrongRevision,
    ConflictingRoles,
    Unavailable,
    ShardCount,
    ShardLength,
    WeightOverflow,
    WeightBudget { needed: u64, available: u64 },
    Shard { index: usize, cause: String },
    Splits(String),
    GenerationOverflow,
    Bind(String),
    Canary(String),
    CanaryLogits,
    NativeContext,
    Policy(PolicyError),
    Profile(ProfileError),
    Start(String),
    Step(String),
    ContextFull { limit: usize },
}

struct Charge {
    used: Arc<AtomicU64>,
    bytes: u64,
}

impl Drop for Charge {
    fn drop(&mut self) {
        // Publish budget availability only after owned mappings have dropped.
        self.used.fetch_sub(self.bytes, Ordering::Release);
    }
}

struct Snapshot {
    identity: Identity,
    serial: u64,
    // Fields drop in order. The reservation outlives every owned mapping.
    shards: Vec<Arc<VerifiedShard>>,
    _charge: Charge,
}

/// A checked view with the whole generation's snapshot reservation. The inner
/// TensorView cannot escape independently of that reservation.
struct LeasedTensor {
    view: TensorView,
    _snapshot: Arc<Snapshot>,
}

impl LeasedTensor {
    fn bytes(&self) -> &[u8] {
        self.view.bytes()
    }
}

impl Snapshot {
    fn tensor(self: &Arc<Self>, name: &str) -> Option<LeasedTensor> {
        let view = self.shards.iter().find_map(|shard| shard.tensor(name))?;
        Some(LeasedTensor {
            view,
            _snapshot: Arc::clone(self),
        })
    }
}

/// Private trusted adapter contract. Bind to the exact supplied snapshots, keep
/// the binding immutable, and run the probe through the same binding as a fresh
/// consumer. The adapter may borrow or internally retain a mapping; it must not
/// export bare owning handles or retain them outside the returned binding.
trait TargetBinding {
    type Session;

    fn native_context_limit(&self) -> u64;
    fn vocabulary_size(&self) -> u64;
    fn canary_token(&self) -> u32;
    fn start(&self) -> Result<Self::Session, String>;
    fn step(session: &mut Self::Session, id: u32) -> Result<Vec<f32>, String>;
}

struct Target<B> {
    binding: B,
    policy: OperatorPolicy,
    snapshot: Arc<Snapshot>,
}

struct TargetLease<B> {
    target: Arc<Target<B>>,
    profile: ResolvedProfile,
}

impl<B> TargetLease<B> {
    fn profile(&self) -> &ResolvedProfile {
        &self.profile
    }

    fn serial(&self) -> u64 {
        self.target.snapshot.serial
    }

    fn tensor(&self, name: &str) -> Option<LeasedTensor> {
        self.target.snapshot.tensor(name)
    }
}

impl<B: TargetBinding> TargetLease<B> {
    fn start(&self, input_tokens: usize, output_tokens: usize) -> Result<TargetConsumer<B>, Error> {
        self.profile
            .check_budget(input_tokens, output_tokens)
            .map_err(Error::Profile)?;
        let session = self.target.binding.start().map_err(Error::Start)?;
        Ok(TargetConsumer {
            session,
            _target: Arc::clone(&self.target),
            limit: self.profile.context_limit(),
            position: 0,
        })
    }
}

struct TargetConsumer<B: TargetBinding> {
    // Finish dropping graph-owned views before releasing the generation charge.
    session: B::Session,
    _target: Arc<Target<B>>,
    limit: usize,
    position: usize,
}

impl<B: TargetBinding> TargetConsumer<B> {
    fn step(&mut self, id: u32) -> Result<Vec<f32>, Error> {
        if self.position == self.limit {
            return Err(Error::ContextFull { limit: self.limit });
        }
        let logits = B::step(&mut self.session, id).map_err(Error::Step)?;
        self.position += 1;
        Ok(logits)
    }
}

/// Verified draft storage only. It has no profile or runnable capability.
struct DraftLease(Arc<Snapshot>);

impl DraftLease {
    fn tensor(&self, name: &str) -> Option<LeasedTensor> {
        self.0.tensor(name)
    }
}

/// One synchronous publisher. Selection retains at most one active generation
/// per role. Retired consumers have no path back to the publisher or to new bytes.
struct Generations<B> {
    limit: u64,
    used: Arc<AtomicU64>,
    serial: u64,
    target: Option<Arc<Target<B>>>,
    draft: Option<Arc<Snapshot>>,
}

impl<B: TargetBinding> Generations<B> {
    fn new(weight_limit: u64) -> Self {
        Self {
            limit: weight_limit,
            used: Arc::new(AtomicU64::new(0)),
            serial: 0,
            target: None,
            draft: None,
        }
    }

    fn reserve(&mut self, bytes: u64) -> Result<Charge, Error> {
        // Only this publisher adds bytes; concurrent readers can only release.
        let available = self.limit - self.used.load(Ordering::Acquire);
        if bytes > available {
            return Err(Error::WeightBudget {
                needed: bytes,
                available,
            });
        }
        self.used.fetch_add(bytes, Ordering::Relaxed);
        Ok(Charge {
            used: Arc::clone(&self.used),
            bytes,
        })
    }

    fn open_candidate(
        &mut self,
        role: Role,
        expected: Identity,
        manifest: &Manifest<'_>,
    ) -> Result<Arc<Snapshot>, Error> {
        require_role(role, expected.role)?;
        require_role(role, manifest.role)?;
        let (identity, bytes) = manifest.binding()?;
        require_revision(expected, identity)?;
        let other = match role {
            Role::Target => self.draft.as_deref(),
            Role::Draft => self.target.as_ref().map(|t| t.snapshot.as_ref()),
        };
        if other.is_some_and(|active| active.identity.revision == identity.revision) {
            return Err(Error::ConflictingRoles);
        }
        let serial = self
            .serial
            .checked_add(1)
            .ok_or(Error::GenerationOverflow)?;
        let charge = self.reserve(bytes)?;
        let shards = manifest
            .shards
            .iter()
            .enumerate()
            .map(|(index, shard)| {
                VerifiedShard::open(shard.path, shard.bytes, shard.digest)
                    .map(Arc::new)
                    .map_err(|cause| Error::Shard { index, cause })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let indexes = shards.iter().map(|shard| shard.index()).collect::<Vec<_>>();
        validate_splits(&indexes).map_err(Error::Splits)?;
        Ok(Arc::new(Snapshot {
            identity,
            serial,
            shards,
            _charge: charge,
        }))
    }

    fn replace_target(
        &mut self,
        expected: Identity,
        manifest: &Manifest<'_>,
        model: &str,
        context_limit: usize,
        bind: impl FnOnce(&[Arc<VerifiedShard>]) -> Result<B, String>,
    ) -> Result<(), Error> {
        let snapshot = self.open_candidate(Role::Target, expected, manifest)?;
        let binding = bind(&snapshot.shards).map_err(Error::Bind)?;
        if context_limit as u64 > binding.native_context_limit() {
            return Err(Error::NativeContext);
        }
        let policy = OperatorPolicy::new(
            model,
            context_limit,
            RouteCapabilities {
                base_context_limit: context_limit,
                rope_scales: vec![RopeScale::X1],
                qualified_aliases: Vec::new(),
            },
        )
        .map_err(Error::Policy)?;
        // Execute the same bind/step operations as a target consumer, but drop
        // the probe's mutable state before publication. New consumers start fresh.
        let mut probe = binding.start().map_err(Error::Bind)?;
        let logits = B::step(&mut probe, binding.canary_token()).map_err(Error::Canary)?;
        if logits.len() as u64 != binding.vocabulary_size() || greedy(&logits).is_none() {
            return Err(Error::CanaryLogits);
        }
        drop(probe);
        let next = Arc::new(Target {
            binding,
            policy,
            snapshot,
        });
        self.serial = next.snapshot.serial;
        self.target = Some(next);
        Ok(())
    }

    fn replace_draft(&mut self, expected: Identity, manifest: &Manifest<'_>) -> Result<(), Error> {
        let snapshot = self.open_candidate(Role::Draft, expected, manifest)?;
        self.serial = snapshot.serial;
        self.draft = Some(snapshot);
        Ok(())
    }

    fn target(
        &self,
        expected: Identity,
        model: &str,
        limit: Option<usize>,
        quality: Option<&str>,
    ) -> Result<TargetLease<B>, Error> {
        require_role(Role::Target, expected.role)?;
        let target = self.target.as_ref().ok_or(Error::Unavailable)?;
        require_revision(expected, target.snapshot.identity)?;
        let profile = target
            .policy
            .resolve(model, limit, quality)
            .map_err(Error::Profile)?;
        Ok(TargetLease {
            target: Arc::clone(target),
            profile,
        })
    }

    fn draft(&self, expected: Identity) -> Result<DraftLease, Error> {
        require_role(Role::Draft, expected.role)?;
        let snapshot = self.draft.as_ref().ok_or(Error::Unavailable)?;
        require_revision(expected, snapshot.identity)?;
        Ok(DraftLease(Arc::clone(snapshot)))
    }
}

fn require_role(expected: Role, supplied: Role) -> Result<(), Error> {
    if expected != supplied {
        return Err(Error::WrongRole { expected, supplied });
    }
    Ok(())
}

fn require_revision(expected: Identity, supplied: Identity) -> Result<(), Error> {
    if expected.revision != supplied.revision {
        return Err(Error::WrongRevision);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
