//! DEV-01/04/05: bounded, advisory inventory for an optional driver adapter.
mod identity;

use crate::manifest::DType;
use identity::{Identity, IdentityGroup};
use std::num::NonZeroU64;

#[cfg(test)]
mod inventory_tests;

const MAX_DEVICES: usize = 16; // per backend; an oversized report is not a partial snapshot
const MAX_MATVECS: usize = 8; // exact variants per device

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Backend {
    Cuda,
    Vulkan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DriverError {
    Unavailable,
    Incompatible,
    OutOfMemory,
    DeviceLost,
}

/// A driver adapter supplies descriptions, not native handles. A successful
/// count/describe sequence must describe one coherent adapter snapshot.
pub(crate) trait InventorySource {
    fn count(&self) -> Result<usize, DriverError>;
    fn describe(&self, ordinal: usize) -> Result<Observation<'_>, DriverError>;
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Observation<'a> {
    /// Native UUID bytes, in canonical API order (no host-endian word casts).
    pub(crate) uuid: Option<[u8; 16]>,
    /// Complete domain, bus, device and function, or None if any is unknown.
    pub(crate) pci: Option<[u32; 4]>,
    /// The adapter owner must not reuse a generation when an ordinal is
    /// removed, replaced or reopened (including after device loss).
    pub(crate) generation: NonZeroU64,
    pub(crate) memory: MemoryDomain,
    pub(crate) matvecs: &'a [Matvec],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemoryDomain {
    Dedicated,
    SharedHost,
}

/// One advertised variant of a packed, contiguous weight matvec, not a range
/// or a claim of backend/graph-wide execution. Contract IDs must match exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Matvec {
    pub(crate) dtype: DType,
    pub(crate) width: u64,
    pub(crate) rows: usize,
    pub(crate) contract: u32,
}

impl Matvec {
    fn well_formed(self) -> bool {
        self.rows != 0
            && self.contract != 0
            && self
                .dtype
                .row_bytes(self.width)
                .and_then(|bytes| bytes.checked_mul(self.rows))
                .is_some()
    }
}

/// Advisory key scoped to an adapter owner's lifetime; not a resource handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RouteHandle {
    backend: Backend,
    ordinal: usize,
    generation: NonZeroU64,
}

impl RouteHandle {
    /// Coordinates for the owning adapter, which must validate them again
    /// against the live generation before accessing any resources.
    pub(crate) fn coordinates(self) -> (Backend, usize, NonZeroU64) {
        (self.backend, self.ordinal, self.generation)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EligibilityError {
    Unavailable,
    Stale,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Issue {
    pub(crate) backend: Backend,
    pub(crate) ordinal: Option<usize>,
    pub(crate) reason: IssueKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IssueKind {
    Driver(DriverError),
    TooManyDevices,
    InvalidCapabilities,
    DuplicateIdentity,
    ConflictingIdentity,
    UnprovenSeparation,
}

pub(crate) struct Route {
    pub(crate) handle: RouteHandle,
    pub(crate) memory: MemoryDomain,
    matvecs: Vec<Matvec>,
}

impl Route {
    pub(crate) fn matvecs(&self) -> &[Matvec] {
        &self.matvecs
    }
}

struct Record {
    handle: RouteHandle,
    identity: Identity,
    memory: MemoryDomain,
    matvecs: Option<Vec<Matvec>>,
}

#[derive(Default)]
pub(crate) struct Inventory {
    routes: Vec<Route>,
    issues: Vec<Issue>,
}

impl Inventory {
    pub(crate) fn scan(
        cuda: Option<&dyn InventorySource>,
        vulkan: Option<&dyn InventorySource>,
    ) -> Self {
        let mut inventory = Self::default();
        let mut records = Vec::new();
        for (backend, source) in [(Backend::Cuda, cuda), (Backend::Vulkan, vulkan)] {
            inventory.enumerate(backend, source, &mut records);
        }
        inventory.retain_routes(records);
        inventory
    }

    pub(crate) fn routes(&self) -> &[Route] {
        &self.routes
    }

    pub(crate) fn issues(&self) -> &[Issue] {
        &self.issues
    }

    /// Check against the latest snapshot before touching state. This does not
    /// pin a generation, submit work or replace the live adapter's own checks.
    pub(crate) fn check(
        &self,
        handle: RouteHandle,
        request: Matvec,
    ) -> Result<(), EligibilityError> {
        let route = self
            .routes
            .iter()
            .find(|r| r.handle.backend == handle.backend && r.handle.ordinal == handle.ordinal)
            .ok_or(EligibilityError::Unavailable)?;
        if route.handle.generation != handle.generation {
            return Err(EligibilityError::Stale);
        }
        if !route.matvecs.contains(&request) {
            return Err(EligibilityError::Unsupported);
        }
        Ok(())
    }

    fn enumerate(
        &mut self,
        backend: Backend,
        source: Option<&dyn InventorySource>,
        records: &mut Vec<Record>,
    ) {
        let Some(source) = source else {
            return self.issue(backend, None, IssueKind::Driver(DriverError::Unavailable));
        };
        let count = match source.count() {
            Ok(count) if count <= MAX_DEVICES => count,
            Ok(_) => return self.issue(backend, None, IssueKind::TooManyDevices),
            Err(error) => return self.issue(backend, None, IssueKind::Driver(error)),
        };
        for ordinal in 0..count {
            let device = match source.describe(ordinal) {
                Ok(device) => device,
                Err(error) => {
                    self.issue(backend, Some(ordinal), IssueKind::Driver(error));
                    continue;
                }
            };
            let matvecs = if (1..=MAX_MATVECS).contains(&device.matvecs.len())
                && device.matvecs.iter().all(|cap| cap.well_formed())
            {
                Some(device.matvecs.to_vec())
            } else {
                self.issue(backend, Some(ordinal), IssueKind::InvalidCapabilities);
                None
            };
            // Even an ineligible row can correlate identities; it supplies no capabilities.
            records.push(Record {
                handle: RouteHandle {
                    backend,
                    ordinal,
                    generation: device.generation,
                },
                identity: Identity::normalize(device.uuid, device.pci),
                memory: device.memory,
                matvecs,
            });
        }
    }

    fn retain_routes(&mut self, mut records: Vec<Record>) {
        let identities: Vec<_> = records.iter().map(|record| record.identity).collect();
        let mut candidates = Vec::new();
        let rank = |i: usize| {
            let record = &records[i];
            (
                record.handle.backend,
                record.identity.missing_fields(),
                record.identity,
                record.handle.ordinal,
            )
        };
        for group in IdentityGroup::partition(&identities) {
            let Some(preferred) = group
                .members()
                .iter()
                .copied()
                .filter(|&i| records[i].matvecs.is_some())
                .min_by_key(|&i| rank(i))
            else {
                continue;
            };
            let alias_reason = if group.conflicts() {
                IssueKind::ConflictingIdentity
            } else {
                IssueKind::DuplicateIdentity
            };
            for &i in group.members() {
                if records[i].matvecs.is_some()
                    && (i != preferred || alias_reason == IssueKind::ConflictingIdentity)
                {
                    self.route_issue(records[i].handle, alias_reason);
                }
            }
            candidates.push((preferred, group));
        }

        // Consider groups with comparable evidence before unverifiable identities.
        // Within that class prefer CUDA, then a stable identity ordering.
        candidates.sort_by_key(|(i, group)| (!group.has_evidence(), rank(*i)));
        let mut retained: Vec<IdentityGroup> = Vec::new();
        for (i, group) in candidates {
            let record = &mut records[i];
            if retained.iter().any(|other| !group.proven_distinct(other)) {
                self.route_issue(record.handle, IssueKind::UnprovenSeparation);
                continue;
            }
            self.routes.push(Route {
                handle: record.handle,
                memory: record.memory,
                matvecs: record
                    .matvecs
                    .take()
                    .expect("preferred route has valid capabilities"),
            });
            retained.push(group);
        }
    }

    fn route_issue(&mut self, handle: RouteHandle, reason: IssueKind) {
        self.issue(handle.backend, Some(handle.ordinal), reason);
    }

    fn issue(&mut self, backend: Backend, ordinal: Option<usize>, reason: IssueKind) {
        self.issues.push(Issue {
            backend,
            ordinal,
            reason,
        });
    }
}
