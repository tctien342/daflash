//! Correlate identity claims without spending memory for unproven distinct GPUs.

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PciAddress {
    domain: u16,
    bus: u8,
    device: u8,
    function: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Identity {
    uuid: Option<[u8; 16]>,
    pci: Option<PciAddress>,
}

impl Identity {
    pub(super) fn normalize(uuid: Option<[u8; 16]>, pci: Option<[u32; 4]>) -> Self {
        Self {
            uuid: uuid.filter(|id| *id != [0; 16]),
            pci: pci.and_then(|[domain, bus, device, function]| {
                if device > 31 || function > 7 {
                    return None;
                }
                Some(PciAddress {
                    domain: domain.try_into().ok()?,
                    bus: bus.try_into().ok()?,
                    device: device as u8,
                    function: function as u8,
                })
            }),
        }
    }

    pub(super) fn missing_fields(self) -> u8 {
        u8::from(self.uuid.is_none()) + u8::from(self.pci.is_none())
    }

    fn may_alias(self, other: Self) -> bool {
        self.uuid.is_some_and(|id| other.uuid == Some(id))
            || self.pci.is_some_and(|id| other.pci == Some(id))
    }
}

#[derive(Default)]
enum Evidence<T> {
    #[default]
    Unknown,
    Known(T),
    Conflict,
}

impl<T: Eq> Evidence<T> {
    fn observe(&mut self, value: Option<T>) {
        if let Some(value) = value {
            match self {
                Self::Unknown => *self = Self::Known(value),
                Self::Known(previous) if *previous != value => *self = Self::Conflict,
                _ => {}
            }
        }
    }

    fn differs(&self, other: &Self) -> bool {
        matches!((self, other), (Self::Known(a), Self::Known(b)) if a != b)
    }
}

/// A matching UUID or complete PCI address is enough to correlate records, even
/// transitively. Disagreement inside a group invalidates that field as evidence
/// of separation. Grouping never combines capabilities or memory properties.
pub(super) struct IdentityGroup {
    members: Vec<usize>,
    uuid: Evidence<[u8; 16]>,
    pci: Evidence<PciAddress>,
}

impl IdentityGroup {
    pub(super) fn partition(identities: &[Identity]) -> Vec<Self> {
        let mut visited = vec![false; identities.len()];
        let mut groups = Vec::new();
        for start in 0..identities.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            let mut group = Self {
                members: vec![start],
                uuid: Evidence::Unknown,
                pci: Evidence::Unknown,
            };
            let mut cursor = 0;
            while let Some(&i) = group.members.get(cursor) {
                let current = identities[i];
                group.uuid.observe(current.uuid);
                group.pci.observe(current.pci);
                for (j, candidate) in identities.iter().copied().enumerate() {
                    if !visited[j] && current.may_alias(candidate) {
                        visited[j] = true;
                        group.members.push(j);
                    }
                }
                cursor += 1;
            }
            groups.push(group);
        }
        groups
    }

    pub(super) fn members(&self) -> &[usize] {
        &self.members
    }

    pub(super) fn conflicts(&self) -> bool {
        matches!(self.uuid, Evidence::Conflict) || matches!(self.pci, Evidence::Conflict)
    }

    pub(super) fn has_evidence(&self) -> bool {
        matches!(self.uuid, Evidence::Known(_)) || matches!(self.pci, Evidence::Known(_))
    }

    pub(super) fn proven_distinct(&self, other: &Self) -> bool {
        self.uuid.differs(&other.uuid) || self.pci.differs(&other.pci)
    }
}
