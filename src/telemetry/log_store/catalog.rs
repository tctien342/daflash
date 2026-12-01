//! Plan one retirement without filesystem or catalog publication authority.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Identity {
    store: u128,
    generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Segment {
    root: u64,
    file: u128,
    ordinal: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Charge {
    Retained(u64),
    DeletePending(u64),
    Unknown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Entry {
    segment: Segment,
    charge: Charge,
}

/// Plain contents; constructing a catalog confers no publication authority.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Catalog {
    identity: Identity,
    all_roots_verified: bool,
    entries: Vec<Entry>,
}

impl Catalog {
    fn charged_bytes(&self) -> Option<u64> {
        if !self.all_roots_verified {
            return None;
        }
        self.entries.iter().try_fold(0_u64, |sum, entry| {
            let bytes = match entry.charge {
                Charge::Retained(bytes) | Charge::DeletePending(bytes) => bytes,
                Charge::Unknown => return None,
            };
            sum.checked_add(bytes)
        })
    }
}

mod observation {
    use super::Catalog;

    /// Identity, ordering, root ownership and CURRENT publication/reopen
    /// barriers belong to the native observer, not the retirement planner.
    pub(super) struct VerifiedCurrent<'a>(&'a Catalog);

    impl<'a> VerifiedCurrent<'a> {
        pub(super) fn contents(&self) -> &'a Catalog {
            self.0
        }

        // No native constructor until that observer is implemented.
        #[cfg(test)]
        pub(super) fn fixture_observation(catalog: &'a Catalog) -> Self {
            Self(catalog)
        }
    }
}

use observation::VerifiedCurrent;

/// The native owner supplies this only after exact-name absence under the
/// pending intent and a successful barrier on the verified data root.
#[derive(Clone, Copy)]
struct VerifiedAbsence {
    base: Identity,
    segment: Segment,
    charged_bytes: u64,
}

#[derive(Debug, Eq, PartialEq)]
enum Refusal {
    WrongBase,
    IncompleteInventory,
    WrongIntent,
    GenerationExhausted,
}

struct Retirement {
    candidate: Catalog,
}

impl Retirement {
    fn prepare(base: &VerifiedCurrent<'_>, absence: VerifiedAbsence) -> Result<Self, Refusal> {
        let base = base.contents();
        if base.identity != absence.base {
            return Err(Refusal::WrongBase);
        }
        base.charged_bytes().ok_or(Refusal::IncompleteInventory)?;

        let mut pending = base
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| matches!(entry.charge, Charge::DeletePending(_)));
        let Some((index, entry)) = pending.next() else {
            return Err(Refusal::WrongIntent);
        };
        if pending.next().is_some()
            || entry.segment != absence.segment
            || entry.charge != Charge::DeletePending(absence.charged_bytes)
        {
            return Err(Refusal::WrongIntent);
        }

        let generation = base
            .identity
            .generation
            .checked_add(1)
            .ok_or(Refusal::GenerationExhausted)?;
        let mut candidate = base.clone();
        candidate.identity.generation = generation;
        candidate.entries.remove(index);
        Ok(Self { candidate })
    }

    /// The proposed contents, not a confirmed inventory or byte credit.
    fn candidate(&self) -> &Catalog {
        &self.candidate
    }

    /// The caller supplies Some only after establishing authenticated CURRENT
    /// through the publication/reopen barriers and revalidation.
    fn confirmed_charge(&self, observation: Option<&VerifiedCurrent<'_>>) -> Option<u64> {
        let current = observation?.contents();
        if current != &self.candidate {
            return None;
        }
        current.charged_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inventory() -> (Catalog, VerifiedAbsence) {
        let identity = Identity {
            store: 111,
            generation: 7,
        };
        let pending = Segment {
            root: 10,
            file: 100,
            ordinal: 1,
        };
        let current = Catalog {
            identity,
            all_roots_verified: true,
            entries: vec![
                Entry {
                    segment: pending,
                    charge: Charge::DeletePending(300),
                },
                Entry {
                    segment: Segment {
                        root: 20,
                        file: 200,
                        ordinal: 2,
                    },
                    charge: Charge::Retained(500),
                },
            ],
        };
        let absence = VerifiedAbsence {
            base: identity,
            segment: pending,
            charged_bytes: 300,
        };
        (current, absence)
    }

    #[test]
    fn unlink_and_candidate_do_not_credit_until_exact_current() {
        let (base, absence) = inventory();
        assert_eq!(base.charged_bytes(), Some(800));

        let base_observation = VerifiedCurrent::fixture_observation(&base);
        let retirement = Retirement::prepare(&base_observation, absence).expect("matching intent");
        let candidate = retirement.candidate();
        assert_eq!(candidate.identity.generation, 8);
        assert_eq!(candidate.entries, base.entries[1..]);
        assert_eq!(base.charged_bytes(), Some(800));
        assert_eq!(retirement.confirmed_charge(None), None);
        assert_eq!(retirement.confirmed_charge(Some(&base_observation)), None);

        let mut lookalike = candidate.clone();
        lookalike.entries[0].segment.file = 999;
        let wrong_observation = VerifiedCurrent::fixture_observation(&lookalike);
        assert_eq!(retirement.confirmed_charge(Some(&wrong_observation)), None);
        assert_eq!(base_observation.contents().charged_bytes(), Some(800));

        // Script a separate read of CURRENT; a plain candidate is not evidence.
        let mut selected = base.clone();
        selected.identity.generation = 8;
        selected.entries.remove(0);
        let observation = VerifiedCurrent::fixture_observation(&selected);
        assert_eq!(retirement.confirmed_charge(Some(&observation)), Some(500));
        assert_eq!(retirement.confirmed_charge(Some(&observation)), Some(500));
        assert_eq!(
            Retirement::prepare(&observation, absence).err(),
            Some(Refusal::WrongBase),
        );
    }

    fn refuse(base: &Catalog, absence: VerifiedAbsence) -> Option<Refusal> {
        Retirement::prepare(&VerifiedCurrent::fixture_observation(base), absence).err()
    }

    #[test]
    fn unrelated_or_ambiguous_intent_cannot_retire() {
        let (mut base, mut absence) = inventory();
        absence.segment.root = 40;
        assert_eq!(refuse(&base, absence), Some(Refusal::WrongIntent));
        absence.segment.root = 10;
        absence.charged_bytes = 299;
        assert_eq!(refuse(&base, absence), Some(Refusal::WrongIntent));
        absence.charged_bytes = 300;
        base.entries[1].charge = Charge::DeletePending(500);
        assert_eq!(refuse(&base, absence), Some(Refusal::WrongIntent));
        assert_eq!(base.charged_bytes(), Some(800));
    }

    #[test]
    fn unknown_root_size_or_overflow_never_supplies_credit() {
        let (mut base, absence) = inventory();
        base.all_roots_verified = false;
        assert_eq!(base.charged_bytes(), None);
        assert_eq!(refuse(&base, absence), Some(Refusal::IncompleteInventory));
        base.all_roots_verified = true;
        for charge in [Charge::Unknown, Charge::Retained(u64::MAX)] {
            base.entries[1].charge = charge;
            assert_eq!(base.charged_bytes(), None);
            assert_eq!(refuse(&base, absence), Some(Refusal::IncompleteInventory));
        }
    }

    #[test]
    fn retirement_does_not_wrap_current_generation() {
        let (mut base, mut absence) = inventory();
        base.identity.generation = u64::MAX;
        absence.base = base.identity;
        assert_eq!(refuse(&base, absence), Some(Refusal::GenerationExhausted));
        assert_eq!(base.charged_bytes(), Some(800));
    }
}
