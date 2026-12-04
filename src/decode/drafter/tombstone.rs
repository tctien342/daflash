//! Partition-local negative windows over caller-supplied token normalization.
use super::DraftError;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const MAX_WINDOW: usize = 65;

/// Class IDs are tagged separately from identity tokens, so a class cannot
/// accidentally shadow an unrelated token with the same numeric ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Normalized {
    Token(u32),
    Class(u32),
    White,
}

/// A reserved mapping class: consecutive tokens here normalize to one atom.
pub(crate) const WHITESPACE_CLASS: u32 = u32::MAX;

#[derive(Clone, Default)]
pub(crate) struct Normalizer(pub(crate) BTreeMap<u32, u32>);

impl Normalizer {
    pub(crate) fn token(&self, id: u32) -> Normalized {
        match self.0.get(&id).copied() {
            Some(WHITESPACE_CLASS) => Normalized::White,
            Some(class) => Normalized::Class(class),
            None => Normalized::Token(id),
        }
    }

    pub(crate) fn key(&self, ids: impl IntoIterator<Item = u32>) -> Vec<Normalized> {
        let mut key = Vec::new();
        for id in ids {
            let atom = self.token(id);
            if atom != Normalized::White || key.last() != Some(&Normalized::White) {
                key.push(atom);
            }
        }
        key
    }
}

pub(crate) struct Tombstones {
    normalize: Normalizer,
    capacity: usize,
    blocked_until: u64,
    blocked_forever: bool,
    records: BTreeMap<Vec<Normalized>, u64>,
    lengths: BTreeSet<usize>,
}

impl Tombstones {
    pub(crate) fn new(capacity: usize, normalize: Normalizer) -> Self {
        Self {
            normalize,
            capacity,
            blocked_until: 0,
            blocked_forever: false,
            records: BTreeMap::new(),
            lengths: BTreeSet::new(),
        }
    }

    /// The caller supplies normalized key windows, including their final
    /// continuation token, and a clock advanced only by committed tokens.
    /// Admission pressure disables drafting/admission until the discarded
    /// negatives expire rather than silently letting a loop back in.
    pub(crate) fn tombstone(
        &mut self,
        keys: &[Vec<Normalized>],
        now: u64,
        decay: u64,
    ) -> Result<(), DraftError> {
        if decay == 0 || keys.iter().any(|k| k.is_empty() || k.len() > MAX_WINDOW) {
            return Err(DraftError::InvalidFeedback);
        }
        let Some(until) = now.checked_add(decay) else {
            self.blocked_forever = true;
            return Err(DraftError::Capacity);
        };
        self.expire(now);
        for key in keys {
            if let Some(expires) = self.records.get_mut(key) {
                *expires = (*expires).max(until);
            } else if self.records.len() == self.capacity {
                self.blocked_until = self.blocked_until.max(until);
            } else {
                self.lengths.insert(key.len());
                self.records.insert(key.clone(), until);
            }
        }
        Ok(())
    }

    fn expire(&mut self, now: u64) {
        self.records.retain(|_, until| *until > now);
        self.lengths.clear();
        self.lengths.extend(self.records.keys().map(Vec::len));
    }

    /// Check each observed/predicted continuation against the exact suffixes
    /// ending at it. `prefix` and `next` are original IDs, not class IDs.
    pub(crate) fn blocks(&self, prefix: &[u32], next: u32, now: u64) -> bool {
        if self.blocked_forever || now < self.blocked_until {
            return true;
        }
        let Some(&max) = self.lengths.last() else {
            return false;
        };
        let mut key = [Normalized::Token(0); MAX_WINDOW];
        let mut start = key.len();
        for id in std::iter::once(next).chain(prefix.iter().rev().copied()) {
            let atom = self.normalize.token(id);
            if atom != Normalized::White || key.get(start) != Some(&Normalized::White) {
                start -= 1;
                key[start] = atom;
                if key.len() - start == max {
                    break;
                }
            }
        }
        self.lengths.range(..=key.len() - start).any(|&n| {
            self.records
                .get(&key[key.len() - n..])
                .is_some_and(|&until| until > now)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_whitespace_windows_match_across_changed_raw_width() {
        let norm = Normalizer(BTreeMap::from([
            (8, WHITESPACE_CLASS),
            (9, WHITESPACE_CLASS),
        ]));
        let key = norm.key([5, 8, 9, 6, 8]);
        assert_eq!(
            key,
            [
                Normalized::Token(5),
                Normalized::White,
                Normalized::Token(6),
                Normalized::White
            ]
        );
        let mut t = Tombstones::new(1, norm);
        t.tombstone(&[key], 0, 5).unwrap();
        assert!(t.blocks(&[4, 5, 9, 6, 8, 9], 9, 4));
        assert!(!t.blocks(&[4, 5, 9, 6, 8, 9], 9, 5));
        assert!(!t.blocks(&[4, 5, 9, 7, 8, 9], 9, 4));
    }

    #[test]
    fn exact_keys_are_normalized_scoped_and_fail_closed_at_capacity() {
        let mut t = Tombstones::new(1, Normalizer(BTreeMap::from([(4, 1), (5, 1)])));
        let other = Tombstones::new(1, Normalizer::default());
        t.tombstone(&[vec![Normalized::Token(2), Normalized::Class(1)]], 10, 5)
            .unwrap();
        assert!(t.blocks(&[0, 2], 5, 14));
        assert!(!t.blocks(&[2], 1, 14));
        assert!(!other.blocks(&[2], 5, 14));
        t.tombstone(&[vec![Normalized::Token(8)]], 14, 10).unwrap();
        assert!(t.blocks(&[], 9, 23));
        assert!(!t.blocks(&[], 9, 24));
        assert!(!t.blocks(&[2], 4, 24));
    }
}
