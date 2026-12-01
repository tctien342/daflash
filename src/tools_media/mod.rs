//! Internal consumer of private frames already classified by the slot and grammar.
mod arguments;
mod calculator;
mod datetime;
mod execution;
#[cfg(test)]
mod execution_tests;
mod helpers;
mod journal;
#[cfg(test)]
mod tests;

use self::arguments::Arguments;
use std::collections::{BTreeMap, btree_map::Entry as MapEntry};

const MAX_CALLS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Epoch(pub(super) u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CallId(pub(super) u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CallKey {
    pub(super) epoch: Epoch,
    pub(super) id: CallId,
}

/// The owner supplies provenance from the checked commit path, never from text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Provenance {
    Speculative,
    Rejected,
    Committed,
}

/// These markers come from a private grammar, not from scanning public text.
pub(super) enum PrivateFrame<'a> {
    Begin,
    Arguments(&'a [u8]),
    Finish,
    /// An authoritative cancellation, not a marker interpreted from tool bytes.
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FixtureResult {
    Accepted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rejection {
    Uncommitted,
    StaleEpoch,
    UnknownCall,
    CallLimit,
    AlreadyBegun,
    Closed,
    ArgumentLimit,
    InvalidUtf8,
    InvalidJson,
}

struct Completion {
    argument_digest: [u8; 32],
    result: FixtureResult,
}

enum Entry {
    Pending(Arguments),
    Completed(Completion),
    Invalid,
    Cancelled,
}

/// A single writer owns this journal for one request. No I/O or dispatch.
pub(super) struct Journal {
    epoch: Epoch,
    calls: BTreeMap<CallId, Entry>,
}

impl Journal {
    pub(super) fn new(epoch: Epoch) -> Self {
        Self {
            epoch,
            calls: BTreeMap::new(),
        }
    }

    /// Retire all old entries, including any unfinished arguments and receipts.
    pub(super) fn advance_epoch(&mut self, next: Epoch) -> Result<(), Rejection> {
        if next <= self.epoch {
            return Err(Rejection::StaleEpoch);
        }
        self.calls.clear();
        self.epoch = next;
        Ok(())
    }

    pub(super) fn apply(
        &mut self,
        key: CallKey,
        provenance: Provenance,
        frame: PrivateFrame<'_>,
    ) -> Result<(), Rejection> {
        if provenance != Provenance::Committed {
            return Err(Rejection::Uncommitted);
        }
        if key.epoch != self.epoch {
            return Err(Rejection::StaleEpoch);
        }

        let full = self.calls.len() == MAX_CALLS;
        let entry = match self.calls.entry(key.id) {
            MapEntry::Occupied(entry) => entry.into_mut(),
            MapEntry::Vacant(entry) => {
                let initial = match frame {
                    PrivateFrame::Begin => Entry::Pending(Arguments::default()),
                    PrivateFrame::Cancel => Entry::Cancelled,
                    PrivateFrame::Arguments(_) | PrivateFrame::Finish => {
                        return Err(Rejection::UnknownCall);
                    }
                };
                if full {
                    return Err(Rejection::CallLimit);
                }
                entry.insert(initial);
                return Ok(());
            }
        };

        match (entry, frame) {
            (Entry::Completed(_), PrivateFrame::Finish)
            | (Entry::Cancelled, PrivateFrame::Cancel) => Ok(()),
            (entry @ Entry::Pending(_), PrivateFrame::Begin) => {
                // Ambiguous ownership: do not splice fragments from two attempts.
                *entry = Entry::Invalid;
                Err(Rejection::AlreadyBegun)
            }
            (entry @ Entry::Pending(_), PrivateFrame::Cancel) => {
                *entry = Entry::Cancelled;
                Ok(())
            }
            (entry, PrivateFrame::Arguments(bytes)) => {
                let Entry::Pending(arguments) = entry else {
                    return Err(Rejection::Closed);
                };
                if let Err(error) = arguments.push(bytes) {
                    *entry = Entry::Invalid;
                    return Err(error);
                }
                Ok(())
            }
            (entry @ Entry::Pending(_), PrivateFrame::Finish) => {
                let Entry::Pending(arguments) = std::mem::replace(entry, Entry::Invalid) else {
                    unreachable!();
                };
                let argument_digest = arguments.finish()?;
                // No receipt is visible until validation has succeeded and this is stored.
                *entry = Entry::Completed(Completion {
                    argument_digest,
                    result: FixtureResult::Accepted,
                });
                Ok(())
            }
            _ => Err(Rejection::Closed),
        }
    }

    /// The caller can only read a completed fixture result, not arguments or their digest.
    pub(super) fn receipt(&self, key: CallKey) -> Option<&FixtureResult> {
        if key.epoch != self.epoch {
            return None;
        }
        match self.calls.get(&key.id)? {
            Entry::Completed(record) => Some(&record.result),
            _ => None,
        }
    }
}
