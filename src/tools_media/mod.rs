//! Private tool frames: the client call frame grammar (AUX-01), the private
//! mini-batch envelope and its orchestrator (AUX-01/04), and the fixture-only
//! journal state that predates the durable one.

mod frames;
mod mini_batch;
mod text;

/// The XML frame grammar over one generation's bytes, for the serving caller.
pub(crate) use frames::{BOUNDARY_TAGS, ToolCallFrame};

/// The private batch surface serving binds after the slot commits a frame.
#[cfg(test)]
pub(crate) use mini_batch::ENGINE_MINI_BATCH;
pub(crate) use mini_batch::{MiniBatchFrame, MiniBatchInput, MiniBatchRunner};

// Execution, its durable journal and the helpers the orchestrator runs.
mod calculator;
mod datetime;
mod execution;
mod helpers;
mod journal;

#[cfg(test)]
mod arguments;
#[cfg(test)]
mod execution_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
use self::arguments::Arguments;
#[cfg(test)]
use std::collections::{BTreeMap, btree_map::Entry as MapEntry};

#[cfg(test)]
const MAX_CALLS: usize = 8;

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Epoch(pub(super) u64);

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CallId(pub(super) u64);

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CallKey {
    pub(super) epoch: Epoch,
    pub(super) id: CallId,
}

/// The owner supplies provenance from the checked commit path, never from text.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Provenance {
    Speculative,
    Rejected,
    Committed,
}

/// These markers come from a private grammar, not from scanning public text.
#[cfg(test)]
pub(super) enum PrivateFrame<'a> {
    Begin,
    Arguments(&'a [u8]),
    Finish,
    /// An authoritative cancellation, not a marker interpreted from tool bytes.
    Cancel,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FixtureResult {
    Accepted,
}

#[cfg(test)]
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

#[cfg(test)]
struct Completion {
    argument_digest: [u8; 32],
    result: FixtureResult,
}

#[cfg(test)]
enum Entry {
    Pending(Arguments),
    Completed(Completion),
    Invalid,
    Cancelled,
}

/// A single writer owns this journal for one request. No I/O or dispatch.
#[cfg(test)]
pub(super) struct Journal {
    epoch: Epoch,
    calls: BTreeMap<CallId, Entry>,
}

#[cfg(test)]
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
