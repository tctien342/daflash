//! Provenance-preserving bridge to the actual DEC-06 stores.
use super::{Error, WINDOW};
use crate::decode::drafter::{
    DraftFeedback, DraftRoot, Source, SourceSpan,
    shared::{Partition, SharedTable},
    suffix::Suffix,
    tombstone::{MAX_WINDOW, Normalized, Normalizer},
};
use std::collections::{BTreeSet, VecDeque};

const DECAY: u64 = 4096;
const MAX_MARKS: usize = 64;

/// The owner supplies the same `Normalizer` when it attaches its drafters.
/// Hygiene is executed before the guard returns a new offer/admission state.
#[derive(Default)]
pub(crate) struct Stores<'a> {
    pub suffix: Option<&'a mut Suffix>,
    pub shared: Option<(&'a SharedTable, &'a Partition)>,
}

#[derive(Default)]
pub(super) struct Hygiene {
    tail: VecDeque<(usize, u32)>,
    flagged: Vec<SourceSpan>,
    saturated: bool,
}

impl Hygiene {
    pub(super) fn push(&mut self, at: usize, token: u32) {
        if self.tail.len() == WINDOW {
            self.tail.pop_front();
        }
        self.tail.push_back((at, token));
    }

    pub(super) fn clear_tail(&mut self) {
        self.tail.clear();
    }

    pub(super) fn token_at(&self, at: usize) -> Option<u32> {
        self.tail
            .binary_search_by_key(&at, |&(pos, _)| pos)
            .ok()
            .map(|i| self.tail[i].1)
    }

    pub(super) fn flags(&self, span: SourceSpan) -> bool {
        span.source == Source::Generated
            && (self.saturated || self.flagged.iter().any(|old| old.overlaps(span)))
    }

    pub(super) fn mark(&mut self, span: SourceSpan) {
        if let Some(old) = self.flagged.iter_mut().find(|old| {
            old.overlaps(span)
                || (old.end == span.start
                    && old.slot_id == span.slot_id
                    && old.generation == span.generation
                    && old.source == span.source)
        }) {
            old.start = old.start.min(span.start);
            old.end = old.end.max(span.end);
        } else if self.flagged.len() < MAX_MARKS {
            self.flagged.push(span);
        } else {
            self.saturated = true;
        }
    }

    pub(super) fn span(root: DraftRoot, start: usize, end: usize) -> SourceSpan {
        SourceSpan {
            slot_id: root.slot_id,
            generation: root.generation,
            start,
            end,
            source: Source::Generated,
        }
    }

    pub(super) fn feedback(&self, span: SourceSpan, feedback: DraftFeedback) -> DraftFeedback {
        DraftFeedback {
            looped: feedback.looped || self.flags(span),
            ..feedback
        }
    }

    pub(super) fn scrub(
        &mut self,
        stores: &mut Stores<'_>,
        normalize: &Normalizer,
        root: DraftRoot,
        start: usize,
        end: usize,
        period: usize,
    ) -> Result<(), Error> {
        let span = Self::span(root, start.saturating_sub(period), end);
        self.mark(span);
        let width = period.saturating_add(1).clamp(3, MAX_WINDOW);
        // Include candidate continuations at each recorded cycle position,
        // including near-cycle edits, without widening a key beyond store ABI.
        let mut recent = VecDeque::with_capacity(width);
        let mut prior = None;
        let mut keys = BTreeSet::<Vec<Normalized>>::new();
        for &(at, id) in &self.tail {
            if prior.is_some_and(|p| p + 1 != at) {
                recent.clear();
            }
            if recent.len() == width {
                recent.pop_front();
            }
            recent.push_back(id);
            if recent.len() == width && (start..end).contains(&at) {
                keys.insert(normalize.key(recent.iter().copied()));
            }
            prior = Some(at);
        }
        let keys: Vec<_> = keys.into_iter().collect();
        if let Some(suffix) = &mut stores.suffix {
            suffix.purge(span);
            suffix.tombstone(&keys, DECAY).map_err(|_| Error::Hygiene)?;
        }
        if let Some((table, partition)) = stores.shared {
            table.purge(partition, span).map_err(|_| Error::Hygiene)?;
            table
                .tombstone(partition, &keys, DECAY)
                .map_err(|_| Error::Hygiene)?;
        }
        Ok(())
    }
}
