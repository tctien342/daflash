//! Host-side proposals. Only the slot owner can publish target state.

// The parent decoder currently registers only in library tests.
#![allow(dead_code)]

#[cfg(test)]
mod replay;
pub(crate) mod shared;
pub(crate) mod suffix;
pub(crate) mod tombstone;
pub(crate) mod v10;

use std::{
    num::NonZeroUsize,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct DraftRoot {
    pub slot_id: u64,
    pub generation: u64,
    /// Number of consumed inputs. The pending input is not yet consumed.
    pub consumed_position: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Source {
    Prompt,
    Tool,
    Generated,
    /// Not extractable into either corpus, including as an n-gram key.
    Steering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Token {
    pub id: u32,
    pub source: Source,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct SourceSpan {
    pub slot_id: u64,
    pub generation: u64,
    pub start: usize,
    pub end: usize,
    pub source: Source,
}

impl SourceSpan {
    /// Source positions are absolute and half open, including key and payload.
    pub(crate) fn overlaps(self, rhs: Self) -> bool {
        self.slot_id == rhs.slot_id
            && self.generation == rhs.generation
            && self.source == rhs.source
            && self.start < self.end
            && rhs.start < rhs.end
            && self.start < rhs.end
            && rhs.start < self.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrafterId {
    Suffix,
    SharedNgram,
    V10,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DraftMode {
    Greedy,
    Sampled,
}

pub(crate) type Eligible<'a> = dyn Fn(&[u32], u32) -> bool + 'a;

pub(crate) struct DraftContext<'a> {
    pub root: DraftRoot,
    pub history: &'a [Token],
    pub pending: Token,
    pub vocab: u32,
    pub mode: DraftMode,
    pub eligible: Option<&'a Eligible<'a>>,
    pub loop_open: bool,
}

impl DraftContext<'_> {
    pub(crate) fn allows(&self, prefix: &[u32], id: u32) -> bool {
        id < self.vocab && self.eligible.is_none_or(|eligible| eligible(prefix, id))
    }
}

/// Limits are clipped to context, phase, output and credit by the slot owner.
#[derive(Clone, Copy)]
pub(crate) struct DraftBudget {
    pub tokens: usize,
    pub target_rows: usize,
    pub bytes: usize,
    pub bytes_per_row: NonZeroUsize,
}

impl DraftBudget {
    pub(crate) fn cap(self) -> usize {
        let row = self.bytes_per_row.get();
        let payload = size_of::<u32>()
            + size_of::<DraftMass>()
            + size_of::<f32>()
            + size_of::<Option<SourceSpan>>();
        let Some(per_token) = row.checked_add(payload) else {
            return 0;
        };
        self.tokens
            .min(self.target_rows.saturating_sub(1))
            .min(self.bytes.saturating_sub(row) / per_token)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OfferId {
    owner: u64,
    sequence: u64,
}

#[derive(Debug, PartialEq)]
pub(crate) enum DraftMass {
    Point(u32),
    /// Future sampled adapters retain every post-policy mass through DEC-03.
    Full(Box<[f64]>),
}

#[derive(Debug)]
pub(crate) struct DraftProposal {
    pub root: DraftRoot,
    pub id: OfferId,
    pub drafter: DrafterId,
    pub tokens: Vec<u32>,
    pub q: Vec<DraftMass>,
    pub confidence: Vec<f32>,
    pub sources: Vec<Option<SourceSpan>>,
    pub estimated_time: Duration,
}

#[cfg(test)]
pub(super) fn fixture_offer(root: DraftRoot, confidence: &[f32]) -> DraftProposal {
    let ctx = DraftContext {
        root,
        history: &[],
        pending: Token {
            id: 0,
            source: Source::Prompt,
        },
        vocab: 256,
        mode: DraftMode::Greedy,
        eligible: None,
        loop_open: false,
    };
    Cursor::new(&ctx)
        .unwrap()
        .issue(
            DrafterId::Suffix,
            vec![17; confidence.len()],
            confidence.to_vec(),
            vec![None; confidence.len()],
            Duration::ZERO,
        )
        .unwrap()
}

/// A settled verifier can stop before observing the whole offered suffix.
/// `reached` includes at most the first mismatch, not the censored tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DraftFeedback {
    pub offer: OfferId,
    pub reached: usize,
    pub matched: usize,
    pub looped: bool,
}

pub(crate) struct CommittedDelta<'a> {
    pub old: DraftRoot,
    pub new: DraftRoot,
    pub emitted: &'a [u32],
    pub consumed: &'a [Token],
    /// `None` is terminal, not an ordinary decode fallback.
    pub pending: Option<Token>,
    /// Populated only for this drafter's selected offer. Deliver observations
    /// after publication, including ordinary decode and corrections/bonuses.
    pub feedback: Option<DraftFeedback>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DraftError {
    StaleRoot,
    InvalidHistory,
    InvalidFeedback,
    InvalidProposal,
    Admission,
    Capacity,
    Backend,
}

pub(crate) trait Drafter {
    fn propose(
        &mut self,
        ctx: &DraftContext<'_>,
        budget: DraftBudget,
    ) -> Result<Option<DraftProposal>, DraftError>;
    /// Recheck an offer at verifier admission, after any intervening guard
    /// action. The coordinator must order this check and row admission with
    /// purge/tombstone; a caller cannot undo an already settled target commit.
    fn validate_offer(
        &self,
        ctx: &DraftContext<'_>,
        offer: &DraftProposal,
    ) -> Result<(), DraftError>;
    fn observe(&mut self, delta: &CommittedDelta<'_>) -> Result<(), DraftError>;
}

/// Single slot/generation cursor. The caller supplies trusted committed history
/// once at attachment; on subsequent calls it supplies the same settled view.
struct Cursor {
    root: DraftRoot,
    pending: Option<Token>,
    vocab: u32,
    owner: u64,
    sequence: u64,
    offered: Option<(OfferId, Vec<u32>)>,
}

impl Cursor {
    fn new(ctx: &DraftContext<'_>) -> Result<Self, DraftError> {
        if ctx.root.generation == 0
            || ctx.history.len() != ctx.root.consumed_position
            || ctx.pending.id >= ctx.vocab
            || ctx.history.iter().any(|t| t.id >= ctx.vocab)
        {
            return Err(DraftError::InvalidHistory);
        }
        static LAST_OWNER: AtomicU64 = AtomicU64::new(0);
        let owner = LAST_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| DraftError::Capacity)?;
        Ok(Self {
            root: ctx.root,
            pending: Some(ctx.pending),
            vocab: ctx.vocab,
            owner,
            sequence: 0,
            offered: None,
        })
    }

    fn check_context(&self, ctx: &DraftContext<'_>) -> Result<(), DraftError> {
        if self.root != ctx.root || self.pending != Some(ctx.pending) {
            return Err(DraftError::StaleRoot);
        }
        if self.vocab != ctx.vocab || ctx.history.len() != self.root.consumed_position {
            return Err(DraftError::InvalidHistory);
        }
        Ok(())
    }

    fn issue(
        &mut self,
        drafter: DrafterId,
        tokens: Vec<u32>,
        confidence: Vec<f32>,
        sources: Vec<Option<SourceSpan>>,
        estimated_time: Duration,
    ) -> Result<DraftProposal, DraftError> {
        if tokens.is_empty()
            || confidence.len() != tokens.len()
            || sources.len() != tokens.len()
            || tokens.iter().any(|&t| t >= self.vocab)
            || confidence.iter().any(|x| !(0.0..=1.0).contains(x))
            || sources
                .iter()
                .flatten()
                .any(|s| s.start >= s.end || s.source == Source::Steering)
        {
            return Err(DraftError::InvalidProposal);
        }
        self.sequence = self.sequence.checked_add(1).ok_or(DraftError::Capacity)?;
        let id = OfferId {
            owner: self.owner,
            sequence: self.sequence,
        };
        self.offered = Some((id, tokens.clone()));
        let q = tokens.iter().copied().map(DraftMass::Point).collect();
        Ok(DraftProposal {
            root: self.root,
            id,
            drafter,
            tokens,
            q,
            confidence,
            sources,
            estimated_time,
        })
    }

    fn check_offer(
        &self,
        ctx: &DraftContext<'_>,
        p: &DraftProposal,
        drafter: DrafterId,
    ) -> Result<(), DraftError> {
        self.check_context(ctx)?;
        if p.root != ctx.root
            || self
                .offered
                .as_ref()
                .map(|(id, tokens)| (*id, tokens.as_slice()))
                != Some((p.id, p.tokens.as_slice()))
            || p.drafter != drafter
            || p.q.len() != p.tokens.len()
            || p.tokens
                .iter()
                .zip(&p.q)
                .enumerate()
                .any(|(i, (&id, q))| *q != DraftMass::Point(id) || !ctx.allows(&p.tokens[..i], id))
        {
            return Err(DraftError::InvalidProposal);
        }
        Ok(())
    }

    fn clear_offer(&mut self) {
        self.offered = None;
    }

    fn validate_delta(&self, d: &CommittedDelta<'_>) -> Result<(), DraftError> {
        if self.root != d.old
            || self.pending.is_none()
            || d.old.slot_id != d.new.slot_id
            || d.old.generation != d.new.generation
        {
            return Err(DraftError::StaleRoot);
        }
        if self.pending != d.consumed.first().copied()
            || d.old.consumed_position.checked_add(d.consumed.len())
                != Some(d.new.consumed_position)
            || d.consumed
                .iter()
                .chain(d.pending.iter())
                .any(|t| t.id >= self.vocab)
            || d.emitted.iter().any(|&t| t >= self.vocab)
        {
            return Err(DraftError::InvalidFeedback);
        }
        if let Some(f) = d.feedback {
            let Some((id, draft)) = &self.offered else {
                return Err(DraftError::InvalidFeedback);
            };
            if f.offer != *id
                || f.reached == 0
                || f.reached > draft.len()
                || f.matched > f.reached
                || f.reached - f.matched > 1
                || !d.consumed[1..]
                    .iter()
                    .take(f.matched)
                    .zip(draft)
                    .all(|(got, expected)| got.id == *expected)
            {
                return Err(DraftError::InvalidFeedback);
            }
        }
        Ok(())
    }

    /// Call only after validation and successful store/backend observation.
    fn advance(&mut self, d: &CommittedDelta<'_>) {
        self.root = d.new;
        self.pending = d.pending;
        self.clear_offer();
    }
}
