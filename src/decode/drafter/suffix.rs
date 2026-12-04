//! Bounded local suffix2, with deterministic first-token confidence gating.
use super::{
    tombstone::{MAX_WINDOW, Normalized, Normalizer, Tombstones},
    *,
};
use std::{
    collections::{HashMap, VecDeque},
    time::Instant,
};

#[cfg(test)]
mod tests;

const N: usize = 2;
const MAX_DRAFT: usize = 64;
const MATCH_HISTORY: usize = 8;
const RECENT: usize = 24;
const MIN_EVIDENCE: usize = 4;

#[derive(Clone, Copy)]
pub(crate) enum SuffixPolicy {
    /// Exact T5b recency control, without confidence-based source selection.
    Recent,
    /// Refuse a first token with weak support; prefer exact longer context
    /// when a recent suffix2 match also has that context.
    Gated,
}

pub(crate) struct Suffix {
    cursor: Cursor,
    policy: SuffixPolicy,
    limit: usize,
    start: usize,
    tape: VecDeque<Option<Token>>,
    // Each end is the absolute position of the first continuation token.
    // Exact keys are compared by the map, not by a truncated fingerprint.
    index: HashMap<[u32; N], VecDeque<usize>>,
    clock: u64,
    negatives: Tombstones,
    suppressed_pending: bool,
    offered_while_loop_open: bool,
    offer_blocked: bool,
}

impl Suffix {
    pub(crate) fn attach(
        ctx: &DraftContext<'_>,
        limit: usize,
        policy: SuffixPolicy,
        normalizer: Normalizer,
        negative_capacity: usize,
    ) -> Result<Self, DraftError> {
        if !(MAX_WINDOW..=524_288).contains(&limit) {
            return Err(DraftError::Capacity);
        }
        let first = ctx.history.len().saturating_sub(limit);
        let mut this = Self {
            cursor: Cursor::new(ctx)?,
            policy,
            limit,
            start: first,
            tape: VecDeque::new(),
            index: HashMap::new(),
            clock: 0,
            negatives: Tombstones::new(negative_capacity, normalizer),
            suppressed_pending: false,
            offered_while_loop_open: false,
            offer_blocked: false,
        };
        for &token in &ctx.history[first..] {
            this.append(token);
        }
        Ok(this)
    }

    fn retained(&self, at: usize) -> Option<Token> {
        self.tape
            .get(at.checked_sub(self.start)?)
            .copied()
            .flatten()
    }

    fn visible(&self, at: usize, pending: Token, loop_open: bool) -> Option<Token> {
        let token = if at == self.start + self.tape.len() {
            Some(pending)
        } else {
            self.retained(at)
        }?;
        if token.source == Source::Steering || (loop_open && token.source == Source::Generated) {
            return None;
        }
        Some(token)
    }

    fn key(&self, end: usize) -> Option<[u32; N]> {
        let a = self.retained(end.checked_sub(2)?)?;
        let b = self.retained(end - 1)?;
        (a.source != Source::Steering && b.source != Source::Steering).then_some([a.id, b.id])
    }

    fn append(&mut self, token: Token) {
        let end = self.start + self.tape.len();
        if self.tape.len() == self.limit {
            // Remove the only indexed anchor whose key loses its first token.
            let expired = self.start + N;
            if let Some(key) = self.key(expired)
                && let Some(list) = self.index.get_mut(&key)
            {
                if list.front() == Some(&expired) {
                    list.pop_front();
                }
                if list.is_empty() {
                    self.index.remove(&key);
                }
            }
            self.tape.pop_front();
            self.start += 1;
        }
        let safe = token.source != Source::Steering && !self.blocked_append(token.id);
        self.tape.push_back(safe.then_some(token));
        if safe && let Some(key) = self.key(end) {
            self.index.entry(key).or_default().push_back(end);
        }
    }

    fn blocked_append(&self, id: u32) -> bool {
        let mut prefix = [0; MAX_WINDOW - 1];
        let mut start = prefix.len();
        for token in self.tape.iter().rev().take(prefix.len()) {
            let Some(token) = token else {
                break;
            };
            start -= 1;
            prefix[start] = token.id;
        }
        self.negatives.blocks(&prefix[start..], id, self.clock)
    }

    /// Remove only the specified source; the same token IDs in genuine prompt
    /// or tool ranges are still usable (unless the continuation is tombstoned).
    pub(crate) fn purge(&mut self, span: SourceSpan) {
        let root = self.cursor.root;
        if (span.slot_id, span.generation) != (root.slot_id, root.generation)
            || span.start >= span.end
        {
            return;
        }
        let mut changed = false;
        for at in span.start.max(self.start)..span.end.min(self.start + self.tape.len()) {
            let cell = &mut self.tape[at - self.start];
            if cell.is_some_and(|token| token.source == span.source) {
                *cell = None;
                changed = true;
            }
        }
        if changed {
            let tape = &self.tape;
            let start = self.start;
            self.index.retain(|_, list| {
                list.retain(|&end| (end - N..=end).all(|at| tape[at - start].is_some()));
                !list.is_empty()
            });
        }
        // An offer may refer to the currently committed-but-unconsumed
        // pending input, which is not present in the index.
        if span.start <= root.consumed_position
            && root.consumed_position < span.end
            && self.cursor.pending.is_some_and(|t| t.source == span.source)
        {
            self.suppressed_pending = true;
            changed = true;
        }
        if changed {
            // Keep the receipt for a target that settled before suppression.
            // Only future admission is refused; observation cannot undo it.
            self.offer_blocked = true;
        }
    }

    pub(crate) fn tombstone(
        &mut self,
        keys: &[Vec<Normalized>],
        decay: u64,
    ) -> Result<(), DraftError> {
        let result = self.negatives.tombstone(keys, self.clock, decay);
        if result != Err(DraftError::InvalidFeedback) {
            self.offer_blocked = true;
        }
        result
    }

    fn choose(
        &self,
        ctx: &DraftContext<'_>,
        key: [u32; N],
        end: usize,
        prefix: &[u32],
    ) -> Option<(usize, f32)> {
        let pending_anchor = self.key(end).filter(|&other| other == key).map(|_| end);
        let indexed = self
            .index
            .get(&key)
            .into_iter()
            .flat_map(|xs| xs.iter().rev().copied());
        let legal = |pos| {
            let pending = self.pending_for_index(ctx.pending);
            (pos - N..pos).all(|i| self.visible(i, pending, ctx.loop_open).is_some())
                && self.visible(pos, pending, ctx.loop_open).is_some_and(|t| {
                    ctx.allows(&[], t.id) && !self.negatives.blocks(prefix, t.id, self.clock)
                })
        };
        let mut recent = pending_anchor
            .into_iter()
            .chain(indexed)
            .take(RECENT)
            .filter(|&pos| legal(pos));
        if matches!(self.policy, SuffixPolicy::Recent) {
            return recent.next().map(|pos| (pos, 0.5));
        }
        let pending = self.pending_for_index(ctx.pending);
        let mut matches = [(0usize, 0u32); RECENT];
        let mut count = 0;
        let mut best = N;
        for pos in recent {
            let mut n = N;
            while n < MATCH_HISTORY && n < pos && n < end + 1 {
                let a = self
                    .visible(pos - n - 1, pending, ctx.loop_open)
                    .map(|t| t.id);
                let b = self.visible(end - n, pending, false).map(|t| t.id);
                if a.is_none() || a != b {
                    break;
                }
                n += 1;
            }
            if n > best && n >= 4 {
                best = n;
                count = 0;
            }
            if n >= best || (best == N && n < 4) {
                let tok = self.visible(pos, pending, ctx.loop_open)?.id;
                matches[count] = (pos, tok);
                count += 1;
            }
        }
        let sample = &matches[..count];
        let votes = |id| sample.iter().filter(|(_, t)| *t == id).count();
        let &(pos, id) = sample.iter().max_by_key(|&&(pos, id)| (votes(id), pos))?;
        let support = votes(id);
        if count >= MIN_EVIDENCE && support * 4 < count {
            return None;
        }
        let confidence = (support + 1) as f32 / (count + 2) as f32;
        Some((pos, confidence))
    }

    fn pending_for_index(&self, pending: Token) -> Token {
        if self.suppressed_pending {
            Token {
                source: Source::Steering,
                ..pending
            }
        } else {
            pending
        }
    }
}

impl Drafter for Suffix {
    fn propose(
        &mut self,
        ctx: &DraftContext<'_>,
        budget: DraftBudget,
    ) -> Result<Option<DraftProposal>, DraftError> {
        self.cursor.check_context(ctx)?;
        self.cursor.clear_offer();
        let cap = budget.cap().min(MAX_DRAFT);
        let end = self.cursor.root.consumed_position;
        let pending = self.pending_for_index(ctx.pending);
        if cap == 0 || end == 0 || pending.source == Source::Steering {
            return Ok(None);
        }
        let Some(last) = self.visible(end - 1, pending, false) else {
            return Ok(None);
        };
        let start = Instant::now();
        // The rejection key follows the actual causal context, not the
        // retained source index. A purged slot cell must not shorten it.
        let tail = ctx.history.len().saturating_sub(MAX_WINDOW - 2);
        let mut prefix = Vec::with_capacity(MAX_WINDOW + cap);
        prefix.extend(ctx.history[tail..].iter().map(|t| t.id));
        prefix.push(pending.id);
        let Some((from, confidence)) = self.choose(ctx, [last.id, pending.id], end, &prefix) else {
            return Ok(None);
        };
        let mut tokens = Vec::with_capacity(cap);
        let mut sources = Vec::with_capacity(cap);
        for at in from..=end.min(from.saturating_add(cap - 1)) {
            let Some(t) = self.visible(at, pending, ctx.loop_open) else {
                break;
            };
            if !ctx.allows(&tokens, t.id) || self.negatives.blocks(&prefix, t.id, self.clock) {
                break;
            }
            let mut head = at;
            while head > from - N
                && self
                    .visible(head - 1, pending, ctx.loop_open)
                    .is_some_and(|tok| tok.source == t.source)
            {
                head -= 1;
            }
            sources.push(Some(SourceSpan {
                slot_id: ctx.root.slot_id,
                generation: ctx.root.generation,
                start: head,
                end: at + 1,
                source: t.source,
            }));
            tokens.push(t.id);
            prefix.push(t.id);
        }
        if tokens.is_empty() {
            return Ok(None);
        }
        self.offered_while_loop_open = ctx.loop_open;
        self.offer_blocked = false;
        let confidence = vec![confidence; tokens.len()];
        self.cursor
            .issue(
                DrafterId::Suffix,
                tokens,
                confidence,
                sources,
                start.elapsed(),
            )
            .map(Some)
    }

    fn validate_offer(
        &self,
        ctx: &DraftContext<'_>,
        offer: &DraftProposal,
    ) -> Result<(), DraftError> {
        self.cursor.check_offer(ctx, offer, DrafterId::Suffix)?;
        // A newly opened event forbids any self-output source, including a
        // generated portion of the source key that crossed a role boundary.
        if self.offer_blocked || (ctx.loop_open && !self.offered_while_loop_open) {
            return Err(DraftError::InvalidProposal);
        }
        Ok(())
    }

    fn observe(&mut self, d: &CommittedDelta<'_>) -> Result<(), DraftError> {
        self.cursor.validate_delta(d)?;
        let clock = self
            .clock
            .checked_add(d.consumed.len() as u64)
            .ok_or(DraftError::Capacity)?;
        for (i, &token) in d.consumed.iter().enumerate() {
            let token = if i == 0 {
                self.pending_for_index(token)
            } else {
                token
            };
            self.append(token);
            self.clock += 1;
        }
        self.suppressed_pending = false;
        debug_assert_eq!(self.clock, clock);
        self.cursor.advance(d);
        Ok(())
    }
}
