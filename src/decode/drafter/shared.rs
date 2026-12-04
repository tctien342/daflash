//! Cross-slot deterministic n-gram drafting for one exact corpus partition.

use super::{
    CommittedDelta, Cursor, DraftBudget, DraftContext, DraftError, DraftProposal, Drafter,
    DrafterId, Source, SourceSpan, Token,
    tombstone::{MAX_WINDOW, Normalized, Normalizer, Tombstones},
};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, Mutex, MutexGuard},
    time::Instant,
};

const MIN_N: usize = 2;
const MAX_N: usize = 8;
const MAX_DEPTH: usize = 16;
const MAX_KEYS: usize = 8192;
const MAX_BRANCHES: usize = 4;
const MAX_SOURCES: usize = 8;
const MAX_NEGATIVES: usize = 1024;
const HALF_LIFE: f64 = 4096.0;
const MIN_CONFIDENCE: f64 = 0.35;

/// Resolved identities supplied by the corpus owner, never request aliases or
/// fingerprints of these identities. Even a shared scope requires a principal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Partition {
    pub scope: String,
    pub principal: String,
    pub model_revision: String,
    pub adapter: Option<String>,
    pub profile: String,
}

#[derive(Clone)]
pub(crate) struct SharedTable(Arc<Table>);

struct Table {
    partition: Partition,
    vocab: u32,
    junk: BTreeSet<u32>,
    state: Mutex<State>,
}

// The mutex serializes all shared mutations. A destructive change invalidates
// earlier offer evidence, without rolling back the slot's committed cursor.
struct State {
    clock: u64,
    // None permanently disables the partition if a negative cannot be
    // represented (for example, if its expiry would overflow the clock).
    epoch: Option<u64>,
    active: BTreeSet<u64>,
    entries: BTreeMap<Vec<u32>, Entry>,
    fifo: VecDeque<Vec<u32>>,
    purged: Vec<SourceSpan>,
    purge_full: bool,
    tombstones: Tombstones,
}

#[derive(Default)]
struct Entry {
    branches: Vec<Branch>,
    saturated: bool,
}

struct Branch {
    next: u32,
    sources: Vec<SourceSpan>,
    hit: f64,
    miss: f64,
    at: u64,
}

impl Branch {
    fn factor(&self, now: u64) -> f64 {
        (-((now - self.at) as f64) / HALF_LIFE).exp2()
    }

    fn confidence(&self, now: u64) -> f64 {
        let f = self.factor(now);
        (1.0 + self.hit * f) / (2.0 + (self.hit + self.miss) * f)
    }

    fn record(&mut self, now: u64, matched: bool) {
        let f = self.factor(now);
        self.hit = self.hit * f + f64::from(matched);
        self.miss = self.miss * f + f64::from(!matched);
        self.at = now;
    }
}

impl State {
    fn invalidate(&mut self) -> Result<(), DraftError> {
        self.epoch = self.epoch.and_then(|epoch| epoch.checked_add(1));
        self.epoch.map(|_| ()).ok_or(DraftError::Capacity)
    }

    fn insert(&mut self, key: &[u32], next: u32, span: SourceSpan) -> Result<(), DraftError> {
        if !self.entries.contains_key(key) {
            if self.entries.len() == MAX_KEYS {
                self.invalidate()?;
                let oldest = self.fifo.pop_front().expect("one FIFO key per entry");
                self.entries.remove(&oldest);
            }
            self.fifo.push_back(key.to_vec());
        }
        let entry = self.entries.entry(key.to_vec()).or_default();
        if entry.saturated {
            return Ok(());
        }
        if let Some(branch) = entry.branches.iter_mut().find(|b| b.next == next) {
            // Reingesting a source (or different windows from it) adds no vote.
            if branch.sources.len() < MAX_SOURCES
                && !branch
                    .sources
                    .iter()
                    .any(|s| (s.slot_id, s.generation) == (span.slot_id, span.generation))
            {
                branch.sources.push(span);
            }
        } else if entry.branches.len() < MAX_BRANCHES {
            entry.branches.push(Branch {
                next,
                sources: vec![span],
                hit: 0.0,
                miss: 0.0,
                at: self.clock,
            });
        } else {
            // Do not vote from a truncated sample of a high-fanout key.
            entry.saturated = true;
        }
        Ok(())
    }
}

impl SharedTable {
    pub(crate) fn new(
        partition: Partition,
        vocab: u32,
        junk: BTreeSet<u32>,
        normalize: Normalizer,
    ) -> Result<Self, DraftError> {
        if partition.scope.is_empty()
            || partition.principal.is_empty()
            || partition.model_revision.is_empty()
            || partition.profile.is_empty()
            || partition.adapter.as_ref().is_some_and(String::is_empty)
            || vocab == 0
            || junk.iter().chain(normalize.0.keys()).any(|&id| id >= vocab)
        {
            return Err(DraftError::Admission);
        }
        Ok(Self(Arc::new(Table {
            partition,
            vocab,
            junk,
            state: Mutex::new(State {
                clock: 0,
                epoch: Some(0),
                active: BTreeSet::new(),
                entries: BTreeMap::new(),
                fifo: VecDeque::new(),
                purged: Vec::new(),
                purge_full: false,
                tombstones: Tombstones::new(MAX_NEGATIVES, normalize),
            }),
        })))
    }

    fn check_partition(&self, partition: &Partition) -> Result<(), DraftError> {
        if self.0.partition != *partition {
            return Err(DraftError::Admission);
        }
        Ok(())
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>, DraftError> {
        self.0.state.lock().map_err(|_| DraftError::Backend)
    }

    pub(crate) fn attach(
        &self,
        partition: &Partition,
        ctx: &DraftContext<'_>,
    ) -> Result<SharedDrafter, DraftError> {
        self.check_partition(partition)?;
        if ctx.vocab != self.0.vocab {
            return Err(DraftError::Admission);
        }
        let cursor = Cursor::new(ctx)?;
        if !self.lock()?.active.insert(ctx.root.slot_id) {
            return Err(DraftError::Admission);
        }
        Ok(SharedDrafter {
            table: self.clone(),
            cursor,
            offered: None,
        })
    }

    /// Trusted owner call only: the supplied homogeneous span is from a
    /// finished/attested response or approved prompt/tool text. A guard-flagged
    /// segment is never indexed. Observation cannot invoke this path.
    pub(crate) fn admit_trusted_span(
        &self,
        partition: &Partition,
        span: SourceSpan,
        tokens: &[Token],
        flagged: bool,
    ) -> Result<(), DraftError> {
        self.check_partition(partition)?;
        if flagged || span.source == Source::Steering {
            return Ok(());
        }
        if span.generation == 0
            || tokens.is_empty()
            || span.end.checked_sub(span.start) != Some(tokens.len())
            || tokens
                .iter()
                .any(|t| t.source != span.source || t.id >= self.0.vocab)
        {
            return Err(DraftError::Admission);
        }
        let mut state = self.lock()?;
        if state.epoch.is_none() || (span.source == Source::Generated && state.purge_full) {
            return Err(DraftError::Capacity);
        }
        let mut ids = VecDeque::with_capacity(MAX_WINDOW - 1);
        let mut clean = 0;
        for (i, token) in tokens.iter().enumerate() {
            let prefix = ids.make_contiguous();
            if self.0.junk.contains(&token.id)
                || state.tombstones.blocks(prefix, token.id, state.clock)
                || periodic(prefix, token.id)
            {
                clean = 0;
            } else {
                for n in (MIN_N..=clean).rev() {
                    let source = SourceSpan {
                        start: span.start + i - n,
                        end: span.start + i + 1,
                        ..span
                    };
                    if !state.purged.iter().any(|s| s.overlaps(source)) {
                        state.insert(&prefix[prefix.len() - n..], token.id, source)?;
                    }
                }
                clean = (clean + 1).min(MAX_N);
            }
            if ids.len() == MAX_WINDOW - 1 {
                ids.pop_front();
            }
            ids.push_back(token.id);
        }
        Ok(())
    }

    /// Erase generated evidence overlapping the requested absolute span.
    /// If the non-expiring deny list is exhausted, stop generated admissions
    /// rather than forgetting a purged span. Prompt/tool evidence is retained.
    pub(crate) fn purge(&self, partition: &Partition, span: SourceSpan) -> Result<(), DraftError> {
        self.check_partition(partition)?;
        if span.source != Source::Generated || span.generation == 0 || span.start >= span.end {
            return Err(DraftError::InvalidFeedback);
        }
        let mut state = self.lock()?;
        state.invalidate()?;
        // An ongoing event extends the same deny range; do not consume a
        // fresh slot in the bounded list for each refresh.
        let mut merged = span;
        let mut i = 0;
        while i < state.purged.len() {
            let old = state.purged[i];
            if old.slot_id == merged.slot_id
                && old.generation == merged.generation
                && old.source == merged.source
                && old.start <= merged.end
                && merged.start <= old.end
            {
                merged.start = merged.start.min(old.start);
                merged.end = merged.end.max(old.end);
                state.purged.swap_remove(i);
                i = 0;
            } else {
                i += 1;
            }
        }
        if state.purged.len() == MAX_NEGATIVES {
            state.purge_full = true;
        } else {
            state.purged.push(merged);
        }
        state.entries.retain(|_, entry| {
            entry.branches.retain_mut(|branch| {
                let before = branch.sources.len();
                branch.sources.retain(|s| !s.overlaps(span));
                if branch.sources.len() != before {
                    // Quality evidence was pooled; it cannot be attributed
                    // solely to the surviving sources after a purge.
                    branch.hit = 0.0;
                    branch.miss = 0.0;
                }
                !branch.sources.is_empty()
            });
            !entry.branches.is_empty()
        });
        let State { entries, fifo, .. } = &mut *state;
        fifo.retain(|key| entries.contains_key(key));
        Ok(())
    }

    pub(crate) fn tombstone(
        &self,
        partition: &Partition,
        keys: &[Vec<Normalized>],
        decay: u64,
    ) -> Result<(), DraftError> {
        self.check_partition(partition)?;
        let mut state = self.lock()?;
        let now = state.clock;
        state.invalidate()?;
        let result = state.tombstones.tombstone(keys, now, decay);
        if result == Err(DraftError::Capacity) {
            state.epoch = None;
        }
        result
    }
}

fn periodic(prefix: &[u32], next: u32) -> bool {
    // Stop on the third copy of any short exact period, at any draft depth.
    let len = prefix.len() + 1;
    (1..=MAX_N.min(len / 3)).any(|p| {
        next == prefix[len - 1 - p]
            && (len - 3 * p..len - 1 - p).all(|i| prefix[i] == prefix[i + p])
    })
}

struct Step {
    key: Vec<u32>,
    next: u32,
    source: SourceSpan,
    confidence: f64,
    votes: usize,
}

pub(crate) struct SharedDrafter {
    table: SharedTable,
    cursor: Cursor,
    offered: Option<(u64, Vec<Step>)>,
}

impl Drop for SharedDrafter {
    fn drop(&mut self) {
        if let Ok(mut state) = self.table.lock() {
            state.active.remove(&self.cursor.root.slot_id);
        }
    }
}

impl Drafter for SharedDrafter {
    fn propose(
        &mut self,
        ctx: &DraftContext<'_>,
        budget: DraftBudget,
    ) -> Result<Option<DraftProposal>, DraftError> {
        self.cursor.check_context(ctx)?;
        self.cursor.clear_offer();
        self.offered = None;
        let started = Instant::now();
        let cap = budget.cap().min(MAX_DEPTH);
        let history = &ctx.history[ctx.history.len().saturating_sub(MAX_WINDOW - 2)..];
        let context = history.iter().chain(std::iter::once(&ctx.pending));
        let mut clean = context
            .clone()
            .rev()
            .take(MAX_N)
            .take_while(|t| t.source != Source::Steering && !self.table.0.junk.contains(&t.id))
            .count();
        let mut prefix: Vec<u32> = context.map(|t| t.id).collect();
        let Some(epoch) = self.table.lock()?.epoch else {
            return Ok(None);
        };
        let mut steps = Vec::new();
        let mut tokens = Vec::new();
        for _ in 0..cap {
            // The eligibility callback runs without the shared mutex. Recheck
            // the epoch before publication in case a concurrent purge won.
            let mut candidates = Vec::new();
            {
                let state = self.table.lock()?;
                if state.epoch != Some(epoch) {
                    return Ok(None);
                }
                let mut seen = BTreeSet::new();
                for n in (MIN_N..=clean).rev() {
                    let key = &prefix[prefix.len() - n..];
                    let Some(entry) = state.entries.get(key).filter(|e| !e.saturated) else {
                        continue;
                    };
                    for branch in entry.branches.iter().filter(|b| b.sources.len() >= 2) {
                        let confidence = branch.confidence(state.clock);
                        // A shorter suffix cannot bypass the better-matched
                        // branch's quality evidence for the same next token.
                        if seen.insert(branch.next)
                            && confidence >= MIN_CONFIDENCE
                            && !periodic(&prefix, branch.next)
                            && !state.tombstones.blocks(&prefix, branch.next, state.clock)
                        {
                            candidates.push(Step {
                                key: key.to_vec(),
                                next: branch.next,
                                confidence,
                                source: *branch.sources.iter().min().expect("at least two sources"),
                                votes: branch.sources.len(),
                            });
                        }
                    }
                }
            }
            candidates.sort_unstable_by(|a, b| {
                b.key
                    .len()
                    .cmp(&a.key.len())
                    .then_with(|| b.votes.cmp(&a.votes))
                    .then_with(|| b.confidence.total_cmp(&a.confidence))
                    .then_with(|| a.next.cmp(&b.next))
            });
            let Some(step) = candidates.into_iter().find(|s| ctx.allows(&tokens, s.next)) else {
                break;
            };
            prefix.push(step.next);
            tokens.push(step.next);
            steps.push(step);
            clean = (clean + 1).min(MAX_N);
        }
        let state = self.table.lock()?;
        if steps.is_empty() || state.epoch != Some(epoch) {
            return Ok(None);
        }
        let proposal = self.cursor.issue(
            DrafterId::SharedNgram,
            tokens,
            steps.iter().map(|s| s.confidence as f32).collect(),
            steps.iter().map(|s| Some(s.source)).collect(),
            started.elapsed(),
        )?;
        self.offered = Some((epoch, steps));
        Ok(Some(proposal))
    }

    fn validate_offer(
        &self,
        ctx: &DraftContext<'_>,
        offer: &DraftProposal,
    ) -> Result<(), DraftError> {
        self.cursor
            .check_offer(ctx, offer, DrafterId::SharedNgram)?;
        let state = self.table.lock()?;
        if self
            .offered
            .as_ref()
            .is_none_or(|(epoch, _)| Some(*epoch) != state.epoch)
        {
            return Err(DraftError::InvalidProposal);
        }
        Ok(())
    }

    fn observe(&mut self, delta: &CommittedDelta<'_>) -> Result<(), DraftError> {
        self.cursor.validate_delta(delta)?;
        let mut state = self.table.lock()?;
        let now = state
            .clock
            .checked_add(delta.consumed.len() as u64)
            .ok_or(DraftError::Capacity)?;
        if let (Some(feedback), Some((epoch, steps))) = (delta.feedback, &self.offered)
            && Some(*epoch) == state.epoch
        {
            for (i, step) in steps.iter().take(feedback.reached).enumerate() {
                if let Some(branch) = state
                    .entries
                    .get_mut(&step.key)
                    .and_then(|e| e.branches.iter_mut().find(|b| b.next == step.next))
                {
                    branch.record(now, !feedback.looped && i < feedback.matched);
                }
            }
        }
        state.clock = now;
        self.cursor.advance(delta);
        self.offered = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
