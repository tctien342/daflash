//! Decode-first plan assembly for the CPU route (SCH-01, SCH-05).
//!
//! Policy sees only rows whose serving owner holds credit and a live grant.
//! It owns no slot, graph, token ID or publication authority. Time samples are
//! the elapsed wall time of one joined wave, not the sum of worker times.
use std::{collections::VecDeque, num::NonZeroUsize, time::Duration};

pub(crate) const CPU_STEP_TARGET: StepTarget = StepTarget(Duration::from_secs(6));
const COST_SAMPLES: usize = 20;
const MAX_PREFILL_ROWS: usize = 32;

/// A target, not a promise: all ready decode rows are required even when the
/// estimated or observed cost of those rows alone is above the target.
#[derive(Clone, Copy)]
pub(crate) struct StepTarget(pub Duration);

/// Physical slot plus its non-reusable request epoch.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct SlotKey(pub usize, pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RowKind {
    Decode,
    Prefill,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StepRow {
    pub slot: SlotKey,
    pub position: u64,
    pub kind: RowKind,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ReadyWork {
    Decode,
    Prefill { remaining: NonZeroUsize },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadySlot {
    pub slot: SlotKey,
    /// Zero-based position before the next row advances the graph.
    pub position: u64,
    pub work: ReadyWork,
    /// Increasing admission order, never refreshed by work or a credit wait.
    pub age: u64,
}

/// A flat ordered plan with causal waves. A wave has at most one row per slot;
/// its rows may execute together. A slot's suffix needs its previous wave.
#[derive(Debug, Default)]
pub(crate) struct RaggedStep {
    rows: Vec<StepRow>,
    wave_ends: Vec<usize>,
    pub estimate: Duration,
}

impl RaggedStep {
    pub(crate) fn rows(&self) -> &[StepRow] {
        &self.rows
    }

    pub(crate) fn waves(&self) -> impl Iterator<Item = &[StepRow]> {
        self.wave_ends.iter().scan(0, |start, &end| {
            let wave = &self.rows[*start..end];
            *start = end;
            Some(wave)
        })
    }
}

pub(crate) struct StepPlanner {
    target: StepTarget,
    seed: Duration,
    /// Index 0 describes width one, and so on; bounded by route slot capacity.
    costs: Vec<VecDeque<Duration>>,
}

impl StepPlanner {
    pub(crate) fn new(target: StepTarget, initial_row_cost: Duration, slots: usize) -> Self {
        assert!(!target.0.is_zero() && !initial_row_cost.is_zero() && slots > 0);
        Self {
            target,
            seed: initial_row_cost,
            costs: vec![VecDeque::new(); slots],
        }
    }

    pub(crate) fn target(&self) -> Duration {
        self.target.0
    }

    pub(crate) fn slot_limit(&self) -> usize {
        self.costs.len()
    }

    /// Record a fully joined, measured wave, not aborted or partly run work.
    /// The sample window is shape-local, bounded, and uses nearest-rank p95.
    pub(crate) fn record_wave(&mut self, rows: usize, elapsed: Duration) {
        if let Some(samples) = rows.checked_sub(1).and_then(|i| self.costs.get_mut(i)) {
            if samples.len() == COST_SAMPLES {
                samples.pop_front();
            }
            samples.push_back(elapsed.max(Duration::from_nanos(1)));
        }
    }

    fn estimate_wave(&self, rows: usize) -> Duration {
        if rows == 0 {
            return Duration::ZERO;
        }
        let p95 = |samples: &VecDeque<Duration>| {
            if samples.is_empty() {
                return None;
            }
            let mut sorted: Vec<_> = samples.iter().copied().collect();
            let rank = (95 * sorted.len()).div_ceil(100);
            Some(*sorted.select_nth_unstable(rank - 1).1)
        };
        let one = p95(&self.costs[0]).unwrap_or(self.seed);
        // An unseen wider shape provisionally pays one extra row per missing
        // lane above the nearest observed narrower wave. This avoids assuming
        // new rows are free before any measurement.
        for n in (1..=rows).rev() {
            if let Some(cost) = p95(&self.costs[n - 1]) {
                return cost.saturating_add(one.saturating_mul((rows - n) as u32));
            }
        }
        one.saturating_mul(rows as u32)
    }

    pub(crate) fn plan(&self, ready: &[ReadySlot]) -> RaggedStep {
        self.plan_waves(ready, true)
    }

    /// Leave a dispatcher turn between causal waves when a new admission can
    /// arrive. The first wave obeys the same age, decode and budget rules.
    pub(crate) fn plan_one_wave(&self, ready: &[ReadySlot]) -> RaggedStep {
        self.plan_waves(ready, false)
    }

    fn plan_waves(&self, ready: &[ReadySlot], prefill_follow_on: bool) -> RaggedStep {
        debug_assert!(ready.len() <= self.costs.len());
        debug_assert!(
            ready
                .iter()
                .enumerate()
                .all(|(i, x)| ready[..i].iter().all(|y| x.slot != y.slot))
        );
        let mut plan = RaggedStep::default();
        let mut prompt = Vec::new();
        for &r in ready {
            match r.work {
                ReadyWork::Decode => plan.rows.push(StepRow {
                    slot: r.slot,
                    position: r.position,
                    kind: RowKind::Decode,
                }),
                ReadyWork::Prefill { remaining } => prompt.push((r, remaining.get())),
            }
        }
        let prefill_only = plan.rows.is_empty();
        prompt.sort_by_key(|(r, _)| (r.age, r.slot));
        let mut prefill = 0;
        loop {
            let start = plan.wave_ends.last().copied().unwrap_or(0);
            if prefill_only && start > 0 {
                // Don't repeatedly narrow the tail to the oldest lane. With
                // no decode to protect, replan immediately so the next step
                // can give all still-ready prompts another parallel wave.
                let width = prompt
                    .iter()
                    .filter(|(_, remaining)| *remaining > 0)
                    .count();
                if width > MAX_PREFILL_ROWS - prefill
                    || plan.estimate.saturating_add(self.estimate_wave(width)) > self.target.0
                {
                    break;
                }
            }
            // Include each prompt at most once per wave, oldest ready first.
            // Another wave is the next row of the same contiguous span.
            for (r, remaining) in &mut prompt {
                if *remaining == 0 || prefill == MAX_PREFILL_ROWS {
                    continue;
                }
                let width = plan.rows.len() - start + 1;
                let predicted = plan.estimate.saturating_add(self.estimate_wave(width));
                if predicted > self.target.0 && !plan.rows.is_empty() {
                    // Do not skip the oldest prompt in favor of younger work.
                    break;
                }
                // With no decoding and no prior wave, always allow the first
                // prompt row. Even a single over-target row must progress.
                plan.rows.push(StepRow {
                    slot: r.slot,
                    position: r.position,
                    kind: RowKind::Prefill,
                });
                r.position += 1;
                *remaining -= 1;
                prefill += 1;
            }
            let end = plan.rows.len();
            if end == start {
                break;
            }
            plan.estimate = plan
                .estimate
                .saturating_add(self.estimate_wave(end - start));
            plan.wave_ends.push(end);
            // A decoder publishes at this join. Never put a sequential
            // prefill suffix on an active stream's next-token path.
            if !prefill_follow_on
                || !prefill_only
                || prefill == MAX_PREFILL_ROWS
                || plan.estimate >= self.target.0
            {
                break;
            }
        }
        plan
    }
}

#[cfg(test)]
mod tests;
