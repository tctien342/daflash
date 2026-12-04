//! DEC-07 host policy over committed generation, independent of slot execution.
#![allow(dead_code)] // The parent decoder is currently a libtest-only candidate.

pub(crate) mod action;
mod detector;
pub(crate) mod hygiene;
#[cfg(test)]
mod replay;
#[cfg(test)]
mod tests;

use crate::decode::drafter::{
    DraftFeedback, SourceSpan,
    tombstone::{Normalized, Normalizer},
};
use action::{
    ActionOwner, Applied, ApplyResult, Plan, SlotView, Templates, Visibility, ending, steering,
};
use detector::{Atom, Detector, Hit, Kind};
use hygiene::{Hygiene, Stores};
use std::sync::atomic::{AtomicU64, Ordering};

const WINDOW: usize = 4096;
const RECOVERY: usize = 1024;
const NUDGE_FOR: usize = 256;
static NEXT_PLAN: AtomicU64 = AtomicU64::new(1);

fn plan_nonce() -> Result<u64, Error> {
    NEXT_PLAN
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| Error::Capacity)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Mode {
    Off,
    Observe,
    Nudge,
    Steer,
    Full,
}

impl Mode {
    pub(crate) fn operator(s: &str) -> Result<Self, Error> {
        match s {
            "off" => Ok(Self::Off),
            "observe" => Ok(Self::Observe),
            "nudge" => Ok(Self::Nudge),
            "steer" => Ok(Self::Steer),
            "full" => Ok(Self::Full),
            _ => Err(Error::Mode),
        }
    }
    pub(crate) fn resolve(self, request: Option<&str>, eval: bool) -> Result<Self, Error> {
        if eval {
            return Ok(Self::Off);
        }
        let requested = match request {
            None | Some("full") => Self::Full,
            Some("off") => Self::Off,
            Some("observe") => Self::Observe,
            _ => return Err(Error::Mode),
        };
        Ok(self.min(requested))
    }
    fn ceiling(self) -> u8 {
        match self {
            Self::Off | Self::Observe => 0,
            Self::Nudge => 1,
            Self::Steer => 3,
            Self::Full => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Thinking,
    Answer,
    ToolArguments,
}

/// Caller-proven properties, not inferences from role-like text in output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exemption {
    PromptCopy,
    ToolCopy,
    Code,
    Table,
    StructuredDistinct,
    GrammarRequired,
    RepeatOk,
}

pub(crate) struct Committed<'a> {
    pub id: u32,
    /// Incremental detokenized text from this generated token only.
    pub text: &'a str,
    pub exemption: Option<Exemption>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    Mode,
    Template,
    Frontier,
    Pending,
    StalePlan,
    Refused,
    Uncertain,
    Hygiene,
    Capacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Recovered,
    Recurred,
    Terminated,
}

#[derive(Clone, Debug)]
pub(crate) struct LoopEvent {
    pub id: u64,
    pub slot: u64,
    pub generation: u64,
    pub phase: Phase,
    pub period: usize,
    pub first_cycle_start: usize,
    pub repetitions: usize,
    pub detector: Kind,
    pub confidence: f32,
}

struct Active {
    event: LoopEvent,
    signature: Vec<Atom>,
    /// Highest applied level; skipped injections are not reported as applied.
    level: u8,
    last_seen: usize,
    last_action: usize,
    last_scrub: usize,
    last_window: (usize, usize, usize),
    continued: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Nudge {
    /// Exact token that extends the matched raw suffix, not its entire class.
    id: u32,
    amount: f32,
}

impl Nudge {
    pub(crate) fn penalty(self, id: u32) -> f32 {
        if id == self.id { self.amount } else { 0.0 }
    }
}

#[derive(Default)]
pub(crate) struct Update {
    pub opened: Option<LoopEvent>,
    pub recovered: Option<u64>,
    pub recurred: bool,
    pub nudged: bool,
    pub loop_open: bool,
    pub hold_back: usize,
    pub plan: Option<Plan>,
    release_through: Option<usize>,
}

impl Update {
    /// Upper bound for delivery *before* settling a pending intervention.
    /// Computed from this observation's absolute frontier, never moves left
    /// of the already-sent frontier, and freezes delivery during a plan.
    pub(crate) fn release_through(&self) -> Option<usize> {
        self.release_through
    }
}

pub(crate) struct LoopGuard {
    mode: Mode,
    view: SlotView,
    phase_start: usize,
    templates: Templates,
    normalize: Normalizer,
    detector: Option<Detector>,
    hygiene: Hygiene,
    active: Option<Active>,
    previous: Option<(Phase, Kind, Vec<Atom>)>,
    /// Counts output observations, never rollback or inserted steering IDs.
    tick: usize,
    next_id: u64,
    pending: Option<u64>,
    poisoned: bool,
    ended: bool,
    nudge_until: usize,
    nudge: Option<Nudge>,
    injected: usize,
}

impl LoopGuard {
    pub(crate) fn attach(
        view: SlotView,
        mode: Mode,
        templates: Templates,
        normalize: Normalizer,
    ) -> Result<Self, Error> {
        if !view.valid() {
            return Err(Error::Frontier);
        }
        Ok(Self {
            mode,
            view,
            phase_start: view.root.consumed_position,
            templates,
            normalize,
            detector: (mode != Mode::Off).then(Detector::new),
            hygiene: Hygiene::default(),
            active: None,
            previous: None,
            tick: 0,
            next_id: 0,
            pending: None,
            poisoned: false,
            ended: false,
            nudge_until: 0,
            nudge: None,
            injected: 0,
        })
    }

    pub(crate) fn nudge(&self) -> Option<Nudge> {
        self.nudge
    }
    pub(crate) fn injected_tokens(&self) -> usize {
        self.injected
    }
    pub(crate) fn flags_finished_span(&self, span: SourceSpan) -> bool {
        self.hygiene.flags(span)
    }
    pub(crate) fn draft_feedback(
        &self,
        span: SourceSpan,
        feedback: DraftFeedback,
    ) -> DraftFeedback {
        self.hygiene.feedback(span, feedback)
    }

    fn next_id(&mut self) -> Result<u64, Error> {
        self.next_id = self.next_id.checked_add(1).ok_or(Error::Capacity)?;
        Ok(self.next_id)
    }

    fn ready(&self) -> Result<(), Error> {
        if self.poisoned {
            Err(Error::Uncertain)
        } else if self.pending.is_some() {
            Err(Error::Pending)
        } else if self.ended {
            Err(Error::Frontier)
        } else {
            Ok(())
        }
    }

    /// A real semantic phase change, after the previous operation settled. No
    /// change means no detector reset; callers cannot use this to skip tokens.
    pub(crate) fn phase_boundary(
        &mut self,
        view: SlotView,
        mut stores: Stores<'_>,
    ) -> Result<(), Error> {
        self.ready()?;
        if !view.valid()
            || view.phase == self.view.phase
            || view.root != self.view.root
            || view.flushed < self.view.flushed
        {
            return Err(Error::Frontier);
        }
        self.flush_hygiene(&mut stores)?;
        self.view = view;
        self.reset_phase();
        Ok(())
    }

    fn reset_phase(&mut self) {
        self.phase_start = self.view.root.consumed_position;
        self.active = None;
        self.previous = None;
        self.nudge = None;
        self.nudge_until = 0;
        self.reset_detector();
    }

    fn reset_detector(&mut self) {
        self.detector = (self.mode != Mode::Off).then(Detector::new);
        self.hygiene.clear_tail();
    }

    /// Observe one canonical generated token after publication, before the
    /// owner releases held output or admits another drafter offer.
    pub(crate) fn observe(
        &mut self,
        view: SlotView,
        token: Committed<'_>,
        mut stores: Stores<'_>,
    ) -> Result<Update, Error> {
        self.ready()?;
        let at = self.view.root.consumed_position;
        if !view.valid()
            || view.phase != self.view.phase
            || view.root.slot_id != self.view.root.slot_id
            || view.root.generation != self.view.root.generation
            || at.checked_add(1) != Some(view.root.consumed_position)
            || view.flushed < self.view.flushed
            || view.flushed > at
        {
            return Err(Error::Frontier);
        }
        let tick = self.tick.checked_add(1).ok_or(Error::Capacity)?;
        self.view = view;
        self.tick = tick;
        self.nudge = None;
        let Some(detector) = &mut self.detector else {
            return Ok(Update {
                release_through: Some(view.root.consumed_position),
                ..Update::default()
            });
        };
        let atom = match self.normalize.token(token.id) {
            Normalized::Token(id) => Atom::Token(id),
            Normalized::Class(_) => Atom::Digit,
            Normalized::White => Atom::White,
        };
        if token.exemption.is_none() {
            self.hygiene.push(at, token.id);
        }
        let reading = detector.push(at, atom, token.text, token.exemption.is_some());
        let mut update = Update::default();
        if let Some(hit) = reading.hit {
            self.confirm(&hit, &mut stores, &mut update)?;
        } else if let Some(active) = &self.active
            && tick - active.last_seen >= RECOVERY
        {
            self.flush_hygiene(&mut stores)?;
            self.retire(&mut update);
        }
        update.loop_open = self.active.is_some();
        if self.mode >= Mode::Steer
            && (view.phase == Phase::Answer
                || (view.phase == Phase::Thinking
                    && self.templates.thinking_visibility == Visibility::Private))
            && view.private_overhead.is_some()
        {
            update.hold_back = reading
                .candidate
                .or_else(|| self.active.as_ref().map(|a| a.event.period))
                .map_or(0, |period| period.min(128));
        }
        update.release_through = Some(if update.plan.is_some() {
            view.flushed
        } else {
            view.flushed
                .max(view.root.consumed_position.saturating_sub(update.hold_back))
        });
        Ok(update)
    }

    /// Also call before finalizing a response while an event is still open.
    pub(crate) fn flush_hygiene(&mut self, stores: &mut Stores<'_>) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Uncertain);
        }
        if let Some(active) = &mut self.active
            && active.last_scrub != active.last_seen
        {
            let (start, end, period) = active.last_window;
            if let Err(err) =
                self.hygiene
                    .scrub(stores, &self.normalize, self.view.root, start, end, period)
            {
                self.poisoned = true;
                return Err(err);
            }
            active.last_scrub = active.last_seen;
        }
        Ok(())
    }

    fn retire(&mut self, update: &mut Update) {
        if let Some(active) = self.active.take() {
            update.recovered = Some(active.event.id);
            self.previous = Some((active.event.phase, active.event.detector, active.signature));
            self.nudge_until = 0;
        }
    }

    fn confirm(
        &mut self,
        hit: &Hit,
        stores: &mut Stores<'_>,
        update: &mut Update,
    ) -> Result<(), Error> {
        let tick = self.tick;
        let same = self
            .active
            .as_ref()
            .is_some_and(|a| a.event.detector == hit.kind && a.signature == hit.signature);
        if !same {
            // A different cycle may replace an open event, but this is not
            // proof of a 1024-token recovery of the prior one.
            self.flush_hygiene(stores)?;
            if self.active.take().is_some() {
                self.nudge_until = 0;
            }
            let event = LoopEvent {
                id: self.next_id()?,
                slot: self.view.root.slot_id,
                generation: self.view.root.generation,
                phase: self.view.phase,
                period: hit.period,
                first_cycle_start: hit.start,
                repetitions: hit.repetitions,
                detector: hit.kind,
                confidence: hit.confidence,
            };
            update.recurred = self.previous.as_ref().is_some_and(|(phase, kind, sig)| {
                *phase == event.phase && *kind == hit.kind && *sig == hit.signature
            });
            update.opened = Some(event.clone());
            self.active = Some(Active {
                event,
                signature: hit.signature.clone(),
                level: 0,
                last_seen: tick,
                last_action: tick,
                last_scrub: 0,
                last_window: (hit.start, hit.end, hit.period),
                continued: 0,
            });
        }
        let active = self.active.as_mut().expect("confirmation admits an event");
        if same {
            // For sentences the detector only reports complete units; credit
            // at most the latest unit, and never before the last intervention.
            let evidence = if hit.kind == Kind::Sentence {
                hit.period
            } else {
                1
            };
            active.continued = active.continued.saturating_add(
                evidence
                    .min(tick - active.last_seen)
                    .min(tick - active.last_action),
            );
        }
        active.last_seen = tick;
        active.last_window = (hit.start, hit.end, hit.period);
        let cadence = hit.period.saturating_mul(2).clamp(1, 128);
        if active.last_scrub == 0 || tick - active.last_scrub >= cadence {
            if let Err(error) = self.hygiene.scrub(
                stores,
                &self.normalize,
                self.view.root,
                hit.start,
                hit.end,
                hit.period,
            ) {
                self.poisoned = true;
                return Err(error);
            }
            active.last_scrub = tick;
        } else {
            self.hygiene
                .mark(Hygiene::span(self.view.root, hit.start, hit.end));
        }
        let ceiling = self.mode.ceiling();
        if active.level == 0 && ceiling >= 1 {
            active.level = 1;
            active.last_action = tick;
            active.continued = 0;
            self.nudge_until = tick.saturating_add(NUDGE_FOR);
            update.nudged = true;
        }
        if tick < self.nudge_until && hit.kind == Kind::Cycle {
            if let Some(last) = &hit.last_full
                && last.end == hit.end
                && let Some(id) = self.hygiene.token_at(last.start)
            {
                let amount = ((hit.end - hit.start) as f32 / 64.0).clamp(1.0, 8.0);
                self.nudge = Some(Nudge { id, amount });
            }
        }
        // Do not escalate on the observation that first enabled the nudge, a
        // different cycle, or insufficient subsequently confirmed output.
        if active.continued < cadence {
            return Ok(());
        }
        let next = active.level + 1;
        if next > ceiling {
            return Ok(());
        }
        let (level, action) = if matches!(next, 2 | 3) {
            match steering(&self.templates, next, self.view, hit.last_full.as_ref()) {
                Some(action) => (next, Some(action)),
                // If a whole repetition merely isn't withheld *yet*, wait
                // for an eligible checkpoint rather than terminating early.
                None if self.view.phase == Phase::ToolArguments
                    || (self.view.phase == Phase::Answer
                        && self.view.private_overhead.is_none()) =>
                {
                    (
                        4,
                        (ceiling == 4)
                            .then(|| ending(&self.templates, self.view))
                            .flatten(),
                    )
                }
                None if active.continued >= 2 * cadence && ceiling == 4 => {
                    (4, ending(&self.templates, self.view))
                }
                None => (next, None),
            }
        } else {
            (4, ending(&self.templates, self.view))
        };
        if let Some(intervention) = action {
            let event = active.event.id;
            self.flush_hygiene(stores)?;
            let nonce = plan_nonce()?;
            self.pending = Some(nonce);
            update.plan = Some(Plan {
                nonce,
                event,
                level,
                before: self.view,
                intervention,
            });
        }
        Ok(())
    }

    /// Execute through one exclusive restore/prefill owner. This is the only
    /// method that hands an intervention to the slot. Any inconsistent or
    /// partial acknowledgement quarantines the controller; never replay it.
    pub(crate) fn apply(
        &mut self,
        slot: &mut impl ActionOwner,
        plan: Plan,
    ) -> Result<Option<Outcome>, Error> {
        if self.poisoned {
            return Err(Error::Uncertain);
        }
        if self.pending != Some(plan.nonce)
            || plan.before != self.view
            || self
                .active
                .as_ref()
                .is_none_or(|a| a.event.id != plan.event)
        {
            return Err(Error::StalePlan);
        }
        self.pending = None;
        if slot.current() != plan.before {
            return Err(Error::StalePlan);
        }
        let expect = plan.intervention.expected(plan.before);
        self.poisoned = true;
        let applied = match slot.apply_checked(&plan) {
            ApplyResult::Settled(result) if result == expect => result,
            ApplyResult::Refused if slot.current() == plan.before => {
                self.poisoned = false;
                if let Some(active) = &mut self.active {
                    active.last_action = self.tick;
                    active.continued = 0;
                }
                return Err(Error::Refused);
            }
            _ => return Err(Error::Uncertain),
        };
        let after = slot.current();
        if !after.valid()
            || (after.root, after.phase) != (applied.root, applied.phase)
            || after.flushed < plan.before.flushed
            || matches!(
                &plan.intervention,
                action::Intervention::Steer {
                    visibility: Visibility::Private,
                    ..
                }
            ) && after.flushed != plan.before.flushed
        {
            return Err(Error::Uncertain);
        }
        self.settled(&plan, after, applied)
    }

    fn settled(
        &mut self,
        plan: &Plan,
        after: SlotView,
        applied: Applied,
    ) -> Result<Option<Outcome>, Error> {
        self.injected = self
            .injected
            .checked_add(applied.injected)
            .ok_or(Error::Capacity)?;
        self.view = after;
        if plan.level == 4 {
            self.hygiene.mark(Hygiene::span(
                after.root,
                self.phase_start,
                plan.before.root.consumed_position,
            ));
            self.ended = applied.terminated;
            self.reset_phase();
            self.poisoned = false;
            return Ok(Some(Outcome::Terminated));
        }
        let active = self.active.as_mut().expect("settled live event");
        active.level = plan.level;
        active.last_action = self.tick;
        active.continued = 0;
        self.reset_detector();
        self.nudge = None;
        self.poisoned = false;
        Ok(None)
    }
}
