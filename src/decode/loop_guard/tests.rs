use super::*;
use crate::decode::drafter::DraftRoot;
use action::{Intervention, ToolEnd};

pub(super) fn view(phase: Phase) -> SlotView {
    SlotView {
        root: DraftRoot {
            slot_id: 8,
            generation: 1,
            consumed_position: 0,
        },
        phase,
        flushed: 0,
        restore_floor: 0,
        capacity: 1_000_000,
        private_overhead: Some(2),
        tool_end: ToolEnd::LiveGrammar,
    }
}

pub(super) fn templates(visibility: Visibility) -> Templates {
    Templates::checked(
        2,
        vec![202, 203],
        vec![204, 205],
        vec![206],
        visibility,
        256,
        &[0, 1, 2],
    )
    .unwrap()
}

pub(super) fn commit(
    guard: &mut LoopGuard,
    id: u32,
    text: &str,
    exemption: Option<Exemption>,
) -> Update {
    let mut after = guard.view;
    after.root.consumed_position += 1;
    guard
        .observe(
            after,
            Committed {
                id,
                text,
                exemption,
            },
            Stores::default(),
        )
        .unwrap()
}

#[test]
fn profiles_and_eval_do_not_change_ordinary_decode() {
    for (name, mode, ceiling) in [
        ("off", Mode::Off, 0),
        ("observe", Mode::Observe, 0),
        ("nudge", Mode::Nudge, 1),
        ("steer", Mode::Steer, 3),
        ("full", Mode::Full, 4),
    ] {
        assert_eq!(Mode::operator(name), Ok(mode));
        assert_eq!(mode.ceiling(), ceiling);
        assert_eq!(mode.resolve(None, true), Ok(Mode::Off));
        assert_eq!(mode.resolve(Some("full"), false), Ok(mode));
    }
    assert_eq!(
        Mode::Full.resolve(Some("observe"), false),
        Ok(Mode::Observe)
    );
    assert_eq!(Mode::Full.resolve(Some("steer"), false), Err(Error::Mode));
    let mut guard = LoopGuard::attach(
        view(Phase::Answer),
        Mode::Off,
        templates(Visibility::Thinking),
        Normalizer::default(),
    )
    .unwrap();
    for _ in 0..180 {
        let u = commit(&mut guard, 77, "continue", None);
        assert!(!u.loop_open && u.hold_back == 0 && u.plan.is_none() && guard.detector.is_none());
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Checkpoint {
    kv: u64,
    recurrent: u64,
    rng: u64,
    grammar: u64,
    phase: u64,
}

impl Checkpoint {
    fn step(self, id: u32, phase: Phase) -> Self {
        let id = u64::from(id);
        Self {
            kv: self.kv.rotate_left(7) ^ id,
            recurrent: self.recurrent.wrapping_mul(3) ^ id,
            rng: self.rng.wrapping_mul(13).wrapping_add(id + 17),
            grammar: self.grammar.rotate_right(31) ^ id,
            phase: phase as u64,
        }
    }
}

struct Slot {
    view: SlotView,
    ids: Vec<u32>,
    checkpoints: Vec<Checkpoint>,
    flushed: Vec<u32>,
    inserts: Vec<(Visibility, Vec<u32>)>,
    private_prefix: bool,
    generated: usize,
    uncertain: bool,
    refused: bool,
}

impl Slot {
    fn new(view: SlotView) -> Self {
        Self {
            view,
            ids: Vec::new(),
            checkpoints: vec![Checkpoint::default()],
            flushed: Vec::new(),
            inserts: Vec::new(),
            private_prefix: false,
            generated: 0,
            uncertain: false,
            refused: false,
        }
    }
    fn append(&mut self, id: u32) {
        self.ids.push(id);
        self.checkpoints
            .push(self.checkpoints.last().unwrap().step(id, self.view.phase));
        self.view.root.consumed_position += 1;
    }
    fn generated(&mut self, guard: &mut LoopGuard, id: u32) -> Update {
        self.append(id);
        self.generated += 1;
        guard
            .observe(
                self.view,
                Committed {
                    id,
                    text: "",
                    exemption: None,
                },
                Stores::default(),
            )
            .unwrap()
    }
}

impl ActionOwner for Slot {
    fn current(&self) -> SlotView {
        self.view
    }
    fn apply_checked(&mut self, plan: &Plan) -> ApplyResult {
        if plan.before() != self.view || self.refused {
            return ApplyResult::Refused;
        }
        if self.uncertain {
            return ApplyResult::Uncertain;
        }
        let before = self.view;
        match plan.intervention() {
            Intervention::Steer {
                payload,
                visibility,
                rollback,
                ..
            } => {
                if let Some(at) = rollback {
                    if *at < self.view.flushed || *at < self.view.restore_floor {
                        return ApplyResult::Refused;
                    }
                    self.ids.truncate(*at);
                    self.checkpoints.truncate(at + 1);
                    self.view.root.consumed_position = *at;
                    self.generated -= before.root.consumed_position - at;
                }
                if *visibility == Visibility::Private {
                    self.append(250);
                    self.private_prefix = true;
                }
                for &id in payload {
                    self.append(id);
                }
                if *visibility == Visibility::Private {
                    self.append(251);
                } else {
                    self.flushed.extend(payload);
                }
                self.inserts.push((*visibility, payload.clone()));
            }
            Intervention::CloseThinking { tokens, .. } => {
                for &id in tokens {
                    self.append(id);
                }
                self.view.phase = Phase::Answer;
            }
            Intervention::StopAnswer => (),
            Intervention::StopToolAtDeadEnd => {
                assert_eq!(self.view.tool_end, ToolEnd::GrammarDeadEnd)
            }
        }
        ApplyResult::Settled(plan.intervention().expected(before))
    }
}

#[test]
fn full_ladder_is_single_use_with_visible_thinking_and_one_shot_close() {
    let mut slot = Slot::new(view(Phase::Thinking));
    let mut guard = LoopGuard::attach(
        slot.view,
        Mode::Full,
        templates(Visibility::Thinking),
        Normalizer::default(),
    )
    .unwrap();
    let mut levels = Vec::new();
    let mut generated_at = Vec::new();
    for t in 1..=260 {
        let u = slot.generated(&mut guard, 31);
        if let Some(ev) = &u.opened {
            assert_eq!((ev.first_cycle_start, ev.period), (0, 1));
        }
        if u.nudged {
            assert_eq!(t, 64);
            assert!(guard.nudge().unwrap().penalty(31) > 0.0);
            assert_eq!(guard.nudge().unwrap().penalty(32), 0.0);
            levels.push(1);
            generated_at.push(t);
        }
        if let Some(plan) = u.plan {
            assert!(t - generated_at.last().unwrap() >= 2);
            levels.push(plan.level());
            generated_at.push(t);
            if guard.apply(&mut slot, plan).unwrap() == Some(Outcome::Terminated) {
                break;
            }
        }
    }
    assert_eq!(levels, [1, 2, 3, 4]);
    assert_eq!(generated_at[1], 66);
    assert_eq!(slot.view.phase, Phase::Answer);
    assert_eq!(slot.flushed, [202, 203, 204, 205]);
    assert_eq!(guard.injected_tokens(), 4);
    assert_eq!(slot.generated, generated_at[3]);
    assert!(!slot.private_prefix);
    assert!(guard.flags_finished_span(Hygiene::span(slot.view.root, 0, 1)));
}

#[test]
fn checked_private_restore_preserves_sent_prefix_and_matches_exact_checkpoint() {
    for (phase, visibility) in [
        (Phase::Answer, Visibility::Thinking),
        (Phase::Thinking, Visibility::Private),
    ] {
        let mut slot = Slot::new(view(phase));
        let mut guard = LoopGuard::attach(
            slot.view,
            Mode::Steer,
            templates(visibility),
            Normalizer::default(),
        )
        .unwrap();
        let mut plan = None;
        for _ in 0..66 {
            let u = slot.generated(&mut guard, 55);
            let through = u.release_through().unwrap();
            slot.flushed
                .extend_from_slice(&slot.ids[slot.view.flushed..through]);
            slot.view.flushed = through;
            if let Some(action) = u.plan {
                plan = Some(action);
                break;
            }
        }
        let plan = plan.unwrap();
        assert_eq!(plan.before().flushed, 65 - 1);
        assert!(matches!(
            plan.intervention(),
            Intervention::Steer {
                visibility: Visibility::Private,
                rollback: Some(65),
                ..
            }
        ));
        // At the exact boundary: rollback to 65 is legal; at 66 it isn't.
        let mut at_edge = plan.before();
        at_edge.flushed = 65;
        assert!(steering(&guard.templates, 2, at_edge, Some(&(65..66))).is_some());
        at_edge.flushed += 1;
        assert!(steering(&guard.templates, 2, at_edge, Some(&(65..66))).is_none());
        assert_eq!(slot.view, plan.before());
        let sent = slot.flushed.clone();
        let checkpoint = slot.checkpoints[65];
        guard.apply(&mut slot, plan).unwrap();
        assert_eq!(slot.checkpoints[65], checkpoint);
        let independent = [250, 202, 203, 251]
            .into_iter()
            .fold(checkpoint, |s, id| s.step(id, phase));
        assert_eq!(*slot.checkpoints.last().unwrap(), independent);
        assert_eq!(slot.flushed, sent);
        assert!(slot.flushed.iter().all(|&id| id == 55) && slot.private_prefix);
        assert_eq!(slot.generated, 65);
        assert_eq!(guard.injected_tokens(), 4);
    }
}

#[test]
fn stale_or_uncertain_plan_never_reaches_a_second_mutation() {
    for stale in [true, false] {
        let mut slot = Slot::new(view(Phase::Thinking));
        let mut guard = LoopGuard::attach(
            slot.view,
            Mode::Full,
            templates(Visibility::Thinking),
            Normalizer::default(),
        )
        .unwrap();
        for _ in 0..65 {
            assert!(slot.generated(&mut guard, 11).plan.is_none());
        }
        let plan = slot.generated(&mut guard, 11).plan.unwrap();
        if stale {
            slot.view.flushed += 1;
        } else {
            slot.uncertain = true;
        }
        assert_eq!(
            guard.apply(&mut slot, plan),
            Err(if stale {
                Error::StalePlan
            } else {
                Error::Uncertain
            })
        );
        assert!(slot.inserts.is_empty());
        if !stale {
            assert_eq!(guard.ready(), Err(Error::Uncertain));
        }
    }
}

#[test]
fn absent_private_frame_ends_answer_but_tool_requires_grammar_dead_end() {
    for phase in [Phase::Answer, Phase::ToolArguments] {
        let mut initial = view(phase);
        initial.private_overhead = None;
        let mut slot = Slot::new(initial);
        let mut guard = LoopGuard::attach(
            slot.view,
            Mode::Full,
            templates(Visibility::Thinking),
            Normalizer::default(),
        )
        .unwrap();
        for _ in 0..65 {
            assert!(slot.generated(&mut guard, 73).plan.is_none());
        }
        if phase == Phase::ToolArguments {
            assert!(slot.generated(&mut guard, 73).plan.is_none());
            slot.view.tool_end = ToolEnd::GrammarDeadEnd;
        }
        let plan = slot.generated(&mut guard, 73).plan.unwrap();
        assert_eq!(plan.level(), 4);
        assert_eq!(guard.apply(&mut slot, plan), Ok(Some(Outcome::Terminated)));
        assert!(slot.inserts.is_empty());
        assert!(guard.ended);
    }
}

#[test]
fn confirmed_loop_scrubs_both_drafters_and_blocks_attested_readmission() {
    use crate::decode::drafter::{
        DraftBudget, DraftContext, DraftError, DraftMode, Drafter, Source, SourceSpan, Token,
        shared::{Partition, SharedTable},
        suffix::{Suffix, SuffixPolicy},
    };
    use std::num::NonZeroUsize;

    let partition = Partition {
        scope: "scope".into(),
        principal: "owner".into(),
        model_revision: "rev".into(),
        adapter: None,
        profile: "full".into(),
    };
    let table = SharedTable::new(
        partition.clone(),
        256,
        Default::default(),
        Normalizer::default(),
    )
    .unwrap();
    let seq: Vec<_> = (0..64)
        .map(|i| Token {
            id: 10 + i % 7,
            source: Source::Generated,
        })
        .collect();
    let source = |slot_id, source| SourceSpan {
        slot_id,
        generation: 1,
        start: 0,
        end: seq.len(),
        source,
    };
    for (slot, role) in [
        (8, Source::Generated),
        (18, Source::Prompt),
        (19, Source::Tool),
    ] {
        let copy: Vec<_> = seq.iter().map(|&t| Token { source: role, ..t }).collect();
        table
            .admit_trusted_span(&partition, source(slot, role), &copy, false)
            .unwrap();
    }
    let untouched: Vec<_> = [21, 22, 23]
        .into_iter()
        .map(|id| Token {
            id,
            source: Source::Tool,
        })
        .collect();
    for slot_id in [18, 19] {
        table
            .admit_trusted_span(
                &partition,
                SourceSpan {
                    end: 3,
                    ..source(slot_id, Source::Tool)
                },
                &untouched,
                false,
            )
            .unwrap();
    }
    let v = view(Phase::Answer);
    let mk_ctx = |slot_id, n: usize| DraftContext {
        root: DraftRoot {
            slot_id,
            consumed_position: n,
            ..v.root
        },
        history: &seq[..n],
        pending: seq[n],
        vocab: 256,
        mode: DraftMode::Greedy,
        eligible: None,
        loop_open: false,
    };
    let local_ctx = mk_ctx(8, 63);
    // A short probe avoids the drafter's independent third-copy junk gate.
    let shared_ctx = mk_ctx(9, 7);
    let budget = DraftBudget {
        tokens: 1,
        target_rows: 2,
        bytes: 4096,
        bytes_per_row: NonZeroUsize::MIN,
    };
    let mut suffix = Suffix::attach(
        &local_ctx,
        WINDOW,
        SuffixPolicy::Recent,
        Normalizer::default(),
        256,
    )
    .unwrap();
    let mut shared = table.attach(&partition, &shared_ctx).unwrap();
    let old_local = suffix.propose(&local_ctx, budget).unwrap().unwrap();
    let old_shared = shared.propose(&shared_ctx, budget).unwrap().unwrap();
    assert_eq!(old_shared.tokens, [11]);
    let mut guard = LoopGuard::attach(
        v,
        Mode::Observe,
        templates(Visibility::Thinking),
        Normalizer::default(),
    )
    .unwrap();
    let mut pos = v;
    for (i, t) in seq.iter().enumerate() {
        pos.root.consumed_position += 1;
        let update = guard
            .observe(
                pos,
                Committed {
                    id: t.id,
                    text: "",
                    exemption: None,
                },
                Stores {
                    suffix: Some(&mut suffix),
                    shared: Some((&table, &partition)),
                },
            )
            .unwrap();
        assert_eq!(update.loop_open, i == 63);
    }
    assert_eq!(
        suffix.validate_offer(&local_ctx, &old_local),
        Err(DraftError::InvalidProposal)
    );
    assert_eq!(
        shared.validate_offer(&shared_ctx, &old_shared),
        Err(DraftError::InvalidProposal)
    );
    assert!(suffix.propose(&local_ctx, budget).unwrap().is_none());
    assert!(shared.propose(&shared_ctx, budget).unwrap().is_none());
    // Fresh prompt/tool evidence from other slots cannot revive the cycle.
    // A no-tombstone table supplied the exact same spans can still offer it.
    let control = SharedTable::new(
        partition.clone(),
        256,
        Default::default(),
        Normalizer::default(),
    )
    .unwrap();
    for (slot_id, role) in [(30, Source::Prompt), (31, Source::Tool)] {
        let probe: Vec<_> = seq[..9]
            .iter()
            .map(|&t| Token { source: role, ..t })
            .collect();
        let span = SourceSpan {
            end: probe.len(),
            ..source(slot_id, role)
        };
        for store in [&table, &control] {
            store
                .admit_trusted_span(&partition, span, &probe, false)
                .unwrap();
        }
    }
    assert_eq!(
        control
            .attach(&partition, &shared_ctx)
            .unwrap()
            .propose(&shared_ctx, budget)
            .unwrap()
            .unwrap()
            .tokens,
        [11]
    );
    assert!(shared.propose(&shared_ctx, budget).unwrap().is_none());
    // Affected finalized response is not admitted; the same scope can still
    // use a prompt/tool continuation that was not part of the cycle.
    let flagged = source(8, Source::Generated);
    assert!(guard.flags_finished_span(flagged));
    table
        .admit_trusted_span(
            &partition,
            flagged,
            &seq,
            guard.flags_finished_span(flagged),
        )
        .unwrap();
    let corrected = guard.draft_feedback(
        flagged,
        DraftFeedback {
            offer: old_local.id,
            matched: 1,
            reached: 1,
            looped: false,
        },
    );
    assert!(corrected.looped);
    let unrelated_ctx = DraftContext {
        root: DraftRoot {
            slot_id: 20,
            consumed_position: 1,
            ..v.root
        },
        history: &untouched[..1],
        pending: untouched[1],
        ..local_ctx
    };
    let mut other = table.attach(&partition, &unrelated_ctx).unwrap();
    assert_eq!(
        other
            .propose(&unrelated_ctx, budget)
            .unwrap()
            .unwrap()
            .tokens,
        [23]
    );
}

#[test]
fn recovery_requires_1024_observations_and_phase_change_clears_event() {
    let mut guard = LoopGuard::attach(
        view(Phase::Thinking),
        Mode::Observe,
        templates(Visibility::Thinking),
        Normalizer::default(),
    )
    .unwrap();
    for _ in 0..64 {
        commit(&mut guard, 1, "", None);
    }
    assert!(guard.active.is_some());
    for i in 0..1024 {
        let u = commit(&mut guard, 5000 + i, "", None);
        assert_eq!(u.recovered.is_some(), i == 1023);
    }
    for i in 0..64 {
        let u = commit(&mut guard, 1, "", None);
        assert_eq!(u.recurred, i == 63);
    }
    let mut after = guard.view;
    after.phase = Phase::Answer;
    assert_eq!(
        guard.phase_boundary(guard.view, Stores::default()),
        Err(Error::Frontier)
    );
    guard.phase_boundary(after, Stores::default()).unwrap();
    assert!(guard.active.is_none());
}
