use super::*;

fn t(id: u32, source: Source) -> Token {
    Token { id, source }
}
fn context(tape: &[Token]) -> DraftContext<'_> {
    let (&pending, history) = tape.split_last().unwrap();
    DraftContext {
        root: DraftRoot {
            slot_id: 1,
            generation: 1,
            consumed_position: history.len(),
        },
        history,
        pending,
        vocab: 32,
        mode: DraftMode::Greedy,
        eligible: None,
        loop_open: false,
    }
}
fn budget(n: usize) -> DraftBudget {
    DraftBudget {
        tokens: n,
        target_rows: n + 1,
        bytes: 16_384,
        bytes_per_row: NonZeroUsize::MIN,
    }
}
fn suffix(tape: &[Token], policy: SuffixPolicy) -> Suffix {
    Suffix::attach(&context(tape), 65, policy, Normalizer::default(), 4).unwrap()
}
fn push(d: &mut Suffix, tape: &mut Vec<Token>, new: Token) {
    let ctx = context(tape);
    let old = ctx.root;
    let consumed = [ctx.pending];
    tape.push(new);
    d.observe(&CommittedDelta {
        old,
        new: context(tape).root,
        emitted: &[new.id],
        consumed: &consumed,
        pending: Some(new),
        feedback: None,
    })
    .unwrap();
}

#[test]
fn rolling_recency_matches_exact_t5b_with_bounded_retention() {
    let mut x = 1234_u32;
    let mut tape = vec![t(1, Source::Prompt)];
    let mut d = suffix(&tape, SuffixPolicy::Recent);
    for _ in 0..700 {
        let ctx = context(&tape);
        let got = d
            .propose(&ctx, budget(9))
            .unwrap()
            .map_or_else(Vec::new, |p| p.tokens);
        let start = ctx.history.len().saturating_sub(65);
        let n = tape.len();
        let expected: Vec<_> = if n < 2 {
            vec![]
        } else {
            (start + N..n)
                .rev()
                .find(|&at| tape[at - N..at] == tape[n - N..])
                .map_or_else(Vec::new, |at| {
                    tape[at..n.min(at + 9)].iter().map(|x| x.id).collect()
                })
        };
        assert_eq!(got, expected, "prefix {n}");
        assert!(d.index.values().map(VecDeque::len).sum::<usize>() <= 65);
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        push(&mut d, &mut tape, t((x >> 8) % 7, Source::Prompt));
    }
}

#[test]
fn provenance_purge_and_loop_event_keep_only_prompt_copy() {
    let mut tape = vec![
        t(1, Source::Prompt),
        t(2, Source::Prompt),
        t(3, Source::Prompt),
        t(1, Source::Generated),
        t(2, Source::Generated),
        t(4, Source::Generated),
        t(1, Source::Generated),
        t(2, Source::Generated),
    ];
    let mut d = suffix(&tape, SuffixPolicy::Recent);
    let mut ctx = context(&tape);
    let p = d.propose(&ctx, budget(3)).unwrap().unwrap();
    assert_eq!(p.tokens[0], 4);
    assert_eq!(p.sources[0].unwrap().source, Source::Generated);
    ctx.loop_open = true;
    assert_eq!(d.propose(&ctx, budget(3)).unwrap().unwrap().tokens, [3]);
    ctx.loop_open = false;
    d.purge(SourceSpan {
        slot_id: 1,
        generation: 1,
        start: 3,
        end: 6,
        source: Source::Generated,
    });
    assert_eq!(d.propose(&ctx, budget(1)).unwrap().unwrap().tokens, [3]);
    d.tombstone(
        &[vec![
            Normalized::Token(1),
            Normalized::Token(2),
            Normalized::Token(3),
        ]],
        7,
    )
    .unwrap();
    assert!(d.propose(&ctx, budget(1)).unwrap().is_none());
    // A committed repetition cannot seed another copy while its key is banned.
    let banned = ctx.root.consumed_position + 1;
    push(&mut d, &mut tape, t(3, Source::Generated));
    push(&mut d, &mut tape, t(5, Source::Generated));
    assert_eq!(d.retained(banned), None);
    for id in [5, 5, 5, 5, 5, 1, 2] {
        push(&mut d, &mut tape, t(id, Source::Generated));
    }
    assert_eq!(
        d.propose(&context(&tape), budget(1))
            .unwrap()
            .unwrap()
            .tokens,
        [3]
    );
}

#[test]
fn a_purge_revokes_admission_without_rewinding_an_already_committed_target() {
    let tape: Vec<_> = [1, 2, 3, 1, 2]
        .into_iter()
        .map(|id| t(id, Source::Generated))
        .collect();
    let ctx = context(&tape);
    let mut d = suffix(&tape, SuffixPolicy::Recent);
    let offer = d.propose(&ctx, budget(1)).unwrap().unwrap();
    d.validate_offer(&ctx, &offer).unwrap();
    d.purge(SourceSpan {
        slot_id: 1,
        generation: 1,
        start: 0,
        end: 3,
        source: Source::Generated,
    });
    assert_eq!(
        d.validate_offer(&ctx, &offer),
        Err(DraftError::InvalidProposal)
    );
    let d1 = CommittedDelta {
        old: ctx.root,
        new: DraftRoot {
            consumed_position: 5,
            ..ctx.root
        },
        emitted: &[3],
        consumed: &[ctx.pending],
        pending: Some(t(3, Source::Generated)),
        feedback: Some(DraftFeedback {
            offer: offer.id,
            reached: 1,
            matched: 1,
            looped: true,
        }),
    };
    d.observe(&d1).unwrap();
    assert_eq!(d.observe(&d1), Err(DraftError::StaleRoot));
    assert!(d.retained(2).is_none());
}

#[test]
fn ambiguity_gate_and_confidence_are_separate_from_point_mass() {
    let mut ids = vec![];
    for id in 3..11 {
        ids.extend([0, 1, 2, id]);
    }
    ids.extend([19, 20, 1, 2]);
    let tape: Vec<_> = ids.into_iter().map(|id| t(id, Source::Prompt)).collect();
    let ctx = context(&tape);
    let mut d = suffix(&tape, SuffixPolicy::Gated);
    assert!(d.propose(&ctx, budget(1)).unwrap().is_none());
    let mut recent = suffix(&tape, SuffixPolicy::Recent);
    let p = recent.propose(&ctx, budget(1)).unwrap().unwrap();
    assert_eq!(p.q, [DraftMass::Point(10)]);
    assert_eq!(p.confidence, [0.5]);
}

#[test]
fn shorter_budget_grammar_and_steering_do_not_enter_suffix() {
    let tape = [
        t(1, Source::Prompt),
        t(2, Source::Prompt),
        t(3, Source::Steering),
        t(1, Source::Prompt),
        t(2, Source::Prompt),
    ];
    let mut d = suffix(&tape, SuffixPolicy::Recent);
    assert!(d.propose(&context(&tape), budget(2)).unwrap().is_none());
    let mut ctx = context(&tape);
    ctx.eligible = Some(&|_, _| false);
    assert!(d.propose(&ctx, budget(1)).unwrap().is_none());
    assert_eq!(
        DraftBudget {
            bytes: 0,
            ..budget(8)
        }
        .cap(),
        0
    );
}
