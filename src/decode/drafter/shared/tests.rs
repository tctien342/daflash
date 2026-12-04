use super::super::{DraftFeedback, DraftMass, DraftMode, DraftRoot};
use super::*;
use std::num::NonZeroUsize;

fn fixture() -> (Partition, SharedTable) {
    let partition = Partition {
        scope: "shared-scope".into(),
        principal: "principal".into(),
        model_revision: "model@rev".into(),
        adapter: Some("adapter@rev".into()),
        profile: "lossless".into(),
    };
    let table = SharedTable::new(
        partition.clone(),
        256,
        BTreeSet::from([0]),
        Normalizer::default(),
    )
    .unwrap();
    (partition, table)
}

fn tokens(ids: &[u32], source: Source) -> Vec<Token> {
    ids.iter().map(|&id| Token { id, source }).collect()
}

fn context(slot_id: u64, history: &[Token], id: u32) -> DraftContext<'_> {
    DraftContext {
        root: DraftRoot {
            slot_id,
            generation: 1,
            consumed_position: history.len(),
        },
        history,
        pending: Token {
            id,
            source: Source::Generated,
        },
        vocab: 256,
        mode: DraftMode::Sampled,
        eligible: None,
        loop_open: false,
    }
}

fn budget(tokens: usize) -> DraftBudget {
    DraftBudget {
        tokens,
        target_rows: tokens + 1,
        bytes: 10_000,
        bytes_per_row: NonZeroUsize::MIN,
    }
}

fn admit(
    table: &SharedTable,
    partition: &Partition,
    slot_id: u64,
    ids: &[u32],
    source: Source,
    flagged: bool,
) -> SourceSpan {
    let span = SourceSpan {
        slot_id,
        generation: 1,
        start: 20,
        end: 20 + ids.len(),
        source,
    };
    table
        .admit_trusted_span(partition, span, &tokens(ids, source), flagged)
        .unwrap();
    span
}

fn advance(
    drafter: &mut SharedDrafter,
    consumed: &[Token],
    emitted: &[u32],
    feedback: Option<DraftFeedback>,
) -> Result<(), DraftError> {
    let old = drafter.cursor.root;
    let new = DraftRoot {
        consumed_position: old.consumed_position + consumed.len(),
        ..old
    };
    drafter.observe(&CommittedDelta {
        old,
        new,
        emitted,
        consumed,
        pending: None,
        feedback,
    })
}

#[test]
fn exact_partition_distinct_sources_and_checked_cursor() {
    let (partition, table) = fixture();
    let h = tokens(&[2, 3, 4], Source::Prompt);
    let ctx = context(10, &h, 5);
    for other in [
        Partition {
            principal: "stranger".into(),
            ..partition.clone()
        },
        Partition {
            adapter: None,
            ..partition.clone()
        },
        Partition {
            scope: "other".into(),
            ..partition.clone()
        },
        Partition {
            model_revision: "older".into(),
            ..partition.clone()
        },
        Partition {
            profile: "compact".into(),
            ..partition.clone()
        },
    ] {
        assert!(matches!(
            table.attach(&other, &ctx),
            Err(DraftError::Admission)
        ));
        assert_eq!(
            table.admit_trusted_span(
                &other,
                SourceSpan {
                    slot_id: 2,
                    generation: 1,
                    start: 0,
                    end: 1,
                    source: Source::Generated,
                },
                &tokens(&[2], Source::Generated),
                false
            ),
            Err(DraftError::Admission)
        );
    }
    let mut a = table.attach(&partition, &ctx).unwrap();
    assert!(matches!(
        table.attach(&partition, &ctx),
        Err(DraftError::Admission)
    ));
    let ids = &[2, 3, 4, 5, 6, 7];
    let span = admit(&table, &partition, 1, ids, Source::Generated, false);
    admit(&table, &partition, 1, ids, Source::Generated, false);
    admit(&table, &partition, 2, ids, Source::Steering, false);
    admit(&table, &partition, 3, ids, Source::Generated, true);
    assert!(a.propose(&ctx, budget(4)).unwrap().is_none());
    admit(&table, &partition, 4, ids, Source::Generated, false);
    // A competing shorter key has more votes. Longest exact match wins.
    for slot in 5..8 {
        admit(
            &table,
            &partition,
            slot,
            &[4, 5, 8],
            Source::Generated,
            false,
        );
    }
    let offer = a.propose(&ctx, budget(4)).unwrap().unwrap();
    assert_eq!(offer.tokens, [6, 7]);
    assert_eq!(offer.q, [DraftMass::Point(6), DraftMass::Point(7)]);
    assert_eq!(offer.confidence, [0.5, 0.5]);
    assert_eq!(
        offer.sources,
        [Some(SourceSpan { end: 25, ..span }), Some(span)]
    );
    let mut changed = context(10, &h, 9);
    assert!(matches!(
        a.propose(&changed, budget(4)),
        Err(DraftError::StaleRoot)
    ));
    changed.pending = ctx.pending;
    changed.eligible = Some(&|prefix, id| prefix.is_empty() && id != 6);
    assert_eq!(a.propose(&changed, budget(4)).unwrap().unwrap().tokens, [8]);
}

#[test]
fn online_commits_do_not_admit_and_feedback_is_censored_and_decays() {
    let (p, table) = fixture();
    let h = tokens(&[2, 3], Source::Prompt);
    for slot in 1..=2 {
        let pending_only = context(slot, &[], 2);
        let mut a = table.attach(&p, &pending_only).unwrap();
        advance(
            &mut a,
            &tokens(&[2, 3, 4, 5, 6], Source::Generated),
            &[3, 4, 5, 6],
            None,
        )
        .unwrap();
    }
    let ctx = context(3, &h, 4);
    let mut a = table.attach(&p, &ctx).unwrap();
    assert!(a.propose(&ctx, budget(3)).unwrap().is_none());
    for slot in 1..=2 {
        admit(
            &table,
            &p,
            slot,
            &[2, 3, 4, 5, 6, 7],
            Source::Generated,
            false,
        );
    }
    let offer = a.propose(&ctx, budget(3)).unwrap().unwrap();
    assert_eq!(offer.tokens, [5, 6, 7]);
    let mut f = DraftFeedback {
        offer: offer.id,
        reached: 2,
        matched: 1,
        looped: false,
    };
    assert_eq!(
        advance(
            &mut a,
            &tokens(&[4, 8], Source::Generated),
            &[5, 70],
            Some(f)
        ),
        Err(DraftError::InvalidFeedback)
    );
    advance(
        &mut a,
        &tokens(&[4, 5], Source::Generated),
        &[5, 70],
        Some(f),
    )
    .unwrap();
    {
        let state = table.lock().unwrap();
        assert_eq!(
            state.entries[&vec![2, 3, 4]].branches[0].confidence(state.clock),
            2.0 / 3.0
        );
        assert_eq!(
            state.entries[&vec![2, 3, 4, 5]].branches[0].confidence(state.clock),
            1.0 / 3.0
        );
        assert_eq!(
            state.entries[&vec![2, 3, 4, 5, 6]].branches[0].confidence(state.clock),
            0.5
        );
    }
    let bctx = context(4, &h, 4);
    let mut b = table.attach(&p, &bctx).unwrap();
    let offer = b.propose(&bctx, budget(1)).unwrap().unwrap();
    assert!((offer.confidence[0] - 2.0 / 3.0).abs() < 1e-6);
    f = DraftFeedback {
        offer: offer.id,
        reached: 1,
        matched: 1,
        looped: true,
    };
    advance(&mut b, &tokens(&[4, 5], Source::Generated), &[5], Some(f)).unwrap();
    let state = table.lock().unwrap();
    assert_eq!(state.entries[&vec![2, 3, 4]].branches[0].miss, 1.0);
    drop(state);
    let rejecting_history = tokens(&[2, 3, 4], Source::Prompt);
    let rejecting_ctx = context(6, &rejecting_history, 5);
    let mut retry = table.attach(&p, &rejecting_ctx).unwrap();
    assert!(retry.propose(&rejecting_ctx, budget(1)).unwrap().is_none());
    let clock_ctx = context(5, &[], 1);
    let mut clock_slot = table.attach(&p, &clock_ctx).unwrap();
    let ids = vec![1; HALF_LIFE as usize];
    advance(
        &mut clock_slot,
        &tokens(&ids, Source::Generated),
        &ids,
        None,
    )
    .unwrap();
    let recovered = retry.propose(&rejecting_ctx, budget(1)).unwrap().unwrap();
    assert_eq!(recovered.tokens, [6]);
    assert!((recovered.confidence[0] - 0.4).abs() < 1e-4);
}

#[test]
fn purge_invalidates_two_live_offers_and_preserves_prompt_tool() {
    let (p, table) = fixture();
    let ids = &[2, 3, 4, 5, 6];
    let removed = admit(&table, &p, 1, ids, Source::Generated, false);
    admit(&table, &p, 2, ids, Source::Generated, false);
    let h = tokens(&[2, 3], Source::Prompt);
    let ctx_a = context(10, &h, 4);
    let ctx_b = context(11, &h, 4);
    let mut a = table.attach(&p, &ctx_a).unwrap();
    let mut b = table.attach(&p, &ctx_b).unwrap();
    let oa = a.propose(&ctx_a, budget(2)).unwrap().unwrap();
    let ob = b.propose(&ctx_b, budget(2)).unwrap().unwrap();
    let purge = SourceSpan {
        start: 22,
        end: 23,
        ..removed
    };
    // Same slot, generation and coordinates as the generated source;
    // distinct continuations keep the source votes independent.
    let prompt = admit(&table, &p, 1, &[2, 3, 4, 8, 9], Source::Prompt, false);
    let tool = admit(&table, &p, 1, &[2, 3, 4, 9, 8], Source::Tool, false);
    a.validate_offer(&ctx_a, &oa).unwrap();
    b.validate_offer(&ctx_b, &ob).unwrap();
    table.purge(&p, purge).unwrap();
    assert_eq!(
        a.validate_offer(&ctx_a, &oa),
        Err(DraftError::InvalidProposal)
    );
    assert_eq!(
        b.validate_offer(&ctx_b, &ob),
        Err(DraftError::InvalidProposal)
    );
    admit(&table, &p, 1, ids, Source::Generated, false);
    for (drafter, id) in [(&mut a, oa.id), (&mut b, ob.id)] {
        advance(
            drafter,
            &tokens(&[4, 5], Source::Generated),
            &[5],
            Some(DraftFeedback {
                offer: id,
                reached: 1,
                matched: 1,
                looped: false,
            }),
        )
        .unwrap();
    }
    let state = table.lock().unwrap();
    let branch = &state.entries[&vec![2, 3, 4]].branches[0];
    assert_eq!(branch.hit, 0.0);
    assert_eq!(branch.miss, 0.0);
    assert_eq!(branch.sources.len(), 1);
    let branches = &state.entries[&vec![2, 3, 4]].branches;
    for (next, span) in [(8, prompt), (9, tool)] {
        assert!(
            branches
                .iter()
                .any(|b| { b.next == next && b.sources.contains(&SourceSpan { end: 24, ..span }) })
        );
    }
    assert!(
        !state
            .entries
            .values()
            .flat_map(|e| &e.branches)
            .flat_map(|b| &b.sources)
            .any(|s| s.overlaps(purge))
    );
}

#[test]
fn tombstone_blocks_deeper_suffix_admission_and_stale_feedback_until_aged() {
    let (p, table) = fixture();
    let h = tokens(&[2, 3], Source::Prompt);
    let ctx = context(10, &h, 4);
    let mut a = table.attach(&p, &ctx).unwrap();
    for slot in 1..=2 {
        admit(
            &table,
            &p,
            slot,
            &[2, 3, 4, 5, 6, 7],
            Source::Generated,
            false,
        );
    }
    let stale = a.propose(&ctx, budget(3)).unwrap().unwrap();
    let key = vec![
        Normalized::Token(4),
        Normalized::Token(5),
        Normalized::Token(6),
    ];
    table.tombstone(&p, &[key], 2).unwrap();
    let bctx = context(11, &h, 4);
    let mut b = table.attach(&p, &bctx).unwrap();
    assert_eq!(b.propose(&bctx, budget(3)).unwrap().unwrap().tokens, [5]);
    for slot in 3..=4 {
        admit(&table, &p, slot, &[12, 3, 4, 5, 6, 13], Source::Tool, false);
    }
    {
        let state = table.lock().unwrap();
        assert!(!state.entries.contains_key(&vec![12, 3, 4, 5]));
    }
    advance(&mut b, &[bctx.pending], &[20], None).unwrap();
    advance(
        &mut a,
        &tokens(&[4, 5, 6, 7], Source::Generated),
        &[5, 6, 7],
        Some(DraftFeedback {
            offer: stale.id,
            reached: 3,
            matched: 3,
            looped: false,
        }),
    )
    .unwrap();
    let cctx = context(12, &h, 4);
    let mut c = table.attach(&p, &cctx).unwrap();
    let fresh = c.propose(&cctx, budget(3)).unwrap().unwrap();
    assert_eq!(fresh.tokens, [5, 6, 7]);
    assert_eq!(fresh.confidence, [0.5; 3]);
}

#[test]
fn junk_periodicity_fanout_and_negative_capacity_fail_closed() {
    let (p, table) = fixture();
    for slot in 1..=2 {
        admit(
            &table,
            &p,
            slot,
            &[2, 3, 0, 4, 5, 4, 5, 4, 5],
            Source::Tool,
            false,
        );
    }
    let state = table.lock().unwrap();
    assert!(
        state
            .entries
            .iter()
            .all(|(k, e)| !k.contains(&0) && e.branches.iter().all(|b| b.next != 0))
    );
    assert!(!state.entries.contains_key(&vec![4, 5, 4, 5, 4]));
    drop(state);
    for n in 0..=MAX_BRANCHES {
        for slot in [2 * n + 10, 2 * n + 11] {
            admit(
                &table,
                &p,
                slot as u64,
                &[2, 3, 50 + n as u32],
                Source::Tool,
                false,
            );
        }
    }
    let h = tokens(&[2], Source::Prompt);
    let ctx = context(3, &h, 3);
    let mut a = table.attach(&p, &ctx).unwrap();
    assert!(a.propose(&ctx, budget(1)).unwrap().is_none());
    let keys: Vec<_> = (0..=MAX_NEGATIVES)
        .map(|id| vec![Normalized::Class(id as u32)])
        .collect();
    table.tombstone(&p, &keys, 4).unwrap();
    let play = tokens(&[4], Source::Prompt);
    let ctx = context(4, &play, 5);
    let mut b = table.attach(&p, &ctx).unwrap();
    assert!(b.propose(&ctx, budget(1)).unwrap().is_none());
    admit(&table, &p, 33, &[60, 61, 62], Source::Generated, false);
    assert!(!table.lock().unwrap().entries.contains_key(&vec![60, 61]));
}
