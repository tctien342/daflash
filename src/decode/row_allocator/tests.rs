use super::*;
use crate::decode::drafter::{DraftFeedback, fixture_offer};
use cost::{Cell, SkipEvidence, Traffic};

fn root(id: u64) -> DraftRoot {
    DraftRoot {
        slot_id: id,
        generation: 1,
        consumed_position: 0,
    }
}

fn offer(id: u64, confidence: &[f32]) -> DraftProposal {
    fixture_offer(root(id), confidence)
}

fn slot<'a>(p: &'a DraftProposal, a: &'a Acceptance) -> Slot<'a> {
    Slot {
        root: p.root,
        max_rows: p.tokens.len() + 1,
        proposal: Some((p, a)),
        terminal: None,
    }
}

fn cell(layout: Layout, rows: usize, base_ms: f64) -> Cell {
    Cell {
        layout,
        rows,
        base_ms,
        per_union_ms: 0.,
        per_miss_ms: 0.,
    }
}

fn zero(_: Batch<'_>) -> Option<Forecast> {
    Some(Forecast::default())
}
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-9, "{x} vs {y}");
}

#[test]
fn beta_is_conditional_does_not_learn_censored_tail_or_use_confidence_as_mass() {
    let offer = offer(1, &[0.8, 0.5, 0.5]);
    let mut a = Acceptance::new(DrafterId::Suffix);
    let sample = |reached, matched, looped| DraftFeedback {
        offer: offer.id,
        reached,
        matched,
        looped,
    };
    assert_eq!(
        a.observe(&offer, 1, sample(2, 1, false)),
        Err(Error::InvalidFeedback)
    );
    a.observe(&offer, 3, sample(2, 1, false)).unwrap();
    a.observe(&offer, 3, sample(1, 1, true)).unwrap();
    let mut p = [0.; 3];
    a.estimate(DrafterId::Suffix, &offer.confidence, &mut p)
        .unwrap();
    near(p[0], (f64::from(0.8f32) * 4. + 1.) / 6.);
    near(p[1], 2. / 5.);
    near(p[2], 0.5);
    let v = Prepared::build(slot(&offer, &a), 4).unwrap();
    near(v.values[3].matched, p[0] + p[0] * p[1] + p[0] * p[1] * p[2]);
}

#[test]
fn reached_misses_change_depth_on_the_same_offer_and_cost() {
    let x = offer(1, &[0.5]);
    let mut a = Acceptance::new(DrafterId::Suffix);
    let table = CostTable::new([cell(Layout::Solo, 1, 10.), cell(Layout::Solo, 2, 13.)]).unwrap();
    let rows = |a: &Acceptance| {
        allocate(&[slot(&x, a)], Policy::default(), &table, zero)
            .unwrap()
            .rows
    };
    assert_eq!(rows(&a), 2);
    a.observe(
        &x,
        1,
        DraftFeedback {
            offer: x.id,
            reached: 1,
            matched: 0,
            looped: false,
        },
    )
    .unwrap();
    assert_eq!(rows(&a), 2);
    // Same root, confidence and geometry; only the settled evidence changes.
    // The direct posterior update models another independently settled miss.
    a.record(1, 1, 0, false).unwrap();
    a.record(1, 1, 0, false).unwrap();
    assert_eq!(rows(&a), 1);
}

// Independent first-rejection enumeration, not the allocator's cumulative
// survival expression. Output counts differ from matched IDs at known EOS.
fn outcomes(p: &[f32], k: usize, term: Option<Terminal>) -> (f64, f64) {
    let mut matched = 0.;
    let mut committed = 0.;
    let mut reach = 1.;
    for (i, &q) in p[..k].iter().enumerate() {
        let q = f64::from(q);
        matched += reach * (1. - q) * i as f64;
        committed += reach * (1. - q) * (i + 1) as f64;
        reach *= q;
    }
    let all = match term.filter(|t| t.depth == k) {
        None => k + 1,
        Some(t) => k - usize::from(!t.output),
    };
    (matched + k as f64 * reach, committed + all as f64 * reach)
}

#[test]
fn mixed_optimum_matches_outcome_oracle_with_known_nonoutput_terminal() {
    let a = Acceptance::new(DrafterId::Suffix);
    let x = offer(1, &[0.75, 0.5, 0.6]);
    let y = offer(2, &[0.8, 0.9, 0.7]);
    let terminal = Some(Terminal {
        depth: 1,
        output: false,
    });
    let xs = Slot {
        terminal,
        ..slot(&x, &a)
    };
    let ys = slot(&y, &a);
    let cost = |j: usize, k: usize| {
        if j == 0 && k == 0 {
            10.
        } else {
            10. + ((j + k) as f64).powi(2) * 0.45
        }
    };
    let tab = CostTable::new([
        cell(Layout::Distinct, 2, cost(0, 0)),
        cell(Layout::Ragged, 3, cost(0, 1)),
        cell(Layout::Ragged, 4, cost(1, 1)),
        cell(Layout::Ragged, 5, cost(1, 2)),
    ])
    .unwrap();
    let mut oracle = (0., [0, 0]);
    for j in 0..=1 {
        for k in 0..=3 {
            let value = outcomes(&x.confidence, j, terminal).1 + outcomes(&y.confidence, k, None).1;
            let rate = value / cost(j, k);
            if rate > oracle.0 {
                oracle = (rate, [j, k]);
            }
        }
    }
    let plan = allocate(
        &[xs, ys],
        Policy {
            initial_rows: 5,
            ..Policy::default()
        },
        &tab,
        zero,
    )
    .unwrap();
    assert_eq!(
        plan.choices.iter().map(|c| c.k).collect::<Vec<_>>(),
        oracle.1
    );
    near(plan.expected_committed / plan.expected_ms, oracle.0);
    let eos = Prepared::build(xs, 8).unwrap();
    near(eos.values[1].matched, 0.75);
    near(eos.values[1].committed, 0.25);
    let eos_counts = Prepared::build(
        Slot {
            terminal: Some(Terminal {
                depth: 1,
                output: true,
            }),
            ..xs
        },
        8,
    )
    .unwrap();
    near(eos_counts.values[1].committed, 1.0);
    assert_eq!(plan.choices[1].offer, Some(y.id));
}

#[test]
fn wide_charges_entire_tile_and_only_issues_after_prior_acceptance() {
    let a = Acceptance::new(DrafterId::Suffix);
    let x = offer(1, &[0.9; 15]);
    let tab = CostTable::new([
        cell(Layout::Solo, 1, 16.),
        cell(Layout::Tile, 8, 5.),
        cell(Layout::Tile, 16, 25.),
    ])
    .unwrap();
    let policy = Policy {
        initial_rows: 16,
        wide: true,
        ..Policy::default()
    };
    let plan = allocate(&[slot(&x, &a)], policy, &tab, |batch| {
        // Tiny synthetic late-tile cost makes the two-tile regime win.
        Some(Forecast {
            extra_ms: if batch.rows == 8 && batch.spans[0].first_row == 0 {
                9.
            } else {
                0.
            },
            ..Forecast::default()
        })
    })
    .unwrap();
    assert_eq!(plan.rows, 16);
    let first = plan.next_tile(0, 0, false).unwrap();
    assert_eq!(first.rows, 8);
    assert!(plan.next_tile(1, 7, false).is_none());
    assert!(plan.next_tile(1, 8, true).is_none());
    let second = plan.next_tile(1, 8, false).unwrap();
    let reaches = f64::from(0.9f32).powi(8);
    near(second.issue_probability, reaches);
    near(
        plan.expected_ms,
        first.charge.ms + reaches * second.charge.ms,
    );
    near(plan.expected_issued_rows, 8. + reaches * 8.);
    near(plan.expected_committed, outcomes(&x.confidence, 15, None).1);
    assert!(plan.next_tile(2, 16, false).is_none());
    assert_eq!(
        allocate(
            &[slot(&x, &a)],
            Policy {
                wide: false,
                ..policy
            },
            &tab,
            zero
        )
        .unwrap()
        .rows,
        1
    );
}

#[test]
fn pro06_hook_reranks_cost_and_never_bypasses_hard_cap() {
    let a = Acceptance::new(DrafterId::Suffix);
    let x = offer(1, &[0.95; 15]);
    let tab = CostTable::new((1..=16).map(|rows| Cell {
        per_miss_ms: 3.,
        ..cell(Layout::Solo, rows, 6. + 0.1 * rows as f64)
    }))
    .unwrap();
    let full = Traffic {
        union: 20,
        misses: 8,
    };
    let valid = SkipEvidence {
        remaining: Traffic {
            union: 12,
            misses: 0,
        },
        all_users_tail: true,
        true_miss_only: true,
        alternatives_checked: true,
        singular_owner: true,
        weights_and_guards_pass: true,
        increased_k: false,
    };
    let make = |proof| {
        Some(Forecast {
            full,
            skip: Some(proof),
            extra_ms: 0.,
        })
    };
    let policy = Policy {
        qualified_skip: true,
        quality: Quality::Performance,
        hard_rows: 12,
        ..Policy::default()
    };
    let out = allocate(&[slot(&x, &a)], policy, &tab, |_| make(valid)).unwrap();
    assert_eq!(out.rows, 12);
    assert!(
        matches!(out.regime, Regime::Narrow { charge, .. } if charge.full == full && charge.effective == valid.remaining)
    );
    for (p, proof) in [
        (
            Policy {
                quality: Quality::Lossless,
                ..policy
            },
            valid,
        ),
        (
            Policy {
                qualified_skip: false,
                ..policy
            },
            valid,
        ),
        (
            policy,
            SkipEvidence {
                all_users_tail: false,
                ..valid
            },
        ),
        (
            policy,
            SkipEvidence {
                increased_k: true,
                ..valid
            },
        ),
        (
            policy,
            SkipEvidence {
                remaining: Traffic {
                    union: 11,
                    misses: 0,
                },
                ..valid
            },
        ),
    ] {
        let out = allocate(&[slot(&x, &a)], p, &tab, |_| make(proof)).unwrap();
        assert_eq!(out.rows, 8);
        assert!(
            matches!(out.regime, Regime::Narrow { charge, .. } if charge.full == charge.effective && !charge.skipped)
        );
    }
}

#[test]
fn invalid_admission_and_missing_exact_geometry_do_not_produce_plans() {
    let a = Acceptance::new(DrafterId::Suffix);
    let mut x = offer(1, &[0.7; 5]);
    let tab = CostTable::new([cell(Layout::Solo, 1, 9.), cell(Layout::Solo, 4, 10.)]).unwrap();
    let p = Policy::default();
    let admitted = slot(&x, &a);
    assert_eq!(
        allocate(&[admitted, admitted], p, &tab, zero),
        Err(Error::InvalidSlot)
    );
    assert_eq!(
        allocate(
            &[
                admitted,
                Slot {
                    root: root(2),
                    proposal: None,
                    ..admitted
                }
            ],
            p,
            &tab,
            zero
        ),
        Err(Error::Unsupported)
    );
    assert_eq!(
        allocate(&[admitted; 9], p, &tab, zero),
        Err(Error::Capacity)
    );
    assert_eq!(
        allocate(&[admitted], Policy { hard_rows: 17, ..p }, &tab, zero),
        Err(Error::Capacity)
    );
    assert_eq!(
        allocate(
            &[Slot {
                root: root(2),
                ..admitted
            }],
            p,
            &tab,
            zero
        ),
        Err(Error::InvalidOffer)
    );
    assert_eq!(
        allocate(
            &[Slot {
                max_rows: 2,
                ..admitted
            }],
            p,
            &tab,
            zero
        )
        .unwrap()
        .rows,
        1
    );
    assert_eq!(allocate(&[admitted], p, &tab, zero).unwrap().rows, 4);
    x.q[0] = DraftMass::Full(vec![0.5, 0.5].into_boxed_slice());
    assert_eq!(
        allocate(&[slot(&x, &a)], p, &tab, zero),
        Err(Error::InvalidOffer)
    );
    assert!(matches!(
        CostTable::new([cell(Layout::Tile, 7, 10.)]),
        Err(Error::Cost)
    ));
}
