use super::*;

mod cpu;

fn window(vocab: usize, bound: usize) -> Window<'static> {
    Window {
        vocab,
        limits: Limits {
            context: bound,
            output: bound,
            credit: bound,
            phase: bound,
        },
        eos: &[],
        phase_boundary: None,
    }
}

fn greedy_row(logits: &[f32]) -> GreedyRow<'_> {
    GreedyRow {
        logits,
        allowed: None,
    }
}

fn greedy_proposal(id: u32, logits: &[f32]) -> Proposal<GreedyRow<'_>> {
    Proposal {
        id,
        row: greedy_row(logits),
    }
}

fn sampled<'a>(
    id: u32,
    p: &'a [f64],
    q: &'a [f64],
    accept_draw: f64,
    residual_draw: f64,
) -> Proposal<SampledRow<'a>> {
    Proposal {
        id,
        row: SampledRow {
            p,
            q,
            accept_draw,
            residual_draw,
        },
    }
}

fn candidate(accepted: usize, extra: Option<Extra>, stop: Option<Stop>) -> Candidate {
    Candidate {
        accepted,
        extra,
        stop,
    }
}

#[test]
fn greedy_masks_and_chooses_first_max_including_signed_zero() {
    let draft = [
        Proposal {
            id: 1,
            row: GreedyRow {
                logits: &[20.0, -3.0, -3.0],
                allowed: Some(&[false, true, true]),
            },
        },
        greedy_proposal(1, &[-0.0, 0.0, -1.0]),
    ];
    assert_eq!(
        verify_greedy(window(3, 3), &draft, None),
        Ok(candidate(1, Some(Extra::Correction(0)), None))
    );
    // Exactly equal values above tie; one representable step above does not.
    let near = f32::from_bits(1.0_f32.to_bits() + 1);
    assert_eq!(
        verify_greedy(
            window(3, 1),
            &[greedy_proposal(1, &[1.0, near, -1.0])],
            None
        ),
        Ok(candidate(1, None, None))
    );
}

#[test]
fn exact_sampled_boundaries_and_correction_depths() {
    let p = &[0.0, 2.0, 2.0, 6.0, 0.0];
    let q = &[0.0, 7.0, 0.0, 0.0, 0.0];
    let w = window(5, 4);
    for depth in 0..3 {
        let mut draft = [sampled(1, p, q, 0.0, 0.0); 3];
        // Just below p(1)/q(1) = 0.2 accepts. Equality rejects.
        draft[..depth].fill(sampled(1, p, q, 0.2_f64.next_down(), 0.0));
        // The residual has a CDF boundary at 0.25; equality selects ID 3.
        for (draw, want) in [
            (0.0, 2),
            (0.25_f64.next_down(), 2),
            (0.25, 3),
            (1.0_f64.next_down(), 3),
        ] {
            draft[depth] = sampled(1, p, q, 0.2, draw);
            assert_eq!(
                verify_sampled(w, &draft, None),
                Ok(candidate(depth, Some(Extra::Correction(want)), None)),
            );
        }
    }
    // With a zero target mass, even acceptance draw zero must reject.
    assert_eq!(
        verify_sampled(w, &[sampled(1, &[0., 0., 1., 0., 0.], q, 0., 0.)], None),
        Ok(candidate(0, Some(Extra::Correction(2)), None))
    );
}

#[test]
fn masked_sampled_target_and_draft_support() {
    // DEC-03: ID 2 is allowed on both sides at the first position.
    let first = &[0., 0., 1., 0., 0., 0., 0.];
    let prefix = sampled(2, first, first, 0., 0.);

    // After ID 2, the target masks it out but the actual draft still has
    // mass there. Independently normalized p/16 and q/32 give p(1)/q(1)
    // = 1/2. The positive residual has equal mass on IDs 3 (shared
    // support) and 5 (target only), with a masked hole at ID 4.
    let p = &[0., 2., 0., 8., 0., 6., 0.];
    let q = &[8., 8., 12., 4., 0., 0., 0.];
    let w = window(7, 2);
    let half = 0.5_f64;
    assert_eq!(
        verify_sampled(w, &[prefix, sampled(1, p, q, half.next_down(), 0.)], None),
        Ok(candidate(2, None, None))
    );
    for (id, reject_at) in [(1, half), (2, 0.)] {
        for (draw, correction) in [(half.next_down(), 3), (half, 5)] {
            assert_eq!(
                verify_sampled(w, &[prefix, sampled(id, p, q, reject_at, draw)], None),
                Ok(candidate(1, Some(Extra::Correction(correction)), None)),
                "proposal {id}, residual draw {draw}"
            );
        }
    }
}

#[test]
fn large_finite_masses_keep_the_near_one_acceptance_cutoff() {
    let near_one = 1.0_f64.next_down();
    let scale = (f64::MAX / 2.0).next_up();
    let p = &[scale * near_one, scale * (1.0 - near_one)];
    let q = &[f64::MAX, 0.];
    let w = window(2, 1);
    assert_eq!(
        verify_sampled(w, &[sampled(0, p, q, near_one.next_down(), 0.)], None),
        Ok(candidate(1, None, None))
    );
    assert_eq!(
        verify_sampled(w, &[sampled(0, p, q, near_one, 0.)], None),
        Ok(candidate(0, Some(Extra::Correction(1)), None))
    );
}

#[test]
fn enumerated_integer_ticket_oracle_recovers_target_mass() {
    // Separate integer ticket bags define the actual post-mask q and the
    // target-only p. No verifier normalizer, sampler or residual is used to
    // determine expected counts (within each block of 8 * 9 draw pairs).
    let target = [1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4];
    let draft = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];
    let target_only = target.map(|x| x as usize);
    // Deliberately different input mass totals. Correctness needs normalization
    // before computing acceptance *and* the residual.
    let p = [0., 9., 21., 12., 6., 0.];
    let q = [20., 40., 20., 0., 0., 0.];
    let (mut accepted, mut corrected, mut want) = ([0; 6], [0; 6], [0; 6]);
    for id in target_only {
        want[id] += 8 * 9;
    }
    for id in draft {
        for a in 0..8 {
            for r in 0..9 {
                let row = sampled(
                    id,
                    &p,
                    &q,
                    (f64::from(a) + 0.5) / 8.,
                    (f64::from(r) + 0.5) / 9.,
                );
                // One position, so no bonus can hide a wrong one-step marginal.
                let result = verify_sampled(window(6, 1), &[row], None).unwrap();
                match result {
                    Candidate {
                        accepted: 1,
                        extra: None,
                        stop: None,
                    } => accepted[id as usize] += 1,
                    Candidate {
                        accepted: 0,
                        extra: Some(Extra::Correction(id)),
                        stop: None,
                    } => {
                        corrected[id as usize] += 1;
                    }
                    unexpected => panic!("unexpected one-position result: {unexpected:?}"),
                }
            }
        }
    }
    assert_eq!(accepted, [0, 216, 288, 0, 0, 0]);
    assert_eq!(corrected, [0, 0, 216, 288, 144, 0]);
    assert_eq!(
        std::array::from_fn::<_, 6, _>(|i| accepted[i] + corrected[i]),
        want
    );
}

#[test]
fn all_pass_bonus_and_empty_draft_follow_target_only() {
    let w = window(4, 3);
    let q = &[0., 6., 0., 0.];
    let p = &[0., 1., 0., 0.];
    let all_pass = [sampled(1, p, q, 1.0_f64.next_down(), 0.); 2];
    let bonus_p = &[0., 2., 6., 0.];
    let mut counts = [0; 4];
    for k in 0..8 {
        let bonus = Some(SampledBonus {
            p: bonus_p,
            draw: (f64::from(k) + 0.5) / 8.,
        });
        let result = verify_sampled(w, &all_pass, bonus).unwrap();
        let Some(Extra::Bonus(id)) = result.extra else {
            panic!("missing bonus")
        };
        assert_eq!(result, candidate(2, Some(Extra::Bonus(id)), None));
        assert_eq!(
            verify_sampled(w, &[], bonus),
            Ok(candidate(0, Some(Extra::Bonus(id)), None))
        );
        counts[id as usize] += 1;
    }
    assert_eq!(counts, [0, 2, 6, 0]);
    assert_eq!(
        verify_sampled(w, &all_pass, None),
        Err(VerifyError::MissingBonus)
    );
    assert_eq!(
        verify_greedy(
            w,
            &[greedy_proposal(0, &[2., 1., 0., 0.])],
            Some(greedy_row(&[0., -2., 0., 0.]))
        ),
        Ok(candidate(1, Some(Extra::Bonus(0)), None))
    );
}

#[test]
fn each_envelope_limit_independently_bounds_proposals_correction_and_bonus() {
    let draft = [greedy_proposal(1, &[0., 1.]), greedy_proposal(1, &[0., 2.])];
    for axis in 0..4 {
        for bound in [0, 1] {
            let mut w = window(2, 3);
            let l = &mut w.limits;
            *[&mut l.context, &mut l.output, &mut l.credit, &mut l.phase][axis] = bound;
            // Reject overlong input before examining even the first decision row.
            assert_eq!(
                verify_greedy(w, &draft, Some(greedy_row(&[f32::NAN]))),
                Err(VerifyError::OverLimit)
            );
            assert_eq!(
                verify_greedy(w, &draft[..bound], Some(greedy_row(&[f32::NAN]))),
                Ok(candidate(bound, None, None))
            );
            if bound == 1 {
                assert_eq!(
                    verify_greedy(w, &[greedy_proposal(0, &[0., 1.])], None),
                    Ok(candidate(0, Some(Extra::Correction(1)), None))
                );
                assert_eq!(
                    verify_greedy(w, &[], Some(greedy_row(&[0., 1.]))),
                    Ok(candidate(0, Some(Extra::Bonus(1)), None))
                );
            }
        }
    }
}

#[test]
fn accepted_correction_and_bonus_stop_at_selected_eos_or_phase_token() {
    let p = &[0., 0., 1., 0.];
    let q_wrong = &[0., 1., 0., 0.];
    let q_right = &[0., 0., 5., 0.];
    let suffix = sampled(999, &[], &[], f64::NAN, f64::NAN);
    let never_bonus = Some(SampledBonus {
        p: &[],
        draw: f64::NAN,
    });
    for stop in [Stop::Eos, Stop::PhaseBoundary] {
        let mut w = window(4, 4);
        match stop {
            Stop::Eos => w.eos = &[3, 2],
            Stop::PhaseBoundary => w.phase_boundary = Some(2),
        }
        let prefix = sampled(0, &[1., 0., 0., 0.], &[3., 0., 0., 0.], 0., 0.);
        assert_eq!(
            verify_sampled(
                w,
                &[prefix, sampled(2, p, q_right, 0.5, 0.), suffix],
                never_bonus
            ),
            Ok(candidate(2, None, Some(stop)))
        );
        assert_eq!(
            verify_sampled(
                w,
                &[prefix, sampled(1, p, q_wrong, 0., 0.), suffix],
                never_bonus
            ),
            Ok(candidate(1, Some(Extra::Correction(2)), Some(stop)))
        );
        assert_eq!(
            verify_sampled(w, &[prefix], Some(SampledBonus { p, draw: 0. })),
            Ok(candidate(1, Some(Extra::Bonus(2)), Some(stop)))
        );
        // A merely drafted stop ID that loses verification must not terminate.
        assert_eq!(
            verify_sampled(
                w,
                &[sampled(2, q_wrong, q_right, 0., 0.), suffix],
                never_bonus
            ),
            Ok(candidate(0, Some(Extra::Correction(1)), None))
        );
    }
}

#[test]
fn malformed_late_rows_fail_without_returning_partial_candidates() {
    let w = window(3, 3);
    let p = &[1., 0., 2.];
    let q = &[2., 0., 1.];
    let valid = sampled(0, p, q, 0., 0.);
    let cases: &[(&[f64], VerifyError)] = &[
        (&[], VerifyError::Shape),
        (&[1., 2.], VerifyError::Shape),
        (&[1., 2., 3., 4.], VerifyError::Shape),
        (&[1., 0., f64::NAN], VerifyError::InvalidMass),
        (&[1., 0., f64::INFINITY], VerifyError::InvalidMass),
        (&[1., 0., f64::NEG_INFINITY], VerifyError::InvalidMass),
        (&[1., 0., -1.], VerifyError::InvalidMass),
        (&[0., -0., 0.], VerifyError::InvalidMass),
        (&[f64::MAX, 0., f64::MAX], VerifyError::InvalidMass),
        (&[f64::MAX, 0., f64::from_bits(1)], VerifyError::InvalidMass),
    ];
    for (bad, err) in cases {
        for row in [sampled(0, bad, q, 0., 0.), sampled(0, p, bad, 0., 0.)] {
            assert_eq!(
                verify_sampled(w, &[valid, row], None).as_ref().unwrap_err(),
                err,
                "bad mass {bad:?}",
            );
        }
        let bonus = SampledBonus { p: bad, draw: 0. };
        assert_eq!(
            verify_sampled(w, &[valid], Some(bonus))
                .as_ref()
                .unwrap_err(),
            err
        );
    }
    assert_eq!(
        verify_sampled(w, &[valid, sampled(1, p, q, 0., 0.)], None),
        Err(VerifyError::NoDraftSupport)
    );
    for sample in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -f64::EPSILON,
        1.,
        2.,
    ] {
        for row in [sampled(0, p, q, sample, 0.), sampled(0, p, q, 0., sample)] {
            assert_eq!(
                verify_sampled(w, &[valid, row], None),
                Err(VerifyError::InvalidSample)
            );
        }
        let bad_bonus = Some(SampledBonus { p, draw: sample });
        assert_eq!(
            verify_sampled(w, &[valid], bad_bonus),
            Err(VerifyError::InvalidSample)
        );
    }
    assert_eq!(
        verify_sampled(w, &[valid, sampled(3, p, q, 0., 0.)], None),
        Err(VerifyError::TokenOutOfVocab)
    );
}

#[test]
fn malformed_greedy_rows_and_window_headers_do_not_produce_candidates() {
    let valid = greedy_proposal(1, &[0., 1., 0.]);
    let w = window(3, 3);
    for (logits, allowed, error) in [
        (&[0., 1.][..], None, VerifyError::Shape),
        (&[0., 1., 1.][..], Some(&[true][..]), VerifyError::Shape),
        (
            &[f32::NAN, 1., 1.][..],
            Some(&[false, true, true][..]),
            VerifyError::InvalidLogit,
        ),
        (
            &[0., f32::INFINITY, 1.][..],
            None,
            VerifyError::InvalidLogit,
        ),
        (
            &[0., f32::NEG_INFINITY, 1.][..],
            None,
            VerifyError::InvalidLogit,
        ),
        (
            &[0., 1., 1.][..],
            Some(&[false; 3][..]),
            VerifyError::EmptyMask,
        ),
    ] {
        let row = GreedyRow { logits, allowed };
        assert_eq!(
            verify_greedy(w, &[valid, Proposal { id: 1, row }], None).unwrap_err(),
            error
        );
        assert_eq!(verify_greedy(w, &[valid], Some(row)).unwrap_err(), error);
    }
    assert_eq!(
        verify_greedy(window(0, 1), &[], None),
        Err(VerifyError::Shape)
    );
    for bad_header in [
        Window { eos: &[3], ..w },
        Window {
            phase_boundary: Some(3),
            ..w
        },
    ] {
        assert_eq!(
            verify_greedy(bad_header, &[valid], None),
            Err(VerifyError::TokenOutOfVocab)
        );
    }
}

#[test]
fn reordered_verifier_discards_cancelled_epoch() {
    // DEC-02/04/05: toy descriptors associate returned rows by owner and epoch.
    // They are not pool receipts; the slot still owns reservation and enqueue.
    use crate::slots::{SlotCancelled, SlotEvent, SlotPool, SlotReceiver, SlotWriter, SubmitError};
    use std::sync::mpsc::{RecvTimeoutError, sync_channel};
    use std::time::Duration;

    type Row = [f32; 4];
    const WAIT: Duration = Duration::from_secs(5);
    #[derive(Clone, Copy, Debug)]
    enum Request {
        A,
        B,
        C,
    }
    use Request::{A, B, C};

    fn target(request: Request, prefix: &[u32]) -> Row {
        match (request, prefix) {
            (A, [0, 2, 0]) => [0., 8., -2., 1.],
            (A, [0, 2, 0, 1]) => [1., 0., 9., -1.],
            (A, [0, 2, 0, 1, 2]) => [-4., 3., 0., 2.],
            (B, [3]) => [0., 1., 2., 8.],
            (B, [3, 3]) => [1., -1., 3., 0.],
            (C, [1]) => [9., 2., 1., 0.],
            (C, [1, 0]) => [4., 6., -3., 1.],
            _ => panic!("no target row at {request:?} {prefix:?}"),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Phase {
        Thinking,
        Answering,
    }
    use Phase::{Answering, Thinking};
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Delta {
        id: u32,
        position: u64,
        phase: Phase,
        successor: [u32; 4],
    }
    #[derive(Debug, PartialEq, Eq)]
    enum End {
        Length {
            prompt: usize,
            output: usize,
            total: usize,
        },
        Detached,
    }

    // The reference walks exact prefixes, never a draft, descriptor or slot.
    fn target_only(request: Request, prompt: &[u32], phases: &[Phase]) -> Vec<Delta> {
        let mut prefix = prompt.to_vec();
        phases
            .iter()
            .map(|&phase| {
                let row = target(request, &prefix);
                let (id, best) = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                assert_eq!(row.iter().filter(|x| *x == best).count(), 1);
                prefix.push(id as u32);
                Delta {
                    id: id as u32,
                    position: prefix.len() as u64,
                    phase,
                    successor: target(request, &prefix).map(f32::to_bits),
                }
            })
            .collect()
    }
    let want_a = target_only(A, &[0, 2, 0], &[Thinking, Answering]);
    let want_b = target_only(B, &[3], &[Answering]);
    let want_c = target_only(C, &[1], &[Answering]);
    assert_eq!(
        (want_a[0].id, want_a[1].id, want_b[0].id, want_c[0].id),
        (1, 2, 3, 0)
    );
    assert_eq!(
        (want_a[0].position, want_a[1].position, want_c[0].position),
        (4, 5, 2)
    );

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Grant {
        slot: usize,
        epoch: u64,
        ordinal: u64,
        revision: &'static str,
        position: u64,
    }
    let a = Grant {
        slot: 0,
        epoch: 1,
        ordinal: 1,
        revision: "Target/toy-target-r1",
        position: 3,
    };
    let b = Grant {
        slot: 1,
        position: 1,
        ..a
    };
    let c = Grant { epoch: 2, ..b };
    #[derive(Clone, Copy)]
    struct Span {
        grant: Grant,
        offset: usize,
        len: usize,
    }
    #[derive(Debug, PartialEq, Eq)]
    enum FixtureError {
        StaleOwner,
        WrongGrant,
        BadSpan,
        Decision(VerifyError),
        Cancelled,
    }

    fn check_grant(expected: Grant, returned: Grant) -> Result<(), FixtureError> {
        if (expected.slot, expected.epoch) != (returned.slot, returned.epoch) {
            return Err(FixtureError::StaleOwner);
        }
        if expected != returned {
            return Err(FixtureError::WrongGrant);
        }
        Ok(())
    }
    fn verify_span(
        expected: Grant,
        span: Span,
        flat: &[Row],
        draft: &[u32],
        boundary: Option<u32>,
    ) -> Result<Candidate, FixtureError> {
        check_grant(expected, span.grant)?;
        let end = span
            .offset
            .checked_add(span.len)
            .ok_or(FixtureError::BadSpan)?;
        let rows = flat
            .get(span.offset..end)
            .filter(|rows| rows.len() == draft.len())
            .ok_or(FixtureError::BadSpan)?;
        let proposals: Vec<_> = draft
            .iter()
            .zip(rows)
            .map(|(&id, row)| greedy_proposal(id, row))
            .collect();
        let w = Window {
            phase_boundary: boundary,
            ..window(4, draft.len())
        };
        verify_greedy(w, &proposals, None).map_err(FixtureError::Decision)
    }
    fn associate(
        expected: Grant,
        spans: &[Span],
        flat: &[Row],
        draft: &[u32],
        boundary: Option<u32>,
    ) -> Result<Candidate, FixtureError> {
        let span = spans
            .iter()
            .find(|s| s.grant.slot == expected.slot)
            .ok_or(FixtureError::StaleOwner)?;
        verify_span(expected, *span, flat, draft, boundary)
    }
    fn selected(draft: &[u32], decision: Candidate) -> Vec<u32> {
        draft[..decision.accepted]
            .iter()
            .copied()
            .chain(decision.extra.map(|extra| match extra {
                Extra::Correction(id) | Extra::Bonus(id) => id,
            }))
            .collect()
    }

    let (a3, a4, b1) = (
        target(A, &[0, 2, 0]),
        target(A, &[0, 2, 0, 1]),
        target(B, &[3]),
    );
    let a_span = Span {
        grant: a,
        offset: 0,
        len: 2,
    };
    let b_span = Span {
        grant: b,
        offset: 0,
        len: 1,
    };
    let forward = [
        a_span,
        Span {
            offset: 2,
            ..b_span
        },
    ];
    let reverse = [
        b_span,
        Span {
            offset: 1,
            ..a_span
        },
    ];
    let reverse_rows = [b1, a3, a4];
    let a_decision = candidate(1, Some(Extra::Correction(2)), Some(Stop::PhaseBoundary));
    let b_decision = candidate(1, None, None);
    for (spans, rows) in [(&forward, [a3, a4, b1]), (&reverse, reverse_rows)] {
        assert_eq!(associate(a, spans, &rows, &[1, 0], Some(2)), Ok(a_decision));
        assert_eq!(associate(b, spans, &rows, &[3], None), Ok(b_decision));
    }
    assert_eq!(
        verify_span(a, reverse[0], &reverse_rows, &[1, 0], Some(2)),
        Err(FixtureError::StaleOwner)
    );
    assert_eq!(
        verify_span(b, reverse[1], &reverse_rows, &[3], None),
        Err(FixtureError::StaleOwner)
    );
    assert_eq!(
        verify_span(
            a,
            Span {
                len: 1,
                ..reverse[1]
            },
            &reverse_rows,
            &[1, 0],
            Some(2)
        ),
        Err(FixtureError::BadSpan)
    );
    for wrong in [
        Grant { position: 4, ..a },
        Grant {
            revision: "Target/toy-target-r2",
            ..a
        },
    ] {
        assert_eq!(
            verify_span(
                a,
                Span {
                    grant: wrong,
                    ..reverse[1]
                },
                &[],
                &[1, 0],
                Some(2)
            ),
            Err(FixtureError::WrongGrant)
        );
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Frontier {
        prefix: Vec<u32>,
        phase: Phase,
        materializations: usize,
        enqueue_calls: usize,
        committed: usize,
    }
    impl Frontier {
        fn new(prefix: &[u32], phase: Phase) -> Self {
            Self {
                prefix: prefix.to_vec(),
                phase,
                materializations: 0,
                enqueue_calls: 0,
                committed: 0,
            }
        }
        fn emit(
            &mut self,
            slot: &mut SlotWriter<Delta, End>,
            expected: Grant,
            returned: Grant,
            request: Request,
            ids: &[u32],
            boundary: Option<u32>,
        ) -> Result<(), FixtureError> {
            check_grant(expected, returned)?;
            for &id in ids {
                self.materializations += 1;
                let (prefix, delta) = slot
                    .step(|| {
                        let phase = if boundary == Some(id) {
                            Answering
                        } else {
                            self.phase
                        };
                        let mut prefix = self.prefix.clone();
                        prefix.push(id);
                        let delta = Delta {
                            id,
                            position: prefix.len() as u64,
                            phase,
                            successor: target(request, &prefix).map(f32::to_bits),
                        };
                        (prefix, delta)
                    })
                    .map_err(|SlotCancelled| FixtureError::Cancelled)?;
                self.enqueue_calls += 1;
                slot.commit(delta)
                    .map_err(|SlotCancelled| FixtureError::Cancelled)?;
                (self.prefix, self.phase) = (prefix, delta.phase);
                self.committed += 1;
            }
            Ok(())
        }
        fn end(&self) -> End {
            End::Length {
                prompt: self.prefix.len() - self.committed,
                output: self.committed,
                total: self.prefix.len(),
            }
        }
    }
    fn deliver(rx: &mut SlotReceiver<Delta, End>, event: SlotEvent<Delta, End>) {
        assert_eq!(rx.recv_timeout(WAIT), Ok(event));
        rx.ack();
    }

    let mut pool = SlotPool::new(2, 1);
    let reuse = pool.observe_reuse();
    // Controller-owned senders drop before the pool joins on unwind. Each
    // signal is sent once with try_send and every worker gate has a deadline.
    let (start_a, wait_a) = sync_channel(1);
    let (finish_a, wait_a_finish) = sync_channel(1);
    let (b_ready, observe_b) = sync_channel(1);
    let (release_b, wait_b_release) = sync_channel(1);
    let (b_done, observe_b_done) = sync_channel(1);
    let mut a_rx = pool
        .try_submit(move |slot| {
            wait_a.recv_timeout(WAIT).unwrap();
            let chosen = slot
                .step(|| associate(a, &reverse, &reverse_rows, &[1, 0], Some(2)))
                .unwrap()
                .unwrap();
            assert_eq!(chosen, a_decision);
            let ids = selected(&[1, 0], chosen);
            let mut progress = Frontier::new(&[0, 2, 0], Thinking);
            progress.emit(slot, a, a, A, &ids[..1], Some(2)).unwrap();
            wait_a_finish.recv_timeout(WAIT).unwrap();
            progress.emit(slot, a, a, A, &ids[1..], Some(2)).unwrap();
            progress.end()
        })
        .unwrap();
    let mut b_rx = pool
        .try_submit(move |slot| {
            let mut progress = Frontier::new(&[3], Answering);
            let retired = slot.step(|| {
                let chosen = associate(b, &reverse, &reverse_rows, &[3], None).unwrap();
                b_ready.try_send(chosen).unwrap();
                wait_b_release.recv_timeout(WAIT).unwrap();
                chosen
            });
            if let Ok(chosen) = &retired {
                progress
                    .emit(slot, b, b, B, &selected(&[3], *chosen), None)
                    .unwrap();
            }
            b_done.try_send((retired, progress)).unwrap();
            End::Detached
        })
        .unwrap();

    assert_eq!(observe_b.recv_timeout(WAIT), Ok(b_decision));
    let before = reuse.revision().unwrap();
    b_rx.cancel();
    assert_eq!(b_rx.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    assert!(matches!(
        pool.try_submit(|_| End::Detached),
        Err(SubmitError::Full)
    ));
    start_a.try_send(()).unwrap();
    deliver(&mut a_rx, SlotEvent::Delta(want_a[0]));
    assert_eq!(reuse.revision(), Some(before));
    release_b.try_send(()).unwrap();
    let (retired, progress) = observe_b_done.recv_timeout(WAIT).unwrap();
    assert_eq!(retired, Err(SlotCancelled));
    assert_eq!(progress, Frontier::new(&[3], Answering));
    assert!(reuse.wait_after(before, WAIT).is_some());

    // A is still occupied. C can only have claimed the slot released by B.
    // Replay a copy of the old descriptor, never its old row buffer or Step.
    let mut c_rx = pool
        .try_submit(move |slot| {
            let c_span = Span { grant: c, ..b_span };
            let chosen = slot
                .step(|| {
                    assert_eq!(
                        associate(c, &[b_span], &[], &[2], None),
                        Err(FixtureError::StaleOwner)
                    );
                    associate(c, &[c_span], &[target(C, &[1])], &[2], None).unwrap()
                })
                .unwrap();
            assert_eq!(chosen, candidate(0, Some(Extra::Correction(0)), None));
            let mut progress = Frontier::new(&[1], Answering);
            let ids = selected(&[2], chosen);
            // No real grant is in flight now. Even with credit, a stale descriptor
            // cannot reach the materializer or call SlotWriter::commit.
            assert_eq!(
                progress.emit(slot, c, b_span.grant, C, &ids, None),
                Err(FixtureError::StaleOwner)
            );
            assert_eq!(progress, Frontier::new(&[1], Answering));
            progress.emit(slot, c, c_span.grant, C, &ids, None).unwrap();
            progress.end()
        })
        .unwrap();
    deliver(&mut c_rx, SlotEvent::Delta(want_c[0]));
    deliver(
        &mut c_rx,
        SlotEvent::End(End::Length {
            prompt: 1,
            output: 1,
            total: 2,
        }),
    );
    assert_eq!(c_rx.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    assert_eq!(b_rx.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));

    finish_a.try_send(()).unwrap();
    deliver(&mut a_rx, SlotEvent::Delta(want_a[1]));
    deliver(
        &mut a_rx,
        SlotEvent::End(End::Length {
            prompt: 3,
            output: 2,
            total: 5,
        }),
    );
    assert_eq!(a_rx.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
}
