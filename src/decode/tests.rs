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
