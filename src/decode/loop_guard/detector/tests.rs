use super::*;

fn token(i: usize) -> Atom {
    Atom::Token(i as u32)
}

#[test]
fn exact_periods_and_raw_thresholds() {
    for p in [1, 2, 7, 8, 64, 512] {
        let mut detector = Detector::new();
        let base = 37;
        let threshold = if p < 8 { 64 } else { (3 * p).max(96) };
        for i in 0..threshold {
            let reading = detector.push(base + i, token(i % p), "", false);
            if i + 1 < threshold {
                assert!(reading.hit.is_none(), "early hit for p={p} at {i}");
            } else {
                let hit = reading.hit.unwrap_or_else(|| panic!("missing p={p}"));
                let end = base + threshold;
                assert_eq!(hit.kind, Kind::Cycle);
                assert_eq!(hit.start..hit.end, base..end);
                assert_eq!(hit.period, p);
                assert_eq!(hit.repetitions, threshold / p);
                assert_eq!(hit.last_full, Some(end - p..end));
                assert_eq!(hit.confidence, 1.0);
            }
        }
    }
}

fn near_period(period: usize, changes: usize, length: usize) -> Option<Hit> {
    let mut detector = Detector::new();
    let mut hit = None;
    for i in 0..length {
        let offset = i % period;
        let block = i / period;
        let atom = if offset < changes && block != 0 {
            token(length + block * period + offset)
        } else {
            token(offset)
        };
        hit = detector.push(i, atom, "", false).hit.or(hit);
    }
    hit
}

#[test]
fn rounds_mismatch_budget_down_at_small_and_large_periods() {
    assert!(near_period(9, 1, 96).is_none());
    let hit = near_period(10, 1, 96).unwrap();
    assert_eq!((hit.period, hit.start, hit.end), (10, 0, 96));
    assert_eq!(near_period(512, 51, 1536).unwrap().period, 512);
    assert!(near_period(512, 52, 1536).is_none());
}

#[test]
fn near_cycles_accept_five_percent_but_not_fifteen() {
    let hit = near_period(80, 4, 240).unwrap();
    assert_eq!(hit.period, 80);
    assert_eq!(hit.confidence, 0.95);
    assert!(near_period(80, 12, 240).is_none());
}

#[test]
fn compares_aligned_blocks_when_errors_cluster_across_boundaries() {
    let mut detector = Detector::new();
    let mut hit = None;
    for i in 0..300 {
        let offset = i % 100;
        // The middle copy differs at the end, and the last copy retains those
        // changes but differs at the start. Each aligned comparison has ten
        // changes even though a straddling comparison can see twenty.
        let id = if (i >= 100 && offset >= 90) || (i >= 200 && offset < 10) {
            offset + 100
        } else {
            offset
        };
        hit = detector.push(i, token(id), "", false).hit;
    }
    let hit = hit.unwrap();
    assert_eq!((hit.period, hit.start, hit.end), (100, 0, 300));
    assert_eq!(hit.last_full, Some(200..300));
}

#[test]
fn candidate_precedes_confirmation_after_a_long_prefix() {
    let mut detector = Detector::new();
    let prefix = CYCLE_WINDOW + 27;
    for i in 0..prefix {
        let reading = detector.push(i, token(i + 100), "", false);
        assert!(reading.candidate.is_none() && reading.hit.is_none());
    }
    for i in 0..64 {
        let reading = detector.push(prefix + i, token(i % 7), "", false);
        if i == 15 {
            assert_eq!(reading.candidate, Some(7));
        }
        if i == 63 {
            let hit = reading.hit.unwrap();
            assert_eq!(hit.start..hit.end, prefix..prefix + 64);
        } else {
            assert!(reading.hit.is_none());
        }
    }
}

#[test]
fn exact_signatures_agree_after_rotated_restart() {
    // Repeated smallest atoms exercise rotation tie-breaking.
    let pattern = [0, 3, 0, 2, 5];
    let signature = |offset| {
        let mut detector = Detector::new();
        let mut reading = Reading::default();
        for i in 0..64 {
            reading = detector.push(i, token(pattern[(i + offset) % pattern.len()]), "", false);
        }
        reading.hit.unwrap().signature
    };
    assert_eq!(
        signature(0),
        vec![token(0), token(2), token(5), token(0), token(3)]
    );
    assert_eq!(signature(0), signature(3));
}

#[test]
fn whitespace_runs_keep_raw_length_and_rollback_boundaries() {
    let mut detector = Detector::new();
    for i in 0..64 {
        let reading = detector.push(500 + i, Atom::White, "\n", false);
        assert_eq!(reading.hit.is_some(), i == 63);
        if let Some(hit) = reading.hit {
            assert_eq!(hit.start..hit.end, 500..564);
            assert_eq!(hit.last_full, Some(563..564));
        }
    }
    let mut detector = Detector::new();
    let mut at = 100;
    for repeat in 0..20 {
        detector.push(at, token(10), "repeat", false);
        detector.push(at + 1, Atom::Digit, "123", false);
        let whitespace = 1 + repeat % 3;
        for i in 0..whitespace {
            let reading = detector.push(at + 2 + i, Atom::White, " ", false);
            if at + 3 + i >= 164 {
                let hit = reading.hit.unwrap();
                assert_eq!(hit.start..hit.end, 100..at + 3 + i);
                assert_eq!(hit.last_full, Some(at..at + 3 + i));
                assert_eq!(hit.period, 3 + i);
            }
        }
        at += 2 + whitespace;
    }
}

const UNIT: &str = "Review the current plan 12 before starting";

#[test]
fn sentence_detector_normalizes_without_token_periodicity() {
    let mut detector = Detector::new();
    let pieces = [
        ["  REVIEW the", " current  plan 1 before starting!"],
        ["Review the current", " plan 22 before starting\n"],
        ["Review the current plan", " 333 before starting?"],
        ["review the current plan 4444", " BEFORE starting。 "],
    ];
    for (i, piece) in pieces.into_iter().flatten().enumerate() {
        let reading = detector.push(90 + i, token(i), piece, false);
        assert_eq!(reading.candidate, (i == 7).then_some(2));
        if i == 7 {
            let hit = reading.hit.unwrap();
            assert_eq!(hit.kind, Kind::Sentence);
            assert_eq!(hit.repetitions, 4);
            assert_eq!((hit.start, hit.end, hit.period), (90, 98, 2));
            assert_eq!(hit.last_full, Some(96..98));
            assert_eq!(
                hit.signature,
                "review the current plan 0 before starting"
                    .chars()
                    .map(|c| Atom::Token(c as u32))
                    .collect::<Vec<_>>()
            );
        } else {
            assert!(reading.hit.is_none());
        }
    }
}

#[test]
fn sentence_density_window_and_mixed_boundary_tokens() {
    let mut detector = Detector::new();
    let text = format!("{UNIT}.");
    for i in 0..14 {
        detector.push(i, token(i), "unrelated text.", false);
    }
    for i in 14..20 {
        let reading = detector.push(i, token(i), &text, false);
        assert_eq!(reading.hit.is_some(), i == 19); // 6/20 is exactly 30%.
    }
    let mut detector = Detector::new();
    for i in 0..3 {
        detector.push(i, token(i), &text, false);
    }
    let mixed_text = format!("Other text. {UNIT}. Different text");
    let hit = detector.push(3, token(3), &mixed_text, false).hit.unwrap();
    assert_eq!(hit.kind, Kind::Sentence);
    assert_eq!(hit.last_full, None);

    let mut detector = Detector::new();
    for i in 0..3 {
        detector.push(i, token(i), &text, false);
    }
    for i in 3..1024 {
        detector.push(i, token(i), "Unrelated text.", false);
    }
    let reading = detector.push(1024, token(1024), &text, false);
    assert!(reading.hit.is_none());
    let entries = detector
        .sentence
        .units
        .get("review the current plan 0 before starting")
        .unwrap();
    assert_eq!(entries.spans.len(), 3); // Of the original three, raw token 0 expired.
}

#[test]
fn exempt_token_breaks_both_detectors() {
    let mut detector = Detector::new();
    let text = format!("{UNIT}.");
    for i in 0..60 {
        let piece = if i < 3 { text.as_str() } else { "" };
        assert!(detector.push(i, token(0), piece, false).hit.is_none());
    }
    let reading = detector.push(60, token(0), &text, true);
    assert!(reading.hit.is_none() && reading.candidate.is_none());
    for i in 61..125 {
        let piece = if i < 64 { text.as_str() } else { "" };
        let reading = detector.push(i, token(0), piece, false);
        assert_eq!(reading.hit.is_some(), i == 124);
    }
}
