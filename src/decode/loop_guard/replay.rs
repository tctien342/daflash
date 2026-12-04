//! Opt-in local replay. The scorer emits counts only, not session or text IDs.
use super::tests::{templates, view};
use super::*;
use crate::decode::drafter::tombstone::WHITESPACE_CLASS;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
};

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReplayPhase {
    Thinking,
    Answer,
    ToolArguments,
}

impl From<ReplayPhase> for Phase {
    fn from(p: ReplayPhase) -> Self {
        match p {
            ReplayPhase::Thinking => Self::Thinking,
            ReplayPhase::Answer => Self::Answer,
            ReplayPhase::ToolArguments => Self::ToolArguments,
        }
    }
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mark {
    PromptCopy,
    ToolCopy,
    Code,
    Table,
    StructuredDistinct,
    GrammarRequired,
    RepeatOk,
}

impl From<Mark> for Exemption {
    fn from(m: Mark) -> Self {
        match m {
            Mark::PromptCopy => Self::PromptCopy,
            Mark::ToolCopy => Self::ToolCopy,
            Mark::Code => Self::Code,
            Mark::Table => Self::Table,
            Mark::StructuredDistinct => Self::StructuredDistinct,
            Mark::GrammarRequired => Self::GrammarRequired,
            Mark::RepeatOk => Self::RepeatOk,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Piece {
    phase: ReplayPhase,
    id: u32,
    text: String,
    #[serde(default)]
    exempt: Option<Mark>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Label {
    session: u64,
    /// Half-open token ranges independently annotated as loops. An empty
    /// list is an explicit negative, not a missing/unknown annotation.
    loops: Vec<[usize; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Labels {
    #[serde(default)]
    digit_ids: Vec<u32>,
    #[serde(default)]
    whitespace_ids: Vec<u32>,
    sessions: Vec<Label>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Session {
    session: u64,
    tokens: Vec<Piece>,
}

#[derive(Default, Debug)]
struct Counts {
    positives: usize,
    detected: usize,
    negatives: usize,
    false_positives: usize,
    unmatched_events: usize,
}

fn score(session: Session, label: Label, normalize: Normalizer, counts: &mut Counts) {
    assert!(session.session == label.session, "session/label mismatch");
    assert!(!session.tokens.is_empty(), "empty token stream");
    let mut slot = view(session.tokens[0].phase.into());
    slot.capacity = session.tokens.len();
    let mut guard = LoopGuard::attach(
        slot,
        Mode::Observe,
        templates(Visibility::Thinking),
        normalize,
    )
    .unwrap();
    let mut detected = vec![false; label.loops.len()];
    let mut last_end = 0;
    for &[start, end] in &label.loops {
        assert!(
            last_end <= start && start < end && end <= session.tokens.len(),
            "invalid or overlapping annotations"
        );
        last_end = end;
    }
    let mut false_alarm = false;
    for (i, token) in session.tokens.iter().enumerate() {
        if slot.phase != token.phase.into() {
            slot.phase = token.phase.into();
            guard.phase_boundary(slot, Stores::default()).unwrap();
        }
        slot.root.consumed_position = i + 1;
        let reading = guard
            .observe(
                slot,
                Committed {
                    id: token.id,
                    text: &token.text,
                    exemption: token.exempt.map(Into::into),
                },
                Stores::default(),
            )
            .unwrap();
        if reading.opened.is_some() {
            // Score detection time, not start localization. A near-cycle may
            // extend a few tokens into the preceding non-periodic prefix.
            if let Some((index, _)) = label
                .loops
                .iter()
                .enumerate()
                .find(|(_, [start, end])| (*start..*end).contains(&i))
            {
                detected[index] = true;
            } else {
                counts.unmatched_events += 1;
                false_alarm = true;
            }
        }
    }
    counts.positives += detected.len();
    counts.detected += detected.into_iter().filter(|hit| *hit).count();
    if label.loops.is_empty() {
        counts.negatives += 1;
        counts.false_positives += usize::from(false_alarm);
    }
}

#[test]
#[ignore = "explicitly set DAFLASH_LOOP_SESSIONS and DAFLASH_LOOP_LABELS to authorized local files"]
fn local_sessions() {
    let label_file = std::env::var_os("DAFLASH_LOOP_LABELS").expect("set DAFLASH_LOOP_LABELS");
    let session_file =
        std::env::var_os("DAFLASH_LOOP_SESSIONS").expect("set DAFLASH_LOOP_SESSIONS");
    let labels: Labels =
        serde_json::from_reader(BufReader::new(File::open(label_file).expect("open labels")))
            .unwrap_or_else(|e| {
                panic!("invalid labels at line {} column {}", e.line(), e.column())
            });
    let mut norm = BTreeMap::new();
    for (ids, class) in [
        (labels.digit_ids, 0),
        (labels.whitespace_ids, WHITESPACE_CLASS),
    ] {
        for id in ids {
            assert!(
                norm.insert(id, class).is_none(),
                "overlapping or duplicate normalization IDs"
            );
        }
    }
    let norm = Normalizer(norm);
    let mut index = BTreeMap::new();
    for label in labels.sessions {
        assert!(
            index.insert(label.session, label).is_none(),
            "duplicate label"
        );
    }
    let mut counts = Counts::default();
    for (i, line) in BufReader::new(File::open(session_file).expect("open sessions"))
        .lines()
        .enumerate()
    {
        let line = line.expect("read session row");
        let session: Session = serde_json::from_str(&line)
            .unwrap_or_else(|e| panic!("invalid session at line {} column {}", i + 1, e.column()));
        let label = index
            .remove(&session.session)
            .expect("missing or duplicate session label");
        score(session, label, norm.clone(), &mut counts);
    }
    assert!(index.is_empty(), "unscored labels");
    assert!(
        counts.positives > 0 && counts.negatives > 0,
        "replay needs positive and negative controls"
    );
    print_counts(&counts);
}

fn print_counts(c: &Counts) {
    println!(
        "loop_guard positive_spans={} detected_spans={} recall={:.4} negative_sessions={} false_positive_sessions={} unmatched_events={}",
        c.positives,
        c.detected,
        c.detected as f64 / c.positives as f64,
        c.negatives,
        c.false_positives,
        c.unmatched_events
    );
}

#[test]
fn labeled_synthetic_recall_and_false_positives() {
    let mut count = Counts::default();
    let mut session_id = 0;
    let mut run = |tokens: Vec<Piece>, loops| {
        session_id += 1;
        score(
            Session {
                session: session_id,
                tokens,
            },
            Label {
                session: session_id,
                loops,
            },
            Normalizer::default(),
            &mut count,
        );
    };
    let piece = |id, text, exempt| Piece {
        phase: ReplayPhase::Answer,
        id,
        text,
        exempt,
    };
    for p in [1, 2, 7, 8, 64, 512] {
        let end = (3 * p).max(96);
        run(
            (0..end)
                .map(|i| piece(10 + (i % p) as u32, String::new(), None))
                .collect(),
            vec![[0, end]],
        );
    }
    for (changed, positive) in [(4, true), (12, false)] {
        let tokens = (0..240)
            .map(|i| {
                let id = if i % 80 < changed && i >= 80 {
                    i + 1000
                } else {
                    i % 80
                };
                piece(id, String::new(), None)
            })
            .collect();
        run(tokens, if positive { vec![[0, 240]] } else { vec![] });
    }
    let mut tokens: Vec<_> = (0..4200)
        .map(|i| piece(i + 1000, String::new(), None))
        .collect();
    tokens.extend((0..96).map(|i| piece(10 + i % 8, String::new(), None)));
    run(tokens, vec![[4200, 4296]]);
    // Same complete normalized sentence (case/counters), split into different
    // incremental pieces and unrelated IDs, so only the sentence path works.
    let tokens = (0..6)
        .flat_map(|copy| {
            [
                format!("Review the current plan {copy} "),
                "BEFORE moving to the next step.".into(),
            ]
            .into_iter()
            .enumerate()
            .map(move |(i, text)| (copy * 2 + i, text))
        })
        .map(|(i, text)| piece(i as u32, text, None))
        .collect();
    run(tokens, vec![[0, 12]]);
    // Lexical near-repeats, not general semantic equivalence. One substituted
    // word per fixed-length copy; differing strings defeat sentence equality.
    let words: Vec<&str> = "Next I will carefully read the written plan and verify the stated assumptions before taking any further action today".split_whitespace().collect();
    let tokens = (0..6 * words.len())
        .map(|i| {
            let (copy, j) = (i / words.len(), i % words.len());
            let alternatives = [
                "carefully",
                "slowly",
                "closely",
                "calmly",
                "thoroughly",
                "deliberately",
            ];
            let (id, word) = if j == 3 {
                (60 + copy, alternatives[copy])
            } else {
                (j, words[j])
            };
            piece(
                id as u32,
                format!("{word}{}", if j + 1 == words.len() { "." } else { " " }),
                None,
            )
        })
        .collect();
    run(tokens, vec![[0, 6 * words.len()]]);
    for (mark, text) in [
        (Mark::Code, "    accumulator += weight;\n"),
        (Mark::Table, "| Column | Repeated normalized value |\n"),
        (Mark::StructuredDistinct, "{\"field\": [10, 20, 30]}\n"),
        (Mark::GrammarRequired, " \n"),
        (
            Mark::PromptCopy,
            "This chorus appears verbatim in the prompt.\n",
        ),
        (
            Mark::ToolCopy,
            "This row appears verbatim in the tool result.\n",
        ),
        (
            Mark::RepeatOk,
            "The requested refrain is intentionally identical.\n",
        ),
    ] {
        run(
            (0..1200)
                .map(|i| piece(i % 7, text.into(), Some(mark)))
                .collect(),
            vec![],
        );
    }
    run(
        (0..1200)
            .map(|i| {
                piece(
                    i,
                    format!(
                        "{}. Distinct topic {} for this numbered item.\n",
                        i,
                        char::from_u32(0x1000 + i).unwrap()
                    ),
                    None,
                )
            })
            .collect(),
        vec![],
    );
    run(
        (0..400).map(|i| piece(i, String::new(), None)).collect(),
        vec![],
    );
    assert_eq!(
        (
            count.detected,
            count.positives,
            count.false_positives,
            count.negatives,
            count.unmatched_events
        ),
        (10, 10, 0, 10, 0)
    );
    print_counts(&count);
}
