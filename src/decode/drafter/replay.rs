//! Optional local T5b trace replay. No assets are installed by this test.
use super::{
    suffix::{Suffix, SuffixPolicy},
    *,
};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

const VOCAB: u32 = 248_320;
struct Event {
    source: Source,
    phase: &'static str,
    end: usize,
}
struct Session {
    id: u64,
    tape: Vec<Token>,
    events: Vec<Event>,
}

fn read_sessions(path: &Path) -> Vec<Session> {
    let mut sessions: Vec<Session> = Vec::new();
    for (line_no, line) in BufReader::new(File::open(path).unwrap())
        .lines()
        .enumerate()
    {
        let line = line.expect("read T5b event");
        let mut cols = line.split('\t');
        let id = cols
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .expect("session id");
        let source = match cols.next() {
            Some("p" | "i") => Source::Prompt,
            Some("t") => Source::Tool,
            Some("a") => Source::Generated,
            _ => panic!("bad event source at line {line_no}"),
        };
        let phase = match cols.next() {
            Some("code") => "code",
            Some("prose") => "prose",
            Some("tool") => "tool",
            _ => panic!("bad phase at line {line_no}"),
        };
        if sessions.last().is_none_or(|s| s.id != id) {
            assert!(sessions.last().is_none_or(|s| s.id < id));
            assert_ne!(source, Source::Generated);
            sessions.push(Session {
                id,
                tape: vec![],
                events: vec![],
            });
        }
        let s = sessions.last_mut().unwrap();
        let len = s.tape.len();
        for token in cols.next().expect("token column").split_ascii_whitespace() {
            let id = token
                .parse::<u32>()
                .ok()
                .filter(|&id| id < VOCAB)
                .expect("vocabulary range");
            s.tape.push(Token { id, source });
        }
        assert!(cols.next().is_none() && s.tape.len() > len && s.tape.len() <= 524_288);
        s.events.push(Event {
            source,
            phase,
            end: s.tape.len(),
        });
    }
    assert!(!sessions.is_empty());
    sessions
}

fn context(s: &Session, i: usize) -> DraftContext<'_> {
    DraftContext {
        root: DraftRoot {
            slot_id: s.id,
            generation: 1,
            consumed_position: i - 1,
        },
        history: &s.tape[..i - 1],
        pending: s.tape[i - 1],
        vocab: VOCAB,
        mode: DraftMode::Greedy,
        eligible: None,
        loop_open: false,
    }
}

fn walk(s: &Session, policy: SuffixPolicy, cap: usize, fixed: bool, out: &mut impl Write) {
    let (first, rest) = s.events.split_first().unwrap();
    let mut i = first.end;
    let mut d = Suffix::attach(&context(s, i), 524_288, policy, Default::default(), 16).unwrap();
    let d: &mut dyn Drafter = &mut d;
    let budget = DraftBudget {
        tokens: cap,
        target_rows: cap + 1,
        bytes: 16384,
        bytes_per_row: NonZeroUsize::new(4).unwrap(),
    };
    let mut outpos = 0;
    for (index, event) in rest.iter().enumerate() {
        if event.source != Source::Generated {
            d.observe(&CommittedDelta {
                old: context(s, i).root,
                new: context(s, event.end).root,
                emitted: &[],
                consumed: &s.tape[i - 1..event.end - 1],
                pending: Some(s.tape[event.end - 1]),
                feedback: None,
            })
            .unwrap();
            i = event.end;
            continue;
        }
        while i < event.end {
            let ctx = context(s, i);
            let start = std::time::Instant::now();
            let proposal = d.propose(&ctx, budget).unwrap();
            let ns = start.elapsed().as_nanos();
            if let Some(p) = &proposal {
                d.validate_offer(&ctx, p).unwrap();
            }
            let ids = proposal.as_ref().map_or(&[][..], |p| &p.tokens);
            let actual = &s.tape[i..event.end];
            let matched = ids
                .iter()
                .zip(actual)
                .take_while(|(p, t)| **p == t.id)
                .count();
            let reached = matched + usize::from(matched < ids.len() && matched < actual.len());
            let censored = matched == actual.len() && matched < ids.len();
            let j = if fixed {
                i + 1
            } else {
                (i + matched + 1).min(event.end)
            };
            let feedback = proposal.as_ref().filter(|_| !fixed).map(|p| DraftFeedback {
                offer: p.id,
                reached,
                matched,
                looped: false,
            });
            let mut emitted = [0; 65];
            for (dst, t) in emitted.iter_mut().zip(&s.tape[i..j]) {
                *dst = t.id;
            }
            d.observe(&CommittedDelta {
                old: ctx.root,
                new: context(s, j).root,
                emitted: &emitted[..j - i],
                consumed: &s.tape[i - 1..j - 1],
                pending: Some(s.tape[j - 1]),
                feedback,
            })
            .unwrap();
            let producer = if ids.is_empty() { "none" } else { "suffix" };
            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{producer}\t{}\t{matched}\t{reached}\t{}\t{ns}",
                s.id,
                index + 1,
                event.phase,
                i - 1,
                outpos,
                j - i,
                ids.len(),
                u8::from(censored)
            )
            .unwrap();
            outpos += j - i;
            i = j;
        }
    }
}

#[test]
#[ignore = "requires explicit local T5b CSV/TSV corpus; only numeric rows are written to a fresh private file"]
fn t5b_local_suffix() {
    let var = |key| std::env::var(key).unwrap_or_else(|_| panic!("set {key} explicitly"));
    let path = var("DAFLASH_T5B_EVENTS");
    let cap = match var("DAFLASH_T5B_CAP").as_str() {
        "16" => 16,
        "64" => 64,
        _ => panic!("expected 16 or 64"),
    };
    let policy = match var("DAFLASH_T5B_POLICY").as_str() {
        "recent" => SuffixPolicy::Recent,
        "gated" => SuffixPolicy::Gated,
        _ => panic!("expected recent or gated"),
    };
    let fixed = match var("DAFLASH_T5B_WALK").as_str() {
        "walk" => false,
        "fixed" => true,
        _ => panic!("expected walk or fixed"),
    };
    let outpath = var("DAFLASH_T5B_OUTPUT");
    let sessions = read_sessions(Path::new(&path));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(outpath)
        .unwrap();
    let mut out = BufWriter::new(file);
    writeln!(out, "session\tevent\tphase\tprocessed\tassistant_offset\tadvance\tproducer\toffered\tmatched\treached\tcensored\tns").unwrap();
    for s in &sessions {
        walk(s, policy, cap, fixed, &mut out);
    }
    out.flush().unwrap();
}
