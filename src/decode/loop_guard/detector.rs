use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

const MAX_PERIOD: usize = 512;
const CYCLE_WINDOW: usize = 4096;
const SENTENCE_WINDOW: usize = 1024;
// Bound scratch and history even when a caller supplies unusually large token pieces.
const MAX_SENTENCE_BYTES: usize = 8192;
const MAX_SENTENCES: usize = SENTENCE_WINDOW;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Atom {
    Token(u32),
    Digit,
    White,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kind {
    Cycle,
    Sentence,
}

#[derive(Debug)]
pub(super) struct Hit {
    pub(super) kind: Kind,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) period: usize,
    pub(super) repetitions: usize,
    pub(super) last_full: Option<Range<usize>>,
    pub(super) confidence: f32,
    pub(super) signature: Vec<Atom>,
}

#[derive(Debug, Default)]
pub(super) struct Reading {
    pub(super) candidate: Option<usize>,
    pub(super) hit: Option<Hit>,
}

pub(super) struct Detector {
    cycle: Cycle,
    sentence: Sentence,
    first: Option<usize>,
}

impl Detector {
    pub(super) fn new() -> Self {
        Self {
            cycle: Cycle::default(),
            sentence: Sentence::default(),
            first: None,
        }
    }

    pub(super) fn push(&mut self, at: usize, atom: Atom, text: &str, exempt: bool) -> Reading {
        if exempt {
            self.cycle.clear();
            self.sentence = Sentence::default();
            self.first = None;
            return Reading::default();
        }
        let first = *self.first.get_or_insert(at);
        let mut reading = self.cycle.push(at, atom);
        let sentence = self.sentence.push(at, first, text);
        if reading.hit.is_none() {
            if let Some(hit) = &sentence {
                reading.candidate.get_or_insert(hit.period);
            }
            reading.hit = sentence;
        }
        reading
    }
}

struct Symbol {
    atom: Atom,
    start: usize,
}

#[derive(Clone, Copy, Default)]
struct Phase {
    // Verified aligned run ending at the previous visit to this phase. Includes
    // up to p-1 verified atoms before its first complete repetition.
    span: u16,
    suffix: u16,
}

struct Period {
    phases: Vec<Phase>,
    misses: VecDeque<usize>,
}

#[derive(Default)]
struct Cycle {
    symbols: VecDeque<Symbol>,
    count: usize,
    periods: Vec<Period>,
    active: Option<(usize, Vec<Atom>)>,
}

impl Cycle {
    fn clear(&mut self) {
        self.symbols.clear();
        self.count = 0;
        self.active = None;
        // Phase storage is reused; the first p visits overwrite old entries.
    }

    fn push(&mut self, at: usize, atom: Atom) -> Reading {
        if atom != Atom::White || self.symbols.back().is_none_or(|s| s.atom != Atom::White) {
            if self.symbols.len() == CYCLE_WINDOW {
                self.symbols.pop_front();
            }
            self.symbols.push_back(Symbol { atom, start: at });
            self.count += 1;
            self.update_periods(atom);
        }
        let reading = self.read(at + 1);
        if reading.hit.is_none() {
            self.active = None;
        }
        reading
    }

    fn update_periods(&mut self, atom: Atom) {
        let n = self.count;
        let len = self.symbols.len();
        for p in 1..=MAX_PERIOD.min(len - 1) {
            let budget = p / 10;
            if p > self.periods.len() {
                self.periods.push(Period {
                    phases: vec![Phase::default(); p],
                    misses: VecDeque::with_capacity(budget + 1),
                });
            }
            let period = &mut self.periods[p - 1];
            if n == p + 1 {
                period.misses.clear();
            }
            // Comparison ending at normalized position n (1-based). Keep just
            // the most recent budget+1 mismatches to test any trailing window.
            if atom != self.symbols[len - 1 - p].atom {
                if period.misses.len() > budget {
                    period.misses.pop_front();
                }
                period.misses.push_back(n);
            }
            let suffix = if period.misses.len() > budget {
                n - period.misses[0]
            } else {
                n - p
            };
            let phase = &mut period.phases[n % p];
            let span = if n >= 2 * p && suffix >= p {
                if n >= 3 * p && phase.span != 0 {
                    // Limit the remembered span without changing its alignment.
                    let span = usize::from(phase.span) + p;
                    if span >= CYCLE_WINDOW + p {
                        span - p
                    } else {
                        span
                    }
                } else {
                    let prefix = if n > 2 * p {
                        usize::from(phase.suffix)
                    } else {
                        0
                    };
                    2 * p + prefix
                }
            } else {
                0
            };
            *phase = Phase {
                span: span as u16,
                suffix: suffix.min(p - 1) as u16,
            };
        }
    }

    fn read(&mut self, end: usize) -> Reading {
        let len = self.symbols.len();
        let head = end.saturating_sub(CYCLE_WINDOW);
        let tail = &self.symbols[len - 1];
        // Collapsing whitespace must not hide a loop consisting solely of a
        // whitespace run. Its observable granularity is one raw token.
        let mut reading = Reading::default();
        if tail.atom == Atom::White {
            let start = tail.start.max(head);
            let raw = end - start;
            if raw >= 64 {
                return Reading {
                    candidate: Some(1),
                    hit: Some(Hit {
                        kind: Kind::Cycle,
                        start,
                        end,
                        period: 1,
                        repetitions: raw,
                        last_full: Some(end - 1..end),
                        confidence: 1.0,
                        signature: vec![Atom::White],
                    }),
                };
            }
            if raw >= 16 {
                reading.candidate = Some(1);
            }
        }
        for p in 1..=MAX_PERIOD.min(len / 2) {
            let state = &self.periods[p - 1];
            let span = usize::from(state.phases[self.count % p].span).min(len);
            if span == 0 || self.symbols[len - 2 * p].start < head {
                continue;
            }
            let full_start = self.symbols[len - p].start;
            let period = end - full_start;
            let start = self.symbols[len - span].start.max(head);
            let raw = end - start;
            if raw >= 16 {
                reading.candidate.get_or_insert(period);
            }
            let minimum = if p < 8 { 64 } else { (3 * p).max(96) };
            if raw < minimum || span < 3 * p || self.symbols[len - 3 * p].start < head {
                continue;
            }
            // Count complete copies still present in the raw window. Binary
            // search only for the winning period, not every candidate.
            let first = self.symbols.partition_point(|s| s.start < head);
            let repetitions = span.min(len - first) / p;
            // Keep the verified representative stable as near copies vary.
            // A fresh detector can recover the same signature for any phase
            // of an exact cycle, but not for two differently edited copies.
            let signature = match &self.active {
                Some((active, signature)) if *active == p => signature.clone(),
                _ => {
                    let mut signature: Vec<_> =
                        self.symbols.range(len - p..).map(|s| s.atom).collect();
                    canonicalize(&mut signature);
                    self.active = Some((p, signature.clone()));
                    signature
                }
            };
            let misses = state
                .misses
                .iter()
                .rev()
                .take_while(|&&i| i > self.count - p)
                .count();
            return Reading {
                candidate: Some(period),
                hit: Some(Hit {
                    kind: Kind::Cycle,
                    start,
                    end,
                    period,
                    repetitions,
                    last_full: Some(full_start..end),
                    confidence: 1.0 - misses as f32 / p as f32,
                    signature,
                }),
            };
        }
        reading
    }
}

// Two competing rotations; a mismatch rules out every skipped start in the
// lexicographically larger rotation. Linear in the period, including ties.
fn canonicalize(atoms: &mut [Atom]) {
    let n = atoms.len();
    let (mut i, mut j, mut k) = (0, 1, 0);
    while i < n && j < n && k < n {
        match atoms[(i + k) % n].cmp(&atoms[(j + k) % n]) {
            std::cmp::Ordering::Equal => {
                k += 1;
                continue;
            }
            std::cmp::Ordering::Greater => {
                i += k + 1;
                if i == j {
                    i += 1;
                }
            }
            std::cmp::Ordering::Less => {
                j += k + 1;
                if i == j {
                    j += 1;
                }
            }
        }
        k = 0;
    }
    atoms.rotate_left(i.min(j));
}

#[derive(Default)]
struct Occurrences {
    spans: VecDeque<Range<usize>>,
    covered: usize,
}

#[derive(Default)]
struct Sentence {
    unit: String,
    start: Option<usize>,
    clean_start: bool,
    overflow: bool,
    space: bool,
    digit: bool,
    order: VecDeque<(usize, Arc<str>)>,
    units: BTreeMap<Arc<str>, Occurrences>,
}

impl Sentence {
    fn push(&mut self, at: usize, first: usize, text: &str) -> Option<Hit> {
        let end = at + 1;
        let head = first.max(end.saturating_sub(SENTENCE_WINDOW));
        while self.order.front().is_some_and(|(start, _)| *start < head) {
            self.expire();
        }
        let content_end = text.trim_end().len();
        let content_start = text.len() - text.trim_start().len();
        let mut hit = None;
        for (i, c) in text.char_indices() {
            if matches!(c, '.' | '!' | '?' | '\n' | '\r' | '。' | '！' | '？') {
                if let Some(start) = self.start.take()
                    && start >= head
                    && !self.overflow
                    && self.unit.chars().take(24).count() == 24
                {
                    hit = self
                        .record(start..end, head, i + c.len_utf8() >= content_end)
                        .or(hit);
                }
                self.unit.clear();
                self.overflow = false;
                self.space = false;
                self.digit = false;
            } else if c.is_whitespace() {
                self.space = self.start.is_some();
                self.digit = false;
            } else if !self.overflow {
                if self.start.is_none() {
                    self.start = Some(at);
                    self.clean_start = i == content_start;
                }
                if std::mem::take(&mut self.space) {
                    self.unit.push(' ');
                }
                if c.is_numeric() {
                    if !self.digit {
                        self.unit.push('0');
                    }
                    self.digit = true;
                } else {
                    self.unit.extend(c.to_lowercase());
                    self.digit = false;
                }
                self.overflow = self.unit.len() > MAX_SENTENCE_BYTES;
            }
        }
        hit
    }

    fn expire(&mut self) {
        let (_, key) = self.order.pop_front().unwrap();
        let entries = self.units.get_mut(&key).unwrap();
        let span = entries.spans.pop_front().unwrap();
        let overlap = entries
            .spans
            .front()
            .map_or(0, |next| span.end.saturating_sub(next.start));
        entries.covered -= span.len() - overlap;
        if entries.spans.is_empty() {
            self.units.remove(&key);
        }
    }

    fn record(&mut self, span: Range<usize>, head: usize, clean_end: bool) -> Option<Hit> {
        if self.order.len() == MAX_SENTENCES {
            self.expire();
        }
        let key = self.units.get_key_value(self.unit.as_str()).map_or_else(
            || Arc::<str>::from(self.unit.as_str()),
            |(key, _)| Arc::clone(key),
        );
        let entries = self.units.entry(Arc::clone(&key)).or_default();
        let overlap = entries
            .spans
            .back()
            .map_or(0, |prev| prev.end.saturating_sub(span.start));
        entries.covered += span.len() - overlap;
        entries.spans.push_back(span.clone());
        self.order.push_back((span.start, Arc::clone(&key)));
        let window = span.end - head;
        let repetitions = entries.spans.len();
        if repetitions < 4 || entries.covered * 10 < window * 3 {
            return None;
        }
        Some(Hit {
            kind: Kind::Sentence,
            start: entries.spans[0].start,
            end: span.end,
            period: span.len(),
            repetitions,
            last_full: (self.clean_start && clean_end).then_some(span),
            confidence: 1.0,
            signature: key.chars().map(|c| Atom::Token(c as u32)).collect(),
        })
    }
}

#[cfg(test)]
mod tests;
