//! Paired fixed-root allocator simulation on existing numeric T5b scores.
use super::*;
use cost::{Cell, Traffic};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
};

const HEADER: &str = "session\tevent\tphase\tprocessed\tassistant_offset\tadvance\tproducer\toffered\tmatched\treached\tcensored\tns";
const MAX_OFFER: usize = 64;

#[derive(Debug)]
struct Row {
    event: usize,
    position: usize,
    offset: usize,
    offered: usize,
    matched: usize,
    room: usize,
}

type Streams = Vec<Vec<Row>>;

fn load(input: impl BufRead) -> Result<Streams, &'static str> {
    let mut lines = input.lines();
    if lines
        .next()
        .transpose()
        .map_err(|_| "read header")?
        .as_deref()
        != Some(HEADER)
    {
        return Err("not fixed-root T5b format");
    }
    let mut streams: BTreeMap<usize, Vec<Row>> = BTreeMap::new();
    let number = |s: &str| s.parse::<usize>().map_err(|_| "invalid numeric field");
    for line in lines {
        let line = line.map_err(|_| "read replay row")?;
        let fields: Vec<_> = line.split('\t').collect();
        let &[
            session,
            event,
            _phase,
            pos,
            offset,
            advance,
            producer,
            offered,
            matched,
            reached,
            censored,
            _ns,
        ] = fields.as_slice()
        else {
            return Err("wrong field count");
        };
        let (session, event, position, offset) = (
            number(session)?,
            number(event)?,
            number(pos)?,
            number(offset)?,
        );
        let (offered, matched, reached, censored) = (
            number(offered)?,
            number(matched)?,
            number(reached)?,
            number(censored)?,
        );
        if event == 0
            || advance != "1"
            || offered > MAX_OFFER
            || matched > reached
            || reached > offered
            || reached - matched > 1
            || censored > 1
            || (offered == 0 && producer != "none")
            || (offered > 0 && producer != "suffix")
        {
            return Err("invalid proposal/censoring or non-fixed replay");
        }
        let rows = streams.entry(session).or_default();
        if rows.last().is_some_and(|r| {
            r.offset.checked_add(1) != Some(offset)
                || r.position >= position
                || r.event > event
                || (r.event == event && r.position.checked_add(1) != Some(position))
        }) {
            return Err("misordered or missing roots");
        }
        rows.push(Row {
            event,
            position,
            offset,
            offered,
            matched,
            room: 0,
        });
    }
    if streams.is_empty() {
        return Err("empty cohort");
    }
    for rows in streams.values_mut() {
        let mut group = None;
        let mut room = 0usize;
        for r in rows.iter_mut().rev() {
            if group != Some(r.event) {
                room = 0;
                group = Some(r.event);
            }
            room += 1;
            r.room = room;
            if r.matched > room {
                return Err("match crosses event");
            }
        }
    }
    Ok(streams.into_values().collect())
}

// Synthetic millisecond model, not fitted to M27. Widths/layouts are always
// explicit. Solo tile fixed cost is larger than R1 and marginal tile rows
// cheaper at large widths. No varying replay score can affect the cost.
fn synthetic() -> CostTable {
    CostTable::new(
        [Layout::Solo, Layout::Distinct, Layout::Ragged, Layout::Tile]
            .into_iter()
            .flat_map(|layout| {
                let (start, base, slope) = match layout {
                    Layout::Solo => (1, 12.0, 2.7),
                    Layout::Distinct => (1, 14.0, 2.4),
                    Layout::Ragged => (1, 15.0, 2.0),
                    Layout::Tile => (8, 21.0, 1.05),
                };
                (start..=MAX_ROWS).map(move |rows| Cell {
                    layout,
                    rows,
                    base_ms: base + slope * (rows - 1) as f64,
                    per_union_ms: 0.045,
                    per_miss_ms: 0.4,
                })
            }),
    )
    .unwrap()
}

fn synthetic_routes(batch: Batch<'_>) -> Option<Forecast> {
    // Deterministic hypothetical overlap and one known coordinate effect;
    // there are no measured expert routes in a numeric score TSV.
    let union = (10 + 5 * batch.spans.len() + 2 * batch.rows) as u32;
    let start = batch.spans[0].root.consumed_position + batch.spans[0].first_row;
    let misses = (start % 3) as u32;
    Some(Forecast {
        full: Traffic { union, misses },
        ..Forecast::default()
    })
}

#[derive(Debug, Default, PartialEq)]
struct Summary {
    steps: usize,
    slot_roots: usize,
    matched: usize,
    committed: usize,
    planned: [usize; MAX_ROWS + 1],
    issued: [usize; MAX_ROWS + 1],
    wide_steps: usize,
    cost_ms: f64,
}

impl Summary {
    fn report(&self, policy: &str, cohort: usize, cap: usize) {
        assert!(self.steps > 0);
        println!(
            "allocator model=synthetic-w-v1 policy={policy} slots={cohort} cap={cap} steps={} slot_roots={} matched={} committed={} matched_per_step={:.6} committed_per_step={:.6} modeled_ms={:.3} modeled_commits_per_ms={:.8} wide={} planned={:?} issued={:?}",
            self.steps,
            self.slot_roots,
            self.matched,
            self.committed,
            self.matched as f64 / self.steps as f64,
            self.committed as f64 / self.steps as f64,
            self.cost_ms,
            self.committed as f64 / self.cost_ms,
            self.wide_steps,
            self.planned,
            self.issued
        );
    }
}

fn baseline(step: usize, slots: &[Prepared], policy: Policy, table: &CostTable) -> Plan {
    let mut choices: Vec<_> = slots
        .iter()
        .map(|s| Choice {
            root: s.root,
            offer: None,
            k: 0,
        })
        .collect();
    let mut rows = choices.len();
    // Give all ready roots their base. At a cap that cannot fit fixed k=3
    // for every root, rotate extras round-robin; do not exclude base work.
    for round in 0..3 {
        for i in 0..slots.len() {
            let i = (step + i) % slots.len();
            if slots[i].max_k > round && rows < policy.initial_rows {
                choices[i].k += 1;
                rows += 1;
            }
        }
    }
    let spans: Vec<_> = choices
        .iter()
        .map(|c| Span {
            root: c.root,
            first_row: 0,
            rows: c.k + 1,
        })
        .collect();
    let layout = if slots.len() == 1 {
        Layout::Solo
    } else if rows == slots.len() {
        Layout::Distinct
    } else {
        Layout::Ragged
    };
    let charge = table
        .predict(
            Batch {
                layout,
                spans: &spans,
                rows,
            },
            policy.quality,
            false,
            &synthetic_routes,
        )
        .unwrap()
        .unwrap();
    Plan {
        choices,
        regime: Regime::Narrow { layout, charge },
        rows,
        expected_matched: 0.,
        expected_committed: 0.,
        expected_issued_rows: rows as f64,
        expected_ms: charge.ms + policy.common_ms,
    }
}

fn simulate(streams: &Streams, cohort: usize, cap: usize, adaptive: bool) -> Summary {
    let policy = Policy {
        initial_rows: cap,
        hard_rows: cap,
        wide: adaptive,
        common_ms: 0.3,
        ..Policy::default()
    };
    let table = synthetic();
    let mut posteriors = vec![Acceptance::new(DrafterId::Suffix); streams.len()];
    let mut cursors = vec![0; streams.len()];
    let mut summary = Summary::default();
    let mut cursor = 0;
    loop {
        let mut selected = Vec::with_capacity(cohort);
        for _ in 0..streams.len() {
            let i = cursor;
            cursor = (cursor + 1) % streams.len();
            if cursors[i] < streams[i].len() {
                selected.push(i);
            }
            if selected.len() == cohort {
                break;
            }
        }
        if selected.is_empty() {
            break;
        }
        // Outcome columns are not read until *after* this plan. T5b numeric
        // rows do not retain per-position confidence, so use a neutral prior.
        let inputs: Vec<_> = selected
            .iter()
            .map(|&i| {
                let row = &streams[i][cursors[i]];
                let root = DraftRoot {
                    slot_id: i as u64,
                    generation: 1,
                    consumed_position: row.position,
                };
                let max_k = row.offered.min(cap.min(row.room) - 1);
                Prepared::numeric(
                    root,
                    None,
                    max_k,
                    &[0.5; MAX_OFFER],
                    &posteriors[i],
                    DrafterId::Suffix,
                    None,
                )
                .unwrap()
            })
            .collect();
        let plan = if adaptive {
            select(&inputs, policy, &table, &synthetic_routes).unwrap()
        } else {
            baseline(summary.steps, &inputs, policy, &table)
        };
        assert!(plan.rows <= cap);
        let mut issued = 0;
        let mut cost = policy.common_ms;
        if let Regime::Narrow { charge, .. } = plan.regime {
            cost += charge.ms;
            issued = plan.rows;
        } else {
            summary.wide_steps += 1;
            let matched = streams[selected[0]][cursors[selected[0]]]
                .matched
                .min(plan.choices[0].k);
            let mut settled = 0;
            let mut prefix = 0;
            while let Some(tile) = plan.next_tile(settled, prefix, false) {
                issued += tile.rows;
                cost += tile.charge.ms;
                settled += 1;
                if matched < issued {
                    break;
                }
                prefix = issued;
            }
            assert!(issued >= 8 && issued <= plan.rows);
        }
        for (&i, c) in selected.iter().zip(plan.choices) {
            let row = &streams[i][cursors[i]];
            let matched = c.k.min(row.matched);
            let reached = matched + usize::from(matched < c.k);
            assert!(c.k < row.room);
            posteriors[i].record(c.k, reached, matched, false).unwrap();
            summary.matched += matched;
            summary.committed += matched + 1;
            cursors[i] += 1;
        }
        summary.steps += 1;
        summary.slot_roots += selected.len();
        summary.planned[plan.rows] += 1;
        summary.issued[issued] += 1;
        summary.cost_ms += cost;
    }
    summary
}

#[test]
#[ignore = "requires an existing local numeric T5b fixed-root suffix proposal/score TSV"]
fn t5b_fixed_roots() {
    let input = std::env::var_os("DAFLASH_ALLOCATOR_T5B_FIXED")
        .expect("set DAFLASH_ALLOCATOR_T5B_FIXED explicitly");
    let streams = load(BufReader::new(
        File::open(input).expect("open numeric replay"),
    ))
    .unwrap();
    assert_eq!(streams.len(), 6);
    assert_eq!(streams.iter().map(Vec::len).sum::<usize>(), 130_481);
    for cap in [8, 16] {
        for cohort in [1, 4] {
            let control = simulate(&streams, cohort, cap, false);
            let adaptive = simulate(&streams, cohort, cap, true);
            assert_eq!(
                (control.steps, control.slot_roots),
                (adaptive.steps, adaptive.slot_roots)
            );
            control.report("fixed-k3", cohort, cap);
            adaptive.report("allocator", cohort, cap);
        }
    }
}

#[test]
fn numeric_loader_and_paired_fixture() {
    let mut data = format!("{HEADER}\n");
    for stream in [3, 9] {
        for i in 0..40 {
            data.push_str(&format!(
                "{stream}\t1\tanswer\t{i}\t{i}\t1\tsuffix\t15\t0\t1\t0\t0\n"
            ));
        }
    }
    let streams = load(data.as_bytes()).unwrap();
    assert_eq!((streams.len(), streams[0][32].room), (2, 8));
    let fixed = simulate(&streams, 2, 8, false);
    let adaptive = simulate(&streams, 2, 8, true);
    assert_eq!(
        (fixed.steps, fixed.committed),
        (adaptive.steps, adaptive.committed)
    );
    assert_eq!(fixed.committed, 80);
    // A neutral prior can spend extra rows before it has seen misses.
    assert!(adaptive.issued[2] * 4 > adaptive.steps * 3);
    assert_eq!(adaptive.planned, adaptive.issued);
    assert!(adaptive.cost_ms < fixed.cost_ms);
    assert!(load(data.replace("\t1\tsuffix", "\t2\tsuffix").as_bytes()).is_err());
}
