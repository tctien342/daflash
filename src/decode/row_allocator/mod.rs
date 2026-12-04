//! Host-only verifier geometry and cost decisions. No target state is staged.
#![allow(dead_code)] // The decode candidate is registered on the libtest path.

pub(crate) mod acceptance;
pub(crate) mod cost;
#[cfg(test)]
mod replay;
#[cfg(test)]
mod tests;

use crate::decode::drafter::{DraftMass, DraftProposal, DraftRoot, DrafterId, OfferId};
use acceptance::Acceptance;
use cost::{Batch, Charge, CostTable, Forecast, Layout, Quality, Span, valid_extra};

pub(crate) const MAX_ROWS: usize = 16;
pub(crate) const INITIAL_ROWS: usize = 8;
const MIN_TILE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    Capacity,
    InvalidSlot,
    InvalidOffer,
    InvalidFeedback,
    Cost,
    Unsupported,
}

#[derive(Clone, Copy)]
pub(crate) struct Policy {
    pub initial_rows: usize,
    pub hard_rows: usize,
    pub wide: bool,
    pub quality: Quality,
    /// Must be false until this profile's target skip policy is qualified.
    pub qualified_skip: bool,
    /// Common elapsed drafting/setup cost already charged to the step; not in W.
    pub common_ms: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            initial_rows: INITIAL_ROWS,
            hard_rows: MAX_ROWS,
            wide: false,
            quality: Quality::Lossless,
            qualified_skip: false,
            common_ms: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Terminal {
    /// One-based depth of the known terminal proposal token.
    pub depth: usize,
    /// Is this ID a newly committed output for the objective (e.g. not EOS)?
    pub output: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Slot<'a> {
    pub root: DraftRoot,
    /// Owner-clipped context, credit, memory, phase and output bound in rows.
    pub max_rows: usize,
    pub proposal: Option<(&'a DraftProposal, &'a Acceptance)>,
    pub terminal: Option<Terminal>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    pub root: DraftRoot,
    pub offer: Option<OfferId>,
    pub k: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tile {
    pub first_row: usize,
    pub rows: usize,
    /// Probability of reaching this tile before seeing any rejection/stop.
    pub issue_probability: f64,
    pub charge: Charge,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Regime {
    Narrow { layout: Layout, charge: Charge },
    Wide(Vec<Tile>),
}

#[derive(Debug, PartialEq)]
pub(crate) struct Plan {
    pub choices: Vec<Choice>,
    pub regime: Regime,
    /// All proposed target rows, including one base per admitted slot.
    pub rows: usize,
    pub expected_matched: f64,
    pub expected_committed: f64,
    pub expected_issued_rows: f64,
    pub expected_ms: f64,
}

impl Plan {
    /// Request one tile after the preceding tile has settled. The caller must
    /// have matched every previous decision and seen no terminal or failure.
    /// A rejection inside a tile never refunds its already-issued rows.
    pub(crate) fn next_tile(
        &self,
        settled_tiles: usize,
        accepted_prefix: usize,
        stopped: bool,
    ) -> Option<&Tile> {
        if stopped {
            return None;
        }
        let Regime::Wide(tiles) = &self.regime else {
            return None;
        };
        let tile = tiles.get(settled_tiles)?;
        (tile.first_row == accepted_prefix).then_some(tile)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Yield {
    survival: f64,
    matched: f64,
    committed: f64,
}

struct Prepared {
    root: DraftRoot,
    offer: Option<OfferId>,
    max_k: usize,
    values: [Yield; MAX_ROWS],
}

impl Prepared {
    fn build(slot: Slot<'_>, limit: usize) -> Result<Self, Error> {
        if slot.root.generation == 0
            || slot.max_rows == 0
            || slot
                .root
                .consumed_position
                .checked_add(slot.max_rows)
                .is_none()
        {
            return Err(Error::InvalidSlot);
        }
        let Some((offer, posterior)) = slot.proposal else {
            if slot.terminal.is_some() {
                return Err(Error::InvalidOffer);
            }
            return Self::numeric(
                slot.root,
                None,
                0,
                &[],
                &Acceptance::new(DrafterId::Suffix),
                DrafterId::Suffix,
                None,
            );
        };
        if offer.root != slot.root
            || offer.tokens.is_empty()
            || offer.tokens.len() != offer.confidence.len()
            || offer.tokens.len() != offer.q.len()
            || offer.tokens.len() != offer.sources.len()
            || offer
                .tokens
                .iter()
                .zip(&offer.q)
                .any(|(&id, q)| *q != DraftMass::Point(id))
            || offer.confidence.iter().any(|c| !(0.0..=1.0).contains(c))
        {
            return Err(Error::InvalidOffer);
        }
        let max_k = offer.tokens.len().min(slot.max_rows.min(limit) - 1);
        Self::numeric(
            slot.root,
            Some(offer.id),
            max_k,
            &offer.confidence,
            posterior,
            offer.drafter,
            slot.terminal,
        )
    }

    fn numeric(
        root: DraftRoot,
        offer: Option<OfferId>,
        max_k: usize,
        confidence: &[f32],
        posterior: &Acceptance,
        drafter: DrafterId,
        terminal: Option<Terminal>,
    ) -> Result<Self, Error> {
        if terminal.is_some_and(|t| t.depth == 0 || t.depth > confidence.len()) {
            return Err(Error::InvalidOffer);
        }
        let max_k = max_k.min(terminal.map_or(MAX_ROWS - 1, |t| t.depth));
        let mut p = [0.; MAX_ROWS - 1];
        posterior.estimate(drafter, confidence, &mut p[..max_k])?;
        let mut values = [Yield::default(); MAX_ROWS];
        values[0] = Yield {
            survival: 1.,
            matched: 0.,
            committed: 1.,
        };
        for (i, p) in p[..max_k].iter().enumerate() {
            let previous = values[i];
            let survival = previous.survival * p;
            let matched = previous.matched + survival;
            let cut = terminal.filter(|t| t.depth == i + 1);
            // On complete acceptance of a known terminal there is no bonus.
            // If it isn't an output ID the terminal doesn't add output either.
            let committed =
                1. + matched - cut.map_or(0., |t| if t.output { survival } else { 2. * survival });
            values[i + 1] = Yield {
                survival,
                matched,
                committed,
            };
        }
        Ok(Self {
            root,
            offer,
            max_k,
            values,
        })
    }
}

pub(crate) fn allocate(
    slots: &[Slot<'_>],
    policy: Policy,
    table: &CostTable,
    forecast: impl Fn(Batch<'_>) -> Option<Forecast>,
) -> Result<Plan, Error> {
    check_policy(slots.len(), policy)?;
    let mut prepared = Vec::with_capacity(slots.len());
    for &slot in slots {
        if prepared
            .iter()
            .any(|p: &Prepared| p.root.slot_id == slot.root.slot_id)
        {
            return Err(Error::InvalidSlot);
        }
        prepared.push(Prepared::build(slot, policy.hard_rows)?);
    }
    select(&prepared, policy, table, &forecast)
}

fn check_policy(slots: usize, p: Policy) -> Result<(), Error> {
    if slots == 0
        || p.initial_rows == 0
        || p.initial_rows > p.hard_rows
        || p.hard_rows > MAX_ROWS
        || slots > p.initial_rows
    {
        return Err(Error::Capacity);
    }
    if !valid_extra(p.common_ms) {
        return Err(Error::Cost);
    }
    Ok(())
}

fn select(
    slots: &[Prepared],
    policy: Policy,
    table: &CostTable,
    forecast: &impl Fn(Batch<'_>) -> Option<Forecast>,
) -> Result<Plan, Error> {
    let mut search = Search {
        slots,
        policy,
        table,
        forecast,
        best: None,
    };
    let mut spans = [Span {
        root: slots[0].root,
        first_row: 0,
        rows: 1,
    }; MAX_ROWS];
    search.narrow(&mut spans[..slots.len()], 0, slots.len(), 0., 0.)?;
    if policy.wide && slots.len() == 1 {
        search.wide()?;
    }
    search.best.ok_or(Error::Unsupported)
}

struct Search<'a, F> {
    slots: &'a [Prepared],
    policy: Policy,
    table: &'a CostTable,
    forecast: &'a F,
    best: Option<Plan>,
}

impl<F: Fn(Batch<'_>) -> Option<Forecast>> Search<'_, F> {
    fn narrow(
        &mut self,
        spans: &mut [Span],
        index: usize,
        rows: usize,
        matched: f64,
        committed: f64,
    ) -> Result<(), Error> {
        if index < self.slots.len() {
            let slot = &self.slots[index];
            let max = if self.policy.qualified_skip && self.policy.quality != Quality::Lossless {
                self.policy.hard_rows
            } else {
                self.policy.initial_rows
            };
            for k in 0..=slot.max_k.min(max - rows) {
                let value = slot.values[k];
                spans[index] = Span {
                    root: slot.root,
                    first_row: 0,
                    rows: k + 1,
                };
                self.narrow(
                    spans,
                    index + 1,
                    rows + k,
                    matched + value.matched,
                    committed + value.committed,
                )?;
            }
            return Ok(());
        }
        let layout = if spans.len() == 1 {
            Layout::Solo
        } else if rows == spans.len() {
            Layout::Distinct
        } else {
            Layout::Ragged
        };
        let Some(charge) = self.table.predict(
            Batch {
                layout,
                spans,
                rows,
            },
            self.policy.quality,
            self.policy.qualified_skip,
            self.forecast,
        )?
        else {
            return Ok(());
        };
        if rows > self.policy.initial_rows && !charge.skipped {
            return Ok(());
        }
        let ms = self.policy.common_ms + charge.ms;
        if self.better(committed, ms, rows)? {
            self.best = Some(Plan {
                choices: spans
                    .iter()
                    .zip(self.slots)
                    .map(|(s, slot)| Choice {
                        root: s.root,
                        offer: slot.offer.filter(|_| s.rows > 1),
                        k: s.rows - 1,
                    })
                    .collect(),
                regime: Regime::Narrow { layout, charge },
                rows,
                expected_matched: matched,
                expected_committed: committed,
                expected_issued_rows: rows as f64,
                expected_ms: ms,
            });
        }
        Ok(())
    }

    fn wide(&mut self) -> Result<(), Error> {
        let slot = &self.slots[0];
        for rows in MIN_TILE..=self.policy.initial_rows.min(slot.max_k + 1) {
            // An exact tile has no fake width or uncharged padding. With the
            // current hard cap of 16, at most two legal tiles can occur.
            for first in std::iter::once(rows).chain(MIN_TILE..=rows - MIN_TILE) {
                let mut ms = self.policy.common_ms;
                let mut expected_rows = 0.;
                let mut tiles = Vec::with_capacity(2);
                let mut start = 0;
                for len in [first, rows - first].into_iter().filter(|&n| n != 0) {
                    let spans = [Span {
                        root: slot.root,
                        first_row: start,
                        rows: len,
                    }];
                    let Some(charge) = self.table.predict(
                        Batch {
                            layout: Layout::Tile,
                            spans: &spans,
                            rows: len,
                        },
                        self.policy.quality,
                        false,
                        self.forecast,
                    )?
                    else {
                        break;
                    };
                    let p = slot.values[start].survival;
                    ms += p * charge.ms;
                    expected_rows += p * len as f64;
                    tiles.push(Tile {
                        first_row: start,
                        rows: len,
                        issue_probability: p,
                        charge,
                    });
                    start += len;
                }
                if start != rows {
                    continue;
                }
                let val = slot.values[rows - 1];
                if self.better(val.committed, ms, rows)? {
                    self.best = Some(Plan {
                        choices: vec![Choice {
                            root: slot.root,
                            offer: slot.offer,
                            k: rows - 1,
                        }],
                        regime: Regime::Wide(tiles),
                        rows,
                        expected_matched: val.matched,
                        expected_committed: val.committed,
                        expected_issued_rows: expected_rows,
                        expected_ms: ms,
                    });
                }
            }
        }
        Ok(())
    }

    fn better(&self, committed: f64, ms: f64, rows: usize) -> Result<bool, Error> {
        let rate = committed / ms;
        if !rate.is_finite() || ms <= 0. || !ms.is_finite() {
            return Err(Error::Cost);
        }
        // Stable tie: use fewer rows, then first choice in caller order;
        // NARROW is visited before WIDE.
        Ok(self.best.as_ref().is_none_or(|best| {
            let prior = best.expected_committed / best.expected_ms;
            rate > prior || (rate == prior && rows < best.rows)
        }))
    }
}
