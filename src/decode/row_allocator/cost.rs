//! Width geometry and wall-cost forecasts, not backend capabilities.
use super::{Error, MAX_ROWS, MIN_TILE};
use crate::decode::drafter::DraftRoot;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    Solo,
    Distinct,
    Ragged,
    Tile,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Traffic {
    /// Expert union across layers, summed in the units of the supplied curve.
    pub union: u32,
    /// Distinct true misses in that same union, not individual rank uses.
    pub misses: u32,
}

impl Traffic {
    fn valid(self) -> bool {
        self.misses <= self.union
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quality {
    Lossless,
    Performance,
    ExtraPerformance,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SkipEvidence {
    pub remaining: Traffic,
    pub all_users_tail: bool,
    pub true_miss_only: bool,
    pub alternatives_checked: bool,
    pub singular_owner: bool,
    pub weights_and_guards_pass: bool,
    pub increased_k: bool,
}

impl SkipEvidence {
    fn effective(self, full: Traffic) -> bool {
        // A skip removes a missing distinct expert from both summed counts.
        self.all_users_tail
            && self.true_miss_only
            && self.alternatives_checked
            && self.singular_owner
            && self.weights_and_guards_pass
            && !self.increased_k
            && self.remaining.valid()
            && self.remaining.misses < full.misses
            && full.union.checked_sub(self.remaining.union)
                == Some(full.misses - self.remaining.misses)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Forecast {
    pub full: Traffic,
    /// Attestation from the profile/route owner for this exact batch. No
    /// runtime skip mask is chosen or authorized by the allocator.
    pub skip: Option<SkipEvidence>,
    /// Additional non-overlapping waits/catch-up not included in the curve.
    pub extra_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub root: DraftRoot,
    pub first_row: usize,
    pub rows: usize,
}

pub(crate) struct Batch<'a> {
    pub layout: Layout,
    pub spans: &'a [Span],
    pub rows: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Cell {
    pub layout: Layout,
    pub rows: usize,
    pub base_ms: f64,
    pub per_union_ms: f64,
    pub per_miss_ms: f64,
}

/// Only an explicit cell enables the corresponding width/layout, never an
/// extrapolation from another width. Profile/table identity is caller owned.
pub(crate) struct CostTable {
    cells: [[Option<Cell>; MAX_ROWS + 1]; 4],
}

impl CostTable {
    pub(crate) fn new(cells: impl IntoIterator<Item = Cell>) -> Result<Self, Error> {
        let mut this = Self {
            cells: [[None; MAX_ROWS + 1]; 4],
        };
        for c in cells {
            if c.rows == 0
                || c.rows > MAX_ROWS
                || (c.layout == Layout::Tile && c.rows < MIN_TILE)
                || !c.base_ms.is_finite()
                || c.base_ms <= 0.0
                || !valid_extra(c.per_union_ms)
                || !valid_extra(c.per_miss_ms)
                || this.cells[c.layout as usize][c.rows].replace(c).is_some()
            {
                return Err(Error::Cost);
            }
        }
        Ok(this)
    }

    pub(super) fn predict(
        &self,
        batch: Batch<'_>,
        quality: Quality,
        qualified_skip: bool,
        forecast: &impl Fn(Batch<'_>) -> Option<Forecast>,
    ) -> Result<Option<Charge>, Error> {
        let Some(cell) = self.cells[batch.layout as usize][batch.rows] else {
            return Ok(None);
        };
        let tile = batch.layout == Layout::Tile;
        let Some(f) = forecast(batch) else {
            return Ok(None);
        };
        if !f.full.valid() || !valid_extra(f.extra_ms) {
            return Err(Error::Cost);
        }
        // WIDE uses prefill kernels; keep all experts for that regime.
        let skip = f.skip.filter(|s| {
            !tile && quality != Quality::Lossless && qualified_skip && s.effective(f.full)
        });
        let effective = skip.map_or(f.full, |s| s.remaining);
        let ms = cell.base_ms
            + cell.per_union_ms * f64::from(effective.union)
            + cell.per_miss_ms * f64::from(effective.misses)
            + f.extra_ms;
        if !ms.is_finite() || ms <= 0.0 {
            return Err(Error::Cost);
        }
        Ok(Some(Charge {
            full: f.full,
            effective,
            ms,
            skipped: skip.is_some(),
        }))
    }
}

pub(super) fn valid_extra(n: f64) -> bool {
    n.is_finite() && n >= 0.0
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Charge {
    pub full: Traffic,
    pub effective: Traffic,
    pub ms: f64,
    pub skipped: bool,
}
