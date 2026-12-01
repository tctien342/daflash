//! AUX-05 image-token cap selection for a warm service latency budget.
//!
//! The encoder has no timing model: how long a warm encode takes depends on the
//! host, the worker count and the pinning. A caller that must fit a warm
//! service latency budget therefore supplies that budget and a cost table
//! measured where the request will be served. Selection returns the largest
//! measured cap whose conservative cost fits. Nothing is extrapolated: a cap
//! that no measured tier covers is not offered, and a table measured under
//! another worker count or ordered core placement is rejected instead of reused.
//!
//! Costs are conservative observed maxima of single warm encodes. Queueing,
//! projector startup and decode interference are outside this arithmetic, so
//! the caller's budget must already exclude them.
//!
//! A table is one series of one build: every rung must come from the same
//! encoder binary and measurement run. Timings from before a kernel or
//! threading change describe a different encoder, and this module cannot
//! detect a table that mixes them, so the caller certifies the series it
//! supplies.

use std::time::Duration;

use super::{Limits, image::MAX_IMAGE_TOKENS};

/// The worker team a [`Table`] was measured under: the pinned workers,
/// including the lead that ran the encode, and the physical cores they were
/// confined to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Qualification<'a> {
    pub workers: usize,
    pub cores: &'a [usize],
}

impl Qualification<'_> {
    /// A positive worker count with one distinct core per worker.
    fn is_valid(&self) -> bool {
        self.workers > 0
            && self.workers == self.cores.len()
            && self
                .cores
                .iter()
                .enumerate()
                .all(|(index, core)| !self.cores[..index].contains(core))
    }

    /// Core order matters: the first core hosts the lead and first-touches weights.
    fn matches(&self, team: &Self) -> bool {
        self.workers == team.workers && self.cores == team.cores
    }
}

/// One measured rung: an image token cap and the conservative cost of one warm
/// encode at that cap.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tier {
    pub tokens: u32,
    pub observed: Duration,
}

/// Rungs measured on one host under one [`Qualification`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Table<'a> {
    pub qualification: Qualification<'a>,
    pub tiers: &'a [Tier],
}

impl Table<'_> {
    /// A usable table is qualified, nonempty, positive and monotonic: distinct
    /// increasing caps with non-decreasing measured costs.
    fn is_valid(&self) -> bool {
        !self.tiers.is_empty()
            && self.qualification.is_valid()
            && self.tiers.iter().all(|tier| {
                (1..=MAX_IMAGE_TOKENS).contains(&tier.tokens) && tier.observed > Duration::ZERO
            })
            && self
                .tiers
                .windows(2)
                .all(|pair| pair[0].tokens < pair[1].tokens && pair[0].observed <= pair[1].observed)
    }
}

/// Why no cap could be selected.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unsupported {
    /// The table has missing or malformed qualification, invalid caps, or a
    /// non-positive or decreasing cost.
    Table,
    /// The configured team is malformed or does not reproduce the table's
    /// worker count and ordered placement, so its timings do not apply.
    Qualification,
    /// The requested minimum is outside the encoder's accepted token range.
    Minimum,
    /// No measured tier fits: the budget is below every tier at or above the
    /// requested minimum, or the minimum is above the largest measured cap.
    NoCap,
}

/// Largest measured cap that is at least `min_tokens` and no more expensive
/// than `budget`, for a team that reproduces the table's [`Qualification`].
///
/// The returned floor is unchanged. Individual images may still fail to
/// satisfy these limits after aspect-ratio-preserving resize.
pub(crate) fn select(
    table: &Table<'_>,
    budget: Duration,
    min_tokens: u32,
    team: Qualification<'_>,
) -> Result<Limits, Unsupported> {
    if !table.is_valid() {
        return Err(Unsupported::Table);
    }
    if !team.is_valid() || !table.qualification.matches(&team) {
        return Err(Unsupported::Qualification);
    }
    if !(1..=MAX_IMAGE_TOKENS).contains(&min_tokens) {
        return Err(Unsupported::Minimum);
    }
    let max_tokens = table
        .tiers
        .iter()
        .filter(|tier| tier.tokens >= min_tokens && tier.observed <= budget)
        .map(|tier| tier.tokens)
        .max()
        .ok_or(Unsupported::NoCap)?;
    Ok(Limits {
        min_tokens,
        max_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORES: &[usize] = &[24, 25, 26, 27, 28, 29];

    /// Conservative observed maxima of one M2 series of the reference guest:
    /// six workers pinned to cores 24-29, warm projector and page cache, one
    /// encode at a time. The 88-token cost is the worse of the paired A/B
    /// maxima. An example table, not a blessed M3 table or production p95:
    /// later M3 samples have maxima below 1.363 s and 1.865 s at 64 and 88,
    /// respectively. Those are a separate series.
    const M2: &[Tier] = &[
        Tier {
            tokens: 64,
            observed: Duration::from_millis(2_706),
        },
        Tier {
            tokens: 88,
            observed: Duration::from_millis(3_600),
        },
        Tier {
            tokens: 256,
            observed: Duration::from_millis(9_955),
        },
        Tier {
            tokens: 1_024,
            observed: Duration::from_millis(68_554),
        },
    ];

    fn table() -> Table<'static> {
        Table {
            qualification: Qualification {
                workers: 6,
                cores: CORES,
            },
            tiers: M2,
        }
    }

    fn team() -> Qualification<'static> {
        table().qualification
    }

    fn selected(budget: Duration, min_tokens: u32) -> Result<Limits, Unsupported> {
        select(&table(), budget, min_tokens, team())
    }

    fn rejected(budget: Duration, min_tokens: u32) -> Option<Unsupported> {
        selected(budget, min_tokens).err()
    }

    fn cap(budget: Duration, min_tokens: u32) -> u32 {
        selected(budget, min_tokens).unwrap().max_tokens
    }

    #[test]
    fn the_budget_selects_the_largest_measured_fitting_tier() {
        // A 3 s budget is below the 88-token sample, so 64 is the largest cap
        // the measurements support.
        assert_eq!(cap(Duration::from_secs(3), 1), 64);
        assert_eq!(cap(Duration::from_secs(4), 1), 88);
        assert_eq!(cap(Duration::from_secs(10), 1), 256);
        assert_eq!(cap(Duration::from_secs(69), 1), 1_024);
        assert_eq!(selected(Duration::from_secs(3), 1).unwrap().min_tokens, 1);
    }

    #[test]
    fn recalibration_can_admit_a_larger_cap_without_changing_the_budget() {
        let tiers = [
            Tier {
                tokens: 64,
                observed: Duration::from_millis(1_363),
            },
            Tier {
                tokens: 88,
                observed: Duration::from_millis(1_865),
            },
        ];
        let m3 = Table {
            qualification: team(),
            tiers: &tiers,
        };
        assert_eq!(
            select(&m3, Duration::from_secs(3), 1, team())
                .unwrap()
                .max_tokens,
            88
        );
    }

    #[test]
    fn a_tier_cost_is_inclusive_at_its_boundary() {
        assert_eq!(cap(Duration::from_millis(3_600), 1), 88);
        assert_eq!(cap(Duration::from_millis(3_599), 1), 64);
        assert_eq!(cap(Duration::from_millis(68_554), 1), 1_024);
        assert_eq!(cap(Duration::from_millis(68_553), 1), 256);
    }

    #[test]
    fn nothing_is_extrapolated_below_the_first_or_above_the_last_tier() {
        assert_eq!(
            rejected(Duration::from_millis(2_705), 1),
            Some(Unsupported::NoCap)
        );
        assert_eq!(rejected(Duration::ZERO, 1), Some(Unsupported::NoCap));
        // A generous budget still caps at the largest measured tier.
        assert_eq!(cap(Duration::from_secs(3_600), 1), 1_024);
    }

    #[test]
    fn the_minimum_excludes_lower_tiers_and_supported_count_is_one_or_many() {
        assert_eq!(
            rejected(Duration::from_secs(3), 88),
            Some(Unsupported::NoCap)
        );
        assert_eq!(cap(Duration::from_secs(4), 88), 88);
        assert_eq!(cap(Duration::from_secs(10), 128), 256);
        // Above the largest measured cap there is no supported cap at all.
        assert_eq!(
            rejected(Duration::from_secs(3_600), 1_025),
            Some(Unsupported::NoCap)
        );
        for floor in [0, MAX_IMAGE_TOKENS + 1] {
            assert_eq!(
                rejected(Duration::from_secs(30), floor),
                Some(Unsupported::Minimum)
            );
        }
        let single = Table {
            qualification: team(),
            tiers: &M2[..1],
        };
        assert_eq!(
            select(&single, Duration::from_secs(3), 1, team())
                .unwrap()
                .max_tokens,
            64
        );
        assert_eq!(
            select(&single, Duration::from_millis(2_705), 1, team()).err(),
            Some(Unsupported::NoCap)
        );
    }

    #[test]
    fn a_series_that_is_not_monotonic_is_rejected() {
        let descending_caps = [M2[1], M2[0], M2[2], M2[3]];
        let descending_costs = [
            Tier {
                tokens: 64,
                observed: Duration::from_millis(3_600),
            },
            Tier {
                tokens: 88,
                observed: Duration::from_millis(2_706),
            },
        ];
        let duplicate_caps = [M2[0], M2[0]];
        let zero_cap = [Tier {
            tokens: 0,
            observed: Duration::from_millis(2_706),
        }];
        let oversize = [Tier {
            tokens: MAX_IMAGE_TOKENS + 1,
            ..M2[0]
        }];
        let zero_cost = [Tier {
            tokens: 64,
            observed: Duration::ZERO,
        }];
        for tiers in [
            &[][..],
            &descending_caps[..],
            &descending_costs[..],
            &duplicate_caps[..],
            &zero_cap[..],
            &oversize[..],
            &zero_cost[..],
        ] {
            let malformed = Table {
                qualification: team(),
                tiers,
            };
            assert_eq!(
                select(&malformed, Duration::from_secs(3), 1, team()).err(),
                Some(Unsupported::Table),
                "{tiers:?}"
            );
        }
        // Equal costs across caps stay monotonic and remain usable.
        let flat = [
            Tier {
                tokens: 64,
                observed: Duration::from_millis(2_706),
            },
            Tier {
                tokens: 88,
                observed: Duration::from_millis(2_706),
            },
        ];
        let table = Table {
            qualification: team(),
            tiers: &flat,
        };
        assert_eq!(
            select(&table, Duration::from_millis(2_706), 1, team())
                .unwrap()
                .max_tokens,
            88
        );
    }

    #[test]
    fn another_worker_count_or_placement_is_rejected() {
        let five = Qualification {
            workers: 5,
            cores: &CORES[..5],
        };
        let elsewhere = Qualification {
            workers: 6,
            cores: &[16, 17, 18, 19, 20, 21],
        };
        let duplicated = Qualification {
            workers: 6,
            cores: &[24, 24, 25, 26, 27, 28],
        };
        let empty_cores = Qualification {
            workers: 6,
            cores: &[],
        };
        for candidate in [five, elsewhere, duplicated, empty_cores] {
            assert_eq!(
                select(&table(), Duration::from_secs(3), 1, candidate).err(),
                Some(Unsupported::Qualification),
                "{candidate:?}"
            );
        }
        // Reordering changes the lead and which core gets each chunk.
        let reordered = Qualification {
            workers: 6,
            cores: &[29, 27, 25, 24, 28, 26],
        };
        assert_eq!(
            select(&table(), Duration::from_secs(3), 1, reordered).err(),
            Some(Unsupported::Qualification)
        );
        // An unqualified table is rejected before the team is compared.
        let unqualified = Table {
            qualification: empty_cores,
            tiers: M2,
        };
        assert_eq!(
            select(&unqualified, Duration::from_secs(3), 1, team()).err(),
            Some(Unsupported::Table)
        );
    }
}
