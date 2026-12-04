//! DEC-02/03/05, PRO-04: decisions on target rows, without state or publication.

pub(crate) mod drafter;
pub(crate) mod loop_guard;
pub(crate) mod row_allocator;

#[cfg(test)]
mod tests;

/// Remaining token positions, measured from the same committed frontier.
/// Credit is the caller's token allowance for this window, not an SSE count.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub context: usize,
    pub output: usize,
    pub credit: usize,
    pub phase: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Window<'a> {
    pub vocab: usize,
    pub limits: Limits,
    pub eos: &'a [u32],
    pub phase_boundary: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct Proposal<R> {
    pub id: u32,
    /// The decision row after the prefix preceding this proposed ID.
    pub row: R,
}

#[derive(Clone, Copy)]
pub(crate) struct GreedyRow<'a> {
    pub logits: &'a [f32],
    /// When present, false entries are ineligible. Logits must still be finite.
    pub allowed: Option<&'a [bool]>,
}

#[derive(Clone, Copy)]
pub(crate) struct SampledRow<'a> {
    /// Full vocabulary masses after the target sampler and grammar.
    pub p: &'a [f64],
    /// Full vocabulary masses of the *actual* draft distribution after its
    /// mask and prior. Zero encodes a masked/out-of-support ID.
    pub q: &'a [f64],
    pub accept_draw: f64,
    pub residual_draw: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct SampledBonus<'a> {
    pub p: &'a [f64],
    pub draw: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Extra {
    Correction(u32),
    Bonus(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    Eos,
    PhaseBoundary,
}

/// Take these first `accepted` IDs from the same proposal list, then `extra`.
/// A terminal ID is included in this selection; nothing here counts as committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub accepted: usize,
    pub extra: Option<Extra>,
    pub stop: Option<Stop>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum VerifyError {
    Shape,
    TokenOutOfVocab,
    OverLimit,
    InvalidLogit,
    EmptyMask,
    InvalidMass,
    NoDraftSupport,
    InvalidSample,
    EmptyResidual,
    MissingBonus,
}

pub(crate) fn verify_greedy(
    window: Window<'_>,
    proposals: &[Proposal<GreedyRow<'_>>],
    bonus: Option<GreedyRow<'_>>,
) -> Result<Candidate, VerifyError> {
    verify(
        window,
        proposals,
        |proposal| {
            let want = first_max(window.vocab, proposal.row)?;
            Ok((want != proposal.id).then_some(want))
        },
        || first_max(window.vocab, bonus.ok_or(VerifyError::MissingBonus)?),
    )
}

pub(crate) fn verify_sampled(
    window: Window<'_>,
    proposals: &[Proposal<SampledRow<'_>>],
    bonus: Option<SampledBonus<'_>>,
) -> Result<Candidate, VerifyError> {
    verify(
        window,
        proposals,
        |proposal| sample_proposal(window.vocab, *proposal),
        || {
            let SampledBonus { p, draw } = bonus.ok_or(VerifyError::MissingBonus)?;
            check_draw(draw)?;
            let p = Mass::new(window.vocab, p)?;
            select(p.weights.iter().copied(), p.total, draw).ok_or(VerifyError::InvalidMass)
        },
    )
}

/// Check and decide only rows reachable along this branch. Nothing consumes
/// caller RNG or mutates the frontier, including when a later reached row fails.
fn verify<R>(
    window: Window<'_>,
    proposals: &[Proposal<R>],
    decide: impl Fn(&Proposal<R>) -> Result<Option<u32>, VerifyError>,
    bonus: impl FnOnce() -> Result<u32, VerifyError>,
) -> Result<Candidate, VerifyError> {
    let max_id = window
        .vocab
        .checked_sub(1)
        .and_then(|id| u32::try_from(id).ok())
        .ok_or(VerifyError::Shape)?;
    if window.eos.iter().any(|&id| id > max_id)
        || window.phase_boundary.is_some_and(|id| id > max_id)
    {
        return Err(VerifyError::TokenOutOfVocab);
    }
    let limits = window.limits;
    let bound = limits
        .context
        .min(limits.output)
        .min(limits.credit)
        .min(limits.phase);
    if proposals.len() > bound {
        return Err(VerifyError::OverLimit);
    }
    let stop = |id| {
        if window.eos.contains(&id) {
            Some(Stop::Eos)
        } else if window.phase_boundary == Some(id) {
            Some(Stop::PhaseBoundary)
        } else {
            None
        }
    };
    for (i, proposal) in proposals.iter().enumerate() {
        if proposal.id > max_id {
            return Err(VerifyError::TokenOutOfVocab);
        }
        if let Some(id) = decide(proposal)? {
            return Ok(Candidate {
                accepted: i,
                extra: Some(Extra::Correction(id)),
                stop: stop(id),
            });
        }
        if let Some(stop) = stop(proposal.id) {
            return Ok(Candidate {
                accepted: i + 1,
                extra: None,
                stop: Some(stop),
            });
        }
    }
    let id = if proposals.len() < bound {
        Some(bonus()?)
    } else {
        None
    };
    Ok(Candidate {
        accepted: proposals.len(),
        extra: id.map(Extra::Bonus),
        stop: id.and_then(stop),
    })
}

fn first_max(vocab: usize, row: GreedyRow<'_>) -> Result<u32, VerifyError> {
    if row.logits.len() != vocab || row.allowed.is_some_and(|mask| mask.len() != vocab) {
        return Err(VerifyError::Shape);
    }
    let mut best = None;
    let mut max = f32::NEG_INFINITY;
    for (id, &x) in row.logits.iter().enumerate() {
        if !x.is_finite() {
            return Err(VerifyError::InvalidLogit);
        }
        if row.allowed.is_none_or(|mask| mask[id]) && x > max {
            best = Some(id as u32);
            max = x;
        }
    }
    best.ok_or(VerifyError::EmptyMask)
}

struct Mass<'a> {
    weights: &'a [f64],
    total: f64,
}

impl<'a> Mass<'a> {
    fn new(vocab: usize, weights: &'a [f64]) -> Result<Self, VerifyError> {
        if weights.len() != vocab {
            return Err(VerifyError::Shape);
        }
        let mut total = 0.0;
        let mut smallest = f64::INFINITY;
        for &x in weights {
            if !x.is_finite() || x < 0.0 {
                return Err(VerifyError::InvalidMass);
            }
            if x > 0.0 {
                smallest = smallest.min(x);
            }
            total += x;
        }
        if !total.is_finite() || total == 0.0 || smallest / total == 0.0 {
            return Err(VerifyError::InvalidMass);
        }
        Ok(Self { weights, total })
    }

    fn probability(&self, id: usize) -> f64 {
        self.weights[id] / self.total
    }
}

fn check_draw(draw: f64) -> Result<(), VerifyError> {
    if (0.0..1.0).contains(&draw) {
        Ok(())
    } else {
        Err(VerifyError::InvalidSample)
    }
}

fn sample_proposal(
    vocab: usize,
    proposal: Proposal<SampledRow<'_>>,
) -> Result<Option<u32>, VerifyError> {
    let SampledRow {
        p,
        q,
        accept_draw,
        residual_draw,
    } = proposal.row;
    check_draw(accept_draw)?;
    check_draw(residual_draw)?;
    let p = Mass::new(vocab, p)?;
    let q = Mass::new(vocab, q)?;
    let id = proposal.id as usize;
    let px = p.probability(id);
    let qx = q.probability(id);
    if qx == 0.0 {
        return Err(VerifyError::NoDraftSupport);
    }
    if px >= qx || accept_draw < px / qx {
        return Ok(None);
    }
    // Include the entire vocabulary, even where the drafter never samples.
    let residual = (0..vocab).map(|i| (p.probability(i) - q.probability(i)).max(0.0));
    let total = residual.clone().sum::<f64>();
    select(residual, total, residual_draw)
        .map(Some)
        .ok_or(VerifyError::EmptyResidual)
}

fn select(weights: impl Iterator<Item = f64>, total: f64, draw: f64) -> Option<u32> {
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let mut cumulative = 0.0;
    for (id, x) in weights.enumerate() {
        cumulative += x;
        if x > 0.0 && draw < cumulative / total {
            return Some(id as u32);
        }
    }
    None
}
