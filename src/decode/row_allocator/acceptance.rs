use super::{Error, MAX_ROWS};
use crate::decode::drafter::{DraftFeedback, DraftProposal, DrafterId};

// The prior strength is a policy constant, not the number of observed trials.
// Position confidence is one prior mean, not an independent likelihood.
const PRIOR: f64 = 4.0;
const MAX_EVIDENCE: f64 = 4096.0;

#[derive(Clone, Copy, Debug, Default)]
struct Evidence {
    hits: f64,
    misses: f64,
}

impl Evidence {
    fn mean(self, confidence: f32) -> f64 {
        // Keep proper Betas even when the input heuristic is exactly 0 or 1.
        let prior = f64::from(confidence).clamp(0.01, 0.99) * PRIOR;
        (prior + self.hits) / (PRIOR + self.hits + self.misses)
    }
    fn record(&mut self, hit: bool) {
        if self.hits + self.misses >= MAX_EVIDENCE {
            self.hits *= 0.5;
            self.misses *= 0.5;
        }
        if hit {
            self.hits += 1.0;
        } else {
            self.misses += 1.0;
        }
    }
}

/// Owned by an admitted slot/producer/profile, never shared across those
/// identities implicitly. Its owner supplies settled observations exactly once.
#[derive(Clone)]
pub(crate) struct Acceptance {
    drafter: DrafterId,
    depths: [Evidence; MAX_ROWS - 1],
}

impl Acceptance {
    pub(crate) fn new(drafter: DrafterId) -> Self {
        Self {
            drafter,
            depths: [Evidence::default(); MAX_ROWS - 1],
        }
    }
    pub(super) fn estimate(
        &self,
        drafter: DrafterId,
        confidence: &[f32],
        out: &mut [f64],
    ) -> Result<(), Error> {
        if drafter != self.drafter || out.len() > self.depths.len() || out.len() > confidence.len()
        {
            return Err(Error::InvalidOffer);
        }
        for ((out, evidence), &c) in out.iter_mut().zip(&self.depths).zip(confidence) {
            if !(0.0..=1.0).contains(&c) {
                return Err(Error::InvalidOffer);
            }
            *out = evidence.mean(c);
        }
        Ok(())
    }
    pub(crate) fn observe(
        &mut self,
        proposal: &DraftProposal,
        selected: usize,
        f: DraftFeedback,
    ) -> Result<(), Error> {
        if proposal.id != f.offer
            || proposal.drafter != self.drafter
            || selected > proposal.tokens.len()
        {
            return Err(Error::InvalidOffer);
        }
        self.record(selected, f.reached, f.matched, f.looped)
    }
    pub(super) fn record(
        &mut self,
        selected: usize,
        reached: usize,
        matched: usize,
        looped: bool,
    ) -> Result<(), Error> {
        if selected > self.depths.len()
            || reached > selected
            || matched > reached
            || reached - matched > 1
        {
            return Err(Error::InvalidFeedback);
        }
        for (depth, evidence) in self.depths[..reached].iter_mut().enumerate() {
            evidence.record(!looped && depth < matched);
        }
        Ok(())
    }
}
