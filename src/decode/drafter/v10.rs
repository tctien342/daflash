//! V10 adapter. The session, device ownership and settlement stay with the
//! caller; this layer never sees HNext pointers or a CUDA context.
use super::*;
use std::time::Instant;

pub(crate) struct GreedyChain {
    pub tokens: Vec<u32>,
    /// Measured/configured allocation signal, not the model's sampled q.
    pub confidence: Vec<f32>,
}

/// The owning V10 session implements this over its exact root lease. Draft
/// work is private. `catch_up` rewinds speculative state and replays the
/// canonical consumed span (including ordinary decode), using the target
/// owner's retained HNext values. It is not a target commit.
pub(crate) trait V10Session {
    fn greedy(
        &mut self,
        ctx: &DraftContext<'_>,
        limit: usize,
    ) -> Result<Option<GreedyChain>, DraftError>;
    fn catch_up(&mut self, delta: &CommittedDelta<'_>) -> Result<(), DraftError>;
}

pub(crate) struct V10<S> {
    session: S,
    cursor: Cursor,
    /// A submit may have queued work even if no eligible proposal survived.
    needs_observation: bool,
    usable: bool,
}

impl<S: V10Session> V10<S> {
    pub(crate) fn attach(session: S, ctx: &DraftContext<'_>) -> Result<Self, DraftError> {
        Ok(Self {
            session,
            cursor: Cursor::new(ctx)?,
            needs_observation: false,
            usable: true,
        })
    }
}

impl<S: V10Session> Drafter for V10<S> {
    fn propose(
        &mut self,
        ctx: &DraftContext<'_>,
        budget: DraftBudget,
    ) -> Result<Option<DraftProposal>, DraftError> {
        if !self.usable {
            return Err(DraftError::Backend);
        }
        self.cursor.check_context(ctx)?;
        let cap = budget.cap().min(3);
        if cap == 0 || ctx.mode != DraftMode::Greedy {
            return Ok(None);
        }
        if self.needs_observation {
            return Err(DraftError::InvalidProposal);
        }
        let start = Instant::now();
        self.usable = false;
        let chain = self.session.greedy(ctx, cap)?;
        self.needs_observation = true;
        let proposal = if let Some(mut chain) = chain {
            if chain.tokens.is_empty()
                || chain.tokens.len() > cap
                || chain.confidence.len() != chain.tokens.len()
                || chain.tokens.iter().any(|&id| id >= ctx.vocab)
                || chain.confidence.iter().any(|s| !(0.0..=1.0).contains(s))
            {
                return Err(DraftError::InvalidProposal);
            }
            let len = (0..chain.tokens.len())
                .take_while(|&i| ctx.allows(&chain.tokens[..i], chain.tokens[i]))
                .count();
            chain.tokens.truncate(len);
            chain.confidence.truncate(len);
            if len == 0 {
                None
            } else {
                Some(self.cursor.issue(
                    DrafterId::V10,
                    chain.tokens,
                    chain.confidence,
                    vec![None; len],
                    start.elapsed(),
                )?)
            }
        } else {
            None
        };
        self.usable = true;
        Ok(proposal)
    }

    fn validate_offer(
        &self,
        ctx: &DraftContext<'_>,
        offer: &DraftProposal,
    ) -> Result<(), DraftError> {
        if !self.usable {
            return Err(DraftError::Backend);
        }
        if ctx.mode != DraftMode::Greedy {
            return Err(DraftError::InvalidProposal);
        }
        self.cursor.check_offer(ctx, offer, DrafterId::V10)
    }

    fn observe(&mut self, delta: &CommittedDelta<'_>) -> Result<(), DraftError> {
        if !self.usable {
            return Err(DraftError::Backend);
        }
        self.cursor.validate_delta(delta)?;
        self.usable = false;
        self.session.catch_up(delta)?;
        self.cursor.advance(delta);
        self.needs_observation = false;
        self.usable = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        greedy_calls: usize,
        observed: Vec<Vec<u32>>,
        fail: bool,
    }
    impl V10Session for Fixture {
        fn greedy(
            &mut self,
            _ctx: &DraftContext<'_>,
            limit: usize,
        ) -> Result<Option<GreedyChain>, DraftError> {
            self.greedy_calls += 1;
            Ok(Some(GreedyChain {
                tokens: vec![2, 3, 4][..limit].to_vec(),
                confidence: vec![0.7; limit],
            }))
        }
        fn catch_up(&mut self, d: &CommittedDelta<'_>) -> Result<(), DraftError> {
            if self.fail {
                return Err(DraftError::Backend);
            }
            self.observed
                .push(d.consumed.iter().map(|t| t.id).collect());
            Ok(())
        }
    }
    fn tok(id: u32) -> Token {
        Token {
            id,
            source: Source::Generated,
        }
    }
    fn context() -> DraftContext<'static> {
        DraftContext {
            root: DraftRoot {
                slot_id: 2,
                generation: 1,
                consumed_position: 0,
            },
            history: &[],
            pending: tok(1),
            vocab: 8,
            mode: DraftMode::Greedy,
            eligible: None,
            loop_open: false,
        }
    }
    fn budget() -> DraftBudget {
        DraftBudget {
            tokens: 4,
            target_rows: 4,
            bytes: 4096,
            bytes_per_row: NonZeroUsize::MIN,
        }
    }
    fn adapter(ctx: &DraftContext<'_>) -> V10<Fixture> {
        V10::attach(
            Fixture {
                greedy_calls: 0,
                observed: vec![],
                fail: false,
            },
            ctx,
        )
        .unwrap()
    }

    #[test]
    fn greedy_q_is_one_hot_and_only_canonical_inputs_reach_the_backend() {
        let mut ctx = context();
        ctx.eligible = Some(&|prefix, _| prefix.is_empty());
        let mut d = adapter(&ctx);
        let p = (&mut d as &mut dyn Drafter)
            .propose(&ctx, budget())
            .unwrap()
            .unwrap();
        assert_eq!(p.tokens, [2]);
        assert_eq!(p.q, [DraftMass::Point(2)]);
        assert_eq!(p.confidence, [0.7]);
        assert_eq!(p.sources, [None]);
        let mut other = adapter(&ctx);
        let foreign = other.propose(&ctx, budget()).unwrap().unwrap().id;
        let mut delta = CommittedDelta {
            old: ctx.root,
            new: DraftRoot {
                consumed_position: 1,
                ..ctx.root
            },
            emitted: &[6],
            consumed: &[tok(1)],
            pending: Some(tok(6)),
            feedback: Some(DraftFeedback {
                offer: foreign,
                reached: 1,
                matched: 0,
                looped: false,
            }),
        };
        assert_eq!(d.observe(&delta), Err(DraftError::InvalidFeedback));
        assert!(d.session.observed.is_empty());
        delta.feedback.as_mut().unwrap().offer = p.id;
        d.observe(&delta).unwrap();
        assert_eq!(d.session.observed, [vec![1]]);
        assert_eq!(d.observe(&delta), Err(DraftError::StaleRoot));
    }

    #[test]
    fn sampled_and_zero_budget_never_call_v10_and_catchup_error_fails_closed() {
        let mut ctx = context();
        let mut d = adapter(&ctx);
        ctx.mode = DraftMode::Sampled;
        assert!(d.propose(&ctx, budget()).unwrap().is_none());
        ctx.mode = DraftMode::Greedy;
        assert!(
            d.propose(
                &ctx,
                DraftBudget {
                    target_rows: 1,
                    ..budget()
                }
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(d.session.greedy_calls, 0);
        let delta = CommittedDelta {
            old: ctx.root,
            new: DraftRoot {
                consumed_position: 1,
                ..ctx.root
            },
            emitted: &[],
            consumed: &[tok(1)],
            pending: None,
            feedback: None,
        };
        d.session.fail = true;
        assert_eq!(d.observe(&delta), Err(DraftError::Backend));
        assert_eq!(d.propose(&ctx, budget()).unwrap_err(), DraftError::Backend);
    }
}
