//! Decode-side interventions. The slot owner, not the detector, restores and
//! pre-fills the model. No token here is a target commit or client output.
use super::{Error, Phase};
use crate::decode::drafter::DraftRoot;

const MAX_TEMPLATE: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Visibility {
    Thinking,
    Private,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToolEnd {
    /// A tool frame is open: termination is legal only through DEC-04.
    GrammarDeadEnd,
    /// The grammar can still extend the frame. Do not stop it.
    LiveGrammar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotView {
    pub root: DraftRoot,
    pub phase: Phase,
    /// Irrevocable output frontier in the same absolute input coordinates.
    pub flushed: usize,
    /// Earliest exact DEC-04 restore point the owner can still access.
    pub restore_floor: usize,
    /// Absolute ceiling, including any private-frame overhead.
    pub capacity: usize,
    /// None when the bound template has no private frame. Otherwise this is
    /// the number of envelope IDs in addition to the checked payload.
    pub private_overhead: Option<usize>,
    pub tool_end: ToolEnd,
}

impl SlotView {
    pub(super) fn valid(self) -> bool {
        let frontier = self.root.consumed_position;
        self.root.generation != 0
            && self.flushed <= frontier
            && self.restore_floor <= frontier
            && frontier <= self.capacity
    }
}

/// Versioned tokenized payloads admitted per model/template/language by the
/// caller. The guard never accepts arbitrary request text for injection.
#[derive(Clone)]
pub(crate) struct Templates {
    pub(super) version: u32,
    pub(super) mild: Vec<u32>,
    pub(super) firm: Vec<u32>,
    pub(super) thinking_close: Vec<u32>,
    pub(super) thinking_visibility: Visibility,
}

impl Templates {
    pub(crate) fn checked(
        version: u32,
        mild: Vec<u32>,
        firm: Vec<u32>,
        thinking_close: Vec<u32>,
        thinking_visibility: Visibility,
        vocab: u32,
        forbidden_payload: &[u32],
    ) -> Result<Self, Error> {
        let valid = |ids: &[u32]| {
            (1..=MAX_TEMPLATE).contains(&ids.len()) && ids.iter().all(|&id| id < vocab)
        };
        if version == 0
            || !valid(&mild)
            || !valid(&firm)
            || !valid(&thinking_close)
            || mild
                .iter()
                .chain(&firm)
                .any(|id| forbidden_payload.contains(id) || thinking_close.contains(id))
        {
            return Err(Error::Template);
        }
        Ok(Self {
            version,
            mild,
            firm,
            thinking_close,
            thinking_visibility,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Intervention {
    Steer {
        template_version: u32,
        payload: Vec<u32>,
        visibility: Visibility,
        /// Last full repetition withheld in its entirety, if one exists.
        rollback: Option<usize>,
        /// End of the would-be prefill, including envelope IDs if private.
        expected_frontier: usize,
    },
    CloseThinking {
        tokens: Vec<u32>,
        expected_frontier: usize,
    },
    StopAnswer,
    /// Use the existing local grammar failure at a dead end, not a forced
    /// end token that could expose a partial tool frame.
    StopToolAtDeadEnd,
}

impl Intervention {
    pub(super) fn expected(self: &Self, old: SlotView) -> Applied {
        let (frontier, phase, terminated, injected) = match self {
            Self::Steer {
                expected_frontier,
                visibility,
                payload,
                ..
            } => (
                *expected_frontier,
                old.phase,
                false,
                payload.len()
                    + if *visibility == Visibility::Private {
                        old.private_overhead.unwrap_or(0)
                    } else {
                        0
                    },
            ),
            Self::CloseThinking {
                expected_frontier, ..
            } => (*expected_frontier, Phase::Answer, false, 0),
            Self::StopAnswer | Self::StopToolAtDeadEnd => {
                (old.root.consumed_position, old.phase, true, 0)
            }
        };
        Applied {
            root: DraftRoot {
                consumed_position: frontier,
                ..old.root
            },
            phase,
            terminated,
            injected,
        }
    }
}

pub(crate) struct Plan {
    pub(super) nonce: u64,
    pub(super) event: u64,
    pub(super) level: u8,
    pub(super) before: SlotView,
    pub(super) intervention: Intervention,
}

impl Plan {
    pub(crate) fn before(&self) -> SlotView {
        self.before
    }
    pub(crate) fn level(&self) -> u8 {
        self.level
    }
    pub(crate) fn intervention(&self) -> &Intervention {
        &self.intervention
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Applied {
    pub root: DraftRoot,
    pub phase: Phase,
    pub terminated: bool,
    /// Context IDs inserted by steering, not user-output usage.
    pub injected: usize,
}

pub(crate) enum ApplyResult {
    Settled(Applied),
    /// Confirmed no state or user-visible effect was applied.
    Refused,
    /// Partial application or unknown state: never replay this action.
    Uncertain,
}

/// One serialized owner of the actual slot. It must compare `plan.before` to
/// its current state *before* mutation and either restore/prefill as one
/// transaction, refuse untouched, or report uncertainty. The decoder cannot
/// manufacture checkpoint or private-frame custody. A private steer must
/// never stream, bill, or execute tools, and any prefix containing it remains
/// local to the continuing slot; visible thinking uses steering-only usage.
pub(crate) trait ActionOwner {
    fn current(&self) -> SlotView;
    fn apply_checked(&mut self, plan: &Plan) -> ApplyResult;
}

/// Fail closed if the last full repetition is not wholly in the owner's
/// unflushed and restorable window. No less precise rollback is substituted.
pub(super) fn steering(
    templates: &Templates,
    level: u8,
    view: SlotView,
    repetition: Option<&std::ops::Range<usize>>,
) -> Option<Intervention> {
    let payload = if level == 2 {
        &templates.mild
    } else {
        &templates.firm
    };
    let visibility = match view.phase {
        Phase::Thinking => templates.thinking_visibility,
        Phase::Answer => Visibility::Private,
        Phase::ToolArguments => return None,
    };
    let frontier = view.root.consumed_position;
    let (rollback, overhead) = match visibility {
        Visibility::Thinking => (None, 0),
        Visibility::Private => {
            let overhead = view.private_overhead?;
            let last = repetition?;
            if last.start < view.flushed
                || last.start < view.restore_floor
                || last.start >= last.end
                || last.end != frontier
                || last.end - last.start > 128
            {
                return None;
            }
            (Some(last.start), overhead)
        }
    };
    let expected_frontier = rollback
        .unwrap_or(frontier)
        .checked_add(payload.len())?
        .checked_add(overhead)?;
    if expected_frontier > view.capacity {
        return None;
    }
    Some(Intervention::Steer {
        template_version: templates.version,
        payload: payload.clone(),
        visibility,
        rollback,
        expected_frontier,
    })
}

pub(super) fn ending(templates: &Templates, view: SlotView) -> Option<Intervention> {
    match view.phase {
        Phase::Thinking => {
            let expected_frontier = view
                .root
                .consumed_position
                .checked_add(templates.thinking_close.len())?;
            (expected_frontier <= view.capacity).then(|| Intervention::CloseThinking {
                tokens: templates.thinking_close.clone(),
                expected_frontier,
            })
        }
        Phase::Answer => Some(Intervention::StopAnswer),
        Phase::ToolArguments if view.tool_end == ToolEnd::GrammarDeadEnd => {
            Some(Intervention::StopToolAtDeadEnd)
        }
        Phase::ToolArguments => None,
    }
}
