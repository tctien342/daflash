//! MOD-05 (device route): the checked plan the two-card Qwen4 session reads before it
//! dispatches a launch.
//!
//! Shapes and bytes only. Nothing here touches a card, reads a file or names a kernel:
//! [`plan::Qwen4Plan::check`] takes the pack's checked `Qwen4Config` plus the session's
//! card split, and returns either the per-layer device state the session must allocate or
//! a diagnostic naming the first key the route cannot serve.
//!
//! The path is the eval-owned one: two cards, contiguous ascending target-layer runs, and
//! the CPU graph as the token-commit frontier. It is registered beside the CUDA session
//! that reads it rather than under `src/model`, whose variant table answers a different
//! question (what a pack may contain) from this one (what the SM120 images can run).

mod plan;
mod ple_rows;

#[cfg(test)]
#[path = "plan_test.rs"]
mod plan_test;

#[cfg(test)]
#[path = "session_test.rs"]
mod session_test;

#[allow(unused_imports)] // The session's pre-dispatch check is the only caller (next slice).
pub(crate) use plan::{Card, Layer, MAX_TOKENS, Qwen4Plan};
#[allow(unused_imports)] // The session gathers the rows; the CPU graph gathers its own.
pub(crate) use ple_rows::rows as ple_rows;
