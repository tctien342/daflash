//! KER-01/KER-04/DEV-01/DEV-05: opt-in acceptance of the routed expert
//! projections on a pair of real SM120 cards, test-target wiring only.
//! Ordinary `cargo test` needs no GPU compiler, driver or cubin; the ignored
//! checks read paths, cases and identities from the environment.
//!
//! The layer-0 MoE check runs every routed and shared projection of the whole
//! feed-forward over one traced operand and compares each plane with the G1 CPU
//! capture, which is the only reference that covers the composition.
//!
//! This file is the target root only: it declares the modules the inventory
//! path and the packed planes need and splices in one file per accepted
//! feature, so every `#[test]` keeps its flat name. The shared fixture,
//! comparator and capture plumbing live in `q5_down_support`.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use std::{env, path::Path};

use daflash::{
    assets,
    kernels::{self, dot_row},
    loader::{self, VerifiedShard},
    manifest::{self, DType},
    model, pack,
};

#[path = "q5_plane.rs"]
mod q5_plane;

// The test target compiles the real inventory path module instead of a fork of
// it. Its CUDA siblings also see the library's pack and schema through the
// imports above.
#[allow(dead_code)]
#[path = "../mod.rs"]
mod backends;

mod residency;
mod residency_test;
#[path = "q5_down_support.rs"]
mod support;

use support::*;

include!("q5_down_planes.rs");
include!("q5_down_matrix.rs");
include!("q5_down_moe.rs");
include!("q5_down_compare.rs");
