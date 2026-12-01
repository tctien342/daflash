//! Test-target wiring only: the CPU library and binary do not register this candidate.
use daflash::{kernels, manifest};

#[path = "../src/backends/mod.rs"]
mod backends;
