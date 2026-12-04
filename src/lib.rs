//! CPU-first DaFlash inference engine.
pub mod assets;
pub mod config;
pub mod kernels;
pub mod loader;
pub mod manifest;
pub mod model;
pub mod pack;
pub mod profiles;

pub mod request;
pub mod slots;
pub mod wire;

pub mod cpu;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod backends;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "backends/cuda/mod.rs"]
pub mod gpu_experts;

// MOD-05 device route: the checked plan the two-card Qwen4 session reads before it
// dispatches. Internal only, and its own file tree, so the variant table answers what a
// pack may contain while this answers what the SM120 images can run.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "models/qwen4/mod.rs"]
pub(crate) mod qwen4_plan;

// Internal verifier fixture only; the release graph has no verification caller.
#[cfg(test)]
mod decode;

pub mod scheduler;
pub mod serving;

// Private tool-frame grammar and the fixture-only mini-tool pipeline.
mod tools_media;

mod vision;
// Internal host-transfer candidate; no runtime caller.
#[cfg(test)]
mod transport;

// Live OPS-02 statistics; replay and logs remain test-only.
mod telemetry;

// Cache, residency and checkpoint candidates.
mod cache;
