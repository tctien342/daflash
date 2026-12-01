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

// Internal verifier fixture only; the release graph has no verification caller.
#[cfg(test)]
mod decode;

pub mod scheduler;
pub mod serving;

// Internal M5 fixture target; no serving or provider registration.
#[cfg(test)]
mod tools_media;

mod vision;
// Internal host-transfer candidate; no runtime caller.
#[cfg(test)]
mod transport;

// Local M6 fixture linkage only; production has no telemetry caller.
#[cfg(test)]
mod telemetry;

// Standalone disk-backed PLE fixture; no release caller.
#[cfg(test)]
mod cache {
    pub(crate) mod ple_ranges;
}
