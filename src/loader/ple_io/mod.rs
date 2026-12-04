//! Candidate-only PLE transport. This is not a generation authority.
// Candidate primitives stay unregistered until a generation owner supplies a
// qualified backing and a caller owns the ticket and final-consumer lifetime.
#[allow(dead_code)]
mod demand_map;
#[allow(dead_code)]
mod file;
// Shared low-level direct-descriptor policy; q4-device consumes these accessors.
#[cfg(target_os = "linux")]
pub(crate) mod linux;
#[allow(dead_code)]
mod positional;
#[allow(dead_code)]
mod range;

// No production caller in this slice; the generation owner wires this seam.
#[allow(dead_code)]
mod reader;
// No production caller in this slice; the seam is registered for the generation owner.
#[allow(unused_imports)]
pub(crate) use reader::{Backend, BatchReport, Choice, Error, PleReader, Reason};

// The direct lanes exist only where a direct descriptor does.
#[cfg(target_os = "linux")]
#[allow(dead_code)]
mod direct;

// Cache integration stays test-only until a generation owner owns the tickets.
#[cfg(test)]
mod source;
#[cfg(test)]
pub(crate) use source::VerifiedPleSource;

#[cfg(test)]
mod reader_tests;
#[cfg(test)]
mod tests;
