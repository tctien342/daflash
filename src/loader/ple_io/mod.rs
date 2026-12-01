//! Candidate-only PLE transport. This is not a generation authority.
// Candidate primitives stay unregistered until a generation owner supplies a
// qualified backing and a caller owns the ticket and final-consumer lifetime.
#[allow(dead_code)]
mod demand_map;
#[allow(dead_code)]
mod file;
#[cfg(target_os = "linux")]
#[allow(dead_code)]
mod linux;
#[allow(dead_code)]
mod positional;
#[allow(dead_code)]
mod range;

mod source;
pub(crate) use source::VerifiedPleSource;

#[cfg(test)]
mod tests;
