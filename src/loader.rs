//! LOD-02: checked GGUF indices and verified tensor leases.

mod mapping;
mod parse;
mod splits;

pub use mapping::{TensorView, VerifiedShard};
pub use parse::{parse_header, parse_shard};
pub use splits::validate_splits;

// Local test wiring only; aggregate integration owns module registration.
#[cfg(test)]
mod generation;
#[cfg(test)]
pub(crate) mod ple_backing;
#[cfg(test)]
pub(crate) mod ple_io;
#[cfg(test)]
mod ple_qa;
#[cfg(test)]
pub(crate) mod verified_revision;
#[cfg(test)]
pub(crate) use verified_revision::VerifiedRevision;

#[cfg(test)]
mod tests;
