//! Cache, residency and checkpoint candidates (CAC-01, CAC-07).
//!
//! PLE ranges serve immutable packed weights; `qsa_kv` is the pinned host block
//! store for streamed K/V. See each module's README for its contract.

#[cfg(test)]
pub(crate) mod ple_ranges;

// M1 host block store. It has no runtime caller yet, and its slab arithmetic
// assumes 4 KiB pages, so it is built for the Linux x86-64 host only.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod qsa_kv;
