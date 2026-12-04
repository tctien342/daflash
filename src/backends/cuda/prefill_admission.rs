//! Custody of an unpublished eval expert pair during fixed prefill admission.

use super::{CUcontext, Driver, check, no_foreign_context};
use std::{fmt, mem, ptr};

/// Clean permits rollback of unused resources; Unknown permits neither
/// cleanup nor reuse. Neither result authorizes replay of submitted work.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AdmissionFault {
    Clean(String),
    Unknown(String),
}

impl fmt::Display for AdmissionFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Clean(error) => f.write_str(error),
            Self::Unknown(error) => write!(f, "CUDA admission custody unknown: {error}"),
        }
    }
}

/// Body allocations must be assigned to the caller's owner before return.
/// It is not enough to return a resource from a closure that can lose it on
/// failed leave. This scope does not submit waves or prove work completion.
///
/// SAFETY: `context` is a live private context owned by this thread, and the
/// Driver stays loaded through the caller's entire admission decision.
pub(super) unsafe fn in_context(
    driver: &Driver,
    context: CUcontext,
    body: impl FnOnce() -> Result<(), String>,
) -> Result<(), AdmissionFault> {
    no_foreign_context(driver).map_err(AdmissionFault::Unknown)?;
    // SAFETY: the calling owner holds the current context exclusively.
    let entered = check(
        unsafe { (driver.ctx_set_current)(context) },
        "enter prefill admission",
    );
    let outcome = entered.and_then(|()| body());
    // SAFETY: no submission has escaped. Restore and verify the boundary
    // even if enter or the admission body reported an error.
    let left = check(
        unsafe { (driver.ctx_set_current)(ptr::null_mut()) },
        "leave prefill admission",
    );
    let boundary = no_foreign_context(driver);
    if let Err(error) = left.and(boundary) {
        return Err(AdmissionFault::Unknown(match outcome {
            Ok(()) => error,
            Err(body) => format!("{body}; {error}"),
        }));
    }
    outcome.map_err(AdmissionFault::Clean)
}

/// The pair is not exposed until all admission steps finish. A clean refusal
/// rolls back without a usable result. Unknown custody retains both owners
/// until eval process exit; no alternate device path can receive this pair.
pub(crate) fn admit_pair<T>(
    mut pair: [T; 2],
    mut admit: impl FnMut(usize, &mut T) -> Result<(), AdmissionFault>,
    mut rollback: impl FnMut(&mut T) -> Result<(), AdmissionFault>,
) -> Result<[T; 2], AdmissionFault> {
    for (index, card) in pair.iter_mut().enumerate() {
        match admit(index, card) {
            Ok(()) => continue,
            Err(AdmissionFault::Clean(error)) => {
                for card in &mut pair {
                    if let Err(cleanup) = rollback(card) {
                        mem::forget(pair);
                        return Err(AdmissionFault::Unknown(format!("{error}; {cleanup}")));
                    }
                }
                return Err(AdmissionFault::Clean(error));
            }
            Err(error @ AdmissionFault::Unknown(_)) => {
                mem::forget(pair);
                return Err(error);
            }
        }
    }
    Ok(pair)
}
