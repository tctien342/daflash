//! Bounded, fenced copies of immutable host bytes (XFR-03/04/05, CAC-01/02).
use std::{
    collections::HashMap,
    ops::Range,
    ptr,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

#[cfg(test)]
mod tests;

/// An identified byte range in a host memory domain. The range length is in `TransferKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct HostSpan {
    pub(super) domain: u64,
    pub(super) allocation: u64,
    pub(super) generation: u64,
    pub(super) layout: u64,
    pub(super) offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct TransferKey {
    pub(super) revision: [u8; 32],
    pub(super) source: HostSpan,
    pub(super) destination: HostSpan,
    pub(super) len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RequestError {
    EmptyRange,
    SourceRange,
    DestinationRange,
    SourceConflict,
    Budget { needed: usize, available: usize },
    Allocation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompletionError {
    SourceUnavailable,
    GenerationRetired,
    OwnerDropped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Signal {
    Copied { bytes: usize },
    Failed(CompletionError),
    Ignored,
}

/// One reader. Dropping it cancels only that read; the owner still drains the fill.
pub(super) struct Lease(Arc<Flight>);

impl Lease {
    pub(super) fn poll(&self) -> Option<Result<&[u8], CompletionError>> {
        self.0.result.get().map(read_result)
    }

    /// Wait on a consumer thread, never on the owner responsible for signaling.
    pub(super) fn wait(&self) -> Result<&[u8], CompletionError> {
        read_result(self.0.result.wait())
    }
}

fn read_result(result: &Result<Staging, CompletionError>) -> Result<&[u8], CompletionError> {
    result
        .as_ref()
        .map(|stage| stage.bytes.as_slice())
        .map_err(|&error| error)
}

/// Only the initial request receives a fence. The token retains no source or staging bytes.
pub(super) struct Fence {
    key: TransferKey,
    flight: Weak<Flight>,
}

#[must_use]
pub(super) struct Admission {
    pub(super) lease: Lease,
    pub(super) fence: Option<Fence>,
}

struct Flight {
    // Retain identity without retaining the Vec payload after the copy drains.
    source: Weak<Vec<u8>>,
    result: OnceLock<Result<Staging, CompletionError>>,
}

struct Pending {
    flight: Arc<Flight>,
    source: Arc<Vec<u8>>,
    range: Range<usize>,
    staging: Staging,
}

impl Pending {
    fn finish(self, status: Result<(), CompletionError>) -> Signal {
        let Self {
            flight,
            source,
            range,
            mut staging,
        } = self;
        match status {
            Ok(()) => {
                // The exact copy fits the staging allocation reserved at admission.
                staging.bytes.extend_from_slice(&source[range]);
                let bytes = staging.bytes.len();
                drop(source);
                assert!(flight.result.set(Ok(staging)).is_ok());
                Signal::Copied { bytes }
            }
            Err(error) => {
                drop(source);
                drop(staging);
                assert!(flight.result.set(Err(error)).is_ok());
                Signal::Failed(error)
            }
        }
    }
}

enum Fill {
    Pending(Pending),
    Ready(Weak<Flight>),
}

impl Fill {
    fn flight(&self) -> Option<Arc<Flight>> {
        match self {
            Self::Pending(pending) => Some(Arc::clone(&pending.flight)),
            Self::Ready(flight) => flight.upgrade(),
        }
    }
}

/// A single writer for host fills. Consumers hold only a lease and can wait independently.
pub(super) struct HostTransfers {
    fills: HashMap<TransferKey, Fill>,
    budget: Arc<Budget>,
}

impl HostTransfers {
    pub(super) fn new(limit_bytes: usize) -> Self {
        Self {
            fills: HashMap::new(),
            budget: Arc::new(Budget {
                limit_bytes,
                used: AtomicUsize::new(0),
            }),
        }
    }

    /// Logical staging payload reserved or retained by leases, not total host memory.
    pub(super) fn used_bytes(&self) -> usize {
        self.budget.used.load(Ordering::Acquire)
    }

    pub(super) fn request(
        &mut self,
        key: TransferKey,
        source: &Arc<Vec<u8>>,
    ) -> Result<Admission, RequestError> {
        if key.len == 0 {
            return Err(RequestError::EmptyRange);
        }
        let start = key.source.offset;
        let end = start
            .checked_add(key.len)
            .filter(|&end| end <= source.len())
            .ok_or(RequestError::SourceRange)?;
        key.destination
            .offset
            .checked_add(key.len)
            .ok_or(RequestError::DestinationRange)?;

        if let Some(flight) = self.fills.get(&key).and_then(Fill::flight) {
            if !ptr::eq(flight.source.as_ptr(), Arc::as_ptr(source)) {
                return Err(RequestError::SourceConflict);
            }
            return Ok(Admission {
                lease: Lease(flight),
                fence: None,
            });
        }

        let staging = Staging::reserve(&self.budget, key.len)?;
        // Prune expired ready entries before inserting new keys so they cannot accumulate.
        self.fills.retain(|_, fill| match fill {
            Fill::Pending(_) => true,
            Fill::Ready(flight) => flight.strong_count() != 0,
        });
        self.fills
            .try_reserve(1)
            .map_err(|_| RequestError::Allocation)?;
        let flight = Arc::new(Flight {
            source: Arc::downgrade(source),
            result: OnceLock::new(),
        });
        let fence = Fence {
            key,
            flight: Arc::downgrade(&flight),
        };
        self.fills.insert(
            key,
            Fill::Pending(Pending {
                flight: Arc::clone(&flight),
                source: Arc::clone(source),
                range: start..end,
                staging,
            }),
        );
        Ok(Admission {
            lease: Lease(flight),
            fence: Some(fence),
        })
    }

    /// Drive a CPU copy or fail a pending fill. A retired or foreign fence affects nothing.
    pub(super) fn signal(&mut self, fence: &Fence, status: Result<(), CompletionError>) -> Signal {
        let Some(fill) = self.fills.get(&fence.key) else {
            return Signal::Ignored;
        };
        match fill {
            Fill::Pending(pending)
                if ptr::eq(fence.flight.as_ptr(), Arc::as_ptr(&pending.flight)) => {}
            _ => return Signal::Ignored,
        }
        let Some(Fill::Pending(pending)) = self.fills.remove(&fence.key) else {
            unreachable!("the single writer just matched this pending fill");
        };
        let signal = pending.finish(status);
        if matches!(signal, Signal::Copied { .. }) && fence.flight.strong_count() != 0 {
            self.fills
                .insert(fence.key, Fill::Ready(fence.flight.clone()));
        }
        signal
    }
}

impl Drop for HostTransfers {
    fn drop(&mut self) {
        for (_, fill) in self.fills.drain() {
            if let Fill::Pending(pending) = fill {
                pending.finish(Err(CompletionError::OwnerDropped));
            }
        }
    }
}

struct Budget {
    limit_bytes: usize,
    used: AtomicUsize,
}

struct Charge {
    budget: Arc<Budget>,
    bytes: usize,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::Release);
    }
}

struct Staging {
    bytes: Vec<u8>,
    _charge: Charge, // field order drops the allocation before returning its credit
}

impl Staging {
    fn reserve(budget: &Arc<Budget>, len: usize) -> Result<Self, RequestError> {
        // HostTransfers is the only writer that adds charges. Concurrent drops only refund.
        let available = budget.limit_bytes - budget.used.load(Ordering::Acquire);
        if len > available {
            return Err(RequestError::Budget {
                needed: len,
                available,
            });
        }
        budget.used.fetch_add(len, Ordering::Relaxed);
        let mut stage = Self {
            bytes: Vec::new(),
            _charge: Charge {
                budget: Arc::clone(budget),
                bytes: len,
            },
        };
        stage
            .bytes
            .try_reserve_exact(len)
            .map_err(|_| RequestError::Allocation)?;
        Ok(stage)
    }
}
