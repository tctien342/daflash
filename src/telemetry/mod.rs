//! Telemetry. [`stats`] is the only live producer; the commit-frontier
//! journal, its replay and its fixtures beside it stay test-only.

pub(crate) mod serving;
pub(crate) mod stats;

#[cfg(test)]
use std::num::{NonZeroU64, NonZeroUsize};

#[cfg(test)]
mod cpu_budget;
#[cfg(test)]
mod log_store;
#[cfg(test)]
mod replay;
#[cfg(test)]
mod tests;

#[cfg(test)]
type Seq = NonZeroU64;

/// Capture-local worker identity, not a host, device, or user identifier.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Worker {
    id: usize,
    generation: Seq,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Lease {
    slot: usize,
    epoch: Seq,
    worker: Worker,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Attempt {
    lease: Lease,
    seq: Seq,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Completion {
    /// A decided output passed the owning compute boundary.
    Accepted,
    /// A current attempt reached the owner but the target failed.
    Failed,
    /// The owner rejected the callback (detached, lost, stale or duplicate).
    Rejected,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    WorkerReady(Worker),
    WorkerLost(Worker),
    Open(Lease),
    Start(Attempt),
    Finish(Attempt, Completion),
    Publish {
        attempt: Attempt,
        id: Seq,
    },
    Dequeue {
        lease: Lease,
        id: Seq,
    },
    AckCalled {
        lease: Lease,
        id: Seq,
    },
    Cancel(Lease),
    /// Independent observation of drain/release; never inferred from ack.
    Retire(Lease),
}

#[cfg(test)]
struct Journal {
    cap: NonZeroUsize,
    capture: Capture,
}

#[cfg(test)]
struct Capture {
    offered: usize,
    records: Vec<Record>,
}

#[cfg(test)]
struct Record {
    ordinal: usize,
    event: Event,
}

#[cfg(test)]
impl Journal {
    fn new(cap: NonZeroUsize) -> Self {
        Self {
            cap,
            capture: Capture {
                offered: 0,
                records: Vec::new(),
            },
        }
    }

    /// Preserve the prefix on overflow and count every offered event.
    fn record(&mut self, event: Event) {
        self.capture.offered = self.capture.offered.saturating_add(1);
        if self.capture.records.len() < self.cap.get() {
            self.capture.records.push(Record {
                ordinal: self.capture.offered,
                event,
            });
        }
    }

    fn seal(self) -> Capture {
        self.capture
    }
}
