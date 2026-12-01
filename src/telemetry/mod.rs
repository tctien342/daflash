//! Bounded observations for offline commit-frontier replay (OPS-01–04, SLT-03/04).

use std::num::{NonZeroU64, NonZeroUsize};

mod cpu_budget;
mod log_store;
mod replay;
#[cfg(test)]
mod tests;

type Seq = NonZeroU64;

/// Capture-local worker identity, not a host, device, or user identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Worker {
    id: usize,
    generation: Seq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Lease {
    slot: usize,
    epoch: Seq,
    worker: Worker,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Attempt {
    lease: Lease,
    seq: Seq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Completion {
    /// A decided output passed the owning compute boundary.
    Accepted,
    /// A current attempt reached the owner but the target failed.
    Failed,
    /// The owner rejected the callback (detached, lost, stale or duplicate).
    Rejected,
}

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

struct Journal {
    cap: NonZeroUsize,
    capture: Capture,
}

struct Capture {
    offered: usize,
    records: Vec<Record>,
}

struct Record {
    ordinal: usize,
    event: Event,
}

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
