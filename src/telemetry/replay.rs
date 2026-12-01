use std::collections::{BTreeMap, VecDeque};

use super::{Attempt, Capture, Completion, Event, Lease, Seq, Worker};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReplayError {
    Dropped { count: usize },
    MissingEvidence { ordinal: usize },
    Inconsistent { ordinal: usize },
}

/// Counts/IDs are capture-local. None of them attests to checkpoint equality,
/// external delivery, successful terminal output, or permission to resume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Frontier {
    pub(super) computed: usize,
    pub(super) last_accepted: Option<Seq>,
    pub(super) in_flight: Option<Seq>,
    pub(super) worker_lost: bool,
    pub(super) published: u64,
    pub(super) dequeued: u64,
    pub(super) ack_called: u64,
    pub(super) failed_attempts: usize,
    pub(super) rejected_callbacks: usize,
    pub(super) detached: bool,
    pub(super) retired: bool,
}

pub(super) fn replay(capture: &Capture) -> Result<BTreeMap<Lease, Frontier>, ReplayError> {
    if capture.offered > capture.records.len() {
        return Err(ReplayError::Dropped {
            count: capture.offered - capture.records.len(),
        });
    }
    if capture.records.is_empty() || capture.offered < capture.records.len() {
        return Err(ReplayError::MissingEvidence { ordinal: 1 });
    }
    let mut state = Replay::default();
    for (index, record) in capture.records.iter().enumerate() {
        let ordinal = index + 1;
        if record.ordinal != ordinal {
            return Err(ReplayError::MissingEvidence { ordinal });
        }
        state.apply(record.event).map_err(|error| match error {
            Violation::Missing => ReplayError::MissingEvidence { ordinal },
            Violation::Invalid => ReplayError::Inconsistent { ordinal },
        })?;
    }
    Ok(state.report())
}

#[derive(Clone, Copy)]
enum Violation {
    Missing,
    Invalid,
}

#[derive(Default)]
struct Replay {
    workers: BTreeMap<usize, WorkerState>,
    latest_slots: BTreeMap<usize, Lease>,
    leases: BTreeMap<Lease, LeaseState>,
}

struct WorkerState {
    generation: Seq,
    live: bool,
}

#[derive(Default)]
struct LeaseState {
    frontier: Frontier,
    last_started: u64,
    publishable: VecDeque<Seq>,
}

// A sequence greater than the next one means earlier evidence is missing.
fn advances(previous: u64, next: Seq) -> Result<(), Violation> {
    if next.get() <= previous {
        Err(Violation::Invalid)
    } else if next.get() - previous != 1 {
        Err(Violation::Missing)
    } else {
        Ok(())
    }
}

impl Replay {
    fn report(self) -> BTreeMap<Lease, Frontier> {
        let Self {
            workers, leases, ..
        } = self;
        leases
            .into_iter()
            .map(|(lease, state)| {
                let mut frontier = state.frontier;
                // Only a lost worker can be superseded by a later generation.
                let worker = &workers[&lease.worker.id];
                frontier.worker_lost = !worker.live || worker.generation != lease.worker.generation;
                (lease, frontier)
            })
            .collect()
    }

    fn worker(&self, worker: Worker) -> Result<&WorkerState, Violation> {
        let state = self.workers.get(&worker.id).ok_or(Violation::Missing)?;
        match state.generation.cmp(&worker.generation) {
            std::cmp::Ordering::Less => Err(Violation::Missing),
            std::cmp::Ordering::Greater => Err(Violation::Invalid),
            std::cmp::Ordering::Equal => Ok(state),
        }
    }

    fn lease(&mut self, lease: Lease) -> Result<&mut LeaseState, Violation> {
        self.leases.get_mut(&lease).ok_or(Violation::Missing)
    }

    fn apply(&mut self, event: Event) -> Result<(), Violation> {
        use Event::*;
        match event {
            WorkerReady(worker) => {
                let previous = self.workers.get(&worker.id);
                advances(
                    previous.map_or(0, |s| s.generation.get()),
                    worker.generation,
                )?;
                if previous.is_some_and(|s| s.live) {
                    return Err(Violation::Invalid);
                }
                self.workers.insert(
                    worker.id,
                    WorkerState {
                        generation: worker.generation,
                        live: true,
                    },
                );
            }
            WorkerLost(worker) => {
                if !self.worker(worker)?.live {
                    return Err(Violation::Invalid);
                }
                self.workers.get_mut(&worker.id).unwrap().live = false;
            }
            Open(lease) => {
                if !self.worker(lease.worker)?.live {
                    return Err(Violation::Invalid);
                }
                let previous = self.latest_slots.get(&lease.slot);
                advances(previous.map_or(0, |old| old.epoch.get()), lease.epoch)?;
                if previous.is_some_and(|old| !self.leases[old].frontier.retired) {
                    return Err(Violation::Invalid);
                }
                self.latest_slots.insert(lease.slot, lease);
                self.leases.insert(lease, LeaseState::default());
            }
            Start(attempt) => {
                let live = self.worker(attempt.lease.worker)?.live;
                let state = self.lease(attempt.lease)?;
                if !live || !state.attached() || state.frontier.in_flight.is_some() {
                    return Err(Violation::Invalid);
                }
                advances(state.last_started, attempt.seq)?;
                state.last_started = attempt.seq.get();
                state.frontier.in_flight = Some(attempt.seq);
            }
            Finish(attempt, outcome) => {
                // Unlike a start, a callback can name a real prior generation.
                let live = self
                    .workers
                    .get(&attempt.lease.worker.id)
                    .is_some_and(|s| s.live && s.generation == attempt.lease.worker.generation);
                self.lease(attempt.lease)?.finish(attempt, outcome, live)?;
            }
            Publish { attempt, id } => {
                let live = self.worker(attempt.lease.worker)?.live;
                let state = self.lease(attempt.lease)?;
                if !live || !state.attached() {
                    return Err(Violation::Invalid);
                }
                if attempt.seq.get() > state.last_started
                    || state.frontier.in_flight == Some(attempt.seq)
                {
                    return Err(Violation::Missing);
                }
                if state.publishable.front() != Some(&attempt.seq) {
                    return Err(Violation::Invalid);
                }
                advances(state.frontier.published, id)?;
                state.publishable.pop_front();
                state.frontier.published = id.get();
            }
            Dequeue { lease, id } => {
                let state = self.lease(lease)?;
                let f = &state.frontier;
                if !state.attached() || f.ack_called != f.dequeued {
                    return Err(Violation::Invalid);
                }
                if id.get() > f.published {
                    return Err(Violation::Missing);
                }
                advances(f.dequeued, id)?;
                state.frontier.dequeued = id.get();
            }
            AckCalled { lease, id } => {
                let state = self.lease(lease)?;
                if !state.attached() {
                    return Err(Violation::Invalid);
                }
                if id.get() > state.frontier.dequeued {
                    return Err(Violation::Missing);
                }
                advances(state.frontier.ack_called, id)?;
                state.frontier.ack_called = id.get();
            }
            Cancel(lease) => {
                let state = self.lease(lease)?;
                if !state.attached() {
                    return Err(Violation::Invalid);
                }
                state.frontier.detached = true;
                state.publishable.clear();
            }
            Retire(lease) => {
                let state = self.lease(lease)?;
                let f = &mut state.frontier;
                if f.retired
                    || f.in_flight.is_some()
                    || (!f.detached
                        && (!state.publishable.is_empty() || f.ack_called != f.published))
                {
                    return Err(Violation::Invalid);
                }
                f.retired = true;
            }
        }
        Ok(())
    }
}

impl LeaseState {
    fn attached(&self) -> bool {
        !self.frontier.detached && !self.frontier.retired
    }

    fn finish(
        &mut self,
        attempt: Attempt,
        outcome: Completion,
        live: bool,
    ) -> Result<(), Violation> {
        if attempt.seq.get() > self.last_started {
            return Err(Violation::Missing);
        }
        let current = self.frontier.in_flight == Some(attempt.seq);
        let eligible = current && self.attached() && live;
        if eligible == (outcome == Completion::Rejected) {
            return Err(Violation::Invalid);
        }
        if current {
            self.frontier.in_flight = None;
        }
        match outcome {
            Completion::Accepted => {
                self.frontier.computed += 1;
                self.frontier.last_accepted = Some(attempt.seq);
                self.publishable.push_back(attempt.seq);
            }
            Completion::Failed => self.frontier.failed_attempts += 1,
            Completion::Rejected => self.frontier.rejected_callbacks += 1,
        }
        Ok(())
    }
}
