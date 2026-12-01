//! Bounded independent CPU jobs; see the SLT-01 through SLT-04 contract.
use std::fmt;
use std::io;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use channel::{Channel, Owner};

mod channel;
#[cfg(test)]
mod reuse;
#[cfg(test)]
pub(crate) use reuse::{ClaimError, ReuseNotice};
#[cfg(test)]
mod tests;

pub const DEFAULT_SLOT_CAP: usize = 4;
pub const DEFAULT_OUTPUT_CAP: usize = 8;

#[derive(Debug, PartialEq, Eq)]
pub enum SlotEvent<D, E> {
    Delta(D),
    End(E),
}

#[derive(Debug)]
pub enum SubmitError {
    Full,
    Spawn(io::Error),
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full => f.write_str("no request slot available for admission"),
            Self::Spawn(err) => write!(f, "could not start a slot worker: {err}"),
        }
    }
}

impl std::error::Error for SubmitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn(err) => Some(err),
            Self::Full => None,
        }
    }
}

/// A requested active limit outside `1..=capacity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidActiveLimit {
    pub requested: usize,
    pub capacity: usize,
}

impl fmt::Display for InvalidActiveLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "active slot limit {} is outside 1..={}",
            self.requested, self.capacity
        )
    }
}

impl std::error::Error for InvalidActiveLimit {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotCancelled;

impl fmt::Display for SlotCancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("slot no longer owns an active request")
    }
}

impl std::error::Error for SlotCancelled {}

/// A bounded set of request workers. Each worker owns one CPU session.
pub struct SlotPool<D, E> {
    state: Mutex<PoolState<D, E>>,
}

struct PoolState<D, E> {
    active_limit: usize,
    entries: Vec<Entry<D, E>>,
}

struct Entry<D, E> {
    channel: Arc<Channel<D, E>>,
    worker: Option<JoinHandle<()>>,
}

impl<D, E> PoolState<D, E> {
    fn candidate(&self) -> Option<usize> {
        // At physical capacity a claim enforces the limit. Below it, count
        // occupancy across all IDs; peers can only drain while we hold the pool.
        let limit = self.active_limit;
        if limit < self.entries.len()
            && self
                .entries
                .iter()
                .filter(|entry| entry.channel.is_occupied())
                .take(limit)
                .count()
                == limit
        {
            return None;
        }
        self.entries
            .iter()
            .position(|entry| entry.channel.is_reusable())
    }

    fn claim<'a>(&self, pool: &'a SlotPool<D, E>, index: usize) -> SlotClaim<'a, D, E> {
        let channel = Arc::clone(&self.entries[index].channel);
        // Only this pool lock admits owners. A reusable channel cannot become
        // occupied or consume another epoch between candidate and claim.
        let owner = channel
            .claim()
            .expect("checked reusable slot under pool lock");
        SlotClaim {
            pool,
            channel,
            owner,
            launched: false,
        }
    }
}

impl<D, E> Default for SlotPool<D, E> {
    fn default() -> Self {
        Self::new(DEFAULT_SLOT_CAP, DEFAULT_OUTPUT_CAP)
    }
}

impl<D, E> SlotPool<D, E> {
    /// Both capacities must be positive. Output capacity counts events, including
    /// the event handed to the consumer but not yet acknowledged.
    pub fn new(cap: usize, output_cap: usize) -> Self {
        assert!(
            cap > 0 && output_cap > 0,
            "slot and output caps must be positive"
        );
        Self {
            state: Mutex::new(PoolState {
                active_limit: cap,
                entries: (0..cap)
                    .map(|id| Entry {
                        channel: Arc::new(Channel::new(id, output_cap)),
                        worker: None,
                    })
                    .collect(),
            }),
        }
    }

    /// The current admission limit, initially the construction capacity.
    pub fn active_limit(&self) -> usize {
        self.state.lock().unwrap().active_limit
    }

    /// Set the admission limit within `1..=construction capacity`.
    /// Only future claims are affected. Attached receivers (even with an
    /// unacknowledged End) and undrained workers still count at any slot ID.
    /// An out-of-range request leaves the limit unchanged.
    pub fn set_active_limit(&self, limit: usize) -> Result<(), InvalidActiveLimit> {
        let mut state = self.state.lock().unwrap();
        let capacity = state.entries.len();
        if limit == 0 || limit > capacity {
            return Err(InvalidActiveLimit {
                requested: limit,
                capacity,
            });
        }
        #[cfg(test)]
        let raised = limit > state.active_limit;
        state.active_limit = limit;
        #[cfg(test)]
        if raised {
            let notice = state.entries[0].channel.reuse_notice().cloned();
            drop(state);
            if let Some(notice) = notice {
                notice.publish();
            }
        }
        Ok(())
    }

    #[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
    pub(crate) fn draining_grant(&self, slot: usize) -> Option<DrainingGrant<D, E>> {
        let channel = Arc::clone(&self.state.lock().unwrap().entries[slot].channel);
        let step = channel.detached_step()?;
        Some(DrainingGrant { channel, step })
    }
}

/// Read-only marker for a detached request's active grant in the FIN fixture.
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
pub(crate) struct DrainingGrant<D, E> {
    channel: Arc<Channel<D, E>>,
    step: channel::Step,
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
impl<D, E> DrainingGrant<D, E> {
    pub(crate) fn still_in_flight(&self) -> bool {
        self.channel.detached_step() == Some(self.step)
    }

    /// Wait outside the pool lock. Only report a count for the captured lease.
    pub(crate) fn wait_retired(self, timeout: Duration) -> Option<u64> {
        if !self.channel.wait_drained(timeout) {
            return None;
        }
        self.channel.retired_grants(self.step)
    }
}

impl<D: Send + 'static, E: Send + 'static> SlotPool<D, E> {
    /// No waiting admission queue: the active limit or lack of a reusable
    /// slot results in `SubmitError::Full`.
    /// The job must stop on a step/publication cancellation and return promptly.
    pub fn try_submit(
        &self,
        job: impl FnOnce(&mut SlotWriter<D, E>) -> E + Send + 'static,
    ) -> Result<SlotReceiver<D, E>, SubmitError> {
        let claim = {
            let state = self.state.lock().unwrap();
            let index = state.candidate().ok_or(SubmitError::Full)?;
            state.claim(self, index)
        };
        claim.launch(job)
    }
}

/// An unlaunched epoch. Abandoning it leaves the retired worker handle in
/// its entry for the next successful launch (or pool shutdown).
pub(crate) struct SlotClaim<'a, D, E> {
    pool: &'a SlotPool<D, E>,
    channel: Arc<Channel<D, E>>,
    owner: Owner,
    launched: bool,
}

impl<D: Send + 'static, E: Send + 'static> SlotClaim<'_, D, E> {
    pub(crate) fn launch(
        mut self,
        job: impl FnOnce(&mut SlotWriter<D, E>) -> E + Send + 'static,
    ) -> Result<SlotReceiver<D, E>, SubmitError> {
        let Self {
            pool,
            ref channel,
            owner,
            ..
        } = self;
        let old_worker = pool.state.lock().unwrap().entries[owner.slot].worker.take();
        // The new lease keeps other submissions out during reaping and spawn.
        if let Some(worker) = old_worker {
            let _ = worker.join();
        }
        let mut writer = SlotWriter {
            channel: Arc::clone(channel),
            owner,
        };
        let worker = thread::Builder::new()
            .name(format!("daflash-slot-{}", owner.slot))
            .spawn(move || {
                let end = job(&mut writer);
                let _ = writer.channel.publish(owner, SlotEvent::End(end));
            })
            .map_err(SubmitError::Spawn)?;
        // Only hand out the attached receiver after storing the handle.
        pool.state.lock().unwrap().entries[owner.slot].worker = Some(worker);
        self.launched = true;
        Ok(SlotReceiver {
            channel: Arc::clone(channel),
            owner,
        })
    }
}

impl<D, E> Drop for SlotClaim<'_, D, E> {
    fn drop(&mut self) {
        if !self.launched {
            self.channel.cancel(Some(self.owner));
            self.channel.worker_done(self.owner);
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum JoinOutcome {
    Joined,
    Panicked,
    SkippedSelf,
}

impl<D, E> SlotPool<D, E> {
    fn cancel_all_and_join(&mut self, mut record: impl FnMut(usize, JoinOutcome)) {
        let mut entries = std::mem::take(&mut self.state.get_mut().unwrap().entries);
        for entry in &entries {
            entry.channel.cancel(None);
        }

        let current = thread::current().id();
        let mut panic_payloads = Vec::new();
        for slot in 0..entries.len() {
            // Keep channels alive through shutdown, but take the handle by
            // value so no entry borrow or lock is held across join.
            let Some(worker) = entries[slot].worker.take() else {
                continue;
            };
            let outcome = if worker.thread().id() == current {
                // Dropping the handle only detaches it. The current worker
                // still owns its job until it actually exits.
                drop(worker);
                JoinOutcome::SkippedSelf
            } else {
                match worker.join() {
                    Ok(()) => JoinOutcome::Joined,
                    Err(payload) => {
                        panic_payloads.push(payload);
                        JoinOutcome::Panicked
                    }
                }
            };
            record(slot, outcome);
        }
        // Panic payloads can have destructors that unwind. Dispose of them
        // only after every non-self join, without holding any locks.
        drop(panic_payloads);
    }

    #[cfg(test)]
    fn shutdown_for_test(mut self) -> Vec<(usize, JoinOutcome)> {
        let mut outcomes = Vec::new();
        self.cancel_all_and_join(|slot, outcome| outcomes.push((slot, outcome)));
        outcomes
    }
}

impl<D, E> Drop for SlotPool<D, E> {
    fn drop(&mut self) {
        self.cancel_all_and_join(|_, _| {});
    }
}

/// Single writer for an admitted job. Keep its CPU state local to the job.
pub struct SlotWriter<D, E> {
    channel: Arc<Channel<D, E>>,
    owner: Owner,
}

impl<D, E> SlotWriter<D, E> {
    /// Reserve one synchronous CPU operation (including prefill), then check
    /// that its result still belongs to the live request. Never use a step
    /// closure to start work that can outlive the closure.
    pub fn step<T>(&mut self, operation: impl FnOnce() -> T) -> Result<T, SlotCancelled> {
        self.step_with_ticket(|_, _| operation())
    }

    fn step_with_ticket<T>(
        &mut self,
        operation: impl FnOnce(&Arc<Channel<D, E>>, channel::Step) -> T,
    ) -> Result<T, SlotCancelled> {
        let ticket = self.channel.reserve(self.owner)?;
        let result = operation(&self.channel, ticket);
        self.channel.complete(ticket)?;
        Ok(result)
    }

    #[cfg(test)]
    pub(crate) fn install_step<T>(
        &mut self,
        entry: &Arc<()>,
        operation: impl FnOnce(&mut InstallTurn<'_, D, E>) -> T,
    ) -> Result<T, SlotCancelled> {
        self.step_with_ticket(|channel, ticket| {
            operation(&mut InstallTurn {
                channel,
                ticket,
                entry,
                issued: false,
            })
        })
    }

    /// Publish one already-decided delta, waiting for credit if necessary.
    pub fn commit(&mut self, delta: D) -> Result<(), SlotCancelled> {
        self.channel.publish(self.owner, SlotEvent::Delta(delta))
    }
}

// A proposal retains allocation identity only. It cannot reserve, run, or
// retire an operation and does not pin either the slot or the retained bytes.
#[cfg(test)]
pub(crate) struct InstallProposal<D, E> {
    channel: std::sync::Weak<Channel<D, E>>,
    entry: std::sync::Weak<()>,
    ticket: channel::Step,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InstallRefusal {
    StaleGrant,
    Detached,
    AlreadyIssued,
}

#[cfg(test)]
pub(crate) struct InstallTurn<'a, D, E> {
    channel: &'a Arc<Channel<D, E>>,
    entry: &'a Arc<()>,
    ticket: channel::Step,
    issued: bool,
}

#[cfg(test)]
impl<D, E> InstallTurn<'_, D, E> {
    pub(crate) fn proposal(&self) -> InstallProposal<D, E> {
        InstallProposal {
            channel: Arc::downgrade(self.channel),
            entry: Arc::downgrade(self.entry),
            ticket: self.ticket,
        }
    }

    pub(crate) fn issue<T>(
        &mut self,
        proposal: InstallProposal<D, E>,
        private: impl FnOnce() -> T,
    ) -> Result<T, InstallRefusal> {
        let same_binding = proposal.channel.as_ptr() == Arc::as_ptr(self.channel)
            && proposal.entry.as_ptr() == Arc::as_ptr(self.entry);
        self.channel
            .issue_install(self.ticket, proposal.ticket, same_binding, &mut self.issued)?;
        // The channel guard is gone. Completion still decides whether this
        // one bounded private result can leave the synchronous step.
        Ok(private())
    }
}

impl<D, E> Drop for SlotWriter<D, E> {
    fn drop(&mut self) {
        self.channel.worker_done(self.owner);
    }
}

/// The sole consumer of a request's committed events. Drop cancels immediately.
pub struct SlotReceiver<D, E> {
    channel: Arc<Channel<D, E>>,
    owner: Owner,
}

impl<D, E> SlotReceiver<D, E> {
    /// A received event still occupies one credit. Acknowledge it before
    /// receiving another. Closure without an End is not successful delivery.
    pub fn recv_timeout(&mut self, timeout: Duration) -> Result<SlotEvent<D, E>, RecvTimeoutError> {
        self.channel.recv_timeout(self.owner, timeout)
    }

    /// Return the most recent delivery's credit after external delivery.
    /// Acknowledging End detaches the consumer and releases the drained slot.
    pub fn ack(&mut self) {
        self.channel.ack(self.owner);
    }

    /// Discard queued events and wake work waiting on credit, without joining.
    pub fn cancel(&mut self) {
        self.channel.cancel(Some(self.owner));
    }
}

impl<D, E> Drop for SlotReceiver<D, E> {
    fn drop(&mut self) {
        self.cancel();
    }
}
