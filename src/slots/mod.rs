//! Bounded independent CPU jobs; see the SLT-01 through SLT-04 contract.
use std::fmt;
use std::io;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Condvar, Mutex};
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

/// A generation-based wake for a caller that owns slots without a worker.
///
/// Read `generation`, scan the slots, then `wait_after` the value read: a change
/// published in between is kept, so no wake is lost and nothing polls. Only the
/// claimant that installed it on a slot is notified for that epoch.
pub struct SlotWake {
    generation: Mutex<u64>,
    changed: Condvar,
}

impl SlotWake {
    /// A wake with generation 0 and no waiters.
    pub fn new() -> Self {
        Self {
            generation: Mutex::new(0),
            changed: Condvar::new(),
        }
    }

    /// Announce that a slot may have released credit or drained.
    pub fn notify(&self) {
        {
            let mut generation = self.generation.lock().unwrap();
            *generation = generation.wrapping_add(1);
        }
        self.changed.notify_all();
    }

    pub fn generation(&self) -> u64 {
        *self.generation.lock().unwrap()
    }

    /// Block until a notify happens after `seen` and return that generation.
    /// The caller owns any deadline; a slot never holds a wake it cannot serve.
    pub fn wait_after(&self, seen: u64) -> u64 {
        let generation = self
            .changed
            .wait_while(self.generation.lock().unwrap(), |generation| {
                *generation == seen
            })
            .unwrap();
        *generation
    }
}

impl Default for SlotWake {
    fn default() -> Self {
        Self::new()
    }
}

/// A publication that did not take effect, returned with its owner intact.
#[derive(Debug)]
pub enum TryPublishError<D, E> {
    /// No free credit. The slot is otherwise untouched, so the caller may retry
    /// this same event after its wake or publish it through the blocking path.
    NoCredit(SlotEvent<D, E>),
    /// The slot, epoch or ticket is no longer active. Late output of a canceled
    /// request is discarded rather than queued.
    Closed,
}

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

    /// Claim one reusable slot under the pool lock, or report `Full`. Only this
    /// lock admits owners, so a reusable channel cannot become occupied or
    /// consume another epoch between the candidate scan and the claim.
    fn claim_epoch(&self, wake: Option<Arc<SlotWake>>) -> Result<SlotClaim<'_, D, E>, SubmitError> {
        let state = self.state.lock().unwrap();
        let index = state.candidate().ok_or(SubmitError::Full)?;
        let claim = state.claim(self, index);
        if let Some(wake) = wake {
            claim.channel.arm_wake(claim.owner, wake);
        }
        Ok(claim)
    }

    /// Claim one slot for the caller's own thread instead of a spawned worker.
    /// The active limit and old-handle reaping apply exactly as they do to
    /// `try_submit`, but a claim only joins a worker of this slot that already
    /// drained, and a pool used only through this entry has none to join.
    /// Nothing is spawned.
    ///
    /// `wake` is bound to this claim epoch and announced after an ack, cancel,
    /// publication or grant retirement, then forgotten once the channel drains.
    /// A slot announces only the wake of the claim that owns it: a caller that
    /// shares this pool with `try_submit` jobs must announce those slots'
    /// progress itself. The caller announces its own admission enqueue.
    pub fn try_claim_writer(&self, wake: Arc<SlotWake>) -> Result<SlotHandle<D, E>, SubmitError> {
        Ok(self.claim_epoch(Some(wake))?.attach())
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
        self.claim_epoch(None)?.launch(job)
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

impl<D, E> SlotClaim<'_, D, E> {
    /// Join the retired worker of this slot before it is reused, without a pool
    /// lock across the join. Only this claim can do it: the channel is occupied.
    fn reap(&self) {
        let old_worker = self.pool.state.lock().unwrap().entries[self.owner.slot]
            .worker
            .take();
        if let Some(worker) = old_worker {
            let _ = worker.join();
        }
    }

    /// Hand the epoch to the caller's own thread. Nothing is spawned, so the
    /// caller owns stepping, publication, cancellation and detachment.
    fn attach(mut self) -> SlotHandle<D, E> {
        self.reap();
        self.launched = true;
        (
            SlotWriter {
                channel: Arc::clone(&self.channel),
                owner: self.owner,
            },
            SlotReceiver {
                channel: Arc::clone(&self.channel),
                owner: self.owner,
            },
        )
    }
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
        // The new lease keeps other submissions out during reaping and spawn.
        self.reap();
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

    /// This writer's slot and claim epoch. A later claim of the same slot has a
    /// different epoch.
    pub fn key(&self) -> (usize, u64) {
        (self.owner.slot, self.owner.epoch)
    }

    /// The epoch is still admitted and has not been canceled.
    pub fn is_active(&self) -> bool {
        self.channel.is_active(self.owner)
    }

    /// Reserve one checked CPU ticket without waiting for credit. `None` leaves
    /// the slot untouched: the output queue is full, a ticket is already in
    /// flight, and the caller rechecks after its wake. The grant keeps the slot
    /// unreclaimable until it retires, even if this writer is dropped first.
    pub fn try_grant(&self) -> Result<Option<SlotGrant<D, E>>, SlotCancelled> {
        let step = self.channel.try_reserve(self.owner)?;
        Ok(step.map(|step| SlotGrant {
            channel: Arc::clone(&self.channel),
            step,
            retired: false,
        }))
    }

    /// Publish one already-decided event without waiting for credit. The error
    /// keeps the event, so a full queue can be retried after its wake. A
    /// detached or canceled slot discards the event instead.
    pub fn try_publish(&mut self, event: SlotEvent<D, E>) -> Result<(), TryPublishError<D, E>> {
        self.channel.try_publish(self.owner, event)
    }
}

/// One checked ticket reserved for the caller's own CPU step. The channel stays
/// occupied while it exists, so a dropped writer cannot hand the slot to another
/// epoch before the ticket retires.
pub struct SlotGrant<D, E> {
    channel: Arc<Channel<D, E>>,
    step: channel::Step,
    retired: bool,
}

impl<D, E> SlotGrant<D, E> {
    /// The epoch still holds this ticket and has not been canceled.
    pub fn is_active(&self) -> bool {
        self.channel.step_active(self.step)
    }

    /// Retire the ticket and, when `delta` is given, queue that one delta under
    /// the same lock so no other publication can interleave. A canceled epoch
    /// rejects the delta and discards it; the ticket still retires.
    pub fn complete(mut self, delta: Option<D>) -> Result<(), TryPublishError<D, E>> {
        self.retired = true;
        self.channel.finish(self.step, delta)
    }
}

impl<D, E> Drop for SlotGrant<D, E> {
    fn drop(&mut self) {
        if !self.retired {
            // A grant dropped without completing retires exactly its own ticket.
            let _ = self.channel.finish(self.step, None);
        }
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

/// One claim handed to the caller's own thread: its writer and its receiver.
pub type SlotHandle<D, E> = (SlotWriter<D, E>, SlotReceiver<D, E>);

impl<D, E> Drop for SlotReceiver<D, E> {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod seam_tests {
    use super::{SlotEvent, SlotPool, SlotWake, SubmitError, TryPublishError};
    use std::sync::Arc;
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    const WAIT: Duration = Duration::from_secs(5);

    /// A full output queue gives no credit and keeps the event, and the wake a
    /// slot announces before the waiter captures its scan cannot be lost.
    #[test]
    fn refused_publication_keeps_its_event_and_the_next_wake_is_not_lost() {
        let pool = SlotPool::<u32, u32>::new(1, 1);
        let wake = Arc::new(SlotWake::new());
        let (mut writer, mut receiver) = pool.try_claim_writer(Arc::clone(&wake)).unwrap();
        assert_eq!(writer.key(), (0, 1));
        assert!(writer.is_active());

        writer.try_publish(SlotEvent::Delta(1)).unwrap();
        assert!(matches!(
            writer.try_publish(SlotEvent::Delta(2)),
            Err(TryPublishError::NoCredit(SlotEvent::Delta(2)))
        ));
        // No credit, no ticket: a grant never waits for a credit it cannot get.
        assert!(matches!(writer.try_grant(), Ok(None)));

        // Capture before the change, wait after it: the announce the ack makes
        // is kept, so the caller rescans instead of missing the release.
        let seen = wake.generation();
        assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(1)));
        receiver.ack();
        assert!(wake.wait_after(seen) > seen);

        writer.try_publish(SlotEvent::Delta(2)).unwrap();
        assert_eq!(receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(2)));
        receiver.ack();

        let grant = writer.try_grant().unwrap().unwrap();
        assert!(grant.is_active());
        // A ticket in flight refuses a second one without touching the slot.
        assert!(matches!(writer.try_grant(), Ok(None)));
        // Dropping a grant retires exactly its own ticket, with no delta.
        drop(grant);
        assert!(matches!(writer.try_grant(), Ok(Some(_))));
    }

    /// Cancelling after a grant leaves the slot occupied until the CPU graph
    /// retires that ticket; reuse then gets a new epoch that stale work cannot
    /// touch.
    #[test]
    fn cancel_after_grant_drains_before_reuse_and_an_old_epoch_stays_immutable() {
        let pool = SlotPool::<u32, u32>::new(1, 2);
        let wake = Arc::new(SlotWake::new());
        let (writer, mut receiver) = pool.try_claim_writer(Arc::clone(&wake)).unwrap();
        let (old_channel, old_owner, old_key) =
            (Arc::clone(&writer.channel), writer.owner, writer.key());
        let grant = writer.try_grant().unwrap().unwrap();
        // The job returns while its granted graph still runs.
        drop(writer);
        assert!(matches!(
            pool.try_claim_writer(Arc::clone(&wake)),
            Err(SubmitError::Full)
        ));
        receiver.cancel();
        drop(receiver);
        // Cancellation discards output but cannot reclaim a grant in flight.
        assert!(matches!(
            pool.try_claim_writer(Arc::clone(&wake)),
            Err(SubmitError::Full)
        ));
        assert!(!grant.is_active());
        assert!(matches!(
            grant.complete(Some(7)),
            Err(TryPublishError::Closed)
        ));

        let (mut next, mut next_receiver) = pool.try_claim_writer(Arc::clone(&wake)).unwrap();
        assert_ne!(next.key(), old_key);
        assert_eq!(next.key().0, old_key.0);
        // The retired epoch holds no ticket and no publication in the new one.
        assert!(matches!(
            old_channel.try_reserve(old_owner),
            Err(super::SlotCancelled)
        ));
        assert!(matches!(
            old_channel.try_publish(old_owner, SlotEvent::Delta(9)),
            Err(TryPublishError::Closed)
        ));
        assert!(next.is_active());
        next.try_publish(SlotEvent::Delta(3)).unwrap();
        assert_eq!(next_receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(3)));
        assert_eq!(
            next_receiver.recv_timeout(WAIT),
            Err(RecvTimeoutError::Timeout)
        );
        drop(next);
        next_receiver.cancel();
        drop(next_receiver);

        // A grant dropped after cancellation retires its own ticket, and that
        // drain still announces the wake the channel then disarms.
        let (writer, mut receiver) = pool.try_claim_writer(Arc::clone(&wake)).unwrap();
        let canceled = writer.key();
        let grant = writer.try_grant().unwrap().unwrap();
        drop(writer);
        receiver.cancel();
        let seen = wake.generation();
        assert!(matches!(
            pool.try_claim_writer(Arc::clone(&wake)),
            Err(SubmitError::Full)
        ));
        drop(grant);
        assert!(wake.wait_after(seen) > seen);

        let (mut fresh, mut fresh_receiver) = pool.try_claim_writer(Arc::clone(&wake)).unwrap();
        assert_ne!(fresh.key(), canceled);
        fresh.try_publish(SlotEvent::Delta(4)).unwrap();
        assert_eq!(fresh_receiver.recv_timeout(WAIT), Ok(SlotEvent::Delta(4)));
    }
}
