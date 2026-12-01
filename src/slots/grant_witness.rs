//! Test-only observation of a live slot reservation: evidence, never a grant.
//!
//! The witness is registered as a child of the channel module, so it reads the
//! existing bookkeeping without adding a production accessor. It cannot
//! reserve, complete, publish, cancel or retire a reservation, and a match
//! never replaces the decision made by `SlotWriter::step` completion.
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Weak};
use std::time::Duration;

use super::{Channel, Owner};
use crate::slots::{SlotCancelled, SlotEvent, SlotPool, SlotWriter, SubmitError};

const WAIT: Duration = Duration::from_secs(5);

/// The comparator's typed outcome for one presented observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// The presented observation is the reservation in flight now.
    Current,
    /// The bound epoch is active, but its in-flight state does not match.
    Stale,
    /// The bound epoch or channel is no longer active.
    Inactive,
}

/// Reservation bookkeeping read under the channel's state mutex.
///
/// The sequence is the value that `Channel::claim` resets and `Channel::reserve`
/// increments. The predicates assert those canonical boundaries; the fixture
/// never supplies a number of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reservations {
    active: bool,
    step_sequence: u64,
    in_flight: Option<u64>,
}

impl Reservations {
    /// The epoch is claimed and has not issued its first reservation.
    pub(super) fn is_claim_reset(&self) -> bool {
        self.active && self.step_sequence == 0 && self.in_flight.is_none()
    }

    /// The epoch's first reservation is in flight.
    pub(super) fn is_first_reservation(&self) -> bool {
        self.active && self.step_sequence == 1 && self.in_flight == Some(1)
    }
}

/// A non-owning binding to one channel allocation and the epoch that holds it.
pub(super) struct SlotObserver<D, E> {
    channel: Weak<Channel<D, E>>,
    owner: Owner,
}

impl<D, E> SlotObserver<D, E> {
    /// Bind to a live writer's actual channel allocation and epoch.
    pub(super) fn of(writer: &SlotWriter<D, E>) -> Self {
        Self {
            channel: Arc::downgrade(&writer.channel),
            owner: writer.owner,
        }
    }

    /// Read bookkeeping now. The guard is released before this returns.
    pub(super) fn live(&self) -> Option<Reservations> {
        let channel = self.channel.upgrade()?;
        let state = channel.state.lock().unwrap();
        Some(Reservations {
            active: state.active(self.owner),
            step_sequence: state.step_sequence,
            in_flight: state.in_flight,
        })
    }

    /// Observe the reservation in flight for this writer now.
    ///
    /// The weak upgrade and the guard live only inside this call.
    pub(super) fn mint(&self) -> Option<GrantObservation<D, E>> {
        let channel = self.channel.upgrade()?;
        let sequence = {
            let state = channel.state.lock().unwrap();
            if !state.active(self.owner) {
                return None;
            }
            state.in_flight?
        };
        Some(GrantObservation {
            channel: self.channel.clone(),
            owner: self.owner,
            sequence,
        })
    }

    /// Compare a presented observation with the reservation in flight now.
    ///
    /// The guard is released before the verdict is returned, so callers can
    /// count, signal or rendezvous afterwards without holding channel state.
    pub(super) fn verdict(&self, presented: &GrantObservation<D, E>) -> Verdict {
        let Some(channel) = self.channel.upgrade() else {
            return Verdict::Inactive;
        };
        let (active, owner, in_flight) = {
            let state = channel.state.lock().unwrap();
            (state.active(self.owner), state.owner, state.in_flight)
        };
        if !active {
            return Verdict::Inactive;
        }
        if !Weak::ptr_eq(&presented.channel, &self.channel) {
            return Verdict::Stale;
        }
        if presented.owner != owner || Some(presented.sequence) != in_flight {
            return Verdict::Stale;
        }
        Verdict::Current
    }
}

/// One observation of a reservation, bound to the channel allocation that
/// issued it. It carries no authority over that channel.
#[derive(Clone)]
pub(super) struct GrantObservation<D, E> {
    channel: Weak<Channel<D, E>>,
    owner: Owner,
    sequence: u64,
}

impl<D, E> GrantObservation<D, E> {
    /// Both observations name the same channel allocation.
    pub(super) fn same_allocation(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.channel, &other.channel)
    }

    /// Both observations name the same physical slot.
    pub(super) fn same_slot(&self, other: &Self) -> bool {
        self.owner.slot == other.owner.slot
    }

    /// Both observations name the same epoch.
    pub(super) fn same_epoch(&self, other: &Self) -> bool {
        self.owner.epoch == other.owner.epoch
    }

    /// Both observations name the same in-flight sequence.
    pub(super) fn same_sequence(&self, other: &Self) -> bool {
        self.sequence == other.sequence
    }
}

/// A fixture-local effect: proof that a verdict reached an effect site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Effect {
    /// An observation the live reservation must reject produced an effect.
    Rejected,
    /// The observation minted by the live reservation produced its one effect.
    Accepted,
}

/// Fixture counters; a false acceptance or an always-reject comparator fails
/// an assertion instead of passing silently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    stale_presented: u32,
    stale_accepted: u32,
    current_presented: u32,
    current_accepted: u32,
    effects: u32,
}

impl Tally {
    /// Record a verdict for an observation the live reservation must reject.
    fn expect_rejected(&mut self, verdict: Verdict) {
        self.stale_presented += 1;
        if verdict == Verdict::Current {
            self.stale_accepted += 1;
        }
    }

    /// Record a verdict for an observation minted by the live reservation.
    fn expect_accepted(&mut self, verdict: Verdict) {
        self.current_presented += 1;
        if verdict == Verdict::Current {
            self.current_accepted += 1;
        }
    }
}

/// What the replacement worker observed across both of its real steps.
struct Replacement {
    claimed: Reservations,
    first_live: Reservations,
    first: GrantObservation<u32, u32>,
    second: GrantObservation<u32, u32>,
    old_verdict: Verdict,
    first_verdict: Verdict,
    previous_verdict: Verdict,
    second_verdict: Verdict,
    tally: Tally,
}

/// Releases the blocked worker even when a controller assertion fails first.
struct ReleaseOnDrop(Option<mpsc::Sender<()>>);

impl ReleaseOnDrop {
    fn new(release: mpsc::Sender<()>) -> Self {
        Self(Some(release))
    }

    fn release(mut self) {
        self.send();
    }

    fn send(&mut self) {
        if let Some(release) = self.0.take() {
            let _ = release.send(());
        }
    }
}

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.send();
    }
}

#[test]
fn old_slot_grant_observation_is_not_current_after_reuse() {
    let pool = SlotPool::<u32, u32>::new(1, 1);

    let (reserved, is_reserved) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let (reported, old_result) = mpsc::channel();
    let (detached, detached_result) = mpsc::channel();
    let mut old_receiver = pool
        .try_submit(move |writer| {
            let observer = SlotObserver::of(writer);
            let step = writer.step(|| {
                // Minted while this reservation is in flight, so the sequence
                // is the one the real channel reserved.
                let observation = observer.mint().expect("the old reservation is live");
                reserved.send(observation.clone()).unwrap();
                gate.recv_timeout(WAIT).unwrap();
                // The consumer detached while this reservation was held, so the
                // same evidence is inactive for its own epoch.
                detached.send(observer.verdict(&observation)).unwrap();
                7
            });
            let later_step = writer.step(|| 8);
            let late_commit = writer.commit(7);
            reported.send((step, later_step, late_commit)).unwrap();
            7
        })
        .unwrap();

    // The consumer detaches while the old reservation is still held.
    let old_observation = is_reserved.recv_timeout(WAIT).unwrap();
    let escape = ReleaseOnDrop::new(release);
    let old_channel = old_receiver.channel.clone();
    old_receiver.cancel();
    assert!(matches!(pool.try_submit(|_| 99), Err(SubmitError::Full)));
    assert_eq!(
        old_receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    escape.release();
    assert_eq!(
        old_result.recv_timeout(WAIT),
        Ok((Err(SlotCancelled), Err(SlotCancelled), Err(SlotCancelled)))
    );
    // The old epoch's observer saw detachment before the held step returned.
    assert_eq!(detached_result.recv_timeout(WAIT), Ok(Verdict::Inactive));
    // The canceled job returned without publishing a terminal receipt.
    assert_eq!(
        old_receiver.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert!(old_channel.wait_drained(WAIT));

    let (effects, effect_log) = mpsc::channel();
    let (reports, report_result) = mpsc::channel();
    // The replacement worker is presented a clone of the same evidence; the
    // controller keeps the original for the identity assertions below.
    let presented = old_observation.clone();
    let mut next = pool
        .try_submit(move |writer| {
            let observer = SlotObserver::of(writer);
            let claimed = observer.live().expect("the replacement channel is live");
            let mut tally = Tally::default();
            let (first, first_live, old_verdict, first_verdict) = writer
                .step(|| {
                    let live = observer.live().expect("the replacement channel is live");
                    let current = observer.mint().expect("the first reservation is live");
                    let old_verdict = observer.verdict(&presented);
                    if old_verdict == Verdict::Current {
                        effects.send(Effect::Rejected).unwrap();
                    }
                    tally.expect_rejected(old_verdict);
                    let current_verdict = observer.verdict(&current);
                    if current_verdict == Verdict::Current {
                        effects.send(Effect::Accepted).unwrap();
                        tally.effects += 1;
                    }
                    tally.expect_accepted(current_verdict);
                    (current, live, old_verdict, current_verdict)
                })
                .expect("the first step completes under the live reservation");
            let (second, previous_verdict, second_verdict) = writer
                .step(|| {
                    let current = observer.mint().expect("the second reservation is live");
                    let previous_verdict = observer.verdict(&first);
                    if previous_verdict == Verdict::Current {
                        effects.send(Effect::Rejected).unwrap();
                    }
                    tally.expect_rejected(previous_verdict);
                    let current_verdict = observer.verdict(&current);
                    if current_verdict == Verdict::Current {
                        effects.send(Effect::Accepted).unwrap();
                        tally.effects += 1;
                    }
                    tally.expect_accepted(current_verdict);
                    (current, previous_verdict, current_verdict)
                })
                .expect("a stale rejection does not poison the live reservation");
            writer.commit(18).expect("the live reservation still publishes");
            drop(effects);
            reports
                .send(Replacement {
                    claimed,
                    first_live,
                    first,
                    second,
                    old_verdict,
                    first_verdict,
                    previous_verdict,
                    second_verdict,
                    tally,
                })
                .unwrap();
            19
        })
        .unwrap();

    assert_eq!(next.recv_timeout(WAIT), Ok(SlotEvent::Delta(18)));
    next.ack();
    assert_eq!(next.recv_timeout(WAIT), Ok(SlotEvent::End(19)));
    next.ack();
    let report = report_result.recv_timeout(WAIT).unwrap();

    // Reuse repeats the physical slot and the step sequence, so only the epoch
    // separates the old observation from the live reservation.
    assert!(old_observation.same_allocation(&report.first));
    assert!(old_observation.same_slot(&report.first));
    assert!(old_observation.same_sequence(&report.first));
    assert!(!old_observation.same_epoch(&report.first));
    assert!(report.first.same_epoch(&report.second));
    assert!(!report.first.same_sequence(&report.second));

    // The canonical claim reset the counter and the real reserve incremented it.
    assert!(report.claimed.is_claim_reset());
    assert!(report.first_live.is_first_reservation());

    assert_eq!(report.old_verdict, Verdict::Stale);
    assert_eq!(report.first_verdict, Verdict::Current);
    assert_eq!(report.previous_verdict, Verdict::Stale);
    assert_eq!(report.second_verdict, Verdict::Current);

    // Exactly one effect per live reservation; a false acceptance would add a
    // rejected effect and an always-reject comparator would lose an accepted one.
    assert_eq!(
        report.tally,
        Tally {
            stale_presented: 2,
            stale_accepted: 0,
            current_presented: 2,
            current_accepted: 2,
            effects: 2,
        }
    );
    assert_eq!(effect_log.recv_timeout(WAIT), Ok(Effect::Accepted));
    assert_eq!(effect_log.recv_timeout(WAIT), Ok(Effect::Accepted));
    assert_eq!(
        effect_log.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );

    // The replacement retired normally: drained, reusable, terminal acknowledged.
    assert!(next.channel.wait_drained(WAIT));
    assert!(next.channel.is_reusable());
    assert_eq!(
        next.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
}
