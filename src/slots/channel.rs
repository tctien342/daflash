//! One stable channel per slot; all state transitions check the lease.
use std::collections::VecDeque;
use std::mem;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use super::{SlotCancelled, SlotEvent};

#[cfg(test)]
#[path = "grant_witness.rs"]
mod grant_witness;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Owner {
    pub slot: usize,
    epoch: u64,
}

#[derive(Clone, Copy)]
#[cfg_attr(all(test, any(target_os = "macos", target_os = "linux")), derive(PartialEq, Eq))]
pub(super) struct Step {
    owner: Owner,
    sequence: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Delivery {
    Delta,
    End,
}

struct State<D, E> {
    owner: Owner,
    attached: bool,
    done: bool,
    step_sequence: u64,
    in_flight: Option<u64>,
    queue: VecDeque<SlotEvent<D, E>>,
    delivery: Option<Delivery>,
}

impl<D, E> State<D, E> {
    fn occupied(&self) -> bool {
        self.attached || !self.done
    }

    fn active(&self, owner: Owner) -> bool {
        self.owner == owner && self.attached && !self.done
    }

    fn used_credit(&self) -> usize {
        self.queue.len() + usize::from(self.delivery.is_some())
    }
}

pub(super) struct Channel<D, E> {
    cap: usize,
    state: Mutex<State<D, E>>,
    changed: Condvar,
    #[cfg(test)]
    pub(super) notice: Option<std::sync::Arc<super::ReuseNotice>>,
}

impl<D, E> Channel<D, E> {
    pub(super) fn new(slot: usize, cap: usize) -> Self {
        Self {
            cap,
            state: Mutex::new(State {
                owner: Owner { slot, epoch: 0 },
                attached: false,
                done: true,
                step_sequence: 0,
                in_flight: None,
                queue: VecDeque::new(),
                delivery: None,
            }),
            changed: Condvar::new(),
            #[cfg(test)]
            notice: None,
        }
    }

    /// Occupancy is independent of whether another epoch can be claimed.
    pub(super) fn is_occupied(&self) -> bool {
        self.state.lock().unwrap().occupied()
    }

    pub(super) fn is_reusable(&self) -> bool {
        let s = self.state.lock().unwrap();
        !s.occupied() && s.owner.epoch != u64::MAX
    }

    #[cfg(test)]
    pub(super) fn reuse_notice(&self) -> Option<&std::sync::Arc<super::ReuseNotice>> {
        self.notice.as_ref()
    }

    #[cfg(test)]
    fn publish_reusable(&self, reusable: bool) {
        if reusable && let Some(notice) = &self.notice {
            notice.publish();
        }
    }

    pub(super) fn claim(&self) -> Option<Owner> {
        let mut s = self.state.lock().unwrap();
        if s.occupied() {
            return None;
        }
        s.owner.epoch = s.owner.epoch.checked_add(1)?;
        s.attached = true;
        s.done = false;
        s.step_sequence = 0;
        Some(s.owner)
    }

    fn wait_for_credit(&self, owner: Owner) -> Result<MutexGuard<'_, State<D, E>>, SlotCancelled> {
        let s = self
            .changed
            .wait_while(self.state.lock().unwrap(), |s| {
                s.active(owner) && s.used_credit() == self.cap
            })
            .unwrap();
        if !s.active(owner) {
            return Err(SlotCancelled);
        }
        Ok(s)
    }

    pub(super) fn reserve(&self, owner: Owner) -> Result<Step, SlotCancelled> {
        let mut s = self.wait_for_credit(owner)?;
        // Only an unwound operation can leave a reservation at this boundary.
        // Do not let a job that caught the unwind restart its failed session.
        if s.in_flight.is_some() {
            return Err(SlotCancelled);
        }
        s.step_sequence = s.step_sequence.checked_add(1).ok_or(SlotCancelled)?;
        let sequence = s.step_sequence;
        s.in_flight = Some(sequence);
        Ok(Step { owner, sequence })
    }

    #[cfg(test)]
    pub(super) fn issue_install(
        &self,
        current: Step,
        offered: Step,
        same_binding: bool,
        issued: &mut bool,
    ) -> Result<(), super::InstallRefusal> {
        use super::InstallRefusal;
        let s = self.state.lock().unwrap();
        if !s.active(current.owner) || s.in_flight != Some(current.sequence) {
            return Err(InstallRefusal::Detached);
        }
        if !same_binding || offered.owner != current.owner || offered.sequence != current.sequence {
            return Err(InstallRefusal::StaleGrant);
        }
        if *issued {
            return Err(InstallRefusal::AlreadyIssued);
        }
        // This is ordered against detach by the same guard as reserve/complete.
        *issued = true;
        Ok(())
    }

    pub(super) fn complete(&self, step: Step) -> Result<(), SlotCancelled> {
        let mut s = self.state.lock().unwrap();
        if s.owner != step.owner || s.in_flight != Some(step.sequence) {
            return Err(SlotCancelled);
        }
        // Even a canceled completion retires its own reservation. It must
        // never retire a reservation from a different sequence or epoch.
        s.in_flight = None;
        if s.active(step.owner) {
            Ok(())
        } else {
            Err(SlotCancelled)
        }
    }

    pub(super) fn publish(
        &self,
        owner: Owner,
        event: SlotEvent<D, E>,
    ) -> Result<(), SlotCancelled> {
        let mut s = self.wait_for_credit(owner)?;
        if s.in_flight.is_some() {
            return Err(SlotCancelled);
        }
        if matches!(event, SlotEvent::End(_)) {
            // The job has returned and no more CPU work can be issued.
            s.done = true;
        }
        s.queue.push_back(event);
        drop(s);
        self.changed.notify_all();
        Ok(())
    }

    pub(super) fn worker_done(&self, owner: Owner) {
        let mut s = self.state.lock().unwrap();
        if s.owner == owner {
            // On unwind the synchronous operation is no longer executing.
            #[cfg(test)]
            let was_occupied = s.occupied();
            s.in_flight = None;
            s.done = true;
            #[cfg(test)]
            let reusable = was_occupied && !s.occupied();
            drop(s);
            self.changed.notify_all();
            #[cfg(test)]
            self.publish_reusable(reusable);
        }
    }

    pub(super) fn recv_timeout(
        &self,
        owner: Owner,
        timeout: Duration,
    ) -> Result<SlotEvent<D, E>, RecvTimeoutError> {
        let (mut s, _) = self
            .changed
            .wait_timeout_while(self.state.lock().unwrap(), timeout, |s| {
                s.owner == owner
                    && s.attached
                    && (s.delivery.is_some() || (s.queue.is_empty() && !s.done))
            })
            .unwrap();
        if s.owner != owner || !s.attached {
            return Err(RecvTimeoutError::Disconnected);
        }
        if s.delivery.is_none() {
            if let Some(event) = s.queue.pop_front() {
                s.delivery = Some(match event {
                    SlotEvent::Delta(_) => Delivery::Delta,
                    SlotEvent::End(_) => Delivery::End,
                });
                return Ok(event);
            }
            if s.done {
                // Panic or early exit: no terminal receipt to acknowledge.
                s.attached = false;
                #[cfg(test)]
                {
                    drop(s);
                    self.publish_reusable(true);
                }
                return Err(RecvTimeoutError::Disconnected);
            }
        }
        Err(RecvTimeoutError::Timeout)
    }

    pub(super) fn ack(&self, owner: Owner) {
        let mut s = self.state.lock().unwrap();
        if s.owner != owner || !s.attached {
            return;
        }
        let Some(delivery) = s.delivery.take() else {
            return;
        };
        if delivery == Delivery::End {
            s.attached = false;
        }
        #[cfg(test)]
        let reusable = !s.occupied();
        drop(s);
        self.changed.notify_all();
        #[cfg(test)]
        self.publish_reusable(reusable);
    }

    pub(super) fn cancel(&self, owner: Option<Owner>) {
        let mut s = self.state.lock().unwrap();
        if owner.is_none_or(|owner| owner == s.owner) && s.attached {
            s.attached = false;
            s.delivery = None;
            let discarded = mem::take(&mut s.queue);
            #[cfg(test)]
            let reusable = !s.occupied();
            // Wake and drop payloads outside the lock.
            drop(s);
            self.changed.notify_all();
            drop(discarded);
            #[cfg(test)]
            self.publish_reusable(reusable);
        }
    }

    #[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
    pub(super) fn detached_step(&self) -> Option<Step> {
        let s = self.state.lock().unwrap();
        if s.attached || s.done {
            return None;
        }
        s.in_flight.map(|sequence| Step {
            owner: s.owner,
            sequence,
        })
    }

    #[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
    pub(super) fn retired_grants(&self, step: Step) -> Option<u64> {
        let s = self.state.lock().unwrap();
        (s.owner == step.owner && !s.occupied() && s.in_flight.is_none()).then_some(s.step_sequence)
    }

    #[cfg(test)]
    pub(super) fn wait_drained(&self, timeout: Duration) -> bool {
        let (s, _) = self
            .changed
            .wait_timeout_while(self.state.lock().unwrap(), timeout, |s| !s.done)
            .unwrap();
        s.done
    }
}
