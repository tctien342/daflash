//! Observation scope on a synchronous CPU slot worker. Nothing leaves this
//! scope except fixed-size counters, timestamps and a capture-local identity.

use super::stats::{Event, Stats};
use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);
thread_local! {
    static ACTIVE: RefCell<Option<SlotObservation>> = const { RefCell::new(None) };
}

struct SlotObservation {
    stats: Stats,
    id: u64,
}

pub(crate) struct SlotScope(std::marker::PhantomData<std::rc::Rc<()>>);

impl SlotScope {
    /// Call inside the granted worker, before bind. The guard lives until
    /// the charged graph and the last synchronous CPU call have drained.
    pub(crate) fn enter(stats: Stats, started: Instant, prompt_tokens: usize) -> Self {
        let id = NEXT_REQUEST.fetch_add(1, Ordering::Relaxed);
        ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            debug_assert!(active.is_none());
            stats.emit(Event::Begin {
                request_id: id,
                started,
                prompt_tokens,
            });
            *active = Some(SlotObservation { stats, id });
        });
        Self(std::marker::PhantomData)
    }
}

impl Drop for SlotScope {
    fn drop(&mut self) {
        ACTIVE.with(|active| {
            if let Some(slot) = active.borrow_mut().take() {
                slot.stats.emit(Event::End {
                    request_id: slot.id,
                });
            }
        });
    }
}

fn emit(event: impl FnOnce(u64) -> Event) {
    ACTIVE.with(|active| {
        if let Some(slot) = active.borrow().as_ref() {
            slot.stats.emit(event(slot.id));
        }
    });
}

pub(crate) fn fresh_prefill() {
    emit(|request_id| Event::FreshPrefill {
        request_id,
        at: Instant::now(),
    });
}

pub(crate) fn decode() {
    emit(|request_id| Event::Decode { request_id });
}

pub(crate) fn output() {
    emit(|request_id| Event::Output {
        request_id,
        at: Instant::now(),
    });
}
