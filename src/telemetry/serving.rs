//! Observation scope on a synchronous CPU slot worker. Nothing leaves this
//! scope except fixed-size counters, timestamps and a capture-local identity.

use super::stats::{Event, Stats};
use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);

/// Explicit owner for drivers multiplexing requests on one thread. Declared
/// after the graph so its End observes the charged graph's retirement.
pub(crate) struct RequestObservation {
    stats: Stats,
    id: u64,
}

impl RequestObservation {
    pub(crate) fn begin(stats: Stats, started: Instant, prompt_tokens: usize) -> Self {
        let id = NEXT_REQUEST.fetch_add(1, Ordering::Relaxed);
        stats.emit(Event::Begin {
            request_id: id,
            started,
            prompt_tokens,
        });
        Self { stats, id }
    }

    fn emit(&self, event: impl FnOnce(u64) -> Event) {
        self.stats.emit(event(self.id));
    }

    pub(crate) fn fresh_prefill(&self) {
        self.emit(|request_id| Event::FreshPrefill {
            request_id,
            at: Instant::now(),
        });
    }

    pub(crate) fn decode(&self) {
        self.emit(|request_id| Event::Decode { request_id });
    }

    pub(crate) fn output(&self) {
        self.emit(|request_id| Event::Output {
            request_id,
            at: Instant::now(),
        });
    }
}

impl Drop for RequestObservation {
    fn drop(&mut self) {
        self.emit(|request_id| Event::End { request_id });
    }
}
thread_local! {
    static ACTIVE: RefCell<Option<RequestObservation>> = const { RefCell::new(None) };
}

pub(crate) struct SlotScope(std::marker::PhantomData<std::rc::Rc<()>>);

impl SlotScope {
    /// Call inside the granted worker, before bind. The guard lives until
    /// the charged graph and the last synchronous CPU call have drained.
    pub(crate) fn enter(stats: Stats, started: Instant, prompt_tokens: usize) -> Self {
        ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            debug_assert!(active.is_none());
            *active = Some(RequestObservation::begin(stats, started, prompt_tokens));
        });
        Self(std::marker::PhantomData)
    }
}

impl Drop for SlotScope {
    fn drop(&mut self) {
        ACTIVE.with(|active| drop(active.borrow_mut().take()));
    }
}

fn observe(f: impl FnOnce(&RequestObservation)) {
    ACTIVE.with(|active| {
        if let Some(slot) = active.borrow().as_ref() {
            f(slot);
        }
    });
}

pub(crate) fn fresh_prefill() {
    observe(RequestObservation::fresh_prefill);
}
pub(crate) fn decode() {
    observe(RequestObservation::decode);
}
pub(crate) fn output() {
    observe(RequestObservation::output);
}
