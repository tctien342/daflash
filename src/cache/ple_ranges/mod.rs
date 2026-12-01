//! Shared immutable packed PLE ranges (CAC-01, LOD-04).
mod budget;
mod residency;
#[cfg(test)]
mod tests;

pub use budget::{Budget, BudgetSnapshot};
use budget::{Buffer, Buffers};
pub use residency::{CompletionHold, RangeLease};
use residency::{Coverage, Resident, Usage};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackingId {
    pub digest: [u8; 32],
    pub layout: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub offset: u64,
    pub len: usize,
}

impl Span {
    fn end(self) -> Option<u64> {
        self.offset.checked_add(u64::try_from(self.len).ok()?)
    }

    fn contains(self, other: Self) -> bool {
        self.offset <= other.offset && other.end() <= self.end()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FillPlan {
    pub destination_alignment: usize,
    pub workspace_len: usize,
    pub workspace_alignment: usize,
}

#[derive(Debug)]
pub struct ReadOutcome<E> {
    pub result: Result<(), E>,
    pub explicit_fetched: u64,
}

/// Trusted loader/transport adapter bound to one authenticated backing and layout.
/// `plan` checks the capability before lookup. `read` verifies exact packed bytes
/// before returning OK. It must use only the provided buffers for data/proofs and
/// complete all accesses before returning, including failure and fallback paths.
pub trait Source: Send + Sync + 'static {
    type Range: Send + 'static;
    type Error: Clone + Send + Sync + 'static;

    fn identity(&self) -> BackingId;
    fn plan(&self, range: &Self::Range) -> Result<(Span, FillPlan), Self::Error>;
    fn read(
        &self,
        range: &Self::Range,
        dst: &mut [u8],
        workspace: &mut [u8],
    ) -> ReadOutcome<Self::Error>;
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub max_flights: usize,
    pub demand_headroom: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError<E> {
    Source(E),
    InvalidPlan,
    QueueFull,
    Budget { needed: usize, available: usize },
    Allocation,
    Retired,
    Abandoned,
}

/// Logical application/adapter counters, not device traffic, elapsed time, or RSS.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub joins: u64,
    pub evictions: u64,
    pub requested: u64,
    pub delivered: u64,
    pub explicit_fetched: u64,
    pub fills_started: u64,
    pub demand_denied: u64,
    pub suppressed: u64,
    pub prefetch_started: u64,
    pub prefetch_useful: u64,
    pub prefetch_unused: u64,
    pub prefetch_overfetch: u64,
    pub prefetch_discarded_fetch: u64,
    pub prefetch_canceled: u64,
}

fn count(counter: &mut u64, by: u64) {
    *counter = counter.saturating_add(by);
}

/// One owner creates this store for an authorized backing, then shares it across slots.
pub struct RangeCache<S: Source>(Arc<Core<S>>);

impl<S: Source> Clone for RangeCache<S> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

struct Core<S: Source> {
    source: Arc<S>,
    identity: BackingId,
    config: Config,
    budget: Budget,
    state: Mutex<State<S>>,
    usage: Arc<Mutex<Usage>>,
}

struct State<S: Source> {
    ready: Vec<Arc<Resident<S>>>, // oldest demand access first
    flights: Vec<Job<S>>,         // submission order
    stats: Stats,
    retired: bool,
    paused: bool,
}

struct Job<S: Source> {
    flight: Arc<Flight<S>>,
    pending: Option<(S::Range, FillPlan)>, // None after a worker takes ownership
    waiters: usize,
    prefetch: bool, // retain a successful fill even if no demand remains
}

type ReadResult<S> = Result<Arc<Resident<S>>, CacheError<<S as Source>::Error>>;

struct Flight<S: Source> {
    span: Span,
    result: OnceLock<ReadResult<S>>,
}

impl<S: Source> Flight<S> {
    fn new(span: Span) -> Self {
        Self {
            span,
            result: OnceLock::new(),
        }
    }

    fn publish(&self, result: ReadResult<S>) {
        assert!(self.result.set(result).is_ok(), "flight completed twice");
    }
}

impl<S: Source> RangeCache<S> {
    pub fn new(source: Arc<S>, budget: Budget, config: Config) -> Self {
        Self(Arc::new(Core {
            identity: source.identity(),
            source,
            budget,
            config,
            usage: Arc::default(),
            state: Mutex::new(State {
                ready: Vec::new(),
                flights: Vec::new(),
                stats: Stats::default(),
                retired: false,
                paused: false,
            }),
        }))
    }

    pub fn identity(&self) -> BackingId {
        self.0.identity
    }

    fn plan(&self, range: &S::Range) -> Result<(Span, FillPlan), CacheError<S::Error>> {
        let (span, plan) = self.0.source.plan(range).map_err(CacheError::Source)?;
        if span.len == 0 || span.end().is_none() || Buffers::new(span.len, plan, false).is_none() {
            return Err(CacheError::InvalidPlan);
        }
        Ok((span, plan))
    }

    pub fn stats(&self) -> Stats {
        let s = self.0.state.lock().unwrap();
        let usage = self.0.usage.lock().unwrap();
        Stats {
            prefetch_useful: usage.useful,
            prefetch_unused: usage.unused,
            ..s.stats
        }
    }

    /// Submit an independently cancelable demand. An authorized covered hit or join
    /// returns only the requested subrange, never the containing payload.
    pub fn demand(&self, range: S::Range) -> Result<Waiter<S>, CacheError<S::Error>> {
        let (span, plan) = self.plan(&range)?;
        let mut s = self.0.state.lock().unwrap();
        if s.retired {
            return Err(CacheError::Retired);
        }
        let flight = if let Some(i) = s.ready.iter().rposition(|r| r.span.contains(span)) {
            let r = s.ready.remove(i);
            s.ready.push(Arc::clone(&r));
            let f = Arc::new(Flight::new(span));
            f.publish(Ok(r));
            count(&mut s.stats.hits, 1);
            f
        } else if let Some(job) = s.flights.iter_mut().find(|j| j.flight.span.contains(span)) {
            job.waiters += 1;
            let f = Arc::clone(&job.flight);
            count(&mut s.stats.joins, 1);
            f
        } else {
            if s.flights.len() >= self.0.config.max_flights {
                // Demand displaces queued speculation, but never revokes issued buffers.
                if let Some(i) = s
                    .flights
                    .iter()
                    .rposition(|j| j.waiters == 0 && j.pending.is_some())
                {
                    s.flights.remove(i);
                    count(&mut s.stats.suppressed, 1);
                } else {
                    count(&mut s.stats.demand_denied, 1);
                    return Err(CacheError::QueueFull);
                }
            }
            let f = Arc::new(Flight::new(span));
            s.flights.push(Job {
                flight: Arc::clone(&f),
                pending: Some((range, plan)),
                waiters: 1,
                prefetch: false,
            });
            count(&mut s.stats.misses, 1);
            f
        };
        count(&mut s.stats.requested, span.len as u64);
        Ok(Waiter {
            core: Arc::clone(&self.0),
            flight,
            span,
        })
    }

    /// Speculative enqueue. No payload is allocated until a dispatcher issues it.
    pub fn prefetch(&self, range: S::Range) -> Result<bool, CacheError<S::Error>> {
        let (span, plan) = self.plan(&range)?;
        let mut s = self.0.state.lock().unwrap();
        if s.retired {
            return Err(CacheError::Retired);
        }
        if s.ready.iter().any(|r| r.span.contains(span))
            || s.flights.iter().any(|j| j.flight.span.contains(span))
        {
            return Ok(false);
        }
        if s.paused || s.flights.len() >= self.0.config.max_flights {
            count(&mut s.stats.suppressed, 1);
            return Ok(false);
        }
        s.flights.push(Job {
            flight: Arc::new(Flight::new(span)),
            pending: Some((range, plan)),
            waiters: 0,
            prefetch: true,
        });
        Ok(true)
    }

    /// Cancel only speculation with no demand. A dispatched buffer remains charged
    /// until its owner completes or drops it. Later demand may still join it.
    pub fn cancel_prefetch(&self) {
        let mut s = self.0.state.lock().unwrap();
        s.paused = true;
        let mut canceled = 0;
        s.flights.retain_mut(|j| {
            if !j.prefetch || j.waiters != 0 {
                return true;
            }
            j.prefetch = false;
            canceled += 1;
            j.pending.is_none()
        });
        count(&mut s.stats.prefetch_canceled, canceled);
    }

    /// A scheduler/policy can retry after observing recovery. Headroom still applies.
    pub fn resume_prefetch(&self) {
        self.0.state.lock().unwrap().paused = false;
    }

    /// Retire lookup. Existing immutable leases stay readable. Running jobs drain;
    /// no retired in-flight result becomes visible even if I/O succeeds.
    pub fn retire(&self) {
        let mut s = self.0.state.lock().unwrap();
        s.retired = true;
        s.ready.clear();
        s.flights.retain(|j| {
            if j.pending.is_none() {
                true
            } else {
                j.flight.publish(Err(CacheError::Retired));
                false
            }
        });
    }

    /// Pick demand before queued prefetch. May resolve denied/starved entries and
    /// return None. Never block the only owner of this dispatcher in Waiter::wait.
    pub fn next_fill(&self) -> Option<Fill<S>> {
        let mut s = self.0.state.lock().unwrap();
        loop {
            if s.retired {
                return None;
            }
            let i = s
                .flights
                .iter()
                .position(|j| j.pending.is_some() && j.waiters > 0)
                .or_else(|| s.flights.iter().position(|j| j.pending.is_some()))?;
            let speculative = s.flights[i].waiters == 0;
            if !speculative {
                // A promoted fill must not silently turn back into warmup.
                s.flights[i].prefetch = false;
            }
            if speculative && s.paused {
                s.suppress_queued();
                return None;
            }
            let (range, plan) = s.flights[i].pending.take().unwrap();
            let flight = Arc::clone(&s.flights[i].flight);
            let Some(shape) = Buffers::new(flight.span.len, plan, speculative) else {
                s.flights.remove(i);
                flight.publish(Err(CacheError::InvalidPlan));
                continue;
            };
            let headroom = if speculative {
                self.0.config.demand_headroom
            } else {
                0
            };
            let reserved = loop {
                match self.0.budget.reserve(shape, headroom) {
                    Ok(ticket) => break Ok(ticket),
                    Err(available)
                        if !speculative && shape.total <= self.0.budget.snapshot().cap =>
                    {
                        s.paused = true;
                        if !s.evict_one() {
                            break Err(available);
                        }
                    }
                    Err(available) => break Err(available),
                }
            };
            let ticket = match reserved {
                Ok(ticket) => ticket,
                Err(available) => {
                    s.flights.remove(i);
                    s.paused = true;
                    if speculative {
                        count(&mut s.stats.suppressed, 1);
                    } else {
                        count(&mut s.stats.demand_denied, 1);
                    }
                    s.suppress_queued();
                    flight.publish(Err(CacheError::Budget {
                        needed: shape.total,
                        available,
                    }));
                    continue;
                }
            };
            let Some(buffers) = ticket.allocate() else {
                s.flights.remove(i);
                flight.publish(Err(CacheError::Allocation));
                continue;
            };
            return Some(Fill {
                core: Arc::clone(&self.0),
                flight,
                range,
                speculative,
                buffers: Some(buffers),
            });
        }
    }
}

impl<S: Source> State<S> {
    fn suppress_queued(&mut self) {
        let old = self.flights.len();
        self.flights
            .retain(|j| j.waiters > 0 || j.pending.is_none());
        count(
            &mut self.stats.suppressed,
            (old - self.flights.len()) as u64,
        );
    }

    fn evict_one(&mut self) -> bool {
        let Some(i) = self.ready.iter().position(|r| Arc::strong_count(r) == 1) else {
            return false;
        };
        self.ready.remove(i);
        count(&mut self.stats.evictions, 1);
        true
    }
}

#[must_use = "dropping a waiter cancels its demand only"]
pub struct Waiter<S: Source> {
    core: Arc<Core<S>>,
    flight: Arc<Flight<S>>,
    span: Span,
}

impl<S: Source> Waiter<S> {
    pub fn is_ready(&self) -> bool {
        self.flight.result.get().is_some()
    }

    pub fn wait(self) -> Result<RangeLease<S>, CacheError<S::Error>> {
        let r = self.flight.result.wait().as_ref().map_err(Clone::clone)?;
        let mut s = self.core.state.lock().unwrap();
        r.deliver(self.span);
        count(&mut s.stats.delivered, self.span.len as u64);
        Ok(RangeLease {
            resident: Arc::clone(r),
            span: self.span,
        })
    }
}

impl<S: Source> Drop for Waiter<S> {
    fn drop(&mut self) {
        let mut s = self.core.state.lock().unwrap();
        if let Some(i) = s
            .flights
            .iter()
            .position(|j| Arc::ptr_eq(&j.flight, &self.flight))
        {
            let j = &mut s.flights[i];
            j.waiters -= 1;
            if j.waiters == 0 && !j.prefetch && j.pending.is_some() {
                s.flights.remove(i);
            }
        }
    }
}

#[must_use = "run this fill or drop it to fail its waiters and refund"]
pub struct Fill<S: Source> {
    core: Arc<Core<S>>,
    flight: Arc<Flight<S>>,
    range: S::Range,
    speculative: bool,
    buffers: Option<(Buffer, Buffer, Buffer)>,
}

impl<S: Source> Fill<S> {
    /// Synchronous worker owns the writable buffers. I/O runs without the cache lock.
    pub fn run(mut self) {
        {
            let mut s = self.core.state.lock().unwrap();
            let i = s
                .flights
                .iter()
                .position(|j| Arc::ptr_eq(&j.flight, &self.flight))
                .unwrap();
            let job = &s.flights[i];
            if s.retired || (!job.prefetch && job.waiters == 0) {
                drop(self.buffers.take());
                s.flights.remove(i);
                self.flight.publish(Err(if s.retired {
                    CacheError::Retired
                } else {
                    CacheError::Abandoned
                }));
                return;
            }
            // This is the issue boundary: later cancellation drains any I/O.
            count(&mut s.stats.fills_started, 1);
            if self.speculative {
                count(&mut s.stats.prefetch_started, 1);
            }
        }
        let (dst, workspace, _) = self.buffers.as_mut().unwrap();
        let outcome = self
            .core
            .source
            .read(&self.range, dst.bytes_mut(), workspace.bytes_mut());
        let (bytes, workspace, mask) = self.buffers.take().unwrap();
        drop(workspace); // verification complete; refund staging before publication
        self.finish(
            Some((bytes, mask)),
            outcome.result.map_err(CacheError::Source),
            outcome.explicit_fetched,
        );
    }

    fn finish(
        &self,
        buffers: Option<(Buffer, Buffer)>,
        result: Result<(), CacheError<S::Error>>,
        fetched: u64,
    ) {
        let mut s = self.core.state.lock().unwrap();
        let i = s
            .flights
            .iter()
            .position(|j| Arc::ptr_eq(&j.flight, &self.flight))
            .unwrap();
        let job = s.flights.remove(i);
        count(&mut s.stats.explicit_fetched, fetched);
        let result = if s.retired {
            Err(CacheError::Retired)
        } else {
            result
        };
        if result.is_ok() && (job.prefetch || job.waiters > 0) {
            let (bytes, bits) = buffers.unwrap();
            let r = Arc::new(Resident {
                span: self.flight.span,
                bytes,
                coverage: self.speculative.then(|| {
                    Mutex::new(Coverage {
                        bits,
                        useful: 0,
                        usage: Arc::clone(&self.core.usage),
                    })
                }),
                _generation: Arc::clone(&self.core.source),
            });
            if self.speculative {
                count(
                    &mut s.stats.prefetch_overfetch,
                    fetched.saturating_sub(r.span.len as u64),
                );
            }
            s.ready.push(Arc::clone(&r));
            self.flight.publish(Ok(r));
        } else {
            if self.speculative {
                count(&mut s.stats.prefetch_discarded_fetch, fetched);
            }
            drop(buffers);
            self.flight
                .publish(Err(result.err().unwrap_or(CacheError::Abandoned)));
        }
    }
}

impl<S: Source> Drop for Fill<S> {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.take() {
            drop(buffers);
            self.finish(None, Err(CacheError::Abandoned), 0);
        }
    }
}
