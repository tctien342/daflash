//! OPS-02 live statistics: one bounded lane, one immutable snapshot.
//!
//! The producers are inference threads. They format nothing, wait for nothing
//! and keep nothing: [`Stats::emit`] offers one [`Event`] to a bounded
//! [`SyncSender`] with `try_send`. [`Stats::spawn`] runs one detached collector
//! thread that folds the lane into an accumulator and publishes a finished
//! [`serde_json::Value`] about five times a second, even when idle.
//! [`Stats::snapshot`] clones that image behind a short mutex, so a Panel reader
//! never touches producer state or a half-built body.
//!
//! # What the numbers are
//!
//! Every value is measured in this process. Producer times are [`Instant`]s
//! taken by the emitting worker, so a slow client cannot move them: TTFT is the
//! first output's `at` minus the request's `started`, and inter-token latency is
//! the gap between consecutive outputs of the same request. Nothing is read back
//! from SSE frames or wall-clock time.
//!
//! A request is `prefill` from its `Begin` until the producer's `Decode` event,
//! which is the only writer of that field: an output token does not move the
//! phase by itself. Reused prefill before the first output is prefill-phase
//! time to first byte, not TTFT.
//!
//! # Ordering
//!
//! One lane carries every event, so events for one request arrive in the order
//! it emitted them. Times from different slot threads may not be in global
//! order, so a window keeps or drops a sample by comparing the sample time with
//! the cutoff instead of assuming the deque is sorted.
//!
//! # Malformed events
//!
//! One `Begin` opens one request, and every other event must name a live one.
//! A token, a phase or an `End` for an unknown ID, or a second `Begin` for a
//! live ID, is malformed: it is not counted as an orphan token and it marks the
//! lifecycle stale exactly as a lane gap does. A repeated `Decode` is
//! idempotent, not malformed.
//!
//! # Gaps, staleness and lifetime
//!
//! The lane never blocks. A refused event is counted in `dropped_events` and
//! latches the accumulator invalid: a lost `Begin` or `Output` cannot be
//! reconstructed from later events, so the image is `null` and the envelope
//! reports `stale` — including a reader that samples before the collector's
//! next tick. A later [`Event::Startup`] cannot repair that: it proves no
//! current slot and no history, so the lifecycle stays stale until the producer
//! itself is replaced, which means a new [`Stats`] and a new collector. No
//! `Startup` second-hand rebuilds a counter that was never measured. An image
//! older than [`STALE_AFTER`] is reported stale too, which is what a stopped
//! collector leaves behind.
//!
//! The collector holds no reference to the producers: when the last [`Stats`]
//! clone is dropped the lane disconnects and the thread returns.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

/// The envelope schema this module publishes.
pub(crate) const VERSION: u64 = 1;

/// Handed out once per [`Stats::spawn`], so a collector replaced inside one
/// process can never reuse a generation.
static GENERATIONS: AtomicU64 = AtomicU64::new(0);

fn next_generation() -> u64 {
    GENERATIONS.fetch_add(1, Ordering::Relaxed) + 1
}

/// How often the collector publishes. It publishes on this cadence even when
/// nothing happened, so a reader can always tell age from the envelope.
const CADENCE: Duration = Duration::from_millis(200);

/// Beyond this age a published image is reported stale.
const STALE_AFTER: Duration = Duration::from_secs(2);

/// One bounded lane between the inference threads and the collector.
const LANE_CAPACITY: usize = 4096;

/// Events one collector tick absorbs before it publishes. A longer burst waits
/// for the next tick, so a token flood cannot push the publish time out.
const DRAIN: usize = 1024;

/// Trailing timing samples retained for the windows.
const SAMPLES: usize = 8192;

/// Inter-token samples retained per live request.
const ITL_SAMPLES: usize = 1024;

/// The longest trailing window.
const HORIZON: Duration = Duration::from_secs(60);

/// The named trailing windows, shortest first.
const WINDOWS: [(&str, Duration); 2] = [("10s", Duration::from_secs(10)), ("60s", HORIZON)];

/// How far a startup warmup has got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warmup {
    /// Neither the loader nor a grant has started.
    Pending,
    /// A grant is pending or a pass is running; `advised_bytes` is the progress
    /// the warmup has advised so far, zero until it reports one.
    Running { advised_bytes: usize },
    /// The pass finished within its budget.
    Finished { advised_bytes: usize },
    /// The pass was skipped: no mapped pack, demand, or a stop.
    Skipped { advised_bytes: usize },
}

/// One observation a producer offers. Nothing here waits for a reader.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Event {
    /// The startup lifecycle: readiness, the bounded request queue beside it,
    /// warmup progress and the configured logical CPU state budget.
    Startup {
        count_ready: bool,
        text_ready: bool,
        startup_queue_depth: usize,
        warmup: Warmup,
        cpu_state_budget_bytes: Option<usize>,
    },
    /// `started` is the CPU offer (preflight) entry, so a listener or startup
    /// wait is not part of TTFT.
    Begin {
        request_id: u64,
        started: Instant,
        prompt_tokens: usize,
    },
    /// One previous prompt token served from a fresh computation.
    FreshPrefill { request_id: u64, at: Instant },
    /// One previous prompt token served from reuse. The CPU route has no reuse
    /// path today and production has no caller for this, so a scripted fixture
    /// is the only producer.
    #[cfg(test)]
    ReusedPrefill { request_id: u64, at: Instant },
    /// One committed output token.
    Output { request_id: u64, at: Instant },
    /// The request entered its decode phase.
    Decode { request_id: u64 },
    /// The request stopped being live. It is not a terminal outcome.
    End { request_id: u64 },
}

/// The producer handle. Cloning it shares one lane and one collector.
#[derive(Clone)]
pub(crate) struct Stats {
    shared: Arc<Shared>,
    lane: SyncSender<Event>,
}

impl Stats {
    /// Start the collector. It returns `None` if the thread cannot be created;
    /// the caller reports [`unavailable`] instead.
    pub(crate) fn spawn() -> Option<Self> {
        let (lane, events) = sync_channel(LANE_CAPACITY);
        let shared = Arc::new(Shared::default());
        let collector = Arc::clone(&shared);
        // The ID belongs to this call, not to whenever the thread starts.
        let generation = next_generation();
        thread::Builder::new()
            .name("daflash-stats".into())
            .spawn(move || run(Acc::new(Instant::now(), generation), events, collector))
            .ok()?;
        Some(Self { shared, lane })
    }

    /// Offer one event, once. This never waits and never fails visibly: a full
    /// lane and a disconnected one both lose the event, which is counted as a
    /// gap and hides the payload for the rest of this collector's life.
    pub(crate) fn emit(&self, event: Event) {
        if self.lane.try_send(event).is_err() {
            self.shared.lost();
        }
    }

    /// The versioned envelope a Panel reader serves. The payload is an
    /// immutable image; `age_ms` is added here from the publish instant.
    pub(crate) fn snapshot(&self) -> Value {
        let image = self.shared.published.lock().expect("stats image").clone();
        // One load decides the status and the count together, so a reader never
        // reports `ok` beside a non-zero drop or the other way round.
        let dropped = self.shared.dropped();
        let (status, snapshot) = classify(dropped > 0, image, Instant::now());
        envelope(status, snapshot, dropped)
    }
}

/// The envelope for an engine with no collector at all.
pub(crate) fn unavailable() -> Value {
    envelope("unavailable", None, 0)
}

fn envelope(status: &'static str, snapshot: Option<Value>, dropped: u64) -> Value {
    json!({
        "version": VERSION,
        "status": status,
        "snapshot": snapshot,
        "dropped_events": dropped,
    })
}

/// Decide the envelope status for one read. A gap hides the older image even
/// when the collector has not published since; a stale image keeps its payload.
fn classify(
    gap: bool,
    published: Option<Published>,
    now: Instant,
) -> (&'static str, Option<Value>) {
    let Some(published) = published else {
        return ("stale", None);
    };
    if gap {
        return ("stale", None);
    }
    let age = now.saturating_duration_since(published.at);
    let Some(payload) = published.payload else {
        return ("stale", None);
    };
    let mut snapshot = (*payload).clone();
    if let Some(fields) = snapshot.as_object_mut() {
        fields.insert("age_ms".into(), json!(millis(age)));
    }
    let status = if age > STALE_AFTER { "stale" } else { "ok" };
    (status, Some(snapshot))
}

/// State the readers and the collector share. `dropped` only grows: one refused
/// event is a gap for the rest of this collector's life, so either side can
/// decide it without a lock.
#[derive(Default)]
struct Shared {
    dropped: AtomicU64,
    published: Mutex<Option<Published>>,
    /// Test-only: set once the collector thread has returned.
    #[cfg(test)]
    exited: std::sync::atomic::AtomicBool,
}

impl Shared {
    fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    fn lost(&self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    fn publish(&self, at: Instant, payload: Option<Value>) {
        let image = Published {
            at,
            payload: payload.map(Arc::new),
        };
        *self.published.lock().expect("stats image") = Some(image);
    }

    #[cfg(test)]
    fn exited(&self) -> bool {
        self.exited.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn mark_exited(&self) {
        self.exited.store(true, Ordering::Release);
    }
}

#[derive(Clone)]
struct Published {
    at: Instant,
    /// `None` once the lane has a gap: the counters cannot be repaired.
    payload: Option<Arc<Value>>,
}

/// The one collector thread.
fn run(mut acc: Acc, lane: Receiver<Event>, shared: Arc<Shared>) {
    let mut next = Instant::now() + CADENCE;
    loop {
        let now = Instant::now();
        if now >= next {
            acc.observe_gap(shared.dropped());
            shared.publish(now, acc.image(now));
            next = now + CADENCE;
            continue;
        }
        match lane.recv_timeout(next - now) {
            Ok(event) => {
                let at = Instant::now();
                acc.observe_gap(shared.dropped());
                acc.ingest(event, at);
                for _ in 0..DRAIN {
                    match lane.try_recv() {
                        Ok(event) => acc.ingest(event, at),
                        Err(_) => break,
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                #[cfg(test)]
                shared.mark_exited();
                return;
            }
        }
    }
}

/// One startup lifecycle. The first `Startup` the collector sees opens it;
/// later ones only refresh its fields, because a second `Startup` inside the
/// same collector cannot prove a restart.
struct Lifecycle {
    baseline: Instant,
    count_ready: bool,
    text_ready: bool,
    queue_depth: usize,
    warmup: Warmup,
    cpu_state_budget_bytes: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Phase::Prefill => "prefill",
            Phase::Decode => "decode",
        }
    }
}

/// One live request. Bounded by the slot count the route admits.
struct Request {
    started: Instant,
    prompt_tokens: usize,
    phase: Phase,
    fresh: usize,
    reused: usize,
    output: usize,
    ttft: Option<Duration>,
    last_output: Option<Instant>,
    itl: VecDeque<f64>,
    truncated: bool,
}

#[derive(Clone, Copy)]
enum Kind {
    Fresh,
    #[cfg(test)]
    Reused,
    Output,
    Ttft,
    Itl,
}

#[derive(Clone, Copy)]
struct Sample {
    at: Instant,
    kind: Kind,
    value: f64,
}

/// One accumulator. It is the only writer of every counter here.
struct Acc {
    born: Instant,
    sequence: u64,
    /// This collector's process-lifetime ID, fixed at [`Stats::spawn`].
    generation: u64,
    lifecycle: Option<Lifecycle>,
    /// Latched for the collector's whole life by the first refused event.
    invalid: bool,
    requests: BTreeMap<u64, Request>,
    begun: usize,
    ended: usize,
    fresh: usize,
    reused: usize,
    output: usize,
    samples: VecDeque<Sample>,
    samples_dropped: usize,
    cap_hit: Option<Instant>,
}

impl Acc {
    fn new(born: Instant, generation: u64) -> Self {
        Self {
            born,
            sequence: 0,
            generation,
            lifecycle: None,
            invalid: false,
            requests: BTreeMap::new(),
            begun: 0,
            ended: 0,
            fresh: 0,
            reused: 0,
            output: 0,
            samples: VecDeque::new(),
            samples_dropped: 0,
            cap_hit: None,
        }
    }

    /// Take the lane's current drop count. The first refused event latches the
    /// gap; a later `Startup` cannot prove what was lost, so it stays.
    fn observe_gap(&mut self, dropped: u64) {
        self.invalid |= dropped > 0;
    }

    fn ingest(&mut self, event: Event, now: Instant) {
        match event {
            Event::Startup {
                count_ready,
                text_ready,
                startup_queue_depth,
                warmup,
                cpu_state_budget_bytes,
            } => self.startup(
                count_ready,
                text_ready,
                startup_queue_depth,
                warmup,
                cpu_state_budget_bytes,
                now,
            ),
            // A stale lifecycle ignores the rest: a replaced producer is the only
            // source of a trustworthy counter.
            _ if self.invalid => {}
            Event::Begin {
                request_id,
                started,
                prompt_tokens,
            } => {
                if self.requests.contains_key(&request_id) {
                    // One Begin opens one request: a second one for a live ID
                    // would have to guess which state the later tokens belong to.
                    self.invalid = true;
                    return;
                }
                self.begun += 1;
                self.requests.insert(
                    request_id,
                    Request {
                        started,
                        prompt_tokens,
                        phase: Phase::Prefill,
                        fresh: 0,
                        reused: 0,
                        output: 0,
                        ttft: None,
                        last_output: None,
                        itl: VecDeque::new(),
                        truncated: false,
                    },
                );
            }
            Event::FreshPrefill { request_id, at } => {
                let Some(request) = self.requests.get_mut(&request_id) else {
                    self.invalid = true;
                    return;
                };
                request.fresh += 1;
                self.fresh += 1;
                self.sample(at, Kind::Fresh, 0.0, now);
            }
            #[cfg(test)]
            Event::ReusedPrefill { request_id, at } => {
                let Some(request) = self.requests.get_mut(&request_id) else {
                    self.invalid = true;
                    return;
                };
                request.reused += 1;
                self.reused += 1;
                self.sample(at, Kind::Reused, 0.0, now);
            }
            Event::Output { request_id, at } => self.output(request_id, at, now),
            Event::Decode { request_id } => match self.requests.get_mut(&request_id) {
                Some(request) => request.phase = Phase::Decode,
                None => self.invalid = true,
            },
            Event::End { request_id } => {
                if self.requests.remove(&request_id).is_some() {
                    self.ended += 1;
                } else {
                    self.invalid = true;
                }
            }
        }
    }

    fn startup(
        &mut self,
        count_ready: bool,
        text_ready: bool,
        queue_depth: usize,
        warmup: Warmup,
        cpu_state_budget_bytes: Option<usize>,
        now: Instant,
    ) {
        if self.lifecycle.is_none() {
            self.lifecycle = Some(Lifecycle {
                baseline: now,
                count_ready,
                text_ready,
                queue_depth,
                warmup,
                cpu_state_budget_bytes,
            });
            return;
        }
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.count_ready = count_ready;
            lifecycle.text_ready = text_ready;
            lifecycle.queue_depth = queue_depth;
            lifecycle.warmup = warmup;
            lifecycle.cpu_state_budget_bytes = cpu_state_budget_bytes;
        }
    }

    fn output(&mut self, request_id: u64, at: Instant, now: Instant) {
        let Some(request) = self.requests.get_mut(&request_id) else {
            // A token whose request this lifecycle never opened belongs to
            // history that is not here; it is not counted as an orphan.
            self.invalid = true;
            return;
        };
        request.output += 1;
        // The phase moves only on `Decode`.
        let sample = match (request.ttft, request.last_output) {
            (None, _) => {
                let ttft = at.saturating_duration_since(request.started);
                request.ttft = Some(ttft);
                Some((Kind::Ttft, millis_f64(ttft)))
            }
            (Some(_), Some(last)) => {
                let itl = at.saturating_duration_since(last);
                if request.itl.len() >= ITL_SAMPLES {
                    request.itl.pop_front();
                    request.truncated = true;
                }
                request.itl.push_back(millis_f64(itl));
                Some((Kind::Itl, millis_f64(itl)))
            }
            (Some(_), None) => None,
        };
        request.last_output = Some(at);
        self.output += 1;
        self.sample(at, Kind::Output, 0.0, now);
        if let Some((kind, value)) = sample {
            self.sample(at, kind, value, now);
        }
    }

    fn sample(&mut self, at: Instant, kind: Kind, value: f64, now: Instant) {
        if self.samples.len() >= SAMPLES {
            self.samples.pop_front();
            self.samples_dropped += 1;
            self.cap_hit = Some(now);
        }
        self.samples.push_back(Sample { at, kind, value });
    }

    fn prune(&mut self, now: Instant) {
        self.samples
            .retain(|sample| now.saturating_duration_since(sample.at) <= HORIZON);
    }

    /// The immutable image, or `None` while no lifecycle baseline exists or a
    /// lane gap made the counters unrepairable.
    fn image(&mut self, now: Instant) -> Option<Value> {
        if self.invalid {
            return None;
        }
        let baseline = self.lifecycle.as_ref()?.baseline;
        self.prune(now);
        self.sequence += 1;
        let startup = startup_json(self.lifecycle.as_ref()?);
        let live: Vec<Value> = self
            .requests
            .iter()
            .map(|(&id, request)| request_json(id, request, now))
            .collect();
        let windows: Vec<Value> = WINDOWS
            .iter()
            .map(|&(name, window)| self.window_json(name, window, now, baseline))
            .collect();
        Some(json!({
            "sequence": self.sequence,
            "generation": self.generation,
            "uptime_ms": millis(now.saturating_duration_since(self.born)),
            "startup": startup,
            "scheduler": {
                // The serving route admits Q=0 requests today, so a live request
                // owns its slot at once and nothing waits for one. The startup
                // admission queue beside the listener is reported separately in
                // `startup.queue_depth`.
                "active_slots": live.len(),
                "queued_slots": 0,
            },
            "requests": {
                "begun": self.begun,
                "ended": self.ended,
                "live": live,
            },
            "devices": device_json(self.lifecycle.as_ref()?),
            "windows": windows,
            "totals": {
                "fresh_prefill_tokens": self.fresh,
                "reused_prefill_tokens": self.reused,
                "output_tokens": self.output,
                "samples_dropped": self.samples_dropped,
            },
        }))
    }

    fn window_json(
        &self,
        name: &'static str,
        window: Duration,
        now: Instant,
        baseline: Instant,
    ) -> Value {
        let elapsed = now.saturating_duration_since(baseline);
        let span = elapsed.min(window);
        // `reused` only moves under the test-only reuse event.
        #[cfg_attr(not(test), allow(unused_mut))]
        let (mut fresh, mut reused, mut output) = (0usize, 0usize, 0usize);
        let (mut ttft, mut itl) = (Vec::new(), Vec::new());
        for sample in &self.samples {
            if now.saturating_duration_since(sample.at) > window {
                continue;
            }
            match sample.kind {
                Kind::Fresh => fresh += 1,
                #[cfg(test)]
                Kind::Reused => reused += 1,
                Kind::Output => output += 1,
                Kind::Ttft => ttft.push(sample.value),
                Kind::Itl => itl.push(sample.value),
            }
        }
        // The window covers less than its own length, or samples fell out of the
        // retained set inside it: both make the numbers incomplete.
        let truncated = elapsed < window
            || self
                .cap_hit
                .is_some_and(|hit| now.saturating_duration_since(hit) <= window);
        json!({
            "name": name,
            "window_ms": millis(window),
            "elapsed_ms": millis(span),
            "truncated": truncated,
            "fresh_prefill_tokens_per_s": rate(fresh, span),
            "reused_prefill_tokens_per_s": rate(reused, span),
            "output_tokens_per_s": rate(output, span),
            "ttft_ms": quantiles(ttft),
            "itl_ms": quantiles(itl),
        })
    }
}

fn startup_json(lifecycle: &Lifecycle) -> Value {
    let (state, advised) = match lifecycle.warmup {
        Warmup::Pending => ("pending", None),
        Warmup::Running { advised_bytes } => ("running", Some(advised_bytes)),
        Warmup::Finished { advised_bytes } => ("finished", Some(advised_bytes)),
        Warmup::Skipped { advised_bytes } => ("skipped", Some(advised_bytes)),
    };
    json!({
        // The listener is bound and answering from this snapshot's process, which
        // is what its health route reports too.
        "live": true,
        "count_ready": lifecycle.count_ready,
        "text_ready": lifecycle.text_ready,
        "queue_depth": lifecycle.queue_depth,
        "warmup": {"state": state, "advised_bytes": advised},
    })
}

/// The CPU route's logical state budget beside explicitly unknown physical
/// usage: nothing here measures a device, so that value is `null`, not an
/// estimate.
fn device_json(lifecycle: &Lifecycle) -> Value {
    json!({
        "cpu": {
            "state_budget_bytes": lifecycle.cpu_state_budget_bytes,
            "memory_used_bytes": null,
        },
    })
}

fn request_json(id: u64, request: &Request, now: Instant) -> Value {
    json!({
        "id": id,
        "phase": request.phase.label(),
        "prompt_tokens": request.prompt_tokens,
        "age_ms": millis(now.saturating_duration_since(request.started)),
        "fresh_prefill_tokens": request.fresh,
        "reused_prefill_tokens": request.reused,
        "output_tokens": request.output,
        "ttft_ms": request.ttft.map(millis_f64),
        "itl_ms": if request.itl.is_empty() {
            Value::Null
        } else {
            quantiles(request.itl.iter().copied().collect())
        },
        "truncated": request.truncated,
    })
}

/// Nearest-rank quantiles over the retained samples, `null` without any.
fn quantiles(mut values: Vec<f64>) -> Value {
    if values.is_empty() {
        return json!({"p50": null, "p95": null, "samples": 0});
    }
    values.sort_by(f64::total_cmp);
    let samples = values.len();
    let pick = |percent: f64| {
        let rank = (percent / 100.0 * samples as f64).ceil().max(1.0) as usize;
        values[rank.min(samples) - 1]
    };
    json!({
        "p50": round(pick(50.0)),
        "p95": round(pick(95.0)),
        "samples": samples,
    })
}

/// A rate per elapsed second of a window, or `null` before any time elapsed.
fn rate(count: usize, span: Duration) -> Option<f64> {
    let seconds = span.as_secs_f64();
    (seconds > 0.0).then(|| round(count as f64 / seconds))
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn millis_f64(duration: Duration) -> f64 {
    round(duration.as_secs_f64() * 1000.0)
}

fn round(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET: usize = 1 << 26;

    fn startup(count_ready: bool, text_ready: bool, queue_depth: usize, warmup: Warmup) -> Event {
        Event::Startup {
            count_ready,
            text_ready,
            startup_queue_depth: queue_depth,
            warmup,
            cpu_state_budget_bytes: Some(BUDGET),
        }
    }

    fn finished() -> Warmup {
        Warmup::Finished { advised_bytes: 0 }
    }

    /// Wait for a real collector tick. Polling here is bounded by the fixture
    /// timeout and never by a producer.
    fn wait_until(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(Instant::now() < deadline, "condition never held");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn startup_renders_readiness_warmup_and_the_logical_budget() {
        let base = Instant::now();
        let mut acc = Acc::new(base, 1);
        assert!(acc.image(base).is_none(), "no lifecycle yet");

        acc.ingest(startup(false, false, 2, Warmup::Pending), base);
        let image = acc.image(base).unwrap();
        assert_eq!(image["sequence"], 1);
        assert_eq!(image["generation"], 1);
        assert_eq!(image["startup"]["live"], true);
        assert_eq!(image["startup"]["count_ready"], false);
        assert_eq!(image["startup"]["text_ready"], false);
        assert_eq!(image["startup"]["queue_depth"], 2);
        assert_eq!(
            image["startup"]["warmup"],
            json!({"state": "pending", "advised_bytes": null})
        );
        // The configured logical budget, beside explicitly unknown physical use.
        assert_eq!(
            image["devices"],
            json!({"cpu": {"state_budget_bytes": BUDGET, "memory_used_bytes": null}})
        );

        // A later stage of the same lifecycle updates fields without a restart.
        acc.ingest(
            startup(
                true,
                false,
                1,
                Warmup::Running {
                    advised_bytes: 1024,
                },
            ),
            base,
        );
        acc.ingest(
            startup(
                true,
                true,
                0,
                Warmup::Finished {
                    advised_bytes: 4096,
                },
            ),
            base,
        );
        let image = acc.image(base).unwrap();
        assert_eq!(image["sequence"], 2);
        // The collector's own ID: a phase change never advances it.
        assert_eq!(image["generation"], 1);
        assert_eq!(image["startup"]["text_ready"], true);
        assert_eq!(image["startup"]["queue_depth"], 0);
        assert_eq!(
            image["startup"]["warmup"],
            json!({"state": "finished", "advised_bytes": 4096})
        );

        acc.ingest(
            startup(true, true, 0, Warmup::Skipped { advised_bytes: 0 }),
            base,
        );
        assert_eq!(
            acc.image(base).unwrap()["startup"]["warmup"],
            json!({"state": "skipped", "advised_bytes": 0})
        );
    }

    #[test]
    fn windows_report_exact_rates_phases_and_expire_by_sample_time() {
        let base = Instant::now();
        let mut acc = Acc::new(base, 1);
        acc.ingest(startup(true, true, 0, finished()), base);

        let begin = base + Duration::from_secs(1);
        acc.ingest(
            Event::Begin {
                request_id: 7,
                started: begin,
                prompt_tokens: 4,
            },
            begin,
        );
        for step in 0..3 {
            let at = base + Duration::from_millis(1200 + step * 100);
            acc.ingest(Event::FreshPrefill { request_id: 7, at }, at);
        }
        for step in 0..2 {
            let at = base + Duration::from_millis(1500 + step * 100);
            acc.ingest(Event::ReusedPrefill { request_id: 7, at }, at);
        }
        acc.ingest(
            Event::Output {
                request_id: 7,
                at: base + Duration::from_secs(2),
            },
            base + Duration::from_secs(2),
        );
        acc.ingest(
            Event::Output {
                request_id: 7,
                at: base + Duration::from_secs(3),
            },
            base + Duration::from_secs(3),
        );

        // A second request reuses its prompt and has produced nothing yet: it is
        // still in prefill, and it has neither TTFT nor inter-token latency.
        acc.ingest(
            Event::Begin {
                request_id: 8,
                started: base + Duration::from_secs(5),
                prompt_tokens: 9,
            },
            base + Duration::from_secs(5),
        );
        acc.ingest(
            Event::ReusedPrefill {
                request_id: 8,
                at: base + Duration::from_millis(5100),
            },
            base + Duration::from_millis(5100),
        );

        // The phase moves only on `Decode`: two outputs do not change it.
        let before = acc.image(base + Duration::from_secs(10)).unwrap();
        assert_eq!(before["sequence"], 1);
        assert_eq!(before["requests"]["live"][0]["phase"], "prefill");
        acc.ingest(
            Event::Decode { request_id: 7 },
            base + Duration::from_secs(10),
        );

        let image = acc.image(base + Duration::from_secs(10)).unwrap();
        assert_eq!(image["sequence"], 2);
        assert_eq!(
            image["scheduler"],
            json!({"active_slots": 2, "queued_slots": 0})
        );
        let ten = &image["windows"][0];
        assert_eq!(ten["name"], "10s");
        assert_eq!(ten["window_ms"], 10000);
        assert_eq!(ten["elapsed_ms"], 10000);
        assert_eq!(ten["truncated"], false);
        assert_eq!(ten["fresh_prefill_tokens_per_s"], 0.3);
        assert_eq!(ten["reused_prefill_tokens_per_s"], 0.3);
        assert_eq!(ten["output_tokens_per_s"], 0.2);
        assert_eq!(
            ten["ttft_ms"],
            json!({"p50": 1000.0, "p95": 1000.0, "samples": 1})
        );
        assert_eq!(
            ten["itl_ms"],
            json!({"p50": 1000.0, "p95": 1000.0, "samples": 1})
        );
        // Ten seconds is shorter than this window, so it is flagged instead of
        // pretending to describe a minute.
        let sixty = &image["windows"][1];
        assert_eq!(sixty["name"], "60s");
        assert_eq!(sixty["elapsed_ms"], 10000);
        assert_eq!(sixty["truncated"], true);
        assert_eq!(sixty["fresh_prefill_tokens_per_s"], 0.3);

        let live = image["requests"]["live"].as_array().unwrap();
        assert_eq!(live.len(), 2);
        assert_eq!(
            live[0],
            json!({
                "id": 7,
                "phase": "decode",
                "prompt_tokens": 4,
                "age_ms": 9000,
                "fresh_prefill_tokens": 3,
                "reused_prefill_tokens": 2,
                "output_tokens": 2,
                "ttft_ms": 1000.0,
                "itl_ms": {"p50": 1000.0, "p95": 1000.0, "samples": 1},
                "truncated": false,
            })
        );
        assert_eq!(live[1]["id"], 8);
        assert_eq!(live[1]["phase"], "prefill");
        assert_eq!(live[1]["ttft_ms"], Value::Null);
        assert_eq!(live[1]["itl_ms"], Value::Null);
        assert_eq!(image["totals"]["fresh_prefill_tokens"], 3);
        assert_eq!(image["totals"]["reused_prefill_tokens"], 3);
        assert_eq!(image["totals"]["output_tokens"], 2);

        // Past the retained horizon every sample has expired: the counters are
        // still exact, the quantiles have nothing and say so.
        let later = acc.image(base + Duration::from_secs(130)).unwrap();
        for window in later["windows"].as_array().unwrap() {
            assert_eq!(window["truncated"], false);
            assert_eq!(window["fresh_prefill_tokens_per_s"], 0.0);
            assert_eq!(window["output_tokens_per_s"], 0.0);
            assert_eq!(
                window["ttft_ms"],
                json!({"p50": null, "p95": null, "samples": 0})
            );
        }
        assert_eq!(later["windows"][1]["elapsed_ms"], 60000);
        assert_eq!(later["totals"]["output_tokens"], 2);
    }

    #[test]
    fn quantiles_use_nearest_rank_over_the_retained_samples() {
        assert_eq!(
            quantiles(Vec::new()),
            json!({"p50": null, "p95": null, "samples": 0})
        );
        assert_eq!(
            quantiles(vec![5.0]),
            json!({"p50": 5.0, "p95": 5.0, "samples": 1})
        );
        let values = (1..=20).map(f64::from).collect();
        assert_eq!(
            quantiles(values),
            json!({"p50": 10.0, "p95": 19.0, "samples": 20})
        );
    }

    #[test]
    fn an_evicted_timing_sample_is_reported_as_truncated() {
        let base = Instant::now();
        let mut acc = Acc::new(base, 1);
        acc.ingest(startup(true, true, 0, finished()), base);
        acc.ingest(
            Event::Begin {
                request_id: 1,
                started: base,
                prompt_tokens: 1,
            },
            base,
        );
        // Prompt tokens first, so the eviction that follows takes the oldest
        // retained samples and the outputs survive for the quantiles.
        for step in 0..=SAMPLES {
            let at = base + Duration::from_millis(step as u64);
            acc.ingest(Event::FreshPrefill { request_id: 1, at }, at);
        }
        // One inter-token sample per output after the first, past the per-request
        // cap.
        for step in 0..=ITL_SAMPLES + 1 {
            let at = base + Duration::from_millis(1000 + step as u64);
            acc.ingest(Event::Output { request_id: 1, at }, at);
        }

        let image = acc.image(base + Duration::from_secs(10)).unwrap();
        assert_eq!(image["requests"]["live"][0]["truncated"], true);
        assert!(image["totals"]["samples_dropped"].as_u64().unwrap() > 0);
        assert!(
            image["windows"][0]["fresh_prefill_tokens_per_s"]
                .as_f64()
                .unwrap()
                < SAMPLES as f64 / 10.0,
            "the evicted prompt tokens are not counted twice"
        );
        // The window itself covers its full length; only the eviction makes it
        // incomplete, and that is what it reports.
        let ten = &image["windows"][0];
        assert_eq!(ten["elapsed_ms"], 10000);
        assert_eq!(ten["truncated"], true);
        assert!(ten["itl_ms"]["samples"].as_u64().unwrap() > 0);
    }

    #[test]
    fn an_ended_request_leaves_the_live_list() {
        let base = Instant::now();
        let mut acc = Acc::new(base, 1);
        acc.ingest(startup(true, true, 0, finished()), base);
        acc.ingest(
            Event::Begin {
                request_id: 3,
                started: base,
                prompt_tokens: 1,
            },
            base,
        );
        acc.ingest(Event::Decode { request_id: 3 }, base);
        acc.ingest(Event::End { request_id: 3 }, base);
        let image = acc.image(base).unwrap();
        assert_eq!(image["requests"]["begun"], 1);
        assert_eq!(image["requests"]["ended"], 1);
        assert!(image["requests"]["live"].as_array().unwrap().is_empty());
        assert_eq!(
            image["scheduler"],
            json!({"active_slots": 0, "queued_slots": 0})
        );
    }

    #[test]
    fn a_lane_gap_hides_the_payload_for_the_rest_of_the_collector() {
        let base = Instant::now();
        let mut acc = Acc::new(base, 1);
        acc.ingest(startup(true, true, 0, finished()), base);
        acc.ingest(
            Event::Begin {
                request_id: 1,
                started: base,
                prompt_tokens: 2,
            },
            base,
        );
        acc.ingest(
            Event::Output {
                request_id: 1,
                at: base + Duration::from_secs(1),
            },
            base + Duration::from_secs(1),
        );
        assert!(acc.image(base + Duration::from_secs(1)).is_some());

        // Two events were refused: the lifecycle history cannot be guessed.
        acc.observe_gap(2);
        assert!(acc.image(base + Duration::from_secs(2)).is_none());
        // Events that still arrive cannot repair it.
        acc.ingest(Event::End { request_id: 1 }, base + Duration::from_secs(3));
        assert!(acc.image(base + Duration::from_secs(3)).is_none());

        // A startup second-hand cannot either: it proves no slot and no history,
        // so a warmup update while a slot is live cannot hide that slot.
        acc.observe_gap(3);
        acc.ingest(
            startup(
                true,
                true,
                0,
                Warmup::Finished {
                    advised_bytes: 4096,
                },
            ),
            base + Duration::from_secs(4),
        );
        assert!(acc.image(base + Duration::from_secs(4)).is_none());

        // Replacing the producer means a new collector with its own counters.
        let mut replaced = Acc::new(base + Duration::from_secs(5), 2);
        replaced.ingest(
            startup(true, true, 0, finished()),
            base + Duration::from_secs(5),
        );
        let image = replaced.image(base + Duration::from_secs(5)).unwrap();
        assert_eq!(image["generation"], 2);
        assert_eq!(image["requests"]["begun"], 0);
        assert!(image["requests"]["live"].as_array().unwrap().is_empty());
        assert_eq!(image["totals"]["output_tokens"], 0);
    }

    #[test]
    fn a_malformed_lifecycle_marks_the_snapshot_stale() {
        let base = Instant::now();
        let begin = |request_id| Event::Begin {
            request_id,
            started: base,
            prompt_tokens: 1,
        };
        // A token, phase or End for an ID this lifecycle never opened, and a
        // second Begin for one it did, hide the payload instead of counting an
        // orphan token.
        for malformed in [
            Event::FreshPrefill {
                request_id: 9,
                at: base,
            },
            Event::Output {
                request_id: 9,
                at: base,
            },
            Event::Decode { request_id: 9 },
            Event::End { request_id: 9 },
            begin(1),
        ] {
            let mut acc = Acc::new(base, 1);
            acc.ingest(startup(true, true, 0, finished()), base);
            acc.ingest(begin(1), base);
            acc.ingest(malformed, base);
            assert!(acc.image(base).is_none(), "{malformed:?} stayed fresh");
        }

        // A repeated Decode for a live request is idempotent, not malformed.
        let mut acc = Acc::new(base, 1);
        acc.ingest(startup(true, true, 0, finished()), base);
        acc.ingest(begin(1), base);
        acc.ingest(Event::Decode { request_id: 1 }, base);
        acc.ingest(Event::Decode { request_id: 1 }, base);
        assert_eq!(
            acc.image(base).unwrap()["requests"]["live"][0]["phase"],
            "decode"
        );
    }

    #[test]
    fn every_spawn_takes_its_own_generation() {
        let first = Stats::spawn().expect("collector thread");
        let second = Stats::spawn().expect("collector thread");
        for stats in [&first, &second] {
            stats.emit(startup(true, true, 0, finished()));
        }
        wait_until(|| first.snapshot()["status"] == "ok");
        wait_until(|| second.snapshot()["status"] == "ok");
        let first = first.snapshot()["snapshot"]["generation"].as_u64().unwrap();
        let second = second.snapshot()["snapshot"]["generation"]
            .as_u64()
            .unwrap();
        assert!(first > 0, "the first collector had no generation");
        assert!(
            second > first,
            "a replacement collector reused generation {first}"
        );
    }

    #[test]
    fn the_envelope_reports_age_gaps_and_unavailable() {
        let now = Instant::now();
        let payload = Arc::new(json!({"sequence": 1}));
        let published = |at: Instant| Published {
            at,
            payload: Some(Arc::clone(&payload)),
        };

        let (status, image) = classify(
            false,
            Some(published(now - Duration::from_millis(500))),
            now,
        );
        assert_eq!(status, "ok");
        assert_eq!(image.unwrap()["age_ms"], 500);

        // An image the collector stopped replacing stays readable but stale.
        let (status, image) = classify(false, Some(published(now - Duration::from_secs(3))), now);
        assert_eq!(status, "stale");
        assert_eq!(image.unwrap()["age_ms"], 3000);

        // A gap hides even a freshly published image, before the next tick.
        let (status, image) = classify(true, Some(published(now)), now);
        assert_eq!(status, "stale");
        assert!(image.is_none());

        // An image latched invalid by the collector carries no payload.
        let (status, image) = classify(
            false,
            Some(Published {
                at: now,
                payload: None,
            }),
            now,
        );
        assert_eq!(status, "stale");
        assert!(image.is_none());
        assert_eq!(classify(false, None, now), ("stale", None));

        assert_eq!(
            unavailable(),
            json!({
                "version": 1,
                "status": "unavailable",
                "snapshot": null,
                "dropped_events": 0,
            })
        );
    }

    #[test]
    fn a_refused_event_is_counted_and_hides_the_image_at_once() {
        // No collector thread: every offer is refused once the lane is full, so
        // the reader must see the gap without waiting for a tick.
        let (lane, _events) = sync_channel(LANE_CAPACITY);
        let stats = Stats {
            shared: Arc::new(Shared::default()),
            lane,
        };
        for request_id in 0..LANE_CAPACITY as u64 {
            stats.emit(Event::Begin {
                request_id,
                started: Instant::now(),
                prompt_tokens: 1,
            });
        }
        assert_eq!(stats.snapshot()["dropped_events"], 0);
        stats.emit(Event::Begin {
            request_id: u64::MAX,
            started: Instant::now(),
            prompt_tokens: 1,
        });
        let envelope = stats.snapshot();
        assert_eq!(envelope["version"], 1);
        assert_eq!(envelope["dropped_events"], 1);
        assert_eq!(envelope["status"], "stale");
        assert_eq!(envelope["snapshot"], Value::Null);
    }

    #[test]
    fn readers_see_distinct_requests_while_the_lane_advances() {
        let stats = Stats::spawn().expect("collector thread");
        stats.emit(startup(true, true, 0, finished()));
        wait_until(|| stats.snapshot()["status"] == "ok");

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader = {
            let stats = stats.clone();
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                let mut images = 0;
                while !stop.load(Ordering::Acquire) {
                    let envelope = stats.snapshot();
                    if envelope["status"] != "ok" {
                        continue;
                    }
                    let live = envelope["snapshot"]["requests"]["live"]
                        .as_array()
                        .expect("live list")
                        .clone();
                    let mut ids: Vec<u64> = live
                        .iter()
                        .map(|request| request["id"].as_u64().unwrap())
                        .collect();
                    let total = ids.len();
                    ids.sort_unstable();
                    ids.dedup();
                    assert_eq!(ids.len(), total, "one image repeated a request id");
                    images += 1;
                    thread::sleep(Duration::from_millis(2));
                }
                images
            })
        };

        let workers: Vec<_> = (0..4u64)
            .map(|request_id| {
                let stats = stats.clone();
                thread::spawn(move || {
                    let started = Instant::now();
                    stats.emit(Event::Begin {
                        request_id,
                        started,
                        prompt_tokens: 3,
                    });
                    for step in 0..5 {
                        stats.emit(Event::Output {
                            request_id,
                            at: started + Duration::from_millis(step * 10),
                        });
                    }
                    stats.emit(Event::End { request_id });
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        wait_until(|| stats.snapshot()["snapshot"]["requests"]["ended"] == 4);

        stop.store(true, Ordering::Release);
        assert!(reader.join().unwrap() > 0, "no image was readable");
        let envelope = stats.snapshot();
        assert_eq!(envelope["status"], "ok");
        assert_eq!(envelope["dropped_events"], 0);
        let image = &envelope["snapshot"];
        assert_eq!(image["requests"]["begun"], 4);
        assert_eq!(image["totals"]["output_tokens"], 20);
        assert!(image["requests"]["live"].as_array().unwrap().is_empty());
    }

    #[test]
    fn the_collector_returns_when_the_last_handle_is_dropped() {
        let stats = Stats::spawn().expect("collector thread");
        let shared = Arc::clone(&stats.shared);
        stats.emit(startup(true, true, 0, finished()));
        wait_until(|| stats.snapshot()["status"] == "ok");
        let clone = stats.clone();
        drop(stats);
        assert!(!shared.exited(), "the shared lane is still open");
        drop(clone);
        wait_until(|| shared.exited());
    }
}
