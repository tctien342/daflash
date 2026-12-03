//! LOD-01/LOD-03 and API-07: the bound listener beside a model that is still
//! being built.
//!
//! [`Boot`](../../wire/boot.rs) binds both loopback listeners first and serves
//! them with this shell as the engine; the pack, the checked route and the
//! startup canary run on one worker that owns no listener. Until the canary
//! passes, the listener answers `GET /healthz` from the shell's phases and holds
//! each decoded generation request in one bounded wait. Nothing reaches the HTTP
//! layer from the model before readiness: no slot, no state charge, no SSE frame.
//!
//! There is one writer per phase field (the build worker) and one writer per
//! queue count (the request that took the seat), both under the same mutex. A
//! published engine is never replaced while it is live: the counting stage and the
//! ready stage share one `Arc`, so a count never resolves against a different route
//! than the generation that follows it, and a failed startup drops it entirely.
//! Liveness is the listener's, not the build's: health stays live with both stages
//! false after a failure.

use super::{
    CpuChat,
    coordinator::CpuCoordinator,
    cpu_pools::{CpuPoolConfig, CpuSelection},
};
pub use crate::vision::service::{VisionConfig, VisionPlacement};
use crate::{
    pack::{QfnPack, WarmStop},
    request::{
        ChatEngine, ChatRequest, Generation, ImageChat, ImagePrompt, Preflight, PromptRequest,
        Readiness, StartError, ToolChat,
    },
    telemetry::stats::{self, Event, ExecutionReport, LifecycleReport, PoolReport, Stats, Warmup},
    vision::service::VisionService,
};
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// How long one turn of the bounded wait sleeps when the phase has not changed.
/// A phase change and the expiry wake the queue directly; this tick is only how
/// often a queued request looks at its own liveness.
const TICK: Duration = Duration::from_millis(25);

/// The one message a startup refusal answers. The cause of a failure, the phase
/// the build has reached and the timeline stay on the operator's log.
const NOT_READY: &str = "the model is not ready for a request";

/// A request whose client left while it was queued: the binding answers nothing.
const CLIENT_LEFT: &str = "the client left while it was queued";

/// How far one startup has got. Only [`Phase::Ready`] may run a generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The worker has published no route: neither stage answers.
    Building,
    /// The checked route is published and counts prompts; generation still waits.
    Counting,
    /// The canary passed: generation may start.
    Ready,
    /// Startup failed. The published route is dropped, every queued request is
    /// refused and no wait is opened; the listener keeps serving and reporting both
    /// stages false.
    Failed,
}

struct State {
    phase: Phase,
    /// The build's route, published once at [`Phase::Counting`] and shared with
    /// [`Phase::Ready`]. Generation only reaches it through `phase`.
    engine: Option<Arc<dyn ChatEngine>>,
    /// The same mapped pack the published route serves from, published by the build
    /// worker with [`Phase::Ready`] and taken by the one warmup pass.
    pack: Option<Arc<QfnPack>>,
    /// Generation requests currently held in the one bounded wait.
    queued: usize,
    warmup: Warmup,
    cpu_state_budget_bytes: Option<usize>,
    /// The CPU execution this route actually configured. `None` until the build
    /// publishes it: an unbuilt route has no answer, which is not serial.
    cpu_execution: Option<Arc<ExecutionReport>>,
}

/// The engine a `serve` listener holds while its route is being built.
pub struct Startup {
    /// The configured slot cap: the most generation requests held in one queue.
    seats: usize,
    /// The most one queued request may wait before the binding answers overload.
    admission: Duration,
    state: Mutex<State>,
    changed: Condvar,
    /// Stop-on-demand seam for startup work that can be abandoned. The next
    /// loader and warmup slice checks it; this slice only stops before the canary.
    stop: AtomicBool,
    /// Set by the first generation request that reaches the queue, including one
    /// that waits: a startup warmup then gives way to demand. It is never cleared
    /// and never touches a phase, so the canary runs exactly as before.
    demand: AtomicBool,
    stats: Option<Stats>,
}

impl Startup {
    /// A shell with nothing built yet: its listener answers health immediately and
    /// no request can start.
    pub fn new(slots: usize, admission: Duration) -> Arc<Self> {
        let shell = Arc::new(Self {
            seats: slots.max(1),
            admission,
            state: Mutex::new(State {
                phase: Phase::Building,
                engine: None,
                pack: None,
                queued: 0,
                warmup: Warmup::Pending,
                cpu_state_budget_bytes: None,
                cpu_execution: None,
            }),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            demand: AtomicBool::new(false),
            stats: Stats::spawn(),
        });
        shell.observe(&shell.state.lock().unwrap());
        shell
    }

    /// Open the checked CPU route, publish its counting stage, then run the
    /// startup canary and publish readiness. This runs on the build worker, never
    /// on a listener thread.
    ///
    /// `CpuCoordinator::build` checks the slot count, the native context ceiling,
    /// the operator policy and the tokenizer, and text counting works on what it
    /// returns. The canary then takes one position-zero step of the complete
    /// scalar target; only its success publishes generation. A failure returns the
    /// cause to the worker, which reports it and calls [`Self::fail`].
    ///
    /// The pack stays published for the one warmup pass [`Self::warm`] runs after
    /// readiness: the pass advises the pages of the very lease generation serves.
    /// The serial route: `--cpu-threads 1`, or the sole choice of a route that
    /// runs no CPU graph. No topology is discovered.
    pub fn start_cpu(
        self: &Arc<Self>,
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
    ) -> Result<(), String> {
        self.start_cpu_with(
            pack,
            slots,
            context_limit,
            state_budget_bytes,
            CpuSelection::Serial,
        )
    }

    /// The automatic route: the operator named no count, so every CPU this
    /// process may run on is selected here, once, from the affinity-intersected
    /// topology.
    pub fn start_cpu_auto(
        self: &Arc<Self>,
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
    ) -> Result<(), String> {
        self.start_cpu_with(
            pack,
            slots,
            context_limit,
            state_budget_bytes,
            CpuSelection::Auto,
        )
    }

    /// The pooled route: one pool set is built here, on the build worker, and its
    /// executor is shared by the canary and every session this route admits.
    ///
    /// The build is the only place pools are chosen or discovered. A refused
    /// selection returns its cause to the worker like any other startup failure;
    /// it never falls back to the serial route behind the operator's back.
    pub fn start_cpu_pooled(
        self: &Arc<Self>,
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
        pools: CpuPoolConfig,
    ) -> Result<(), String> {
        self.start_cpu_with(
            pack,
            slots,
            context_limit,
            state_budget_bytes,
            CpuSelection::Fixed(pools),
        )
    }

    /// Build the opted-in projector before the shared counting stage is published.
    pub fn start_cpu_vision(
        self: &Arc<Self>,
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
        selection: CpuSelection,
        vision: VisionPlacement,
    ) -> Result<(), String> {
        self.start_with(
            pack,
            slots,
            context_limit,
            state_budget_bytes,
            selection,
            |route| {
                route.attach_vision(VisionService::open(vision)?);
                Ok(())
            },
        )
    }

    fn start_cpu_with(
        self: &Arc<Self>,
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
        selection: CpuSelection,
    ) -> Result<(), String> {
        self.start_with(
            pack,
            slots,
            context_limit,
            state_budget_bytes,
            selection,
            |_| Ok(()),
        )
    }

    /// Start an explicitly selected single-slot hybrid route. GPU state belongs
    /// to the startup canary or the slot worker, never to the startup shell.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn start_hybrid(
        self: &Arc<Self>,
        pack: QfnPack,
        context_limit: usize,
        state_budget_bytes: usize,
        selection: CpuSelection,
        options: crate::gpu_experts::HybridOptions,
    ) -> Result<(), String> {
        let selection = match selection {
            CpuSelection::Auto => CpuSelection::Serial,
            selection => selection,
        };
        self.start_with(
            pack,
            1,
            context_limit,
            state_budget_bytes,
            selection,
            |route| route.enable_hybrid(options, context_limit),
        )
    }

    fn start_with(
        self: &Arc<Self>,
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
        selection: CpuSelection,
        configure: impl FnOnce(&mut CpuCoordinator) -> Result<(), String>,
    ) -> Result<(), String> {
        let set = selection.build()?;
        let (execution, cpu_execution) = match &set {
            Some(set) => {
                let report = ExecutionReport {
                    policy: set.policy(),
                    threads: set.threads(),
                    pools: set
                        .groups()
                        .iter()
                        .map(|group| PoolReport {
                            node: group.node,
                            cpus: group.cpus.clone(),
                        })
                        .collect(),
                };
                (Some(set.execution()), Arc::new(report))
            }
            None => (None, Arc::new(ExecutionReport::serial())),
        };
        let mut coordinator =
            CpuCoordinator::build(pack, slots, context_limit, state_budget_bytes, execution)?;
        configure(&mut coordinator)?;
        coordinator.observe_with(self.stats.clone());
        let built = Arc::new(CpuChat(coordinator));
        let pack = built
            .0
            .pack()
            .ok_or("the startup route holds no mapped pack")?;
        self.publish_counting(
            Arc::clone(&built) as Arc<dyn ChatEngine>,
            Some(state_budget_bytes),
            Some(cpu_execution),
        );
        if self.stopped() {
            return Err("startup stopped before the canary".into());
        }
        built.0.canary()?;
        if self.stopped() {
            return Err("startup stopped after the canary".into());
        }
        self.advance(Phase::Ready);
        self.state.lock().unwrap().pack = Some(pack);
        Ok(())
    }

    /// Run the one finite, low-priority warmup pass over the pack's mapped pages.
    /// The build worker calls it after the canary published generation and after
    /// `text_ready=true` was printed, so nothing and no request waits for it: the
    /// pass stops at its budget, at the first request that reached admission, or
    /// when the server shuts down (`cancel`). On a shell with no published pack it
    /// logs the skip and returns.
    pub fn warm(&self, cancel: &AtomicBool) {
        let pack = {
            let mut state = self.state.lock().unwrap();
            let pack = state.pack.take();
            state.warmup = if pack.is_some() {
                Warmup::Running { advised_bytes: 0 }
            } else {
                Warmup::Skipped { advised_bytes: 0 }
            };
            self.observe(&state);
            pack
        };
        let Some(pack) = pack else {
            eprintln!("warmup=skipped reason=no_pack");
            return;
        };
        let progress = pack.warm_file_pages(&self.demand, cancel, |advised_bytes| {
            self.observe_warmup(Warmup::Running { advised_bytes });
        });
        let advised_bytes = progress.advised;
        self.observe_warmup(match progress.stopped {
            WarmStop::Done | WarmStop::Budget => Warmup::Finished { advised_bytes },
            _ => Warmup::Skipped { advised_bytes },
        });
        eprintln!(
            "warmup={} advised_bytes={} cpu={}",
            progress.stopped.label(),
            progress.advised,
            match progress.cpu {
                Some(cpu) => cpu.to_string(),
                None => "none".into(),
            }
        );
    }

    /// Startup failed: drop the published route, refuse the queue and wake it.
    /// The listener keeps serving, so health stays live with both readiness stages
    /// false. The build worker reports the cause on stderr; nothing here is
    /// answered to a client.
    pub fn fail(&self) {
        {
            let mut state = self.state.lock().unwrap();
            state.phase = Phase::Failed;
            state.engine = None;
            state.pack = None;
            state.cpu_state_budget_bytes = None;
            state.cpu_execution = None;
            state.warmup = Warmup::Skipped { advised_bytes: 0 };
            self.observe(&state);
        }
        self.changed.notify_all();
    }

    /// Ask the build to stop at its next checked boundary. Nothing sets this until
    /// the loader and warmup slice adds a caller.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Publish the checked route and wake the queue: a count may now answer, a
    /// generation still waits for the canary.
    fn publish_counting(
        &self,
        engine: Arc<dyn ChatEngine>,
        cpu_state_budget_bytes: Option<usize>,
        cpu_execution: Option<Arc<ExecutionReport>>,
    ) {
        {
            let mut state = self.state.lock().unwrap();
            state.engine = Some(engine);
            state.phase = Phase::Counting;
            state.cpu_state_budget_bytes = cpu_state_budget_bytes;
            state.cpu_execution = cpu_execution;
            self.observe(&state);
        }
        self.changed.notify_all();
    }

    /// Move the shell forward and wake every waiter. A failed shell never claims a
    /// later phase.
    fn advance(&self, phase: Phase) {
        {
            let mut state = self.state.lock().unwrap();
            if state.phase != Phase::Failed {
                state.phase = phase;
                self.observe(&state);
            }
        }
        self.changed.notify_all();
    }

    /// Emit the complete startup record under its existing writer lock, so all
    /// queue, readiness and warmup updates have the same order as their owner.
    fn observe(&self, state: &State) {
        if let Some(stats) = &self.stats {
            stats.emit(Event::Startup(LifecycleReport {
                count_ready: state.engine.is_some(),
                text_ready: state.phase == Phase::Ready,
                startup_queue_depth: state.queued,
                warmup: state.warmup,
                cpu_state_budget_bytes: state.cpu_state_budget_bytes,
                cpu_execution: state.cpu_execution.clone(),
            }));
        }
    }

    fn observe_warmup(&self, warmup: Warmup) {
        let mut state = self.state.lock().unwrap();
        if state.phase == Phase::Ready {
            state.warmup = warmup;
            self.observe(&state);
        }
    }

    /// Dispatch to the published route. A direct embedder that never waited gets a
    /// typed refusal instead of running a route whose canary has not passed.
    fn ready_engine(&self) -> Result<Arc<dyn ChatEngine>, StartError> {
        let state = self.state.lock().unwrap();
        match (state.phase, &state.engine) {
            (Phase::Ready, Some(engine)) => Ok(Arc::clone(engine)),
            _ => Err(StartError::Unavailable(NOT_READY.into())),
        }
    }

    /// Counting needs the published build only: the canary adds generation, not the
    /// renderer and tokenizer the count shares with it.
    fn counting_engine(&self) -> Result<Arc<dyn ChatEngine>, StartError> {
        let state = self.state.lock().unwrap();
        state
            .engine
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| StartError::Unavailable(NOT_READY.into()))
    }
}

impl ChatEngine for Startup {
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
        self.ready_engine()?.start(request)
    }

    fn start_with(
        &self,
        request: ChatRequest,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.ready_engine()?.start_with(request, preflight)
    }

    fn start_plain_chat_with(
        &self,
        request: ChatRequest,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.ready_engine()?
            .start_plain_chat_with(request, preflight)
    }

    fn start_tool_chat_with(
        &self,
        request: ToolChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.ready_engine()?
            .start_tool_chat_with(request, preflight)
    }

    fn start_image_chat_with(
        &self,
        request: ImageChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.ready_engine()?
            .start_image_chat_with(request, preflight)
    }

    fn count_image_tokens_with(
        &self,
        request: ImagePrompt,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        self.counting_engine()?
            .count_image_tokens_with(request, preflight)
    }

    fn count_tokens(&self, request: PromptRequest) -> Result<usize, StartError> {
        self.counting_engine()?.count_tokens(request)
    }

    fn count_tokens_with(
        &self,
        request: PromptRequest,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        self.counting_engine()?
            .count_tokens_with(request, preflight)
    }

    fn readiness(&self) -> Readiness {
        let state = self.state.lock().unwrap();
        Readiness {
            // This response is written by the serving listener, so liveness holds by
            // construction; a failed build reports its stages false instead.
            live: true,
            count_ready: state.engine.is_some(),
            text_ready: state.phase == Phase::Ready,
        }
    }

    fn engine_stats(&self) -> serde_json::Value {
        self.stats
            .as_ref()
            .map_or_else(stats::unavailable, Stats::snapshot)
    }

    /// Hold one decoded generation request in the one wait, in seats bounded by the
    /// slot cap, and answer how long it was actually queued so the binding holds
    /// that request's ingress deadline still by the same amount.
    ///
    /// A request that takes no seat queues no time: an already ready route answers
    /// `Ok(Duration::ZERO)`, and a full or failed one answers immediately. The
    /// admission budget is measured from the seat, so waiting for the queue itself
    /// is not this request's wait. Expiry is checked before the phase on every turn,
    /// including a wake at the boundary, so a request that spent its whole budget
    /// queued is refused instead of admitted late.
    fn wait_for_startup(&self, live: &dyn Fn() -> bool) -> Result<Duration, StartError> {
        // Any generation request is real demand, whether it waits or is admitted at
        // once: the startup warmup stops at its next checked step from here on. The
        // latch never clears and never changes a phase, so the canary and this wait
        // behave exactly as they did without it.
        self.demand.store(true, Ordering::Release);
        let mut state = self.state.lock().unwrap();
        match state.phase {
            Phase::Ready => return Ok(Duration::ZERO),
            Phase::Failed => return Err(StartError::Unavailable(NOT_READY.into())),
            Phase::Building | Phase::Counting => {}
        }
        if state.queued >= self.seats {
            return Err(StartError::Full);
        }
        state.queued += 1;
        self.observe(&state);
        let since = Instant::now();
        let outcome = loop {
            let spent = since.elapsed();
            if spent >= self.admission {
                break Err(StartError::Full);
            }
            match state.phase {
                Phase::Ready => break Ok(spent),
                Phase::Failed => break Err(StartError::Unavailable(NOT_READY.into())),
                Phase::Building | Phase::Counting => {}
            }
            if !live() {
                break Err(StartError::Unavailable(CLIENT_LEFT.into()));
            }
            let turn = (self.admission - spent).min(TICK);
            let (next, _) = self
                .changed
                .wait_timeout(state, turn)
                .expect("startup queue mutex");
            state = next;
        };
        state.queued -= 1;
        self.observe(&state);
        outcome
    }
}

#[cfg(test)]
impl Startup {
    /// Generation requests still held in the one wait. A fixture waits for this
    /// instead of sleeping on an observation it cannot see.
    fn queued(&self) -> usize {
        self.state.lock().unwrap().queued
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        request::{ChatEnd, Delta, FinishReason},
        slots::SlotPool,
        wire::Server,
    };
    use serde_json::{Value, json};
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
        sync::atomic::AtomicUsize,
        thread,
    };

    const WAIT: Duration = Duration::from_secs(5);
    /// The wire's own head-and-body budget, which the queue must not spend.
    const INGRESS: Duration = Duration::from_secs(10);

    /// The route the shell publishes: the real slot pool and committed events, so a
    /// queued request really traverses admission and a terminal event, with no
    /// model behind it.
    struct Fixture {
        pool: SlotPool<Delta, ChatEnd>,
        starts: AtomicUsize,
        counts: AtomicUsize,
        tools: AtomicUsize,
        plain_chat: AtomicUsize,
        deadline: Mutex<Option<Instant>>,
    }

    impl Fixture {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                pool: SlotPool::new(1, 2),
                starts: AtomicUsize::new(0),
                counts: AtomicUsize::new(0),
                tools: AtomicUsize::new(0),
                plain_chat: AtomicUsize::new(0),
                deadline: Mutex::new(None),
            })
        }

        fn starts(&self) -> usize {
            self.starts.load(Ordering::Relaxed)
        }

        fn counts(&self) -> usize {
            self.counts.load(Ordering::Relaxed)
        }

        fn tools(&self) -> usize {
            self.tools.load(Ordering::Relaxed)
        }

        /// The ingress deadline the last started request reached preflight with.
        fn deadline(&self) -> Instant {
            self.deadline
                .lock()
                .unwrap()
                .expect("a request reached the published route")
        }

        /// The one slot a started generation takes, so a text and a tool request
        /// share the same admission and terminal event.
        fn generation(
            &self,
            prompt_tokens: usize,
            preflight: Preflight,
        ) -> Result<Generation, StartError> {
            *self.deadline.lock().unwrap() = preflight.deadline;
            let events = self
                .pool
                .try_submit(|slot| {
                    let _ = slot.commit(Delta::Content("ok".into()));
                    ChatEnd::Finished {
                        reason: FinishReason::Stop,
                        completion_tokens: 1,
                    }
                })
                .map_err(|_| StartError::Full)?;
            Ok(Generation {
                prompt_tokens,
                events,
            })
        }
    }

    impl ChatEngine for Fixture {
        fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
            self.start_with(request, Preflight::default())
        }

        fn start_with(
            &self,
            request: ChatRequest,
            preflight: Preflight,
        ) -> Result<Generation, StartError> {
            self.starts.fetch_add(1, Ordering::Relaxed);
            self.generation(request.messages.len(), preflight)
        }

        fn start_plain_chat_with(
            &self,
            request: ChatRequest,
            preflight: Preflight,
        ) -> Result<Generation, StartError> {
            self.plain_chat.fetch_add(1, Ordering::Relaxed);
            self.start_with(request, preflight)
        }

        fn start_tool_chat_with(
            &self,
            request: ToolChat,
            preflight: Preflight,
        ) -> Result<Generation, StartError> {
            self.tools.fetch_add(1, Ordering::Relaxed);
            self.generation(request.messages.len(), preflight)
        }

        fn count_tokens(&self, request: PromptRequest) -> Result<usize, StartError> {
            self.count_tokens_with(request, Preflight::default())
        }

        fn count_tokens_with(
            &self,
            request: PromptRequest,
            _preflight: Preflight,
        ) -> Result<usize, StartError> {
            self.counts.fetch_add(1, Ordering::Relaxed);
            Ok(request.messages.len())
        }
    }

    /// One real loopback listener serving the shell, as `serve` binds it.
    struct Listener {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        worker: Option<thread::JoinHandle<std::io::Result<()>>>,
    }

    impl Listener {
        fn start(shell: &Arc<Startup>) -> Self {
            Self::with_engine(shell.clone())
        }

        fn with_engine(engine: Arc<dyn ChatEngine>) -> Self {
            let server = Server::bind("127.0.0.1:0".parse().unwrap(), engine).unwrap();
            let addr = server.local_addr().unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let signal = Arc::clone(&stop);
            let worker = thread::spawn(move || server.serve(&signal));
            Self {
                addr,
                stop,
                worker: Some(worker),
            }
        }

        fn send(&self, request: &str) -> TcpStream {
            let mut socket = TcpStream::connect_timeout(&self.addr, WAIT).unwrap();
            socket.set_read_timeout(Some(WAIT)).unwrap();
            socket.set_write_timeout(Some(WAIT)).unwrap();
            socket.write_all(request.as_bytes()).unwrap();
            socket
        }

        /// The readiness the health route reports, which must be the body a client
        /// can read while a generation request is held.
        fn health(&self) -> Value {
            let response = read(self.send("GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n"));
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
            assert!(head.contains("Content-Type: application/json"), "{head}");
            assert!(head.contains("Content-Length: "), "{head}");
            serde_json::from_str(body).unwrap()
        }
    }

    impl Drop for Listener {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(worker) = self.worker.take() {
                worker.join().unwrap().unwrap();
            }
        }
    }

    fn read(mut socket: TcpStream) -> String {
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        response
    }

    fn count() -> String {
        let body = json!({
            "model": "startup-fixture",
            "messages": [{"role": "user", "content": "Hello?"}],
        })
        .to_string();
        format!(
            "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAnthropic-Version: 2023-06-01\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    fn chat() -> String {
        post(json!({
            "model": "startup-fixture",
            "messages": [{"role": "user", "content": "Hello?"}],
        }))
    }

    /// A chat-completions request, held exactly as a client sends it.
    fn post(body: Value) -> String {
        let body = body.to_string();
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// The same generation request on the tools route, which reaches the engine
    /// through `start_tool_chat_with` instead of the text `start_with`.
    fn tools_chat() -> String {
        post(json!({
            "model": "startup-fixture",
            "messages": [{"role": "user", "content": "Hello?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "looks a city up",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
        }))
    }

    fn error_body(response: &str) -> Value {
        let (_, body) = response.split_once("\r\n\r\n").unwrap();
        serde_json::from_str(body).unwrap()
    }

    /// Wait for the queue itself to report a state. Polling here is bounded by the
    /// fixture timeout and never by the startup admission budget.
    fn wait_until(shell: &Startup, queued: usize) {
        let deadline = Instant::now() + WAIT;
        while shell.queued() != queued {
            assert!(
                Instant::now() < deadline,
                "the queue never reached {queued}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn counting_and_health_answer_before_the_canary_and_generation_waits() {
        let shell = Startup::new(2, WAIT);
        let listener = Listener::start(&shell);
        let building = json!({"live": true, "count_ready": false, "text_ready": false});
        assert_eq!(listener.health(), building);
        // Nothing is published yet, so a count is refused rather than queued.
        let early = read(listener.send(&count()));
        assert!(early.starts_with("HTTP/1.1 503 "), "{early}");

        // One generation request arrives while the build is still running. It holds
        // without a slot, and the health route keeps answering beside it.
        let queued = listener.send(&chat());
        wait_until(&shell, 1);
        assert_eq!(listener.health(), building);

        // The checked build publishes its counting stage: a count answers from the
        // same route, and generation still waits for the canary.
        let fixture = Fixture::new();
        shell.publish_counting(Arc::clone(&fixture) as Arc<dyn ChatEngine>, None, None);
        assert_eq!(
            listener.health(),
            json!({"live": true, "count_ready": true, "text_ready": false})
        );
        let counted = read(listener.send(&count()));
        assert!(counted.starts_with("HTTP/1.1 200 "), "{counted}");
        assert_eq!(fixture.counts(), 1);
        assert_eq!(fixture.starts(), 0, "nothing starts before the canary");

        // Hold long enough that an unfrozen ingress budget would visibly shrink.
        thread::sleep(Duration::from_millis(400));
        shell.advance(Phase::Ready);
        let response = read(queued);
        assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
        assert!(response.contains("ok"), "{response}");
        assert_eq!(fixture.starts(), 1);
        assert_eq!(fixture.plain_chat.load(Ordering::Relaxed), 1);
        assert_eq!(
            listener.health(),
            json!({"live": true, "count_ready": true, "text_ready": true})
        );
        // Only the time actually queued was held still, so the preflight still sees
        // a full ingress budget instead of the 400 ms it spent waiting.
        assert!(
            fixture.deadline() > Instant::now() + INGRESS - Duration::from_millis(200),
            "the queue spent the ingress budget"
        );
    }

    #[test]
    fn a_full_queue_answers_overload_with_retry_after() {
        let shell = Startup::new(1, WAIT);
        let listener = Listener::start(&shell);
        let first = listener.send(&chat());
        wait_until(&shell, 1);
        let refused = read(listener.send(&chat()));
        let (head, _) = refused.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 429 "), "{head}");
        assert!(head.contains("Retry-After: 1"), "{head}");
        let value = error_body(&refused);
        assert_eq!(value["error"]["type"], "rate_limit_error");
        assert_eq!(value["error"]["code"], "startup_overload");
        assert_eq!(value["error"]["message"], NOT_READY);

        // The seat the refusal did not take still holds the one queued request.
        wait_until(&shell, 1);
        let fixture = Fixture::new();
        shell.publish_counting(Arc::clone(&fixture) as Arc<dyn ChatEngine>, None, None);
        shell.advance(Phase::Ready);
        assert!(read(first).starts_with("HTTP/1.1 200 "));
        assert_eq!(fixture.starts(), 1);
    }

    #[test]
    fn a_tool_chat_waits_for_the_canary_then_reaches_the_published_route() {
        let shell = Startup::new(1, WAIT);
        let listener = Listener::start(&shell);
        let fixture = Fixture::new();
        shell.publish_counting(Arc::clone(&fixture) as Arc<dyn ChatEngine>, None, None);
        // A tool request is a generation request: it takes the one seat and waits
        // for the canary instead of reaching the counting route.
        let queued = listener.send(&tools_chat());
        wait_until(&shell, 1);
        assert_eq!(fixture.tools(), 0, "a tool chat started before the canary");
        shell.advance(Phase::Ready);
        let response = read(queued);
        assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
        assert!(response.contains("ok"), "{response}");
        assert_eq!(
            fixture.tools(),
            1,
            "the shell did not dispatch the tool chat"
        );
        assert_eq!(fixture.starts(), 0, "the tool chat took the text route");
        assert_eq!(fixture.plain_chat.load(Ordering::Relaxed), 0);

        // A failed startup refuses a tool request with the shell's own generic
        // message, not with the default engine's "tool calling is not available".
        shell.fail();
        let refused = read(listener.send(&tools_chat()));
        let (head, _) = refused.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 503 "), "{head}");
        assert_eq!(error_body(&refused)["error"]["message"], NOT_READY);
        assert_eq!(fixture.tools(), 1);
    }

    #[test]
    fn an_expired_wait_answers_overload_without_a_route() {
        let shell = Startup::new(1, Duration::from_millis(100));
        let listener = Listener::start(&shell);
        let started = Instant::now();
        let response = read(listener.send(&chat()));
        let (head, _) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 429 "), "{head}");
        assert!(head.contains("Retry-After: 1"), "{head}");
        assert!(started.elapsed() < WAIT, "the wait outlived its budget");
        let value = error_body(&response);
        assert_eq!(value["error"]["code"], "startup_overload");
        assert_eq!(
            listener.health(),
            json!({"live": true, "count_ready": false, "text_ready": false})
        );
    }

    #[test]
    fn a_client_that_leaves_while_queued_never_starts() {
        let shell = Startup::new(1, WAIT);
        let listener = Listener::start(&shell);
        let fixture = Fixture::new();
        shell.publish_counting(Arc::clone(&fixture) as Arc<dyn ChatEngine>, None, None);
        let abandoned = listener.send(&chat());
        wait_until(&shell, 1);
        drop(abandoned);
        // The queue empties only after the waiter saw the client's FIN, so the next
        // phase cannot admit the request the client already left.
        wait_until(&shell, 0);
        shell.advance(Phase::Ready);
        let response = read(listener.send(&chat()));
        assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
        assert_eq!(fixture.starts(), 1, "the abandoned request still started");
    }

    #[test]
    fn a_failed_startup_wakes_the_queue_with_a_generic_refusal() {
        let shell = Startup::new(1, WAIT);
        let listener = Listener::start(&shell);
        let fixture = Fixture::new();
        shell.publish_counting(Arc::clone(&fixture) as Arc<dyn ChatEngine>, None, None);
        let queued = listener.send(&chat());
        wait_until(&shell, 1);
        shell.fail();
        let response = read(queued);
        let (head, _) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 503 "), "{head}");
        let value = error_body(&response);
        assert_eq!(value["error"]["code"], "model_unavailable");
        assert_eq!(value["error"]["message"], NOT_READY);
        // The published route is dropped with the failure: a count is refused to,
        // and liveness still holds because this listener keeps serving.
        assert_eq!(
            listener.health(),
            json!({"live": true, "count_ready": false, "text_ready": false})
        );
        assert_eq!(fixture.counts(), 0);
        let counted = read(listener.send(&count()));
        assert!(counted.starts_with("HTTP/1.1 503 "), "{counted}");
        assert_eq!(
            fixture.counts(),
            0,
            "the failed route still answered a count"
        );
        let after = read(listener.send(&chat()));
        assert!(after.starts_with("HTTP/1.1 503 "), "{after}");
        assert_eq!(fixture.starts(), 0);
    }

    #[test]
    fn engine_stats_is_read_only_and_unavailable_without_a_producer() {
        let listener = Listener::with_engine(Fixture::new());
        let response =
            read(listener.send("GET /v1/engine/stats HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        let (head, _) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
        assert!(head.contains("Cache-Control: no-store"), "{head}");
        let body = error_body(&response);
        assert_eq!(body["version"], 1);
        assert_eq!(body["status"], "unavailable");
        assert_eq!(body["snapshot"], Value::Null);

        for (head, status) in [
            ("POST /v1/engine/stats HTTP/1.1\r\nHost: localhost", 405),
            (
                "GET /v1/engine/stats HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1",
                400,
            ),
            ("GET /v1/engine/stats/x HTTP/1.1\r\nHost: localhost", 404),
        ] {
            let response = read(listener.send(&format!("{head}\r\n\r\n")));
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")),
                "{response}"
            );
            if status == 405 {
                assert!(response.contains("Allow: GET"), "{response}");
            }
        }
    }

    #[test]
    fn health_allows_only_a_body_free_get() {
        let shell = Startup::new(1, WAIT);
        let listener = Listener::start(&shell);
        let request = |head: &str| format!("{head}\r\n\r\n");
        // The exact shape a probe uses, and an explicit zero length, both answer.
        for head in [
            "GET /healthz HTTP/1.1\r\nHost: localhost",
            "GET /healthz HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0",
        ] {
            let response = read(listener.send(&request(head)));
            assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
        }
        // Another method names the one this route allows.
        let method = read(listener.send("POST /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        let (head, _) = method.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 405 "), "{head}");
        assert!(head.contains("Allow: GET"), "{head}");
        // A body-bearing, encoded or expecting GET is refused, not read as empty.
        for (extra, status) in [
            ("Transfer-Encoding: chunked", 400),
            ("Expect: 100-continue", 417),
            ("Content-Length: 3", 400),
            ("Content-Length: 00a", 400),
            ("Content-Length:", 400),
        ] {
            let head = format!("GET /healthz HTTP/1.1\r\nHost: localhost\r\n{extra}");
            let response = read(listener.send(&request(&head)));
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")),
                "{extra}: {response}"
            );
        }
        // The health path is exact, like every other route.
        let missing = read(listener.send("GET /healthz/x HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        assert!(missing.starts_with("HTTP/1.1 404 "), "{missing}");
        assert_eq!(shell.queued(), 0, "health took a queue seat");
    }
}
