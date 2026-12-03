//! API-07 boot and Panel fixtures: the shared boot entry, the merged startup
//! settings, and the separate authenticated listener.

use super::boot::{Boot, CliSettings, EffectiveSettings};
use super::panel::PanelConfig;
use crate::config::StartupOptions;
use crate::request::{
    ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, Preflight, PromptRequest,
    StartError, ToolChat,
};
use crate::slots::{SlotPool, SlotWriter, SubmitError};
use crate::telemetry::stats;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(3);
const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const DOCUMENT: &str = include_str!("../../web/panel/panel.html");
/// The reference every fixture YAML declares. The fake environment ignores the
/// name; the public `resolve` path is the only caller of `std::env::var`.
const TOKEN_ENV: &str = "DAFLASH_PANEL_TEST_TOKEN";

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

fn config(context: usize, slots: usize, state: usize, revision: u64, env: &str) -> StartupOptions {
    StartupOptions::from_bytes(
        format!(
            "profiles:\n  context_limit: {context}\nslots:\n  limit: {slots}\nscheduler:\n  state_budget_mib: {state}\ndaflash_meta:\n  revision: {revision}\npanel:\n  operator_token_ref: env:{env}\n"
        )
        .as_bytes(),
    )
    .unwrap()
}

type Job = Box<dyn FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send>;

/// The boot-entry engine: it enforces the context it was built with, so a
/// fixture can observe which merged setting reached the factory, and publishes
/// the one statistics envelope its fixture scripted.
struct BootEngine {
    context_limit: usize,
    pool: SlotPool<Delta, ChatEnd>,
    job: Mutex<Option<Job>>,
    stats: Mutex<Value>,
    /// Every `engine_stats` call the Panel path made.
    stats_reads: AtomicUsize,
    last_output_cap: AtomicUsize,
    startup_waits: AtomicUsize,
    starts: AtomicUsize,
    counts: AtomicUsize,
}

impl BootEngine {
    fn new(context_limit: usize) -> Self {
        Self {
            context_limit,
            pool: SlotPool::new(2, 4),
            job: Mutex::new(None),
            // The real producer's envelope for an engine with no collector.
            stats: Mutex::new(stats::unavailable()),
            stats_reads: AtomicUsize::new(0),
            last_output_cap: AtomicUsize::new(0),
            startup_waits: AtomicUsize::new(0),
            starts: AtomicUsize::new(0),
            counts: AtomicUsize::new(0),
        }
    }

    /// Script the next snapshots this engine publishes.
    fn publish_stats(&self, value: Value) {
        *self.stats.lock().unwrap() = value;
    }

    fn stats_reads(&self) -> usize {
        self.stats_reads.load(Ordering::Relaxed)
    }

    fn job(&self, job: impl FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send + 'static) {
        *self.job.lock().unwrap() = Some(Box::new(job));
    }
}

impl ChatEngine for BootEngine {
    fn wait_for_startup(&self, _: &dyn Fn() -> bool) -> Result<Duration, StartError> {
        self.startup_waits.fetch_add(1, Ordering::Relaxed);
        Ok(Duration::ZERO)
    }

    fn count_tokens(&self, _: PromptRequest) -> Result<usize, StartError> {
        self.counts.fetch_add(1, Ordering::Relaxed);
        Err(StartError::Unavailable("fixture does not count".into()))
    }

    fn start_tool_chat_with(&self, _: ToolChat, _: Preflight) -> Result<Generation, StartError> {
        self.starts.fetch_add(1, Ordering::Relaxed);
        Err(StartError::Unavailable("fixture does not run tools".into()))
    }

    fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
        self.starts.fetch_add(1, Ordering::Relaxed);
        // A byte count is a deterministic stand-in for the renderer's token
        // count; the fixture only checks which context reached the factory.
        let prompt_tokens: usize = request
            .messages
            .iter()
            .map(|message| message.content.len())
            .sum();
        if prompt_tokens + request.max_tokens > self.context_limit {
            return Err(StartError::Invalid(
                "prompt plus output exceeds the context limit".into(),
            ));
        }
        self.last_output_cap
            .store(request.max_tokens, Ordering::Relaxed);
        let job = self.job.lock().unwrap().take().unwrap_or_else(|| {
            Box::new(|writer| {
                if writer.commit(Delta::Content("ok".into())).is_err() {
                    return ChatEnd::Failed("canceled".into());
                }
                ChatEnd::Finished {
                    reason: FinishReason::Stop,
                    completion_tokens: 1,
                }
            })
        });
        let events = self.pool.try_submit(job).map_err(|error| match error {
            SubmitError::Full => StartError::Full,
            SubmitError::Spawn(error) => StartError::Unavailable(error.to_string()),
        })?;
        Ok(Generation {
            prompt_tokens,
            events,
        })
    }

    fn engine_stats(&self) -> Value {
        self.stats_reads.fetch_add(1, Ordering::Relaxed);
        self.stats.lock().unwrap().clone()
    }
}

struct Harness {
    inference: SocketAddr,
    panel: Option<SocketAddr>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<(), String>>>,
    engine: Arc<BootEngine>,
    /// Every operator-credential lookup the Panel path performed.
    lookups: Arc<AtomicUsize>,
}

impl Harness {
    /// Prepare through the same `Boot` the CLI uses. The engine factory and the
    /// credential lookup are shared seams; the fake environment records every
    /// lookup, so a disabled Panel can prove it never read one.
    fn prepare(
        config: &StartupOptions,
        cli: CliSettings,
        panel: Option<SocketAddr>,
        token: Option<&str>,
    ) -> Self {
        let settings = EffectiveSettings::merge(cli, Some(config)).unwrap();
        let lookups = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&lookups);
        let value = token.map(str::to_owned);
        let panel = PanelConfig::resolve_with(panel, Some(config), move |_: &str| {
            counted.fetch_add(1, Ordering::Relaxed);
            value.clone()
        })
        .unwrap();
        Self::start(settings, panel, lookups)
    }

    fn start(
        settings: EffectiveSettings,
        panel: Option<PanelConfig>,
        lookups: Arc<AtomicUsize>,
    ) -> Self {
        let (engine_tx, engine_rx) = mpsc::channel();
        let boot = Boot::prepare(settings, loopback(), panel, move |settings| {
            let engine = Arc::new(BootEngine::new(settings.context_limit()));
            engine_tx.send(Arc::clone(&engine)).unwrap();
            Ok(engine)
        })
        .unwrap();
        let inference = boot.inference_addr().unwrap();
        let panel = boot.panel_addr().map(|addr| addr.unwrap());
        let engine = engine_rx.recv_timeout(WAIT).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&stop);
        let worker = thread::spawn(move || boot.serve(&signal));
        Self {
            inference,
            panel,
            stop,
            worker: Some(worker),
            engine,
            lookups,
        }
    }

    fn stop(&mut self) -> Result<(), String> {
        self.stop.store(true, Ordering::Release);
        match self.worker.take() {
            Some(worker) => worker.join().expect("the boot thread panicked"),
            None => Ok(()),
        }
    }

    fn panel(&self) -> SocketAddr {
        self.panel.expect("the Panel listener is bound")
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

struct Response {
    head: String,
    body: String,
}

impl Response {
    fn header(&self, name: &str) -> Option<&str> {
        self.head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case(name).then(|| value.trim())
        })
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap()
    }
}

fn exchange(addr: SocketAddr, request: &str) -> Response {
    let mut socket = TcpStream::connect_timeout(&addr, WAIT).unwrap();
    socket.set_read_timeout(Some(WAIT)).unwrap();
    socket.write_all(request.as_bytes()).unwrap();
    let mut bytes = Vec::new();
    socket.read_to_end(&mut bytes).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    Response {
        head: head.to_string(),
        body: body.to_string(),
    }
}

fn panel_get(panel: SocketAddr, path: &str, headers: &str) -> Response {
    exchange(
        panel,
        &format!("GET {path} HTTP/1.1\r\nHost: {panel}\r\n{headers}\r\n"),
    )
}

fn status(panel: SocketAddr, token: Option<&str>) -> Response {
    let headers = token
        .map(|token| format!("Authorization: Bearer {token}\r\n"))
        .unwrap_or_default();
    panel_get(panel, "/panel/api/status", &headers)
}

fn stats(panel: SocketAddr, token: Option<&str>) -> Response {
    let headers = token
        .map(|token| format!("Authorization: Bearer {token}\r\n"))
        .unwrap_or_default();
    panel_get(panel, "/panel/api/stats", &headers)
}

struct ApplyFixture {
    path: PathBuf,
}

impl ApplyFixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(super::next_id("daflash-panel-apply-") + ".yaml");
        std::fs::write(&path, format!("# operator config\nprofiles:\n  context_limit: 64\npanel:\n  operator_token_ref: env:{TOKEN_ENV}\nwire:\n  default_max_tokens: 2\ndaflash_meta:\n  revision: 9007199254740993\n")).unwrap();
        Self { path }
    }

    fn boot(&self, panel: bool) -> Harness {
        let config = StartupOptions::load(&self.path).unwrap();
        Harness::prepare(
            &config,
            CliSettings::default(),
            panel.then(loopback),
            panel.then_some(TOKEN),
        )
    }
}

impl Drop for ApplyFixture {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).unwrap();
    }
}

fn post(addr: SocketAddr, path: &str, headers: &str, body: &str) -> Response {
    exchange(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn adapter_config(configured: bool, default: u32) -> StartupOptions {
    let mut yaml =
        format!("profiles:\n  context_limit: 64\npanel:\n  operator_token_ref: env:{TOKEN_ENV}\n");
    if configured {
        yaml.push_str(&format!(
            "looped_adapter:\n  path: /private/nonexistent-overlay.safetensors\n  sha256: {}\n  base_revision: private-revision\n  default_passes: {default}\n  max_passes: 3\n  qualified_passes:\n    - 1\n    - 3\n",
            "ab".repeat(32),
        ));
    }
    StartupOptions::from_bytes(yaml.as_bytes()).unwrap()
}

#[test]
fn models_discovery_excludes_unloaded_adapters_but_panel_shows_qualified_selectors() {
    let model = crate::serving::MODEL;
    for (configured, default) in [(false, 2), (true, 2), (true, 3)] {
        let mut h = Harness::prepare(
            &adapter_config(configured, default),
            CliSettings::default(),
            Some(loopback()),
            Some(TOKEN),
        );
        let models = panel_get(h.inference, "/v1/models", "");
        assert!(models.head.starts_with("HTTP/1.1 200 "));
        assert!(models.header("x-request-id").is_none());
        assert_eq!(
            models.json(),
            json!({"object":"list", "data":[{"id":model,"object":"model","created":0,"owned_by":"local"}]})
        );
        let denied = status(h.panel(), None);
        assert!(denied.head.starts_with("HTTP/1.1 401 "));
        assert!(denied.json().get("looped_adapters").is_none());
        let panel = status(h.panel(), Some(TOKEN));
        let status = panel.json();
        if configured {
            let mut aliases = vec![format!("{model}:looped:t1"), format!("{model}:looped:t3")];
            if default == 3 {
                aliases.insert(0, format!("{model}:looped"));
            }
            assert_eq!(
                status["looped_adapters"],
                json!([{
                    "model":model, "configured":true, "loaded":false, "default_passes":default,
                    "max_passes":3, "qualified_passes":[1,3], "aliases":aliases,
                }])
            );
        } else {
            assert_eq!(status["looped_adapters"], json!([]));
        }
        for private in ["nonexistent-overlay", "private-revision", &"ab".repeat(32)] {
            assert!(!panel.body.contains(private));
            assert!(!models.body.contains(private));
        }
        assert_eq!(h.engine.startup_waits.load(Ordering::Relaxed), 0);
        assert_eq!(h.engine.starts.load(Ordering::Relaxed), 0);
        assert_eq!(h.engine.counts.load(Ordering::Relaxed), 0);
        h.stop().unwrap();
    }
}

#[test]
fn models_is_an_exact_body_free_inference_route() {
    let mut h = Harness::prepare(
        &adapter_config(false, 2),
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    let method = post(h.inference, "/v1/models", "", "{}");
    assert!(method.head.starts_with("HTTP/1.1 405 "));
    assert_eq!(method.header("allow"), Some("GET"));
    for (path, headers, code) in [
        ("/v1/models/", "", 404),
        ("/v1/models?x=y", "", 404),
        ("/v1/models", "Content-Length: 1\r\n", 400),
        ("/v1/models", "Origin: http://localhost\r\n", 403),
    ] {
        let response = panel_get(h.inference, path, headers);
        assert!(
            response.head.starts_with(&format!("HTTP/1.1 {code} ")),
            "{}",
            response.head
        );
    }
    assert!(
        panel_get(
            h.panel(),
            "/v1/models",
            &format!("Authorization: Bearer {TOKEN}\r\n")
        )
        .head
        .starts_with("HTTP/1.1 404 ")
    );
    h.stop().unwrap();
}

#[test]
fn looped_selector_errors_are_binding_shaped_and_bypass_queue_and_engine() {
    let mut h = Harness::prepare(&adapter_config(true, 3), CliSettings::default(), None, None);
    let model = crate::serving::MODEL;
    let cases = [
        (
            "/v1/chat/completions",
            "",
            json!({"messages":[{"role":"user","content":"x"}],"max_tokens":3,"stream":true}),
        ),
        (
            "/v1/messages",
            "anthropic-version: 2023-06-01\r\n",
            json!({"messages":[{"role":"user","content":"x"}],"max_tokens":3,"stream":true}),
        ),
        (
            "/v1/messages/count_tokens",
            "anthropic-version: 2026-10-21\r\n",
            json!({"messages":[{"role":"user","content":"x"}]}),
        ),
        (
            "/v1/responses",
            "",
            json!({"input":"x","max_output_tokens":3,"stream":true}),
        ),
        ("/v1/responses/input_tokens", "", json!({"input":"x"})),
    ];
    for (path, headers, original) in &cases {
        for (suffix, status, code, message) in [
            (":looped", 503, "adapter_not_loaded", "adapter not loaded"),
            (
                ":looped:t1",
                503,
                "adapter_not_loaded",
                "adapter not loaded",
            ),
            (":other", 404, "unknown_adapter", "unknown adapter"),
            (
                ":looped:t4294967296",
                400,
                "adapter_passes_out_of_range",
                "adapter passes out of range",
            ),
            (
                ":looped:t4",
                400,
                "adapter_passes_out_of_range",
                "adapter passes out of range",
            ),
            (
                ":looped:t2",
                400,
                "adapter_passes_unqualified",
                "adapter passes not qualified",
            ),
            (
                ":looped:t01",
                400,
                "invalid_adapter_selector",
                "invalid adapter selector",
            ),
            ("-256k:looped:t1", 404, "model_not_found", "unknown model"),
        ] {
            let mut body = original.clone();
            body["model"] = json!(format!("{model}{suffix}"));
            let response = post(h.inference, path, headers, &body.to_string());
            assert!(
                response.head.starts_with(&format!("HTTP/1.1 {status} ")),
                "{path} {suffix}: {} {}",
                response.head,
                response.body
            );
            assert_eq!(response.header("content-type"), Some("application/json"));
            let payload = response.json();
            if path.starts_with("/v1/messages") {
                let kind = match status {
                    503 => "api_error",
                    404 => "not_found_error",
                    _ => "invalid_request_error",
                };
                let id = response.header("request-id").unwrap();
                assert!(id.starts_with("req_df_"));
                assert_eq!(
                    payload,
                    json!({"type":"error","error":{"type":kind,"message":message},"request_id":id})
                );
            } else {
                let kind = if status == 503 {
                    "server_error"
                } else {
                    "invalid_request_error"
                };
                assert!(
                    response
                        .header("x-request-id")
                        .unwrap()
                        .starts_with("req_df_")
                );
                assert_eq!(
                    payload,
                    json!({"error":{"type":kind,"code":code,"message":message}})
                );
            }
        }
    }
    let response = post(
        h.inference,
        "/v1/chat/completions",
        "",
        &json!({
            "model":format!("{model}:looped"), "messages":[{"role":"user","content":"x"}],
            "tools":[{"type":"function","function":{"name":"weather"}}], "max_tokens":3,
        })
        .to_string(),
    );
    assert_eq!(response.json()["error"]["code"], "adapter_not_loaded");
    assert_eq!(h.engine.startup_waits.load(Ordering::Relaxed), 0);
    assert_eq!(h.engine.starts.load(Ordering::Relaxed), 0);
    assert_eq!(h.engine.counts.load(Ordering::Relaxed), 0);
    let text = exchange(h.inference, &chat_request(3, false));
    assert!(text.head.starts_with("HTTP/1.1 200 "));
    assert_eq!(h.engine.startup_waits.load(Ordering::Relaxed), 1);
    assert_eq!(h.engine.starts.load(Ordering::Relaxed), 1);
    h.stop().unwrap();

    let mut h = Harness::prepare(
        &adapter_config(false, 2),
        CliSettings::default(),
        None,
        None,
    );
    let response = post(
        h.inference,
        "/v1/responses/input_tokens",
        "",
        &json!({"model":format!("{model}:looped"),"input":"x"}).to_string(),
    );
    assert!(response.head.starts_with("HTTP/1.1 404 "));
    assert_eq!(response.json()["error"]["code"], "unknown_adapter");
    assert_eq!(h.engine.counts.load(Ordering::Relaxed), 0);
    h.stop().unwrap();
}

fn apply_body(api: &str, epoch: &str, base: &str, value: usize) -> String {
    json!({"api": api, "edit_epoch": epoch, "base_revision": base, "default_max_tokens": value})
        .to_string()
}

fn apply_default(panel: SocketAddr, api: &str, epoch: &str, base: &str, value: usize) -> Response {
    post(
        panel,
        "/panel/api/apply",
        &format!("Authorization: Bearer {TOKEN}\r\n"),
        &apply_body(api, epoch, base, value),
    )
}

#[test]
fn apply_persists_the_default_for_next_requests_and_restart_only() {
    use super::panel::API;
    let fixture = ApplyFixture::new();
    let mut harness = fixture.boot(true);
    let panel = harness.panel();
    let status_before = status(panel, Some(TOKEN)).json();
    assert_eq!(status_before["apply_enabled"], true);
    let base = status_before["base_revision"].as_str().unwrap();
    let epoch = status_before["edit_epoch"].as_str().unwrap();
    assert_eq!(base, "9007199254740993");
    assert_eq!(status_before["effective"]["wire.default_max_tokens"], 2);

    // Hold a real streamed request open after it has captured the two-token cap.
    let (release, hold) = mpsc::channel();
    harness.engine.job(move |slot| {
        slot.commit(Delta::Content("a".into())).unwrap();
        hold.recv_timeout(WAIT).expect("release after apply");
        slot.commit(Delta::Content("b".into())).unwrap();
        ChatEnd::Finished {
            reason: FinishReason::Length,
            completion_tokens: 2,
        }
    });
    let body =
        r#"{"model":"local-test","messages":[{"role":"user","content":"Hello?"}],"stream":true}"#;
    let mut old = TcpStream::connect_timeout(&harness.inference, WAIT).unwrap();
    old.set_read_timeout(Some(WAIT)).unwrap();
    write!(old, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    assert!(read_sse_head(&mut old).starts_with("HTTP/1.1 200 "));
    assert_eq!(harness.engine.last_output_cap.load(Ordering::Relaxed), 2);

    let reply = apply_default(panel, API, epoch, base, 3);
    assert!(
        reply.head.starts_with("HTTP/1.1 200 "),
        "{} {}",
        reply.head,
        reply.body
    );
    assert_eq!(
        reply.json(),
        json!({"outcome":"applied","base_revision":"9007199254740994","default_max_tokens":3,"durable":true})
    );
    let status_after = status(panel, Some(TOKEN)).json();
    assert_eq!(status_after["base_revision"], "9007199254740994");
    assert_eq!(status_after["effective"]["wire.default_max_tokens"], 3);
    let saved_revision = status_after["base_revision"].as_str().unwrap();
    let saved_bytes = std::fs::read(&fixture.path).unwrap();
    assert_eq!(
        apply_default(panel, API, epoch, saved_revision, 3).json(),
        json!({"outcome":"unchanged","base_revision":saved_revision,"default_max_tokens":3,"durable":null})
    );
    assert_eq!(std::fs::read(&fixture.path).unwrap(), saved_bytes);

    let next = post(
        harness.inference,
        "/v1/responses",
        "",
        r#"{"model":"local-test","input":"x"}"#,
    );
    assert_eq!(next.json()["max_output_tokens"], 3);
    assert_eq!(harness.engine.last_output_cap.load(Ordering::Relaxed), 3);
    let next_chat = post(harness.inference, "/v1/chat/completions", "", body);
    assert!(next_chat.head.starts_with("HTTP/1.1 200 "));
    assert_eq!(harness.engine.last_output_cap.load(Ordering::Relaxed), 3);
    let explicit = post(
        harness.inference,
        "/v1/responses",
        "",
        r#"{"model":"local-test","input":"x","max_output_tokens":8}"#,
    );
    assert_eq!(explicit.json()["max_output_tokens"], 8);
    let explicit_chat = exchange(harness.inference, &chat_request(7, false));
    assert!(explicit_chat.head.starts_with("HTTP/1.1 200 "));
    assert_eq!(harness.engine.last_output_cap.load(Ordering::Relaxed), 7);
    let messages = post(
        harness.inference,
        "/v1/messages",
        "anthropic-version: 2023-06-01\r\n",
        r#"{"model":"local-test","messages":[{"role":"user","content":"x"}]}"#,
    );
    assert!(messages.head.starts_with("HTTP/1.1 400 "));

    release.send(()).unwrap();
    let mut tail = String::new();
    old.read_to_string(&mut tail).unwrap();
    assert!(
        tail.contains(r#""finish_reason":"length""#) && tail.contains("[DONE]"),
        "{tail}"
    );
    assert!(harness.stop().is_ok());

    let mut restarted = fixture.boot(false);
    let next = post(
        restarted.inference,
        "/v1/responses",
        "",
        r#"{"model":"local-test","input":"x"}"#,
    );
    assert_eq!(next.json()["max_output_tokens"], 3);
    assert!(restarted.panel.is_none());
    restarted.stop().unwrap();

    let mut restarted = fixture.boot(true);
    let status = status(restarted.panel(), Some(TOKEN)).json();
    assert_eq!(status["base_revision"], status_after["base_revision"]);
    assert_ne!(status["edit_epoch"], epoch);
    assert_eq!(
        apply_default(restarted.panel(), API, epoch, "9007199254740994", 5).json()["error"]["code"],
        "config_conflict",
    );
    restarted.stop().unwrap();
}

#[test]
fn failed_apply_preserves_both_active_limit_and_exact_yaml() {
    let fixture = ApplyFixture::new();
    let config = StartupOptions::load(&fixture.path).unwrap();
    let settings = EffectiveSettings::merge(CliSettings::default(), Some(&config)).unwrap();
    let panel = PanelConfig::resolve_with(Some(loopback()), Some(&config), |_| Some(TOKEN.into()))
        .unwrap()
        .unwrap();
    panel.fail_next_apply_at_rename();
    let before = std::fs::read(&fixture.path).unwrap();
    let mut harness = Harness::start(settings, Some(panel), Arc::new(AtomicUsize::new(0)));
    let current = status(harness.panel(), Some(TOKEN)).json();
    let base = current["base_revision"].as_str().unwrap();
    let epoch = current["edit_epoch"].as_str().unwrap();
    let failed = apply_default(harness.panel(), super::panel::API, epoch, base, 3);
    assert!(failed.head.starts_with("HTTP/1.1 500 "), "{}", failed.head);
    assert_eq!(failed.json()["error"]["code"], "config_write_failed");
    assert_eq!(status(harness.panel(), Some(TOKEN)).json(), current);
    assert_eq!(std::fs::read(&fixture.path).unwrap(), before);
    let next = post(
        harness.inference,
        "/v1/responses",
        "",
        r#"{"model":"local-test","input":"x"}"#,
    );
    assert_eq!(next.json()["max_output_tokens"], 2);
    harness.stop().unwrap();
}

#[test]
fn apply_rejections_do_not_change_file_or_live_value() {
    use super::panel::API;
    let fixture = ApplyFixture::new();
    let mut harness = fixture.boot(true);
    let panel = harness.panel();
    let before = std::fs::read(&fixture.path).unwrap();
    let current = status(panel, Some(TOKEN)).json();
    let base = current["base_revision"].as_str().unwrap();
    let epoch = current["edit_epoch"].as_str().unwrap();
    let body = apply_body(API, epoch, base, 3);
    let authenticated = format!("Authorization: Bearer {TOKEN}\r\n");
    let foreign = format!("{authenticated}Origin: https://example.invalid\r\n");
    let duplicate = format!("{authenticated}{authenticated}");
    for (headers, code) in [
        ("", 401),
        (foreign.as_str(), 403),
        (duplicate.as_str(), 401),
    ] {
        let response = post(panel, "/panel/api/apply", headers, &body);
        assert!(
            response.head.starts_with(&format!("HTTP/1.1 {code} ")),
            "{}",
            response.head
        );
    }
    assert_eq!(
        panel_get(panel, "/panel/api/apply", &authenticated).header("allow"),
        Some("POST")
    );
    let oversized = post(panel, "/panel/api/apply", &authenticated, &" ".repeat(1025));
    assert!(oversized.head.starts_with("HTTP/1.1 413 "));
    let inference = post(harness.inference, "/panel/api/apply", &authenticated, &body);
    assert!(inference.head.starts_with("HTTP/1.1 404 "));
    for malformed in [
        body.replacen('{', r#"{"default_max_tokens":3,"#, 1),
        body.replacen('{', r#"{"default_max_\u0074okens":3,"#, 1),
        body.replacen('{', r#"{"unexpected":true,"#, 1),
        format!("{},}}", body.trim_end_matches('}')),
        format!("{body} null"),
        format!("\x0c{body}"),
    ] {
        let rejected = post(panel, "/panel/api/apply", &authenticated, &malformed);
        assert!(
            rejected.head.starts_with("HTTP/1.1 400 "),
            "{}",
            rejected.head
        );
    }
    for (api, base, value, code) in [
        ("1.1", base, 3, "panel_api_mismatch"),
        (API, "0", 3, "config_conflict"),
        (API, base, 4097, "invalid_request"),
    ] {
        let response = apply_default(panel, api, epoch, base, value);
        assert_eq!(response.json()["error"]["code"], code);
    }
    assert_eq!(std::fs::read(&fixture.path).unwrap(), before);
    let committed = apply_default(panel, API, epoch, base, 3).json();
    let revision = committed["base_revision"].as_str().unwrap();
    assert_eq!(
        apply_default(panel, API, epoch, base, 4).json()["error"]["code"],
        "config_conflict"
    );
    let mut external = std::fs::read(&fixture.path).unwrap();
    external.extend_from_slice(b"\n# external edit\n");
    std::fs::write(&fixture.path, &external).unwrap();
    assert_eq!(
        apply_default(panel, API, epoch, revision, 4).json()["error"]["code"],
        "config_conflict"
    );
    assert_eq!(std::fs::read(&fixture.path).unwrap(), external);
    assert_eq!(
        status(panel, Some(TOKEN)).json()["effective"]["wire.default_max_tokens"],
        3
    );
    assert!(harness.stop().is_ok());
}

fn chat_request(max_tokens: usize, stream: bool) -> String {
    let body = format!(
        "{{\"model\":\"local-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello?\"}}],\"max_tokens\":{max_tokens},\"stream\":{stream}}}"
    );
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn read_sse_head(client: &mut TcpStream) -> String {
    let mut head = Vec::new();
    let mut byte = [0; 1];
    while !head.ends_with(b"\r\n\r\n") {
        assert_ne!(client.read(&mut byte).unwrap(), 0, "closed before the head");
        head.push(byte[0]);
    }
    String::from_utf8(head).unwrap()
}

/// Goldens computed from the packaged document: its inline style and both
/// script blocks, which the served CSP must authorize by hash.
const STYLE_HASH: &str = "'sha256-p1W8FXvJBWBHP1kbQNx6YAk5KXlxmrmbOI0N4cC6qPM='";
/// The read model and the page wiring, in document order.
const SCRIPT_HASHES: [&str; 2] = [
    "'sha256-aR6JSjubokLSaafrn1hZCcxEPm1LjR5+F43a9jQvD5A='",
    "'sha256-qy20X0etitYANIMAtfGQFnpcwbrtjr9jrp0TR4l7DL0='",
];

#[test]
fn packaged_document_declares_api_and_keeps_credentials_in_memory() {
    // The document's declaration and the served API version are one constant.
    assert!(DOCUMENT.contains(&format!(
        r#"<meta name="daflash-panel-api" content="{}">"#,
        super::panel::API
    )));
    assert!(DOCUMENT.contains(r#"type="password""#));
    assert!(DOCUMENT.contains("textContent"));
    // Both read-only routes the document talks to, and the poll interval the
    // fixture checks in `web/panel/model.test.mjs`.
    assert!(DOCUMENT.contains("/panel/api/status"));
    assert!(DOCUMENT.contains("/panel/api/stats"));
    assert!(DOCUMENT.contains("/panel/api/apply"));
    for forbidden in [
        "localStorage",
        "sessionStorage",
        "document.cookie",
        "indexedDB",
        "innerHTML",
    ] {
        assert!(!DOCUMENT.contains(forbidden), "{forbidden} is not used");
    }
}

#[test]
fn boot_serves_the_document_and_an_authenticated_redacted_status() {
    let config = config(9, 2, 512, 3, TOKEN_ENV);
    let mut harness = Harness::prepare(
        &config,
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    assert_eq!(harness.lookups.load(Ordering::Relaxed), 1);
    let panel = harness.panel();
    assert_eq!(harness.engine.context_limit, 9);

    // The document is the packaged bytes with its declared API version and
    // a CSP that hashes exactly its inline style and script.
    let document = panel_get(panel, "/panel/", "");
    assert!(
        document.head.starts_with("HTTP/1.1 200 OK"),
        "{}",
        document.head
    );
    assert_eq!(
        document.header("content-type"),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(document.body, DOCUMENT);
    let csp = document.header("content-security-policy").unwrap();
    assert!(csp.contains("default-src 'none'"), "{csp}");
    assert!(csp.contains(STYLE_HASH), "{csp}");
    for hash in SCRIPT_HASHES {
        assert!(csp.contains(hash), "{csp}");
    }
    assert!(!csp.contains("unsafe-inline"), "{csp}");
    assert!(
        !document
            .head
            .to_ascii_lowercase()
            .contains("access-control-")
    );

    // Status requires the bearer token; every failure is a 401 without it.
    let uppercase = "A".repeat(64);
    for token in [None, Some(""), Some(uppercase.as_str())] {
        let rejected = status(panel, token);
        assert!(
            rejected.head.starts_with("HTTP/1.1 401 "),
            "{}",
            rejected.head
        );
        assert_eq!(rejected.json()["error"]["type"], "authentication_error");
    }
    let accepted = status(panel, Some(TOKEN));
    assert!(
        accepted.head.starts_with("HTTP/1.1 200 OK"),
        "{}",
        accepted.head
    );
    assert!(!accepted.head.contains(TOKEN), "the token is never echoed");
    assert!(!accepted.body.contains(TOKEN), "the token is never echoed");
    assert!(
        !accepted.body.contains(TOKEN_ENV),
        "the reference is never echoed"
    );
    let body = accepted.json();
    assert_eq!(body["api"], super::panel::API);
    assert_eq!(body["apply_enabled"], false);
    assert_eq!(body["source"], "builtin");
    assert_eq!(body["revision"], 3);
    assert_eq!(
        body["ui_sha256"],
        format!("{:x}", Sha256::digest(DOCUMENT.as_bytes()))
    );
    assert_eq!(body["effective"]["profiles.context_limit"], 9);
    assert_eq!(body["effective"]["slots.limit"], 2);
    assert_eq!(body["effective"]["scheduler.state_budget_mib"], 512);

    // The same-origin Origin is accepted; any other Origin or Host is not,
    // and no CORS header is ever emitted.
    let same_origin = panel_get(
        panel,
        "/panel/api/status",
        &format!("Authorization: Bearer {TOKEN}\r\nOrigin: http://{panel}\r\n"),
    );
    assert!(same_origin.head.starts_with("HTTP/1.1 200 OK"));
    let foreign = panel_get(
        panel,
        "/panel/api/status",
        &format!("Authorization: Bearer {TOKEN}\r\nOrigin: http://evil.invalid\r\n"),
    );
    assert!(
        foreign.head.starts_with("HTTP/1.1 403 "),
        "{}",
        foreign.head
    );
    assert_eq!(foreign.json()["error"]["code"], "unsupported_origin");
    let wrong_host = exchange(
        panel,
        "GET /panel/api/status HTTP/1.1\r\nHost: localhost:1\r\n\r\n",
    );
    assert!(wrong_host.head.starts_with("HTTP/1.1 403 "));
    assert_eq!(wrong_host.json()["error"]["code"], "invalid_host");

    // Every other target is unavailable; a known target with another
    // method names GET.
    for path in [
        "/",
        "/panel",
        "/panel/api/stats/1",
        "/panel/api/statistics",
        "/v1/chat/completions",
    ] {
        let missing = panel_get(panel, path, "");
        assert!(
            missing.head.starts_with("HTTP/1.1 404 "),
            "{path}: {}",
            missing.head
        );
    }
    for path in ["/panel/api/status", "/panel/api/stats"] {
        let method = exchange(
            panel,
            &format!("POST {path} HTTP/1.1\r\nHost: {panel}\r\nContent-Length: 0\r\n\r\n"),
        );
        assert!(
            method.head.starts_with("HTTP/1.1 405 "),
            "{path}: {}",
            method.head
        );
        assert_eq!(method.header("allow"), Some("GET"));
    }

    // The statistics route reports the real producer envelope for an engine
    // with no collector, and is read exactly once for one authorized request.
    let unauthenticated = stats(panel, None);
    assert!(
        unauthenticated.head.starts_with("HTTP/1.1 401 "),
        "{}",
        unauthenticated.head
    );
    assert_eq!(
        harness.engine.stats_reads(),
        0,
        "no producer call before auth"
    );
    let unavailable = stats(panel, Some(TOKEN));
    assert!(
        unavailable.head.starts_with("HTTP/1.1 200 OK"),
        "{}",
        unavailable.head
    );
    assert_eq!(unavailable.header("cache-control"), Some("no-store"));
    assert_eq!(unavailable.json(), stats::unavailable());
    assert_eq!(harness.engine.stats_reads(), 1);

    // The Panel listener is separate from inference, which keeps serving.
    let chat = exchange(harness.inference, &chat_request(3, false));
    assert!(chat.head.starts_with("HTTP/1.1 200 OK"), "{}", chat.head);
    assert!(harness.stop().is_ok());
}

/// The exact response the Panel answers for a producer envelope it cannot
/// interpret: one static, sorted body with no part of the rejected payload.
const UNSUPPORTED_STATS_ERROR: &str = r#"{"error":{"code":"unsupported_stats_version","message":"the engine statistics envelope is not a supported v1 snapshot","type":"server_error"}}"#;

/// One v1 `ok` envelope carrying the shapes the route must preserve: a numeric
/// zero, an explicit unknown, nested reports and a trailing unknown window.
fn fresh_envelope() -> Value {
    json!({
        "version": 1,
        "status": "ok",
        "snapshot": {
            "sequence": 7,
            "generation": 2,
            "age_ms": 0,
            "startup": {
                "live": true,
                "count_ready": true,
                "text_ready": false,
                "queue_depth": 0,
                "warmup": {"state": "skipped", "advised_bytes": 0},
            },
            "scheduler": {"active_slots": 0, "queued_slots": 0},
            "devices": {
                "cpu": {
                    "state_budget_bytes": 268_435_456,
                    "memory_used_bytes": null,
                    "execution": {"policy": "serial", "threads": 1, "pools": []},
                },
            },
            "windows": [{
                "name": "10s",
                "elapsed_ms": 0,
                "truncated": true,
                "output_tokens_per_s": 0,
                "ttft_ms": {"p50": null, "p95": null, "samples": 0},
            }],
        },
        "dropped_events": 0,
    })
}

#[test]
fn panel_stats_refuses_everything_before_it_reads_the_producer() {
    let config = config(9, 2, 512, 3, TOKEN_ENV);
    let mut harness = Harness::prepare(
        &config,
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    let panel = harness.panel();
    let envelope = fresh_envelope();
    harness.engine.publish_stats(envelope.clone());
    let reads = || harness.engine.stats_reads();

    // No credential, an empty one, a wrong one and a duplicated one are all
    // unauthorized, and none of them reaches the engine.
    let uppercase = "A".repeat(64);
    for token in [None, Some(""), Some(uppercase.as_str())] {
        let rejected = stats(panel, token);
        assert!(
            rejected.head.starts_with("HTTP/1.1 401 "),
            "{token:?}: {}",
            rejected.head
        );
        assert_eq!(rejected.json()["error"]["type"], "authentication_error");
    }
    let duplicate = panel_get(
        panel,
        "/panel/api/stats",
        &format!("Authorization: Bearer {TOKEN}\r\nAuthorization: Bearer {TOKEN}\r\n"),
    );
    assert!(
        duplicate.head.starts_with("HTTP/1.1 401 "),
        "{}",
        duplicate.head
    );
    assert_eq!(
        reads(),
        0,
        "an unauthenticated request never reads a producer"
    );

    // Every framing and origin rejection happens before the producer too.
    let authorized = |headers: &str| format!("Authorization: Bearer {TOKEN}\r\n{headers}");
    let foreign = panel_get(
        panel,
        "/panel/api/stats",
        &authorized("Origin: http://evil.invalid\r\n"),
    );
    assert!(
        foreign.head.starts_with("HTTP/1.1 403 "),
        "{}",
        foreign.head
    );
    assert_eq!(foreign.json()["error"]["code"], "unsupported_origin");
    let wrong_host = exchange(
        panel,
        &format!(
            "GET /panel/api/stats HTTP/1.1\r\nHost: localhost:1\r\nAuthorization: Bearer {TOKEN}\r\n\r\n"
        ),
    );
    assert!(wrong_host.head.starts_with("HTTP/1.1 403 "));
    assert_eq!(wrong_host.json()["error"]["code"], "invalid_host");
    let body = panel_get(
        panel,
        "/panel/api/stats",
        &authorized("Content-Length: 1\r\n"),
    );
    assert!(body.head.starts_with("HTTP/1.1 400 "), "{}", body.head);
    let chunked = panel_get(
        panel,
        "/panel/api/stats",
        &authorized("Transfer-Encoding: chunked\r\n"),
    );
    assert!(
        chunked.head.starts_with("HTTP/1.1 400 "),
        "{}",
        chunked.head
    );
    let method = panel_get(panel, "/panel/api/stats", &authorized(""));
    assert!(method.head.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(
        method.json(),
        envelope,
        "the envelope is forwarded unchanged"
    );
    assert_eq!(reads(), 1, "one authorized request reads the producer once");
    let missing = panel_get(panel, "/panel/api/unknown", &authorized(""));
    assert!(
        missing.head.starts_with("HTTP/1.1 404 "),
        "{}",
        missing.head
    );
    assert_eq!(reads(), 1, "an unknown target never reads a producer");
    assert!(harness.stop().is_ok());
}

#[test]
fn panel_stats_forwards_each_v1_state_unchanged() {
    let config = config(9, 2, 512, 3, TOKEN_ENV);
    let mut harness = Harness::prepare(
        &config,
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    let panel = harness.panel();
    let mut stale = fresh_envelope();
    stale["status"] = json!("stale");
    for envelope in [fresh_envelope(), stale, stats::unavailable()] {
        harness.engine.publish_stats(envelope.clone());
        let accepted = stats(panel, Some(TOKEN));
        assert!(
            accepted.head.starts_with("HTTP/1.1 200 OK"),
            "{}",
            accepted.head
        );
        assert_eq!(
            accepted.header("cache-control"),
            Some("no-store"),
            "a snapshot is never stored"
        );
        assert_eq!(
            accepted.json(),
            envelope,
            "the producer's state and values are preserved"
        );
    }
    // Each request reads one fresh publication rather than a cached body.
    assert_eq!(harness.engine.stats_reads(), 3);
    assert!(harness.stop().is_ok());
}

#[test]
fn panel_stats_answers_one_static_error_for_an_unsupported_envelope() {
    let config = config(9, 2, 512, 3, TOKEN_ENV);
    let mut harness = Harness::prepare(
        &config,
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    let panel = harness.panel();
    let marker = "PRODUCER-PAYLOAD";
    let unsupported = [
        json!(null),
        json!({"version": 2, "status": "ok", "snapshot": {"marker": marker}, "dropped_events": 0}),
        json!({"version": 1, "status": "running", "snapshot": {"marker": marker}, "dropped_events": 0}),
        json!({"version": 1, "status": "ok", "snapshot": null, "dropped_events": 0}),
        json!({"version": 1, "status": "ok", "snapshot": {"marker": marker}, "dropped_events": -1}),
        json!({"version": 1, "status": "ok", "snapshot": {"marker": marker}}),
    ];
    for envelope in &unsupported {
        harness.engine.publish_stats(envelope.clone());
        let rejected = stats(panel, Some(TOKEN));
        assert!(
            rejected.head.starts_with("HTTP/1.1 500 "),
            "{envelope}: {}",
            rejected.head
        );
        let body = rejected.json();
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["code"], "unsupported_stats_version");
        assert_eq!(
            rejected.body, UNSUPPORTED_STATS_ERROR,
            "the rejection is static and echoes no payload"
        );
    }
    assert_eq!(
        harness.engine.stats_reads(),
        unsupported.len(),
        "every authorized request is still checked against the producer"
    );
    // A refused envelope leaves the listener serving.
    harness.engine.publish_stats(fresh_envelope());
    assert!(
        stats(panel, Some(TOKEN))
            .head
            .starts_with("HTTP/1.1 200 OK")
    );
    assert!(harness.stop().is_ok());
}

#[test]
fn yaml_context_bounds_the_engine_at_the_limit_and_rejects_one_more() {
    let config = config(9, 2, 512, 0, TOKEN_ENV);
    let mut harness = Harness::prepare(&config, CliSettings::default(), None, None);
    // A disabled Panel never looks up the reference.
    assert_eq!(harness.lookups.load(Ordering::Relaxed), 0);
    // "Hello?" is six fixture tokens; the YAML context is nine.
    let accepted = exchange(harness.inference, &chat_request(3, false));
    assert!(
        accepted.head.starts_with("HTTP/1.1 200 OK"),
        "{}",
        accepted.head
    );
    let rejected = exchange(harness.inference, &chat_request(4, false));
    assert!(
        rejected.head.starts_with("HTTP/1.1 400 "),
        "{}",
        rejected.head
    );
    assert_eq!(rejected.json()["error"]["type"], "invalid_request_error");
    assert!(harness.stop().is_ok());
}

#[test]
fn a_cli_context_wins_over_yaml_for_the_engine_and_status() {
    let config = config(9, 2, 512, 1, TOKEN_ENV);
    let cli = CliSettings {
        context_limit: Some(20),
        ..CliSettings::default()
    };
    let mut harness = Harness::prepare(&config, cli, Some(loopback()), Some(TOKEN));
    assert_eq!(harness.engine.context_limit, 20);
    // Fourteen fixture tokens plus the six-token prompt reach the CLI limit.
    let accepted = exchange(harness.inference, &chat_request(14, false));
    assert!(
        accepted.head.starts_with("HTTP/1.1 200 OK"),
        "{}",
        accepted.head
    );
    let body = status(harness.panel(), Some(TOKEN)).json();
    assert_eq!(body["effective"]["profiles.context_limit"], 20);
    assert!(harness.stop().is_ok());
}

#[test]
fn without_panel_flags_the_boot_keeps_only_the_inference_listener() {
    // The reference is present but the fake environment is empty: a disabled
    // Panel must not resolve it.
    let config = config(64, 2, 512, 0, TOKEN_ENV);
    let mut harness = Harness::prepare(&config, CliSettings::default(), None, None);
    assert!(harness.panel.is_none());
    assert_eq!(harness.lookups.load(Ordering::Relaxed), 0);
    let missing = exchange(
        harness.inference,
        "GET /panel/api/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(
        missing.head.starts_with("HTTP/1.1 404 "),
        "{}",
        missing.head
    );
    assert!(harness.stop().is_ok());
}

#[test]
fn panel_config_requires_a_config_loopback_and_a_64_hex_token() {
    let config = config(64, 2, 512, 0, TOKEN_ENV);
    let loopback = loopback();
    let public: SocketAddr = "192.0.2.1:8765".parse().unwrap();

    // A disabled Panel never reads the environment, even with a reference.
    let lookups = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&lookups);
    let disabled = PanelConfig::resolve_with(None, Some(&config), move |_: &str| {
        counted.fetch_add(1, Ordering::Relaxed);
        Some(TOKEN.to_owned())
    })
    .unwrap();
    assert!(disabled.is_none());
    assert_eq!(lookups.load(Ordering::Relaxed), 0);

    // An enabled Panel needs the configuration file and a loopback address,
    // and the missing reference fails before any lookup.
    let found = |_: &str| Some(TOKEN.to_owned());
    assert!(PanelConfig::resolve_with(Some(loopback), None, found).is_err());
    assert!(PanelConfig::resolve_with(Some(public), Some(&config), found).is_err());
    let lookups = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&lookups);
    let missing = StartupOptions::default();
    assert!(
        PanelConfig::resolve_with(Some(loopback), Some(&missing), move |_: &str| {
            counted.fetch_add(1, Ordering::Relaxed);
            Some(TOKEN.to_owned())
        })
        .is_err()
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 0);

    // A missing credential is a static error after exactly one lookup.
    let lookups = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&lookups);
    assert!(
        PanelConfig::resolve_with(Some(loopback), Some(&config), move |_: &str| {
            counted.fetch_add(1, Ordering::Relaxed);
            None
        })
        .is_err()
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 1);

    let uppercase = TOKEN.to_uppercase();
    let non_hex = "g".repeat(64);
    for (value, accepted) in [
        (TOKEN, true),
        (uppercase.as_str(), false),
        ("0123456789abcdef", false),
        (non_hex.as_str(), false),
        (TOKEN.trim_end_matches('f'), false),
    ] {
        let resolved = PanelConfig::resolve_with(Some(loopback), Some(&config), |_: &str| {
            Some(value.to_owned())
        });
        assert_eq!(resolved.is_ok(), accepted, "{value}");
        match resolved {
            Ok(Some(resolved)) => assert!(!format!("{resolved:?}").contains(value)),
            Ok(None) => panic!("the Panel was requested"),
            Err(error) => assert!(!error.contains(value), "the value is never echoed"),
        }
    }
}

#[test]
fn an_occupied_panel_port_rolls_the_inference_bind_back() {
    let config = config(64, 2, 512, 0, TOKEN_ENV);
    let occupied = TcpListener::bind(loopback()).unwrap();
    let panel_addr = occupied.local_addr().unwrap();
    // Reserve an inference port, then release it so the boot can claim it.
    let inference = TcpListener::bind(loopback()).unwrap();
    let inference_addr = inference.local_addr().unwrap();
    drop(inference);
    let panel =
        PanelConfig::resolve_with(Some(panel_addr), Some(&config), |_| Some(TOKEN.to_owned()))
            .unwrap();
    let settings = EffectiveSettings::merge(CliSettings::default(), Some(&config)).unwrap();
    // The engine is built before either socket is bound and dropped when the
    // Panel bind fails.
    let built = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&built);
    assert!(
        Boot::prepare(settings, inference_addr, panel, move |_| {
            counted.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(BootEngine::new(64)))
        })
        .is_err()
    );
    assert_eq!(built.load(Ordering::Relaxed), 1);
    // The failed boot held neither socket.
    TcpListener::bind(inference_addr).unwrap();
    drop(occupied);
}

#[test]
fn joint_stop_cancels_active_inference_and_frees_both_ports() {
    let config = config(64, 2, 512, 0, TOKEN_ENV);
    let mut harness = Harness::prepare(
        &config,
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let (canceled_tx, canceled) = mpsc::channel();
    harness.engine.job(move |writer| {
        let outcome = writer.step(|| {
            entered_tx.send(()).unwrap();
            let _ = release_rx.recv_timeout(WAIT);
        });
        canceled_tx.send(outcome.is_err()).unwrap();
        ChatEnd::Finished {
            reason: FinishReason::Stop,
            completion_tokens: 1,
        }
    });
    let mut client = TcpStream::connect_timeout(&harness.inference, WAIT).unwrap();
    client.set_read_timeout(Some(WAIT)).unwrap();
    client.write_all(chat_request(3, true).as_bytes()).unwrap();
    assert!(read_sse_head(&mut client).starts_with("HTTP/1.1 200 OK"));
    entered.recv_timeout(WAIT).unwrap();

    let inference = harness.inference;
    let panel = harness.panel();
    assert!(harness.stop().is_ok());
    // The connection closed without a success terminal, and both listeners
    // are gone while the admitted job is still draining.
    let mut tail = String::new();
    client.read_to_string(&mut tail).unwrap();
    assert!(!tail.contains("[DONE]"), "{tail}");
    assert!(TcpStream::connect_timeout(&inference, WAIT).is_err());
    TcpListener::bind(inference).unwrap();
    TcpListener::bind(panel).unwrap();
    release.send(()).unwrap();
    assert!(canceled.recv_timeout(WAIT).unwrap());
}

#[test]
fn boot_leaves_the_operator_yaml_unchanged() {
    let yaml = format!(
        "profiles:\n  context_limit: 64\nslots:\n  limit: 2\npanel:\n  operator_token_ref: env:{TOKEN_ENV}\n"
    );
    let path = std::env::temp_dir().join(format!(
        "daflash-panel-{}-{}.yaml",
        std::process::id(),
        TOKEN_ENV
    ));
    std::fs::write(&path, &yaml).unwrap();
    let config = StartupOptions::load(&path).unwrap();
    let mut harness = Harness::prepare(
        &config,
        CliSettings::default(),
        Some(loopback()),
        Some(TOKEN),
    );
    assert!(
        status(harness.panel(), Some(TOKEN))
            .head
            .starts_with("HTTP/1.1 200 OK")
    );
    assert!(harness.stop().is_ok());
    assert_eq!(std::fs::read(&path).unwrap(), yaml.as_bytes());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_get_head_with_trailing_bytes_is_a_framing_error() {
    let listener = TcpListener::bind(loopback()).unwrap();
    let addr = listener.local_addr().unwrap();
    let mut client = TcpStream::connect_timeout(&addr, WAIT).unwrap();
    client
        .write_all(b"GET /panel/ HTTP/1.1\r\nHost: 127.0.0.1:1\r\n\r\nX")
        .unwrap();
    let (socket, _) = listener.accept().unwrap();
    let stop = AtomicBool::new(false);
    let mut conn = super::http::Connection::new(socket, &stop).unwrap();
    match conn.read_panel(|_| Ok(((), 0))) {
        Err(super::http::ReadFailure::Http(error)) => {
            assert_eq!(error.status(), 400);
            assert_eq!(error.message(), "unexpected bytes after the request body");
        }
        _ => panic!("trailing bytes must be a framing rejection"),
    }
}
