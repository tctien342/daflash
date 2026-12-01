//! API-07 boot and Panel fixtures: the shared boot entry, the merged startup
//! settings, and the separate authenticated listener.

use super::boot::{Boot, CliSettings, EffectiveSettings};
use super::panel::PanelConfig;
use crate::config::StartupOptions;
use crate::request::{
    ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, StartError,
};
use crate::slots::{SlotPool, SlotWriter, SubmitError};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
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
/// fixture can observe which merged setting reached the factory.
struct BootEngine {
    context_limit: usize,
    pool: SlotPool<Delta, ChatEnd>,
    job: Mutex<Option<Job>>,
}

impl BootEngine {
    fn new(context_limit: usize) -> Self {
        Self {
            context_limit,
            pool: SlotPool::new(2, 4),
            job: Mutex::new(None),
        }
    }

    fn job(&self, job: impl FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send + 'static) {
        *self.job.lock().unwrap() = Some(Box::new(job));
    }
}

impl ChatEngine for BootEngine {
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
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

/// Goldens computed from the packaged document: its inline style and script
/// blocks, which the served CSP must authorize by hash.
const STYLE_HASH: &str = "'sha256-wvXTtrX7PW5ZgnrGwvBOuN8lFc3IFdvpVK/eeeJTKvU='";
const SCRIPT_HASH: &str = "'sha256-6oydl8LLr/PAJ9RBbrS8pfLEOceFiGtp1UUM1TTYi1M='";

#[test]
fn packaged_document_declares_api_1_0_and_keeps_credentials_in_memory() {
    assert!(DOCUMENT.contains(r#"<meta name="daflash-panel-api" content="1.0">"#));
    assert!(DOCUMENT.contains(r#"type="password""#));
    assert!(DOCUMENT.contains("textContent"));
    for forbidden in [
        "localStorage",
        "sessionStorage",
        "document.cookie",
        "indexedDB",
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
    assert!(csp.contains(SCRIPT_HASH), "{csp}");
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
    assert_eq!(body["api"], "1.0");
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
    for path in ["/", "/panel", "/panel/api/stats", "/v1/chat/completions"] {
        let missing = panel_get(panel, path, "");
        assert!(
            missing.head.starts_with("HTTP/1.1 404 "),
            "{path}: {}",
            missing.head
        );
    }
    let method = exchange(
        panel,
        &format!("POST /panel/api/status HTTP/1.1\r\nHost: {panel}\r\nContent-Length: 0\r\n\r\n"),
    );
    assert!(method.head.starts_with("HTTP/1.1 405 "), "{}", method.head);
    assert_eq!(method.header("allow"), Some("GET"));

    // The Panel listener is separate from inference, which keeps serving.
    let chat = exchange(harness.inference, &chat_request(3, false));
    assert!(chat.head.starts_with("HTTP/1.1 200 OK"), "{}", chat.head);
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
    match conn.read_head() {
        Err(super::http::ReadFailure::Http(error)) => {
            assert_eq!(error.status(), 400);
            assert_eq!(error.message(), "unexpected bytes after the request head");
        }
        _ => panic!("trailing bytes must be a framing rejection"),
    }
}
