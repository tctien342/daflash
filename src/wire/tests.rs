//! API-01/API-02/API-03/API-04/API-05 socket fixtures using the real slot pool
//! and a test-only engine that renders with the real synthetic tokenizer and BPE.
use super::Server;
use crate::model::{render_text_chat, text_chat_tokenizer};
use crate::profiles::{
    OperatorPolicy, ProfileError, ResolvedProfile, RopeScale, RouteCapabilities,
};
use crate::request::{
    ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, Message, Preflight,
    PromptRequest, Quality, Role, StartError,
};
use crate::slots::{SlotPool, SlotWriter, SubmitError};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[path = "api_matrix_tests.rs"]
mod api_matrix;
#[path = "image_route_tests.rs"]
mod image_route;

const WAIT: Duration = Duration::from_secs(3);
const FIXTURE_PROMPT_TOKENS: usize = 54;
type Job = Box<dyn FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send>;

#[derive(Default)]
struct FixtureEngine {
    starts: AtomicUsize,
    counts: AtomicUsize,
    /// Submissions that reached the slot pool: preflight rejections never do.
    admits: AtomicUsize,
    /// The controls the binding resolved for the last request it admitted to
    /// preflight, so a fixture can prove what reached the engine.
    resolved: Mutex<Option<Preflight>>,
    next_job: Mutex<Option<Job>>,
    pool: SlotPool<Delta, ChatEnd>,
    ceiling: Option<usize>,
}

impl FixtureEngine {
    fn one_credit() -> Self {
        Self {
            pool: SlotPool::new(1, 1),
            ..Self::default()
        }
    }

    /// The same engine with a different resolved ceiling, so a fixture can walk
    /// the admission boundary of any binding.
    fn ceiling(self, ceiling: usize) -> Self {
        Self {
            ceiling: ceiling.into(),
            ..self
        }
    }

    fn job(&self, job: impl FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send + 'static) {
        *self.next_job.lock().unwrap() = Some(Box::new(job));
    }

    /// The controls the last preflight pass received. Absent means the request
    /// never reached the engine.
    fn resolved(&self) -> Option<Preflight> {
        *self.resolved.lock().unwrap()
    }
}

impl FixtureEngine {
    /// Real profile policy over the fixture's own ceiling.
    fn profile(
        &self,
        model: &str,
        context_limit: Option<usize>,
        quality: Option<Quality>,
    ) -> Result<ResolvedProfile, StartError> {
        match model {
            "local-test" => {}
            // The Responses count default names the configured identity; this
            // fixture resolves that identity to its own policy.
            name if name == crate::serving::MODEL => {}
            "unready-test" => return Err(StartError::Unavailable("model not loaded".into())),
            _ => return Err(StartError::Profile(ProfileError::UnknownModel)),
        }
        let ceiling = self.ceiling.unwrap_or(1024);
        let policy = OperatorPolicy::new(
            "local-test",
            ceiling,
            RouteCapabilities {
                base_context_limit: ceiling,
                rope_scales: vec![RopeScale::X1],
                qualified_aliases: vec![],
            },
        )
        .unwrap();
        // Keep the resolver's typed rejection: the binding maps the variant.
        policy
            .resolve("local-test", context_limit, quality.map(Quality::name))
            .map_err(StartError::Profile)
    }

    /// The same real renderer and synthetic BPE for generation and counting.
    fn render(&self, messages: &[Message]) -> Result<Vec<u32>, String> {
        render_text_chat(&text_chat_tokenizer(), messages)
    }
}

impl FixtureEngine {
    /// The Chat socket fixtures assert the pinned 54-token pass-through count for
    /// `Hello?`; every other input is counted by the real renderer, so generation
    /// and token counting agree on the same content.
    fn prompt_tokens(&self, messages: &[Message]) -> Result<usize, StartError> {
        if messages.last().map(|message| message.content.as_str()) == Some("Hello?") {
            return Ok(FIXTURE_PROMPT_TOKENS);
        }
        self.render(messages)
            .map(|ids| ids.len())
            .map_err(StartError::Invalid)
    }
}

impl ChatEngine for FixtureEngine {
    fn start(&self, req: ChatRequest) -> Result<Generation, StartError> {
        self.preflight(req, None)
    }

    fn start_with(&self, req: ChatRequest, preflight: Preflight) -> Result<Generation, StartError> {
        self.preflight(req, Some(preflight))
    }

    fn count_tokens(&self, req: PromptRequest) -> Result<usize, StartError> {
        self.count(req, None)
    }

    fn count_tokens_with(
        &self,
        req: PromptRequest,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        self.count(req, Some(preflight))
    }
}

impl FixtureEngine {
    /// One preflight pass: resolve the profile, render, check the total, then
    /// admit. A rejection before `admits` never reaches the slot pool.
    fn preflight(
        &self,
        req: ChatRequest,
        controls: Option<Preflight>,
    ) -> Result<Generation, StartError> {
        self.starts.fetch_add(1, Ordering::Relaxed);
        if let Some(controls) = controls {
            *self.resolved.lock().unwrap() = Some(controls);
        }
        let quality = controls.and_then(|controls| controls.quality);
        let plan = self.profile(&req.model, req.context_limit, quality)?;
        if req.messages.last().unwrap().content == "bad context" {
            return Err(StartError::Invalid(
                "prompt rejected during preflight".into(),
            ));
        }
        if req.messages.last().unwrap().content == "expired" {
            return Err(StartError::Deadline);
        }
        assert_eq!(req.messages.last().unwrap().role, Role::User);
        let prompt_tokens = self.prompt_tokens(&req.messages)?;
        plan.check_budget(prompt_tokens, req.max_tokens)
            .map_err(StartError::Profile)?;
        self.admits.fetch_add(1, Ordering::Relaxed);
        let mut next = self.next_job.lock().unwrap();
        let events = self
            .pool
            .try_submit(move_job(next.take(), req.max_tokens))
            .map_err(|e| match e {
                SubmitError::Full => StartError::Full,
                _ => StartError::Unavailable(e.to_string()),
            })?;
        Ok(Generation {
            prompt_tokens,
            events,
        })
    }

    /// The count shares the resolution and renderer but reserves no output.
    fn count(&self, req: PromptRequest, controls: Option<Preflight>) -> Result<usize, StartError> {
        self.counts.fetch_add(1, Ordering::Relaxed);
        if let Some(controls) = controls {
            *self.resolved.lock().unwrap() = Some(controls);
        }
        let quality = controls.and_then(|controls| controls.quality);
        let plan = self.profile(&req.model, None, quality)?;
        if req.messages.last().map(|message| message.content.as_str()) == Some("expired") {
            return Err(StartError::Deadline);
        }
        let prompt = self.render(&req.messages).map_err(StartError::Invalid)?;
        if prompt.len() > plan.context_limit() {
            return Err(StartError::Profile(ProfileError::TokenBudgetExceeded {
                required: prompt.len(),
                limit: plan.context_limit(),
            }));
        }
        Ok(prompt.len())
    }
}

fn move_job(job: Option<Job>, max_tokens: usize) -> Job {
    job.unwrap_or_else(|| {
        Box::new(move |writer| {
            for delta in [
                Delta::Reasoning("思考\n".into()),
                Delta::Content("Hi ".into()),
                Delta::Content("🌱".into()),
            ] {
                if writer.commit(delta).is_err() {
                    return ChatEnd::Failed("canceled".into());
                }
            }
            ChatEnd::Finished {
                reason: if max_tokens == 3 {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                },
                completion_tokens: 3,
            }
        })
    })
}

struct Fixture {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<std::io::Result<()>>>,
}

impl Fixture {
    fn new(engine: Arc<FixtureEngine>) -> Self {
        let server = Server::bind("127.0.0.1:0".parse().unwrap(), engine).unwrap();
        Self::spawn(server.local_addr().unwrap(), move |stop| server.serve(stop))
    }

    fn spawn(
        addr: SocketAddr,
        serve: impl FnOnce(&AtomicBool) -> std::io::Result<()> + Send + 'static,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&stop);
        let worker = thread::spawn(move || serve(&signal));
        Self {
            addr,
            stop,
            worker: Some(worker),
        }
    }

    fn socket(&self) -> TcpStream {
        let socket = TcpStream::connect_timeout(&self.addr, WAIT).unwrap();
        socket.set_read_timeout(Some(WAIT)).unwrap();
        socket.set_write_timeout(Some(WAIT)).unwrap();
        socket
    }

    fn raw(&self, request: &str) -> String {
        let mut socket = self.socket();
        socket.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        response
    }

    fn call(&self, body: &Value) -> String {
        self.raw(&request(body, ""))
    }

    fn begin(&self, body: &Value) -> BufReader<TcpStream> {
        self.begin_raw(&request(body, ""))
    }

    fn begin_raw(&self, request: &str) -> BufReader<TcpStream> {
        let mut socket = self.socket();
        socket.write_all(request.as_bytes()).unwrap();
        BufReader::new(socket)
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.join().unwrap().unwrap();
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn body(stream: bool) -> Value {
    json!({"model":"local-test", "messages":[{"role":"user","content":"Hello?"}], "stream":stream})
}

fn request(body: &Value, extra: &str) -> String {
    let json = body.to_string();
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n{json}",
        json.len()
    )
}

fn split(response: &str, status: u16) -> (&str, &str) {
    assert!(
        response.starts_with(&format!("HTTP/1.1 {status} ")),
        "{response:.200}"
    );
    response.split_once("\r\n\r\n").unwrap()
}

fn sse(payload: &str) -> Vec<&str> {
    payload
        .split_terminator("\n\n")
        .map(|frame| frame.strip_prefix("data: ").unwrap())
        .collect()
}

fn read_first_event(client: &mut impl BufRead) -> Value {
    let mut head = String::new();
    loop {
        let mut line = String::new();
        assert_ne!(client.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        head.push_str(&line);
    }
    assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
    assert!(head.contains("Content-Type: text/event-stream\r\n"));
    let mut event = String::new();
    client.read_line(&mut event).unwrap();
    let chunk = serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap();
    event.clear();
    client.read_line(&mut event).unwrap();
    assert_eq!(event, "\n");
    chunk
}

#[test]
fn chat_sse_first_committed_deltas_finish_usage_done_match_nonstream() {
    let server = Fixture::new(Arc::new(FixtureEngine::one_credit()));
    let mut req = body(true);
    req["stream_options"] = json!({"include_usage": true});
    req["temperature"] = json!(0);
    req["max_completion_tokens"] = json!(3);
    let response = server.call(&req);
    let (head, payload) = split(&response, 200);
    assert!(head.contains("Content-Type: text/event-stream"));
    let mut frames = sse(payload);
    assert_eq!(frames.pop(), Some("[DONE]"));
    let events: Vec<Value> = frames
        .iter()
        .map(|frame| serde_json::from_str(frame).unwrap())
        .collect();
    assert_eq!(events.len(), 6);
    for chunk in &events {
        assert!(chunk["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert_eq!(chunk["id"], events[0]["id"]);
        assert_eq!(chunk["created"], events[0]["created"]);
        assert_eq!(chunk["model"], "local-test");
        assert_eq!(chunk["object"], "chat.completion.chunk");
    }
    assert_eq!(
        events[0]["choices"][0]["delta"],
        json!({"role":"assistant"})
    );
    assert_eq!(
        events[1]["choices"][0]["delta"],
        json!({"reasoning_content":"思考\n"})
    );
    let content: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "Hi 🌱");
    assert_eq!(
        events[4]["choices"][0],
        json!({"index":0,"finish_reason":"length","delta":{}})
    );
    assert!(
        events[..5]
            .iter()
            .all(|e| e.get("usage") == Some(&Value::Null))
    );
    assert_eq!(events[5]["choices"], json!([]));
    assert_eq!(
        events[5]["usage"],
        json!({"prompt_tokens":54,"completion_tokens":3,"total_tokens":57,"prompt_tokens_details":{"cached_tokens":0}})
    );

    req.as_object_mut().unwrap().remove("stream_options");
    req["stream"] = json!(false);
    let response = server.call(&req);
    let (head, payload) = split(&response, 200);
    assert!(head.contains(&format!("Content-Length: {}", payload.len())));
    let result: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(result["object"], "chat.completion");
    assert!(result["id"].as_str().unwrap().starts_with("chatcmpl-df-"));
    assert!(result["created"].is_u64());
    assert_eq!(result["model"], "local-test");
    assert_eq!(result["choices"][0]["index"], 0);
    assert_eq!(result["choices"][0]["finish_reason"], "length");
    assert_eq!(
        result["choices"][0]["message"],
        json!({"role":"assistant","content":content,"reasoning_content":"思考\n"})
    );
    assert_eq!(result["usage"], events[5]["usage"]);
    assert_ne!(result["id"], events[0]["id"]);
}

#[test]
fn total_context_ceiling_is_separate_from_output_limit_on_the_wire() {
    let server = Fixture::new(Arc::new(FixtureEngine::default()));
    let mut req = body(true);
    req["max_tokens"] = json!(3);
    req["context_limit"] = json!(56);
    let response = server.call(&req);
    split(&response, 400);
    assert!(!response.contains("text/event-stream"));
    req["context_limit"] = json!(57);
    split(&server.call(&req), 200);
    req["context_limit"] = json!(1025);
    split(&server.call(&req), 400);
}

#[test]
fn rejects_unsupported_fields_and_http_before_admission() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    for (key, value) in [
        ("tools", json!([])),
        ("n", json!(1)),
        ("temperature", json!(0.1)),
        ("top_p", json!(1)),
        ("max_tokens", json!(0)),
        ("max_completion_tokens", json!(4097)),
        ("context_limit", json!(0)),
        ("context_limit", json!(null)),
        ("context_limit", json!(1.5)),
        ("context_limit", json!("1024")),
        ("stream", json!(null)),
        ("stream_options", json!({"new_field": true})),
        ("stop", json!(["."])),
        ("response_format", json!({"type":"json_object"})),
        (
            "messages",
            json!([{"role":"assistant","content":"prior"},{"role":"user","content":"Hello?"}]),
        ),
        (
            "messages",
            json!([{"role":"user","content":[{"type":"text","text":"Hello?"}]}]),
        ),
        (
            "messages",
            json!([{"role":"user","content":"Hello?","name":"Alice"}]),
        ),
    ] {
        let mut req = body(true);
        req[key] = value;
        let response = server.call(&req);
        let (_, payload) = split(&response, 400);
        let error: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
    }
    let raw = request(&body(true), "");
    let too_many = "X-Extra: x\r\n".repeat(65);
    let large = format!("X-Extra: {}\r\n", "x".repeat(17_000));
    for (raw, status) in [
        (request(&body(true), "Content-Length: 12\r\n"), 400),
        (request(&body(true), "Transfer-Encoding: chunked\r\n"), 400),
        (request(&body(true), "X-Engine-Quality: lossy\r\n"), 400),
        (request(&body(true), "Origin: http://localhost\r\n"), 403),
        (raw.replace("Host: localhost", "Host: example.invalid"), 403),
        (
            raw.replace("POST /v1/chat/completions", "GET /v1/chat/completions"),
            405,
        ),
        (
            raw.replace("POST /v1/chat/completions", "GET /v1/models/unknown"),
            404,
        ),
        (raw.replace("Content-Length:", "X-Length:"), 411),
        (
            raw.replace(
                &format!("Content-Length: {}", body(true).to_string().len()),
                "Content-Length: 1048577",
            ),
            413,
        ),
        (request(&body(true), "Content-Encoding: gzip\r\n"), 415),
        (request(&body(true), "Expect: 100-continue\r\n"), 417),
        (request(&body(true), &too_many), 431),
        (request(&body(true), &large), 431),
    ] {
        split(&server.raw(&raw), status);
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    assert!(Server::bind("0.0.0.0:0".parse().unwrap(), engine).is_err());
}

const RESPONSES: &str = "/v1/responses";
const RESPONSES_COUNT: &str = "/v1/responses/input_tokens";

fn responses_request(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// A JSON response carrying the shared framing headers and exact body length.
fn responses_json(response: &str, status: u16) -> &str {
    let (head, payload) = split(response, status);
    assert!(
        head.lines()
            .any(|line| line == "Content-Type: application/json"),
        "{head}"
    );
    assert!(head.lines().any(|line| line == "Cache-Control: no-store"));
    assert!(head.lines().any(|line| line == "Connection: close"));
    let length = format!("Content-Length: {}", payload.len());
    assert!(head.lines().any(|line| line == length));
    assert_eq!(
        head.lines().any(|line| line == "Allow: POST"),
        status == 405
    );
    payload
}

/// The published `response.output_item.done` items, in output order.
fn done_items(events: &[(String, Value)]) -> Vec<Value> {
    events
        .iter()
        .filter(|(name, _)| name == "response.output_item.done")
        .map(|(_, event)| event["item"].clone())
        .collect()
}

/// A local error envelope: the requested status and code, no success field.
fn responses_error(server: &Fixture, raw: &str, status: u16, code: &str) -> Value {
    let response = server.raw(raw);
    assert!(
        response.starts_with(&format!("HTTP/1.1 {status} ")),
        "{raw:.240} => {response:.240}"
    );
    let error: Value = serde_json::from_str(responses_json(&response, status)).unwrap();
    assert_eq!(
        error["error"]["type"], "invalid_request_error",
        "{raw:.180}"
    );
    assert_eq!(error["error"]["code"], code, "{raw:.180}");
    assert!(error.get("input_tokens").is_none());
    assert!(error.get("object").is_none());
    error
}

#[test]
fn responses_input_tokens_counts_the_shared_renderer_without_admission() {
    let golden = json!({"object": "response.input_tokens", "input_tokens": 239});
    const TEXT: &str = r#"{"input":" \taaa\n"}"#;
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    let count = |body: &str| server.raw(&responses_request(RESPONSES_COUNT, body));

    // One listener serves every recognized target. A path no decoder owns is 404
    // before method or body handling, so it never enters count.
    let mut rejected_heads = 0;
    for path in [
        "/v1/responses/input_tokens/",
        "/v1/responses/input_tokens?x=1",
        "/v1/responses/count",
    ] {
        responses_error(&server, &responses_request(path, TEXT), 404, "not_found");
        rejected_heads += 1;
    }
    let raw = responses_request(RESPONSES_COUNT, TEXT);
    for (request, status, code) in [
        (raw.replace("POST ", "GET "), 405, "method_not_allowed"),
        (
            raw.replace("Host: localhost", "Host: example.invalid"),
            403,
            "invalid_host",
        ),
        (
            raw.replace(
                "Host: localhost",
                "Host: localhost\r\nOrigin: http://localhost",
            ),
            403,
            "unsupported_origin",
        ),
        (
            raw.replace("Content-Length:", "X-Length:"),
            411,
            "length_required",
        ),
        (
            raw.replace("Content-Type: application/json", "Content-Type: text/plain"),
            415,
            "unsupported_media_type",
        ),
        (
            format!(
                "POST {RESPONSES} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 1048577\r\n\r\n"
            ),
            413,
            "body_too_large",
        ),
        (
            format!(
                "POST {RESPONSES_COUNT} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 1048577\r\n\r\n"
            ),
            413,
            "body_too_large",
        ),
    ] {
        responses_error(&server, &request, status, code);
        assert_eq!(engine.counts.load(Ordering::Relaxed), 0, "{request:.180}");
        rejected_heads += 1;
    }

    let rejected_bodies = [
        // History, roles other than user, media and tools are rejected by name.
        (
            r#"{"input":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}"#,
            "invalid_request",
        ),
        (
            r#"{"input":[{"role":"assistant","content":"a"}]}"#,
            "invalid_request",
        ),
        (
            r#"{"input":[{"type":"function_call","role":"user","content":"a"}]}"#,
            "invalid_request",
        ),
        (
            r#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]}"#,
            "invalid_request",
        ),
        (r#"[null,"aaa"]"#, "invalid_request"),
        (r#"{"model":17,"input":"aaa"}"#, "invalid_request"),
        (r#"{"instructions":17,"input":"aaa"}"#, "invalid_request"),
        (r#"{"input":"aaa","store":true}"#, "invalid_request"),
        (r#"{"input":"aaa","tools":[]}"#, "invalid_request"),
        (
            r#"{"input":"aaa","previous_response_id":"resp_1"}"#,
            "invalid_request",
        ),
        (r#"{"input":"aaa","stream":true}"#, "invalid_request"),
        (
            r#"{"input":"aaa","max_output_tokens":4}"#,
            "invalid_request",
        ),
        (r#"{"input":"aaa","context_limit":1024}"#, "invalid_request"),
    ];
    for (body, code) in rejected_bodies {
        responses_error(
            &server,
            &responses_request(RESPONSES_COUNT, body),
            400,
            code,
        );
        assert_eq!(engine.counts.load(Ordering::Relaxed), 0, "{body}");
    }
    // A Responses body is not a Chat body: each decoder stays on its own path.
    responses_error(
        &server,
        &request(&json!({"input": "aaa"}), ""),
        400,
        "invalid_request",
    );
    responses_error(
        &server,
        &responses_request(RESPONSES, &json!({"input": "aaa"}).to_string()),
        400,
        "invalid_request",
    );
    // The engine resolves an explicit identity, so an unknown one is its 404.
    for model in ["other", "qwen3.8-flash-next-256k"] {
        let body = format!(r#"{{"model":"{model}","input":"aaa"}}"#);
        responses_error(
            &server,
            &responses_request(RESPONSES_COUNT, &body),
            404,
            "model_not_found",
        );
    }
    assert_eq!(engine.counts.load(Ordering::Relaxed), 2);
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);

    // Omitted, explicit null and the configured name count the same prompt.
    let accepted = [
        TEXT.to_owned(),
        r#"{"model":null,"input":" \taaa\n"}"#.to_owned(),
        format!(
            r#"{{"model":"{}","input":" \taaa\n"}}"#,
            crate::serving::MODEL
        ),
        " \t\r\n{\"model\":\"qwen3.8-flash-next\",\"input\":\" \\taaa\\n\"}".to_owned(),
    ];
    for body in &accepted {
        let response = count(body);
        let payload = responses_json(&response, 200);
        assert_eq!(
            serde_json::from_str::<Value>(payload).unwrap(),
            golden,
            "{body}"
        );
    }
    assert_eq!(
        engine.counts.load(Ordering::Relaxed),
        2 + accepted.len(),
        "each count renders once and no count admits"
    );
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    println!(
        "responses count: HTTP rejects={rejected_heads}, body rejects={}, count entries={}, renders={}",
        rejected_bodies.len(),
        engine.counts.load(Ordering::Relaxed),
        engine.counts.load(Ordering::Relaxed)
    );
}

#[test]
fn responses_create_streams_and_buffers_the_same_committed_output() {
    const REASONING: &str = "想";
    const TEXT: &str = "Hi 🌱";
    let body = json!({"model": "local-test", "input": "Hello?", "max_output_tokens": 3});
    for with_reasoning in [true, false] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        let script = || {
            engine.job(move |writer| {
                if with_reasoning {
                    writer.commit(Delta::Reasoning(REASONING.into())).unwrap();
                }
                writer.commit(Delta::Content("Hi ".into())).unwrap();
                writer.commit(Delta::Content("🌱".into())).unwrap();
                ChatEnd::Finished {
                    reason: FinishReason::Stop,
                    completion_tokens: 3,
                }
            });
        };
        // `(id prefix, item type, committed text)` in output order.
        let mut items = Vec::new();
        let mut expected = vec!["response.created", "response.in_progress"];
        if with_reasoning {
            expected.extend([
                "response.output_item.added",
                "response.content_part.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.content_part.done",
                "response.output_item.done",
            ]);
            items.push(("rs_", "reasoning", REASONING));
        }
        expected.extend([
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]);
        items.push(("msg_", "message", TEXT));

        script();
        let mut stream = body.clone();
        stream["stream"] = json!(true);
        let response = server.raw(&responses_request(RESPONSES, &stream.to_string()));
        let (head, payload) = split(&response, 200);
        assert!(head.contains("Content-Type: text/event-stream"));
        assert!(!payload.contains("[DONE]"));
        let events = named_sse(payload);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, expected);
        let response_id = events[0].1["response"]["id"].as_str().unwrap().to_owned();
        assert!(response_id.starts_with("resp_"));
        for (index, (name, event)) in events.iter().enumerate() {
            // Named event, matching type member and a gapless sequence.
            assert_eq!(event["type"], *name);
            assert_eq!(event["sequence_number"], index);
        }
        for (name, event) in &events[..2] {
            let response = &event["response"];
            assert_eq!(response["object"], "response");
            assert_eq!(response["id"], response_id.as_str());
            assert!(response["created_at"].is_u64());
            assert_eq!(
                response["created_at"],
                events[0].1["response"]["created_at"]
            );
            assert_eq!(response["status"], "in_progress");
            assert_eq!(response["model"], "local-test");
            assert_eq!(response["max_output_tokens"], 3);
            assert_eq!(response["instructions"], Value::Null);
            assert_eq!(response["output"], json!([]));
            assert_eq!(response["error"], Value::Null);
            assert_eq!(response["incomplete_details"], Value::Null);
            assert_eq!(response["usage"], Value::Null);
            assert!(name.starts_with("response."));
        }

        let added: Vec<&Value> = events
            .iter()
            .filter(|(name, _)| name == "response.output_item.added")
            .map(|(_, event)| &event["item"])
            .collect();
        assert_eq!(added.len(), items.len());
        for (index, ((prefix, kind, _), item)) in items.iter().zip(&added).enumerate() {
            assert!(item["id"].as_str().unwrap().starts_with(prefix), "{item}");
            assert_eq!(item["type"], *kind);
            assert_eq!(item["status"], "in_progress");
            // The added item holds no part yet; content_part.added contributes
            // it, so a client cannot append the same part twice.
            assert_eq!(item["content"], json!([]));
            assert_eq!(added[index]["id"], item["id"]);
        }
        // Every part event names the item it belongs to and the part type its
        // kind allows.
        let mut current = None;
        for (name, event) in &events {
            if name == "response.output_item.added" {
                current = event["item"]["id"].as_str().map(str::to_owned);
            }
            if let Some(item_id) = event.get("item_id") {
                assert_eq!(
                    Some(item_id.as_str().unwrap()),
                    current.as_deref(),
                    "{name}"
                );
            }
            if name.starts_with("response.content_part.") {
                let part = match current.as_deref() {
                    Some(id) if id.starts_with("rs_") => "reasoning_text",
                    _ => "output_text",
                };
                assert_eq!(event["part"]["type"], part, "{name}");
                assert_eq!(event["content_index"], 0);
            }
        }
        let reasoning: String = events
            .iter()
            .filter(|(name, _)| name == "response.reasoning_text.delta")
            .map(|(_, event)| event["delta"].as_str().unwrap())
            .collect();
        assert_eq!(reasoning, if with_reasoning { REASONING } else { "" });
        let text: String = events
            .iter()
            .filter(|(name, _)| name == "response.output_text.delta")
            .map(|(_, event)| event["delta"].as_str().unwrap())
            .collect();
        assert_eq!(text, TEXT);

        let completed = &events.last().unwrap().1["response"];
        assert_eq!(completed["id"], response_id.as_str());
        assert_eq!(
            completed["created_at"],
            events[0].1["response"]["created_at"]
        );
        assert_eq!(completed["status"], "completed");
        assert_eq!(completed["error"], Value::Null);
        assert_eq!(completed["incomplete_details"], Value::Null);
        assert_eq!(
            completed["usage"],
            json!({"input_tokens": FIXTURE_PROMPT_TOKENS,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 3,
                "total_tokens": FIXTURE_PROMPT_TOKENS + 3})
        );
        let output = completed["output"].as_array().unwrap();
        assert_eq!(output.len(), items.len());
        for (index, ((_, kind, whole), item)) in items.iter().zip(output).enumerate() {
            assert_eq!(item["type"], *kind);
            assert_eq!(item["status"], "completed");
            assert_eq!(item["id"], added[index]["id"]);
            assert_eq!(item["content"][0]["text"], *whole);
            if *kind == "message" {
                assert_eq!(item["role"], "assistant");
                assert_eq!(item["content"][0]["annotations"], json!([]));
                assert_eq!(item["content"][0]["logprobs"], json!([]));
            } else {
                assert_eq!(item["summary"], json!([]));
            }
        }
        assert_eq!(done_items(&events), *output);

        // The buffered response reports the same committed output, with its own
        // response and item identifiers.
        script();
        let buffered = server.raw(&responses_request(RESPONSES, &body.to_string()));
        let result: Value = serde_json::from_str(responses_json(&buffered, 200)).unwrap();
        assert_eq!(result["object"], "response");
        assert_eq!(result["status"], "completed");
        assert!(result["id"].as_str().unwrap().starts_with("resp_"));
        assert_ne!(result["id"], response_id.as_str());
        assert_eq!(result["model"], "local-test");
        assert!(result["created_at"].is_u64());
        assert_eq!(result["max_output_tokens"], 3);
        assert_eq!(result["instructions"], Value::Null);
        assert_eq!(result["error"], Value::Null);
        assert_eq!(result["incomplete_details"], Value::Null);
        assert_eq!(result["usage"], completed["usage"]);
        let buffered_items = result["output"].as_array().unwrap();
        assert_eq!(buffered_items.len(), output.len());
        for (streamed, buffered) in output.iter().zip(buffered_items) {
            assert_eq!(streamed["type"], buffered["type"]);
            assert_eq!(streamed["status"], buffered["status"]);
            assert_eq!(streamed["role"], buffered["role"]);
            assert_eq!(streamed["content"], buffered["content"]);
            assert_ne!(streamed["id"], buffered["id"]);
        }
        assert_eq!(engine.starts.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn responses_create_rejects_unsupported_input_before_admission() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    let create = |body: &Value| responses_request(RESPONSES, &body.to_string());
    for body in [
        // History, tools, store and chaining are outside this local subset.
        json!({"model": "local-test", "input": [
            {"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]}),
        json!({"model": "local-test", "input": "a", "tools": []}),
        json!({"model": "local-test", "input": "a", "store": true}),
        json!({"model": "local-test", "input": "a", "previous_response_id": "resp_1"}),
        json!({"model": "local-test", "input": "a", "background": true}),
        json!({"model": "local-test", "input": "a", "max_output_tokens": 4097}),
        json!({"model": "local-test", "input": "a", "max_output_tokens": 0}),
        json!({"model": "local-test", "input": "a", "stream": "yes"}),
        json!({"model": "local-test"}),
        json!({"input": "a"}),
    ] {
        responses_error(&server, &create(&body), 400, "invalid_request");
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    responses_error(
        &server,
        &create(&json!({"model": "other", "input": "a"})),
        404,
        "model_not_found",
    );
    responses_error(
        &server,
        &create(&json!({"model": "local-test", "input": "bad context"})),
        400,
        "invalid_request",
    );
    // Only the two engine-side preflight rejections reached `start`.
    assert_eq!(engine.starts.load(Ordering::Relaxed), 2);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 0);
}

#[test]
fn responses_count_matches_create_usage_on_identical_content() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    // Goldens shared with the Messages count fixtures: the same renderer decides
    // both numbers, so `input` forms that concatenate to one user turn agree.
    let user_blocks = json!([{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "\u{a0}aaa"},
        {"type": "input_text", "text": " café\u{2003}"},
    ]}]);
    let mut creates = 0;
    for (system, expected) in [(None, 245), (Some(SYSTEM_TEXT), 259)] {
        for input in [json!(UNICODE_USER), user_blocks.clone()] {
            let mut body = json!({"model": "local-test", "input": input});
            if let Some(system) = system {
                body["instructions"] = json!(system);
            }
            let counted = server.raw(&responses_request(RESPONSES_COUNT, &body.to_string()));
            let counted: Value = serde_json::from_str(responses_json(&counted, 200)).unwrap();
            assert_eq!(
                counted,
                json!({"object": "response.input_tokens", "input_tokens": expected})
            );
            // A count reserves nothing and never admits.
            assert_eq!(engine.starts.load(Ordering::Relaxed), creates);

            engine.job(|writer| {
                writer.commit(Delta::Content("Hi 🌱".into())).unwrap();
                ChatEnd::Finished {
                    reason: FinishReason::Stop,
                    completion_tokens: 3,
                }
            });
            body["max_output_tokens"] = json!(8);
            let created = server.raw(&responses_request(RESPONSES, &body.to_string()));
            let result: Value = serde_json::from_str(responses_json(&created, 200)).unwrap();
            assert_eq!(result["status"], "completed");
            assert_eq!(
                result["instructions"],
                system.map_or(Value::Null, |s| json!(s))
            );
            assert_eq!(result["usage"]["input_tokens"], expected, "{body}");
            assert_eq!(result["usage"]["output_tokens"], 3);
            assert_eq!(result["output"][0]["content"][0]["text"], "Hi 🌱");
            creates += 1;
        }
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), creates);
    assert_eq!(engine.counts.load(Ordering::Relaxed), creates);
}

#[test]
fn responses_terminal_states_and_failure_leave_no_success_event() {
    // max_output_tokens exhaustion is an incomplete response, not a completed one.
    for stream in [false, true] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        engine.job(|writer| {
            writer.commit(Delta::Content("Hi".into())).unwrap();
            ChatEnd::Finished {
                reason: FinishReason::Length,
                completion_tokens: 3,
            }
        });
        let body = json!({"model": "local-test", "input": "Hello?",
            "max_output_tokens": 3, "stream": stream});
        let response = server.raw(&responses_request(RESPONSES, &body.to_string()));
        if stream {
            let (_, payload) = split(&response, 200);
            let events = named_sse(payload);
            let (name, last) = events.last().unwrap();
            assert_eq!(name, "response.incomplete");
            assert_eq!(last["response"]["status"], "incomplete");
            assert_eq!(
                last["response"]["incomplete_details"],
                json!({"reason": "max_output_tokens"})
            );
            assert_eq!(last["response"]["error"], Value::Null);
            assert_eq!(last["response"]["output"][0]["content"][0]["text"], "Hi");
            assert_eq!(last["response"]["output"][0]["status"], "incomplete");
            assert_eq!(last["response"]["usage"]["output_tokens"], 3);
            assert!(payload.contains("response.output_text.done"));
            assert!(!payload.contains("response.completed"));
            let output = last["response"]["output"].as_array().unwrap();
            assert_eq!(done_items(&events), *output);
        } else {
            let row: Value = serde_json::from_str(responses_json(&response, 200)).unwrap();
            assert_eq!(row["status"], "incomplete");
            assert_eq!(
                row["incomplete_details"],
                json!({"reason": "max_output_tokens"})
            );
            assert_eq!(row["output"][0]["status"], "incomplete");
        }
    }

    // A runtime failure after the stream opens is one structured terminal.
    for stream in [false, true] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        // One closed item and one still open when the engine fails.
        engine.job(|writer| {
            writer.commit(Delta::Reasoning("想".into())).unwrap();
            writer.commit(Delta::Content("Hi".into())).unwrap();
            ChatEnd::Failed("CPU step failed".into())
        });
        let body = json!({"model": "local-test", "input": "Hello?", "stream": stream});
        let response = server.raw(&responses_request(RESPONSES, &body.to_string()));
        if stream {
            let (_, payload) = split(&response, 200);
            let events = named_sse(payload);
            let (name, last) = events.last().unwrap();
            assert_eq!(name, "response.failed");
            assert_eq!(last["response"]["status"], "failed");
            // An opened response reports the provider's failure code; the local
            // code stays on the HTTP error envelope.
            assert_eq!(
                last["response"]["error"],
                json!({"code": "server_error", "message": "CPU step failed"})
            );
            assert_eq!(last["response"]["usage"], Value::Null);
            let output = last["response"]["output"].as_array().unwrap();
            assert_eq!(output.len(), 2);
            assert_eq!(output[0]["type"], "reasoning");
            assert_eq!(output[0]["status"], "completed");
            assert_eq!(output[0]["content"][0]["text"], "想");
            assert_eq!(output[1]["type"], "message");
            assert_eq!(output[1]["status"], "incomplete");
            assert_eq!(output[1]["content"][0]["text"], "Hi");
            // Only the closed item published a terminal, and it matches the
            // failed response at its index.
            assert_eq!(done_items(&events), [output[0].clone()]);
            assert_eq!(
                events
                    .iter()
                    .filter(|(name, _)| name == "response.failed")
                    .count(),
                1
            );
            assert!(
                events
                    .iter()
                    .all(|(name, _)| name != "response.completed" && name != "response.incomplete")
            );
        } else {
            let (_, payload) = split(&response, 500);
            let error: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(error["error"]["code"], "generation_failed");
            assert!(error.get("response").is_none());
        }
    }

    // FIN cancellation publishes no terminal and leaves the slot reusable.
    let engine = Arc::new(FixtureEngine::one_credit());
    let gate = gate(&engine);
    let server = Fixture::new(engine);
    let stream = json!({"model": "local-test", "input": "Hello?", "stream": true});
    let mut client = server.begin_raw(&responses_request(RESPONSES, &stream.to_string()));
    let (name, first) = read_first_named_event(&mut client, "Cache-Control: no-store");
    assert_eq!(name, "response.created");
    assert_eq!(first["response"]["status"], "in_progress");
    gate.entered.recv_timeout(WAIT).unwrap();
    client.get_ref().shutdown(Shutdown::Write).unwrap();
    let mut tail = String::new();
    client.read_to_string(&mut tail).unwrap();
    for terminal in [
        "response.completed",
        "response.incomplete",
        "response.failed",
    ] {
        assert!(
            !tail.contains(terminal),
            "cancelled stream published {terminal}"
        );
    }
    gate.release.send(()).unwrap();
    assert!(gate.canceled.recv_timeout(WAIT).unwrap());

    let deadline = Instant::now() + WAIT;
    let plain = json!({"model": "local-test", "input": "Hello?"});
    let response = loop {
        let response = server.raw(&responses_request(RESPONSES, &plain.to_string()));
        if !response.starts_with("HTTP/1.1 429 ") || Instant::now() >= deadline {
            break response;
        }
    };
    let reused: Value = serde_json::from_str(responses_json(&response, 200)).unwrap();
    assert_eq!(reused["status"], "completed");
    assert_eq!(reused["max_output_tokens"], 256);
    assert!(!response.contains("STALE"));
}

#[test]
fn engine_preflight_rejections_never_start_an_event_stream() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    for (model, prompt, status, code) in [
        ("other-model", "Hello?", 404, "model_not_found"),
        ("unready-test", "Hello?", 503, "model_unavailable"),
        ("local-test", "bad context", 400, "invalid_request"),
    ] {
        let mut req = body(true);
        req["model"] = json!(model);
        req["messages"][0]["content"] = json!(prompt);
        let response = server.call(&req);
        let (head, payload) = split(&response, status);
        assert!(head.contains("Content-Type: application/json"));
        let error: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(error["error"]["code"], code);
    }
    let gate = gate(&engine);
    let mut first = server.begin(&body(true));
    read_first_event(&mut first);
    gate.entered.recv_timeout(WAIT).unwrap();
    split(&server.call(&body(true)), 429);
    first.get_ref().shutdown(Shutdown::Write).unwrap();
    let mut tail = String::new();
    first.read_to_string(&mut tail).unwrap();
    assert!(tail.is_empty());
    gate.release.send(()).unwrap();
    assert!(gate.canceled.recv_timeout(WAIT).unwrap());
}

#[test]
fn inconsistent_engine_terminal_never_publishes_success_usage() {
    for stream in [false, true] {
        for (reason, count, delta) in [
            (FinishReason::Length, 1, None), // below the two-token output budget
            (FinishReason::Stop, 3, None),
            (FinishReason::Stop, 0, Some(Delta::Content(" ".into()))),
            (FinishReason::Stop, 0, Some(Delta::Reasoning("x".into()))),
        ] {
            let engine = Arc::new(FixtureEngine::one_credit());
            let server = Fixture::new(Arc::clone(&engine));
            engine.job(move |writer| {
                if let Some(delta) = delta {
                    writer.commit(delta).unwrap();
                }
                ChatEnd::Finished {
                    reason,
                    completion_tokens: count,
                }
            });
            let mut req = body(stream);
            req["max_tokens"] = json!(2);
            if stream {
                req["stream_options"] = json!({"include_usage":true});
            }
            let response = server.call(&req);
            let (_, payload) = split(&response, if stream { 200 } else { 500 });
            let error: Value = if stream {
                let frames = sse(payload);
                assert!(!frames.contains(&"[DONE]"));
                let chunks: Vec<Value> = frames
                    .iter()
                    .map(|s| serde_json::from_str(s).unwrap())
                    .collect();
                assert!(chunks.iter().all(|c| c["usage"].is_null() && c["choices"][0]["finish_reason"].is_null()));
                chunks.last().unwrap().clone()
            } else {
                serde_json::from_str(payload).unwrap()
            };
            assert_eq!(error["error"]["code"], "invalid_usage");
        }
    }
}

#[test]
fn immediate_stop_is_valid_with_zero_committed_tokens() {
    for stream in [false, true] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        engine.job(|_| ChatEnd::Finished {
            reason: FinishReason::Stop,
            completion_tokens: 0,
        });
        let mut req = body(stream);
        if stream {
            req["stream_options"] = json!({"include_usage":true});
        }
        let response = server.call(&req);
        let (_, payload) = split(&response, 200);
        if stream {
            let frames = sse(payload);
            assert_eq!(frames.len(), 4);
            assert_eq!(frames[3], "[DONE]");
            let finish: Value = serde_json::from_str(frames[1]).unwrap();
            let usage: Value = serde_json::from_str(frames[2]).unwrap();
            assert_eq!(finish["choices"][0]["finish_reason"], "stop");
            assert_eq!(usage["usage"]["completion_tokens"], 0);
        } else {
            let row: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(row["choices"][0]["finish_reason"], "stop");
            assert_eq!(row["choices"][0]["message"]["content"], "");
            assert_eq!(row["usage"]["completion_tokens"], 0);
        }
    }
}

#[test]
fn engine_failure_has_no_success_terminal_or_usage() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    for stream in [true, false] {
        engine.job(|_| ChatEnd::Failed("CPU step failed".into()));
        let response = server.call(&body(stream));
        if stream {
            let (_, payload) = split(&response, 200);
            let events = sse(payload);
            assert_eq!(events.len(), 2);
            let last: Value = serde_json::from_str(events[1]).unwrap();
            assert_eq!(last["error"]["code"], "generation_failed");
            assert!(!payload.contains("[DONE]") && !payload.contains("usage"));
        } else {
            let (_, payload) = split(&response, 500);
            assert!(payload.contains("generation_failed"));
        }
    }
}

struct Gate {
    entered: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
    canceled: mpsc::Receiver<bool>,
}

fn gate(engine: &FixtureEngine) -> Gate {
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let (canceled_tx, canceled) = mpsc::channel();
    engine.job(move |writer| {
        let outcome = writer.step(|| {
            entered_tx.send(()).unwrap();
            let _ = release_rx.recv_timeout(WAIT);
        });
        canceled_tx.send(outcome.is_err()).unwrap();
        if outcome.is_ok() {
            let _ = writer.commit(Delta::Content("STALE".into()));
        }
        ChatEnd::Finished {
            completion_tokens: 1,
            reason: FinishReason::Stop,
        }
    });
    Gate {
        entered,
        release,
        canceled,
    }
}

#[test]
fn disconnect_before_first_committed_event_cancels_then_reuses_slot() {
    for stream in [true, false] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let gate = gate(&engine);
        let server = Fixture::new(engine);
        let mut client = server.begin(&body(stream));
        gate.entered.recv_timeout(WAIT).unwrap();
        if stream {
            let role = read_first_event(&mut client);
            assert_eq!(role["choices"][0]["delta"], json!({"role":"assistant"}));
        }
        // FIN with a reader still available makes the server's close observable
        // before releasing the in-flight step. This is cancellation in M1.
        client.get_ref().shutdown(Shutdown::Write).unwrap();
        let mut tail = String::new();
        client.read_to_string(&mut tail).unwrap();
        assert!(tail.is_empty());
        gate.release.send(()).unwrap();
        assert!(gate.canceled.recv_timeout(WAIT).unwrap());

        let deadline = Instant::now() + WAIT;
        let response = loop {
            let response = server.call(&body(true));
            if !response.starts_with("HTTP/1.1 429 ") || Instant::now() >= deadline {
                break response;
            }
        };
        let (_, payload) = split(&response, 200);
        assert!(payload.contains("Hi "));
        assert!(payload.contains("\"finish_reason\":\"stop\""));
        assert!(!payload.contains("STALE") && !payload.contains("\"usage\""));
        assert_eq!(payload.matches("[DONE]").count(), 1);
    }
}

#[test]
fn disconnect_wakes_a_producer_at_exhausted_delivery_credit() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let (first_tx, first) = mpsc::channel();
    let (second_tx, second) = mpsc::channel();
    engine.job(move |writer| {
        // JSON control-character escaping makes this frame much larger than the
        // loopback socket send buffer while remaining inside the text budget.
        writer
            .commit(Delta::Content("\u{1}".repeat(4 * 1024 * 1024)))
            .unwrap();
        first_tx.send(()).unwrap();
        let result = writer.commit(Delta::Content("late".into()));
        second_tx.send(result.is_err()).unwrap();
        ChatEnd::Finished {
            reason: FinishReason::Stop,
            completion_tokens: 2,
        }
    });
    let server = Fixture::new(engine);
    let mut client = server.begin(&body(true));
    read_first_event(&mut client);
    first.recv_timeout(WAIT).unwrap();
    assert_eq!(
        second.recv_timeout(Duration::from_millis(150)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    drop(client);
    assert!(second.recv_timeout(WAIT).unwrap());
}

#[test]
fn shutdown_closes_a_prefill_stream_and_a_partial_http_request() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let gate = gate(&engine);
    let mut server = Fixture::new(Arc::clone(&engine));
    let mut client = server.begin(&body(true));
    let mut partial = server.socket();
    partial.write_all(b"POST /v1/chat").unwrap();
    read_first_event(&mut client);
    gate.entered.recv_timeout(WAIT).unwrap();
    server.stop();
    let mut tail = String::new();
    client.read_to_string(&mut tail).unwrap();
    assert!(tail.is_empty());
    let read = partial.read(&mut [0]);
    assert!(
        matches!(read, Ok(0))
            || read.is_err_and(|e| e.kind() == std::io::ErrorKind::ConnectionReset)
    );
    assert!(TcpStream::connect_timeout(&server.addr, WAIT).is_err());
    gate.release.send(()).unwrap();
    assert!(gate.canceled.recv_timeout(WAIT).unwrap());
}

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const V2023: &str = "anthropic-version: 2023-06-01\r\n";
const V2026: &str = "anthropic-version: 2026-10-21\r\n";
/// The existing count candidate's independent goldens for this fixture BPE.
const UNICODE_USER: &str = "\u{a0}aaa café\u{2003}";
const SYSTEM_TEXT: &str = " \tWrite short.\u{1c} ";

fn messages_request(path: &str, body: &Value, headers: &str) -> String {
    let json = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{json}",
        json.len()
    )
}

fn messages_body() -> Value {
    json!({"model": "local-test", "max_tokens": 3,
        "messages": [{"role": "user", "content": "Hello?"}]})
}

fn text_blocks(texts: &[&str]) -> Value {
    Value::Array(
        texts
            .iter()
            .map(|text| json!({"type": "text", "text": text}))
            .collect(),
    )
}

/// An Anthropic error: type/error envelope, matching request id header and no
/// success fields.
fn provider_error(response: &str, status: u16, kind: &str) -> Value {
    let (head, payload) = split(response, status);
    assert!(head.contains("Content-Type: application/json"), "{head}");
    let id = head
        .lines()
        .find_map(|line| line.strip_prefix("request-id: "))
        .unwrap_or_else(|| panic!("missing request-id in {head}"));
    assert!(id.starts_with("req_df_"), "{id}");
    let error: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(error["type"], "error", "{payload}");
    assert_eq!(error["error"]["type"], kind, "{payload}");
    assert_eq!(error["request_id"], id);
    assert!(error["error"]["message"].is_string());
    assert!(error.get("content").is_none() && error.get("usage").is_none());
    error
}

fn named_sse(payload: &str) -> Vec<(String, Value)> {
    payload
        .split_terminator("\n\n")
        .map(|frame| {
            let mut lines = frame.lines();
            let name = lines
                .next()
                .unwrap()
                .strip_prefix("event: ")
                .unwrap()
                .to_string();
            let data = lines.next().unwrap().strip_prefix("data: ").unwrap();
            assert!(lines.next().is_none(), "{frame}");
            (name, serde_json::from_str(data).unwrap())
        })
        .collect()
}

fn read_first_named_event(client: &mut impl BufRead, head_contains: &str) -> (String, Value) {
    let mut head = String::new();
    loop {
        let mut line = String::new();
        assert_ne!(client.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        head.push_str(&line);
    }
    assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
    assert!(head.contains("Content-Type: text/event-stream\r\n"));
    assert!(head.contains(head_contains), "{head}");
    let mut event = String::new();
    let mut data = String::new();
    client.read_line(&mut event).unwrap();
    client.read_line(&mut data).unwrap();
    let mut blank = String::new();
    client.read_line(&mut blank).unwrap();
    assert_eq!(blank, "\n");
    (
        event.strip_prefix("event: ").unwrap().trim().to_string(),
        serde_json::from_str(data.strip_prefix("data: ").unwrap().trim()).unwrap(),
    )
}

#[test]
fn messages_create_streams_and_buffers_the_same_blocks_across_versions() {
    for header in [V2023, V2026] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        let script = || {
            engine.job(|writer| {
                writer.commit(Delta::Content(String::new())).unwrap();
                writer.commit(Delta::Reasoning("想".into())).unwrap();
                writer.commit(Delta::Content("Hi".into())).unwrap();
                writer.commit(Delta::Content(" 🌱".into())).unwrap();
                ChatEnd::Finished {
                    reason: FinishReason::Stop,
                    completion_tokens: 3,
                }
            });
        };
        let mut body = messages_body();
        body["system"] = text_blocks(&["one", " two"]);

        script();
        let mut stream = body.clone();
        stream["stream"] = json!(true);
        let response = server.raw(&messages_request(MESSAGES, &stream, header));
        let (head, payload) = split(&response, 200);
        assert!(head.contains("Content-Type: text/event-stream"));
        assert!(head.contains("request-id: req_df_"));
        let events = named_sse(payload);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[0].1["type"], "message_start");
        let message = &events[0].1["message"];
        assert_eq!(message["type"], "message");
        assert_eq!(message["role"], "assistant");
        assert_eq!(message["model"], "local-test");
        assert_eq!(message["content"], json!([]));
        assert_eq!(message["stop_reason"], Value::Null);
        assert_eq!(message["stop_sequence"], Value::Null);
        assert_eq!(
            message["usage"],
            json!({"input_tokens": FIXTURE_PROMPT_TOKENS, "output_tokens": 0})
        );
        assert!(message["id"].as_str().unwrap().starts_with("msg_df_"));
        // Locally generated reasoning carries an empty signature and no
        // signature_delta: this binding cannot claim Anthropic-signed thinking.
        assert_eq!(
            events[1].1["content_block"],
            json!({"type": "thinking", "thinking": "", "signature": ""})
        );
        assert_eq!(events[1].1["index"], 0);
        assert_eq!(
            events[2].1["delta"],
            json!({"type": "thinking_delta", "thinking": "想"})
        );
        assert_eq!(events[3].1["index"], 0);
        assert_eq!(
            events[4].1["content_block"],
            json!({"type": "text", "text": ""})
        );
        assert_eq!(events[4].1["index"], 1);
        assert_eq!(
            events[5].1,
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}})
        );
        assert_eq!(
            events[6].1,
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":" 🌱"}})
        );
        assert_eq!(events[7].1["index"], 1);
        assert_eq!(
            events[8].1,
            json!({"type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                "usage": {"output_tokens": 3}})
        );
        assert_eq!(events[9].1, json!({"type": "message_stop"}));
        assert!(!payload.contains("signature_delta"));

        script();
        let response = server.raw(&messages_request(MESSAGES, &body, header));
        let (head, payload) = split(&response, 200);
        assert!(head.contains(&format!("Content-Length: {}", payload.len())));
        assert!(head.contains("request-id: req_df_"));
        let result: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(result["type"], "message");
        assert!(result["id"].as_str().unwrap().starts_with("msg_df_"));
        assert_eq!(result["model"], "local-test");
        assert_eq!(result["role"], "assistant");
        assert_eq!(
            result["content"],
            json!([
                {"type": "thinking", "thinking": "想", "signature": ""},
                {"type": "text", "text": "Hi 🌱"},
            ])
        );
        assert_eq!(result["stop_reason"], "end_turn");
        assert_eq!(result["stop_sequence"], Value::Null);
        assert_eq!(
            result["usage"],
            json!({"input_tokens": FIXTURE_PROMPT_TOKENS, "output_tokens": 3})
        );
        assert_ne!(result["id"], message["id"]);
        assert_eq!(engine.starts.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn messages_count_matches_generation_usage_on_identical_content() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    // The goldens are the existing count candidate's independent values: 245
    // without a system turn, 259 with this system text. Each body is sent to
    // count and then to create unchanged, so both must use the same renderer.
    let user = json!([{"role": "user", "content": UNICODE_USER}]);
    let user_blocks =
        json!([{"role": "user", "content": text_blocks(&["\u{a0}aaa", " café\u{2003}"])}]);
    let cases = [
        (V2023, json!({"model": "local-test", "messages": user}), 245),
        (
            V2023,
            json!({"model": "local-test", "messages": user_blocks}),
            245,
        ),
        (
            V2026,
            json!({"model": "local-test", "system": SYSTEM_TEXT, "messages": user}),
            259,
        ),
        (
            V2026,
            json!({"model": "local-test",
                "system": text_blocks(&[" \tWrite short.", "\u{1c} "]),
                "messages": user}),
            259,
        ),
    ];
    let mut creates = 0;
    for (header, body, expected) in cases {
        let response = server.raw(&messages_request(COUNT, &body, header));
        let (_, payload) = split(&response, 200);
        assert_eq!(payload, format!(r#"{{"input_tokens":{expected}}}"#));
        // A count reserves nothing and never admits: no start yet.
        assert_eq!(engine.starts.load(Ordering::Relaxed), creates);

        let mut create = body.clone();
        create["max_tokens"] = json!(3);
        let response = server.raw(&messages_request(MESSAGES, &create, header));
        let (_, payload) = split(&response, 200);
        let result: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(result["usage"]["input_tokens"], expected, "{create}");
        assert_eq!(result["usage"]["output_tokens"], 3);
        assert_eq!(result["content"][1]["type"], "text");
        creates += 1;
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), creates);
    assert_eq!(engine.counts.load(Ordering::Relaxed), creates);
}

#[test]
fn messages_versions_gate_sampling_and_reject_unsupported_input() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    let create =
        |headers: &str, body: &Value| server.raw(&messages_request(MESSAGES, body, headers));

    // Neither version needs sampling fields.
    for header in [V2023, V2026] {
        split(&create(header, &messages_body()), 200);
    }
    // 2023 accepts an explicit greedy temperature only.
    let mut greedy = messages_body();
    greedy["temperature"] = json!(0);
    split(&create(V2023, &greedy), 200);
    for (field, value) in [
        ("temperature", json!(0.5)),
        ("top_p", json!(1)),
        ("top_k", json!(5)),
    ] {
        let mut body = messages_body();
        body[field] = value;
        provider_error(&create(V2023, &body), 400, "invalid_request_error");
        // 2026 rejects every sampling control, including greedy temperature.
        provider_error(&create(V2026, &body), 400, "invalid_request_error");
    }
    let mut greedy = messages_body();
    greedy["temperature"] = json!(0);
    provider_error(&create(V2026, &greedy), 400, "invalid_request_error");
    // A count takes no sampling field either.
    let count = json!({"model": "local-test", "temperature": 0,
        "messages": [{"role": "user", "content": "Hello?"}]});
    provider_error(
        &server.raw(&messages_request(COUNT, &count, V2023)),
        400,
        "invalid_request_error",
    );

    // Header selection precedes body handling.
    let raw = messages_request(MESSAGES, &messages_body(), "");
    provider_error(&server.raw(&raw), 400, "invalid_request_error");
    for headers in [
        "anthropic-version: 2022-06-01\r\n",
        "anthropic-version: 2023-06-01\r\nanthropic-version: 2023-06-01\r\n",
        "anthropic-version: 2023-06-01\r\nanthropic-beta: prompt-caching-2024-07-31\r\n",
    ] {
        provider_error(
            &server.raw(&messages_request(MESSAGES, &messages_body(), headers)),
            400,
            "invalid_request_error",
        );
    }
    for path in [MESSAGES, COUNT] {
        let raw = messages_request(path, &messages_body(), V2023).replace("POST ", "GET ");
        provider_error(&server.raw(&raw), 405, "invalid_request_error");
    }

    let mut unknown = messages_body();
    unknown["model"] = json!("other-model");
    provider_error(&create(V2023, &unknown), 404, "not_found_error");
    let mut unready = messages_body();
    unready["model"] = json!("unready-test");
    provider_error(&create(V2023, &unready), 503, "api_error");
    let mut missing = messages_body();
    missing.as_object_mut().unwrap().remove("max_tokens");
    provider_error(&create(V2023, &missing), 400, "invalid_request_error");

    let mut rejected = 0;
    for body in [
        json!({"model": "local-test", "max_tokens": 0, "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 4097, "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 1.5, "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": " ", "max_tokens": 3, "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 3, "system": null, "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 3, "messages": []}),
        json!({"model": "local-test", "max_tokens": 3, "messages": [{"role": "assistant", "content": "Hi"}]}),
        json!({"model": "local-test", "max_tokens": 3, "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}),
        json!({"model": "local-test", "max_tokens": 3, "messages": [
            {"role": "user", "content": "q"}, {"role": "user", "content": "q2"}]}),
        json!({"model": "local-test", "max_tokens": 3,
            "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}),
        json!({"model": "local-test", "max_tokens": 3,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}}]}]}),
        json!({"model": "local-test", "max_tokens": 3, "tools": [],
            "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 3, "stop_sequences": ["\n"],
            "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 3, "stream": null,
            "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "max_tokens": 3,
            "messages": [{"role": "user", "content": "Hello?", "name": "Alice"}]}),
    ] {
        provider_error(&create(V2023, &body), 400, "invalid_request_error");
        rejected += 1;
    }
    for body in [
        json!({"model": "local-test", "max_tokens": 3,
            "messages": [{"role": "user", "content": "Hello?"}]}),
        json!({"model": "local-test", "stream": true,
            "messages": [{"role": "user", "content": "Hello?"}]}),
    ] {
        provider_error(
            &server.raw(&messages_request(COUNT, &body, V2023)),
            400,
            "invalid_request_error",
        );
        rejected += 1;
    }
    // Only the three accepted requests plus the two engine-side preflight
    // rejections reached `start`; no schema or sampling rejection did.
    assert_eq!(engine.starts.load(Ordering::Relaxed), 5);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 0);
    println!("messages provider rejections={rejected}");
}

#[test]
fn messages_disconnect_cancels_the_stream_and_reuses_the_slot() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let gate = gate(&engine);
    let server = Fixture::new(engine);
    let mut body = messages_body();
    body["stream"] = json!(true);
    let mut client = server.begin_raw(&messages_request(MESSAGES, &body, V2023));
    let (name, first) = read_first_named_event(&mut client, "request-id: req_df_");
    assert_eq!(name, "message_start");
    assert_eq!(first["type"], "message_start");
    gate.entered.recv_timeout(WAIT).unwrap();
    // FIN while one granted step is in flight is this binding's cancellation.
    client.get_ref().shutdown(Shutdown::Write).unwrap();
    let mut tail = String::new();
    client.read_to_string(&mut tail).unwrap();
    assert!(tail.is_empty());
    gate.release.send(()).unwrap();
    assert!(gate.canceled.recv_timeout(WAIT).unwrap());

    let deadline = Instant::now() + WAIT;
    let response = loop {
        let response = server.raw(&messages_request(MESSAGES, &messages_body(), V2023));
        if !response.starts_with("HTTP/1.1 429 ") || Instant::now() >= deadline {
            break response;
        }
    };
    let (_, payload) = split(&response, 200);
    let result: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(result["type"], "message");
    assert!(!payload.contains("STALE"));
}

#[test]
fn messages_oversized_body_is_provider_shaped_before_the_engine() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    let raw = format!(
        "POST {MESSAGES} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{V2023}Content-Length: 1048577\r\n\r\n"
    );
    let error = provider_error(&server.raw(&raw), 413, "request_too_large");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("1 MiB")
    );
    // A rejected target keeps the generic envelope and no provider identifier.
    let wrong = format!(
        "POST /v1/messages/stream HTTP/1.1\r\nHost: localhost\r\n{V2023}Content-Length: 2\r\n\r\n{{}}"
    );
    let response = server.raw(&wrong);
    let (head, payload) = split(&response, 404);
    assert!(!head.contains("request-id:"));
    assert_eq!(
        serde_json::from_str::<Value>(payload).unwrap()["error"]["code"],
        "not_found"
    );
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
}

#[test]
fn messages_failure_after_start_is_an_error_event_not_a_terminal() {
    for (reason, count, content) in [(FinishReason::Stop, 1, true), (FinishReason::Stop, 0, true)] {
        for stream in [false, true] {
            let engine = Arc::new(FixtureEngine::one_credit());
            let server = Fixture::new(Arc::clone(&engine));
            engine.job(move |writer| {
                if content {
                    writer.commit(Delta::Content("Hi".into())).unwrap();
                }
                if count == 1 {
                    ChatEnd::Failed("CPU step failed".into())
                } else {
                    // A nonempty text delta rules out a zero-token completion.
                    ChatEnd::Finished {
                        reason,
                        completion_tokens: count,
                    }
                }
            });
            let mut body = messages_body();
            body["stream"] = json!(stream);
            let response = server.raw(&messages_request(MESSAGES, &body, V2023));
            if stream {
                let (_, payload) = split(&response, 200);
                let events = named_sse(payload);
                let (name, error) = events.last().unwrap();
                assert_eq!(name, "error");
                assert_eq!(error["type"], "error");
                assert_eq!(error["error"]["type"], "api_error");
                // The stream error frame carries no request_id.
                assert!(error.get("request_id").is_none());
                assert!(!payload.contains("message_stop"));
                assert!(!payload.contains("message_delta"));
                assert_eq!(engine.starts.load(Ordering::Relaxed), 1);
            } else {
                provider_error(&response, 500, "api_error");
            }
        }
    }
}

/// The five inference targets one request can address, so a binding-wide rule is
/// checked once instead of per route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Binding {
    Chat,
    Messages,
    MessagesCount,
    Responses,
    ResponsesCount,
}

impl Binding {
    const ALL: [Self; 5] = [
        Self::Chat,
        Self::Messages,
        Self::MessagesCount,
        Self::Responses,
        Self::ResponsesCount,
    ];

    fn path(self) -> &'static str {
        match self {
            Self::Chat => "/v1/chat/completions",
            Self::Messages => MESSAGES,
            Self::MessagesCount => COUNT,
            Self::Responses => RESPONSES,
            Self::ResponsesCount => RESPONSES_COUNT,
        }
    }

    /// The one version header the Messages targets require.
    fn version(self) -> &'static str {
        match self {
            Self::Messages | Self::MessagesCount => V2023,
            _ => "",
        }
    }

    fn is_count(self) -> bool {
        matches!(self, Self::MessagesCount | Self::ResponsesCount)
    }

    /// The provider-shaped identifier header this binding echoes.
    fn id_header(self) -> &'static str {
        match self {
            Self::Messages | Self::MessagesCount => "request-id: ",
            _ => "x-request-id: ",
        }
    }

    /// The identifier header the other provider shape uses, which this binding
    /// must not send.
    fn foreign_id_header(self) -> &'static str {
        match self {
            Self::Messages | Self::MessagesCount => "x-request-id: ",
            _ => "request-id: ",
        }
    }

    /// One accepted body with the fixture's prompt and output allowance.
    fn body(self, content: &str, allowance: usize) -> Value {
        match self {
            Self::Chat => json!({"model":"local-test",
                "messages":[{"role":"user","content":content}], "max_tokens":allowance}),
            Self::Messages => json!({"model":"local-test", "max_tokens":allowance,
                "messages":[{"role":"user","content":content}]}),
            Self::MessagesCount => {
                json!({"model":"local-test","messages":[{"role":"user","content":content}]})
            }
            Self::Responses => json!({"model":"local-test", "input":content,
                "max_output_tokens":allowance}),
            Self::ResponsesCount => json!({"input":content}),
        }
    }

    fn request(self, headers: &str, body: &Value) -> String {
        let json = body.to_string();
        format!(
            "POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{}{headers}Content-Length: {}\r\n\r\n{json}",
            self.path(),
            self.version(),
            json.len()
        )
    }
}

#[test]
fn mini_answer_markers_are_text_and_refused_private_frames_end_each_stream() {
    // Use a valid batch after thinking: no new journal means it never ran.
    // In thinking the same bytes are private and the missing close refuses it.
    const FRAME_BODY: &str = concat!(
        "\n<function=engine_mini_batch>\n<parameter=items>\n",
        r#"[{"id":1,"tool":"calculator","arguments":{"expression":"137*241"}}]"#,
        "\n</parameter>\n</function>\n",
    );
    let journal = std::env::temp_dir().join(format!("daflash-mini-wire-{}", std::process::id()));
    std::fs::create_dir(&journal).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(journal.clone());
    let expected = format!("<tool_call>{FRAME_BODY}</tool_call> answer");
    for binding in [Binding::Chat, Binding::Messages, Binding::Responses] {
        for after_thinking in [true, false] {
            let engine = Arc::new(FixtureEngine::one_credit());
            let dir = journal.clone();
            engine.job(move |slot| {
                crate::serving::script_mini_for_wire(slot, dir, after_thinking, FRAME_BODY)
            });
            let server = Fixture::new(engine);
            let mut body = binding.body("Hello?", 256);
            body["stream"] = json!(true);
            if matches!(binding, Binding::Chat) {
                body["stream_options"] = json!({"include_usage": true});
            }
            let response = server.raw(&binding.request("", &body));
            let (_, payload) = split(&response, 200);
            // Reduced tokenizer: one token per ordinary byte, one per control.
            let count = if after_thinking {
                12 + FRAME_BODY.len() + " answer".len()
            } else {
                9
            };
            assert!(!payload.contains("33017"));
            if !after_thinking {
                assert!(!payload.contains("137*241") && !payload.contains("<tool_call>"));
            }
            match binding {
                Binding::Chat => {
                    let mut frames = sse(payload);
                    if after_thinking {
                        assert_eq!(frames.pop(), Some("[DONE]"));
                    }
                    let frames: Vec<Value> = frames
                        .into_iter()
                        .map(|value| serde_json::from_str(value).unwrap())
                        .collect();
                    let terminal = frames.last().unwrap();
                    assert_eq!(terminal["usage"]["completion_tokens"], count);
                    assert_eq!(terminal["usage"]["prompt_tokens"], FIXTURE_PROMPT_TOKENS);
                    let content: String = frames
                        .iter()
                        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str())
                        .collect();
                    assert!(!payload.contains("\"tool_calls\""));
                    if after_thinking {
                        assert_eq!(content, expected);
                        assert_eq!(
                            frames[frames.len() - 2]["choices"][0]["finish_reason"],
                            "stop"
                        );
                        assert!(!payload.contains("\"error\""));
                    } else {
                        assert_eq!(terminal["error"]["code"], "generation_failed");
                        assert!(content.is_empty());
                        assert!(
                            !payload.contains("[DONE]")
                                && !payload.contains("\"finish_reason\":\"stop\"")
                        );
                    }
                }
                Binding::Messages => {
                    let events = named_sse(payload);
                    let (event, terminal) = events.last().unwrap();
                    let content: String = events
                        .iter()
                        .filter(|(name, _)| name == "content_block_delta")
                        .filter_map(|(_, v)| v["delta"]["text"].as_str())
                        .collect();
                    if after_thinking {
                        assert_eq!(event, "message_stop");
                        assert_eq!(content, expected);
                        assert_eq!(events[events.len() - 2].1["usage"]["output_tokens"], count);
                        assert!(!payload.contains("event: error"));
                    } else {
                        assert_eq!(event, "error");
                        assert_eq!(terminal["error"]["type"], "api_error");
                        assert_eq!(terminal["usage"]["output_tokens"], count);
                        assert_eq!(terminal["usage"]["input_tokens"], FIXTURE_PROMPT_TOKENS);
                        assert!(content.is_empty());
                        assert!(!payload.contains("event: message_stop"));
                    }
                }
                Binding::Responses => {
                    let events = named_sse(payload);
                    let (event, terminal) = events.last().unwrap();
                    assert_eq!(terminal["response"]["usage"]["output_tokens"], count);
                    assert_eq!(
                        terminal["response"]["usage"]["input_tokens"],
                        FIXTURE_PROMPT_TOKENS
                    );
                    if after_thinking {
                        assert_eq!(event, "response.completed");
                        assert_eq!(
                            terminal["response"]["output"][1]["content"][0]["text"],
                            expected
                        );
                        assert!(!payload.contains("event: response.failed"));
                    } else {
                        assert_eq!(event, "response.failed");
                        assert_eq!(terminal["response"]["error"]["code"], "server_error");
                        assert_eq!(terminal["response"]["output"].as_array().unwrap().len(), 1);
                        assert!(!payload.contains("event: response.completed"));
                    }
                }
                _ => unreachable!(),
            }
            assert_eq!(std::fs::read_dir(&journal).unwrap().count(), 0);
        }
    }
}

/// The binding's own 400 envelope: the OpenAI-shaped routes carry a code, the
/// Anthropic-shaped ones a type.
fn assert_invalid(binding: Binding, error: &Value) {
    match binding {
        Binding::Messages | Binding::MessagesCount => {
            assert_eq!(error["error"]["type"], "invalid_request_error");
        }
        _ => assert_eq!(error["error"]["code"], "invalid_request"),
    }
}

/// The identifier header on a response, if the binding sent one.
fn request_id(head: &str) -> Option<&str> {
    head.lines().find_map(|line| {
        line.strip_prefix("request-id: ")
            .or_else(|| line.strip_prefix("x-request-id: "))
    })
}

/// A rejection carries the binding's own identifier header, and the
/// Anthropic-shaped routes repeat it in the envelope while the OpenAI-shaped ones
/// keep their envelope without one.
fn assert_error_id(binding: Binding, head: &str, error: &Value) -> String {
    assert!(
        head.lines()
            .any(|line| line.starts_with(binding.id_header())),
        "{head}"
    );
    let id = request_id(head).unwrap_or_else(|| panic!("no request id in {head}"));
    assert!(id.starts_with("req_df_"), "{id}");
    match binding {
        Binding::Messages | Binding::MessagesCount => assert_eq!(error["request_id"], id),
        _ => assert!(error.get("request_id").is_none(), "{error}"),
    }
    id.to_string()
}

#[test]
fn preflight_context_and_quality_reach_every_binding() {
    let attempts = |engine: &FixtureEngine| {
        engine.starts.load(Ordering::Relaxed) + engine.counts.load(Ordering::Relaxed)
    };
    for binding in Binding::ALL {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        // No extension: the engine still receives this request's absolute ingress
        // deadline and no named quality.
        let before = Instant::now();
        split(
            &server.raw(&binding.request("", &binding.body("Hello?", 3))),
            200,
        );
        let resolved = engine.resolved().expect("the binding ran engine preflight");
        assert_eq!(resolved.quality, None);
        let deadline = resolved.deadline.expect("the binding supplies a deadline");
        assert!(
            deadline > before && deadline <= Instant::now() + Duration::from_secs(10),
            "{deadline:?}"
        );
        // An explicit lossless extension is the only accepted value, and it is the
        // same single preflight pass.
        split(
            &server.raw(
                &binding.request("X-Engine-Quality: lossless\r\n", &binding.body("Hello?", 3)),
            ),
            200,
        );
        assert_eq!(engine.resolved().unwrap().quality, Some(Quality::Lossless));

        // Unsupported, duplicated and body-named controls are rejected before the
        // engine resolves, renders or admits anything.
        let attempts_before = attempts(&engine);
        for (headers, field) in [
            ("X-Engine-Quality: performance\r\n", None),
            ("X-Engine-Quality: \r\n", None),
            (
                "X-Engine-Quality: lossless\r\nX-Engine-Quality: lossless\r\n",
                None,
            ),
            ("", Some(("quality", json!("lossless")))),
            ("", Some(("thinking_profile", json!({"base": "xhigh"})))),
            ("", Some(("adapters", json!([{"name": "swift"}])))),
        ] {
            let label = format!("{headers}{field:?}");
            let mut body = binding.body("Hello?", 3);
            if let Some((key, value)) = field {
                body[key] = value;
            }
            let response = server.raw(&binding.request(headers, &body));
            let (head, payload) = split(&response, 400);
            let error: Value = serde_json::from_str(payload).unwrap();
            assert_invalid(binding, &error);
            assert_error_id(binding, head, &error);
            assert_eq!(attempts(&engine), attempts_before, "{label}");
        }
        let admitted = if binding.is_count() { 0 } else { 2 };
        assert_eq!(engine.admits.load(Ordering::Relaxed), admitted);
    }
}

#[test]
fn binding_context_totals_admit_the_ceiling_and_reject_both_neighbours() {
    // A create reserves the rendered prompt plus the whole output allowance, so
    // the boundary sits one token either side of the ceiling.
    const CEILING: usize = FIXTURE_PROMPT_TOKENS + 3;
    for binding in [Binding::Chat, Binding::Messages, Binding::Responses] {
        let engine = Arc::new(FixtureEngine::one_credit().ceiling(CEILING));
        let server = Fixture::new(Arc::clone(&engine));
        for (allowance, status) in [(2, 200), (3, 200), (4, 400)] {
            // A committed count that matches the requested allowance exactly.
            engine.job(move |writer| {
                for _ in 0..allowance {
                    if writer.commit(Delta::Content("x".into())).is_err() {
                        return ChatEnd::Failed("canceled".into());
                    }
                }
                ChatEnd::Finished {
                    reason: FinishReason::Length,
                    completion_tokens: allowance,
                }
            });
            let raw = binding.request("", &binding.body("Hello?", allowance));
            let response = server.raw(&raw);
            let (head, payload) = split(&response, status);
            assert!(!head.contains("text/event-stream"));
            if status == 400 {
                let error: Value = serde_json::from_str(payload).unwrap();
                assert_invalid(binding, &error);
                assert_error_id(binding, head, &error);
                assert!(
                    error["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("context ceiling"),
                    "{payload}"
                );
            }
        }
        // Only the totals at or below the ceiling reached admission.
        assert_eq!(engine.admits.load(Ordering::Relaxed), 2);
    }
    // A count reserves no output: the prompt alone meets the ceiling.
    let rendered = render_text_chat(
        &text_chat_tokenizer(),
        &[Message {
            role: Role::User,
            content: "Hello?".into(),
        }],
    )
    .unwrap()
    .len();
    for binding in [Binding::MessagesCount, Binding::ResponsesCount] {
        for (ceiling, status) in [(rendered - 1, 400), (rendered, 200), (rendered + 1, 200)] {
            let engine = Arc::new(FixtureEngine::one_credit().ceiling(ceiling));
            let server = Fixture::new(Arc::clone(&engine));
            let raw = binding.request("", &binding.body("Hello?", 1));
            split(&server.raw(&raw), status);
            assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
            assert_eq!(engine.admits.load(Ordering::Relaxed), 0);
        }
    }
}

#[test]
fn recognized_routes_fix_one_request_id_per_request() {
    for binding in Binding::ALL {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        let raw = binding.request("", &binding.body("Hello?", 3));
        let response = server.raw(&raw);
        let (head, _) = split(&response, 200);
        let id = request_id(head).unwrap_or_else(|| panic!("no request id in {head}"));
        assert!(id.starts_with("req_df_"), "{id}");
        // Each binding sends only its own header: the OpenAI-shaped routes keep
        // their envelope and never impersonate the Anthropic one.
        let own = binding.id_header();
        let other = binding.foreign_id_header();
        assert!(head.lines().any(|line| line.starts_with(own)), "{head}");
        assert!(!head.lines().any(|line| line.starts_with(other)), "{head}");

        // A rejection after the target is recognized carries a fresh identifier,
        // and the envelope keeps the shape clients can already read.
        let mut body = binding.body("Hello?", 3);
        body["unsupported_field"] = json!(true);
        let response = server.raw(&binding.request("", &body));
        let (head, payload) = split(&response, 400);
        let rejected = request_id(head).expect("a rejection keeps an id");
        assert_ne!(rejected, id);
        let error: Value = serde_json::from_str(payload).unwrap();
        if matches!(binding, Binding::Messages | Binding::MessagesCount) {
            assert_eq!(error["request_id"], rejected);
        } else {
            assert!(error.get("request_id").is_none(), "{payload}");
            assert_invalid(binding, &error);
        }
    }
    // An unrecognized path is not an inference request and fixes no identifier.
    let server = Fixture::new(Arc::new(FixtureEngine::default()));
    let raw = "POST /v1/models/unknown HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
    let response = server.raw(raw);
    let (head, _) = split(&response, 404);
    assert_eq!(request_id(head), None, "{head}");
}

#[test]
fn expired_deadline_uses_the_binding_error_schema() {
    // The engine's own post-render expiry. The check itself is covered by
    // serving::coordinator's scripted-clock fixture; this proves the binding maps
    // the typed failure without parsing any message.
    for binding in Binding::ALL {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        let raw = binding.request("", &binding.body("expired", 3));
        let response = server.raw(&raw);
        let (head, payload) = split(&response, 408);
        let error: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_error_id(binding, head, &error);
        if !matches!(binding, Binding::Messages | Binding::MessagesCount) {
            assert_eq!(error["error"]["code"], "request_timeout");
        }
        assert_eq!(engine.admits.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn overloaded_slot_refuses_per_binding_and_retains_nothing() {
    for binding in [Binding::Chat, Binding::Messages, Binding::Responses] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let gate = gate(&engine);
        let server = Fixture::new(Arc::clone(&engine));
        // One streaming request holds this binding's only slot.
        let mut held_body = binding.body("Hello?", 3);
        held_body["stream"] = json!(true);
        let mut held = server.begin_raw(&binding.request("", &held_body));
        gate.entered.recv_timeout(WAIT).unwrap();

        // The refusal attempted admission, so the fixture counts a second attempt;
        // it takes no slot credit and charges no state of its own.
        let raw = binding.request("", &binding.body("Hello?", 3));
        let response = server.raw(&raw);
        let (head, payload) = split(&response, 429);
        let error: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(error["error"]["type"], "rate_limit_error", "{binding:?}");
        match binding {
            Binding::Messages => assert!(error["error"]["code"].is_null(), "{payload}"),
            _ => assert_eq!(error["error"]["code"], "slot_full"),
        }
        assert_error_id(binding, head, &error);
        assert_eq!(engine.admits.load(Ordering::Relaxed), 2);

        // Canceling the held request returns the slot; nothing from the refusal
        // remains to keep this binding out.
        held.get_ref().shutdown(Shutdown::Write).unwrap();
        let mut tail = String::new();
        held.read_to_string(&mut tail).unwrap();
        gate.release.send(()).unwrap();
        assert!(gate.canceled.recv_timeout(WAIT).unwrap());
        let deadline = Instant::now() + WAIT;
        let response = loop {
            let response = server.raw(&raw);
            if !response.starts_with("HTTP/1.1 429 ") || Instant::now() >= deadline {
                break response;
            }
        };
        let (head, _) = split(&response, 200);
        assert!(request_id(head).is_some(), "{binding:?}: {head}");
    }
}
