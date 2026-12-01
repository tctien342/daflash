//! API-01/API-04 socket fixtures using the real slot pool and a test-only engine.
use super::{Binding, BoundChat, Server, responses_count::SelectedTextCount};
use crate::request::{
    ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, Role, StartError,
};
use crate::slots::{SlotPool, SlotWriter, SubmitError};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(3);
type Job = Box<dyn FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send>;

#[derive(Default)]
struct FixtureEngine {
    starts: AtomicUsize,
    next_job: Mutex<Option<Job>>,
    pool: SlotPool<Delta, ChatEnd>,
}

impl FixtureEngine {
    fn one_credit() -> Self {
        Self {
            pool: SlotPool::new(1, 1),
            ..Self::default()
        }
    }

    fn job(&self, job: impl FnOnce(&mut SlotWriter<Delta, ChatEnd>) -> ChatEnd + Send + 'static) {
        *self.next_job.lock().unwrap() = Some(Box::new(job));
    }
}

impl ChatEngine for FixtureEngine {
    fn start(&self, req: ChatRequest) -> Result<Generation, StartError> {
        self.starts.fetch_add(1, Ordering::Relaxed);
        match req.model.as_str() {
            "local-test" => {}
            "unready-test" => return Err(StartError::Unavailable("model not loaded".into())),
            _ => return Err(StartError::UnknownModel),
        }
        if req.messages.last().unwrap().content != "Hello?" {
            return Err(StartError::Invalid(
                "prompt rejected during preflight".into(),
            ));
        }
        assert_eq!(req.messages.last().unwrap().role, Role::User);
        // Real profile policy, scripted prompt count and token source.
        let policy = crate::profiles::OperatorPolicy::new(
            "local-test",
            1024,
            crate::profiles::RouteCapabilities {
                base_context_limit: 1024,
                rope_scales: vec![crate::profiles::RopeScale::X1],
                qualified_aliases: vec![],
            },
        )
        .unwrap();
        let plan = policy
            .resolve(&req.model, req.context_limit, None)
            .map_err(|e| StartError::Invalid(e.to_string()))?;
        plan.check_budget(54, req.max_tokens)
            .map_err(|e| StartError::Invalid(e.to_string()))?;
        let mut next = self.next_job.lock().unwrap();
        let events = self
            .pool
            .try_submit(move_job(next.take(), req.max_tokens))
            .map_err(|e| match e {
                SubmitError::Full => StartError::Full,
                _ => StartError::Unavailable(e.to_string()),
            })?;
        // The model-side oracle counts 54 for the pinned `Hello?` prompt. This
        // fixture verifies pass-through, not the renderer or numerical backend.
        Ok(Generation {
            prompt_tokens: 54,
            events,
        })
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
        let mut socket = self.socket();
        socket.write_all(request(body, "").as_bytes()).unwrap();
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
            raw.replace("POST /v1/chat/completions", "GET /v1/models"),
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

#[test]
fn responses_input_tokens_is_explicit_bounded_and_no_admission() {
    use crate::{model::text_chat_tokenizer, serving::MODEL};

    struct StartSpy(AtomicUsize);
    impl ChatEngine for StartSpy {
        fn start(&self, _req: ChatRequest) -> Result<Generation, StartError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(StartError::Unavailable("unexpected Chat start".into()))
        }
    }

    const PATH: &str = "/v1/responses/input_tokens";
    const TEXT: &str = r#"{"input":" \taaa\n"}"#;
    const GOLDEN: &str = r#"{"object":"response.input_tokens","input_tokens":239}"#;
    fn count_request(body: &str) -> String {
        format!(
            "POST {PATH} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }
    fn json_response(response: &str, status: u16) -> &str {
        let (head, payload) = split(response, status);
        assert!(head.lines().any(|line| line == "Content-Type: application/json"));
        assert!(head.lines().any(|line| line == "Cache-Control: no-store"));
        assert!(head.lines().any(|line| line == "Connection: close"));
        let length = format!("Content-Length: {}", payload.len());
        assert!(head.lines().any(|line| line == length));
        assert_eq!(head.lines().any(|line| line == "Allow: POST"), status == 405);
        payload
    }
    fn reject(server: &Fixture, raw: &str, status: u16, code: &str) {
        let response = server.raw(raw);
        let error: Value = serde_json::from_str(json_response(&response, status)).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error", "{raw:.180}");
        assert_eq!(error["error"]["code"], code, "{raw:.180}");
        assert!(error.get("input_tokens").is_none());
        assert!(error.get("object").is_none());
    }

    let spy = Arc::new(StartSpy(AtomicUsize::new(0)));
    let chat = Server::bind("127.0.0.1:0".parse().unwrap(), spy.clone()).unwrap();
    let mut chat = Fixture::spawn(chat.local_addr().unwrap(), move |stop| chat.serve(stop));

    let selected = Arc::new(SelectedTextCount::new(MODEL, text_chat_tokenizer()));
    let bound = BoundChat::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let context = Arc::clone(&selected);
    let mut count = Fixture::spawn(bound.local_addr().unwrap(), move |stop| {
        bound.serve_bound(Binding::Count(&context), stop)
    });

    let raw = count_request(TEXT);
    // Both requests are complete and valid for the other route. Isolation is
    // proved by not_found, not by a schema failure from the wrong handler.
    reject(&chat, &raw, 404, "not_found");
    let valid_chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello?"}]});
    reject(&count, &request(&valid_chat, ""), 404, "not_found");
    assert_eq!(spy.0.load(Ordering::SeqCst), 0);
    assert_eq!(selected.counts(), (0, 0));

    let mut rejected_heads = 0;
    for target in [
        "/v1/responses",
        "/v1/responses/input_tokens?x=1",
        "/v1/responses/input_tokens/",
        "/v1/messages/count_tokens",
    ] {
        reject(&count, &raw.replace(PATH, target), 404, "not_found");
        assert_eq!(selected.counts(), (0, 0), "{target}");
        rejected_heads += 1;
    }
    for (request, status, code) in [
        (
            "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n".to_owned(),
            404,
            "not_found",
        ),
        (
            format!("GET {PATH} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            405,
            "method_not_allowed",
        ),
        (
            raw.replace(PATH, "/v1/responses")
                .replace("Host: localhost", "Host: example.invalid"),
            403,
            "invalid_host",
        ),
        (
            raw.replace(PATH, "/v1/responses")
                .replace("Host: localhost", "Host: localhost\r\nOrigin: http://localhost"),
            403,
            "unsupported_origin",
        ),
        (raw.replace("Content-Length:", "X-Length:"), 411, "length_required"),
        (
            format!("POST {PATH} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 1048577\r\n\r\n"),
            413,
            "body_too_large",
        ),
    ] {
        reject(&count, &request, status, code);
        assert_eq!(selected.counts(), (0, 0), "{request:.180}");
        rejected_heads += 1;
    }

    let rejected_bodies = [
        (
            r#"{"input":[{"role":"user","content":[{"type":"input_text","text":"aaa"}]}]}"#,
            400,
            "invalid_request",
        ),
        (r#"[null,"aaa"]"#, 400, "invalid_request"),
        (r#"{"input":"aaa","input":"aaa"}"#, 400, "invalid_request"),
        (
            r#"{"model":null,"model":"qwen3.8-flash-next","input":"aaa"}"#,
            400,
            "invalid_request",
        ),
        (r#"{"model":17,"input":"aaa"}"#, 400, "invalid_request"),
        (r#"{"input":"aaa","routing":"other"}"#, 400, "invalid_request"),
        (r#"{"input":"aaa","stream":true}"#, 400, "invalid_request"),
        (r#"{"input":"aaa","context_limit":1024}"#, 400, "invalid_request"),
        (r#"{"model":"other","input":"aaa"}"#, 404, "model_not_found"),
        (r#"{"model":"qwen3.8-flash-next-256k","input":"aaa"}"#, 404, "model_not_found"),
        (r#"{"model":"qwen3.8-flash-next-512k","input":"aaa"}"#, 404, "model_not_found"),
        (r#"{"model":"qwen3.8-flash-next-1M","input":"aaa"}"#, 404, "model_not_found"),
    ];
    for (i, (body, status, code)) in rejected_bodies.iter().copied().enumerate() {
        reject(&count, &count_request(body), status, code);
        assert_eq!(selected.counts(), (i + 1, 0), "{body}");
    }

    let exact = format!(r#"{{"model":"{MODEL}","input":" \taaa\n"}}"#);
    let accepted = [
        raw,
        count_request(" \t\r\n{\"model\":null,\"input\":\" \\taaa\\n\"}"),
        count_request(&exact),
    ];
    for (i, request) in accepted.iter().enumerate() {
        assert_eq!(json_response(&count.raw(request), 200), GOLDEN);
        assert_eq!(selected.counts(), (rejected_bodies.len() + i + 1, i + 1));
    }

    // serve returns only after all its connection workers have been reaped.
    chat.stop();
    count.stop();
    assert_eq!(spy.0.load(Ordering::SeqCst), 0);
    assert_eq!(
        selected.counts(),
        (rejected_bodies.len() + accepted.len(), accepted.len())
    );
    println!(
        "joined both listeners; opposite-route rejects=2, HTTP rejects={rejected_heads}, body rejects={}, count entries={}, renders={}, Chat starts=0",
        rejected_bodies.len(),
        selected.counts().0,
        selected.counts().1
    );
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
