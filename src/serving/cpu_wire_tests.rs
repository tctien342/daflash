//! Reduced CPU-to-wire acceptance (API-01/04, SCH-05, SLT-03).
//!
//! Uses generated, verified GGUF tensor bytes and real scalar CPU steps. Does
//! not exercise production pack identity/schema, startup canary, pinned tokenizer
//! metadata, or chat-template rendering and its special IDs.
use super::{PREFILL_QUANTUM, generate_after_bind, session::reduced::ReducedAdmission};
use crate::{
    cpu::{
        charged_session_tests::bind_reduced,
        tests::{fixture_config, fixture_weights},
    },
    loader::VerifiedShard,
    model::{Attention, QfnConfig, QfnTokenizer},
    profiles::{OperatorPolicy, RopeScale, RouteCapabilities},
    request::{ChatEnd, ChatEngine, ChatRequest, Delta, Generation, Role, StartError},
    scheduler::CpuByteBudget,
    slots::{SlotPool, SubmitError},
    wire::Server,
};
use serde_json::{Value, json};
use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod fin;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod survivors;

const WAIT: Duration = Duration::from_secs(5);
const MODEL: &str = "reduced-cpu";
const CODEBOOK: [u8; 3] = *b"ABC";
// The final C changes the greedy winner after the 32-ID chunk. Consuming the
// first generated ID changes it again, so stale logits cannot pass by accident.
const PROMPT: &str = "ACACACACACACACACACACACACACACACAAC";
const PROMPT_TOKENS: usize = 33;
const OUTPUT_TOKENS: usize = 2;
const CONTEXT: usize = PROMPT_TOKENS + OUTPUT_TOKENS;

fn config() -> QfnConfig {
    let mut cfg = fixture_config();
    cfg.context_length = CONTEXT as u64;
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 3,
    };
    cfg.qsa.indexer_top_k = 3;
    cfg
}

/// Only preflight is adapted: ordinary text with the byte fixture instead of the
/// pinned chat template, and ReducedAdmission instead of a validated QfnPack.
struct FixtureChat {
    cfg: QfnConfig,
    shard: Arc<VerifiedShard>,
    tok: Arc<QfnTokenizer>,
    policy: OperatorPolicy,
    budget: CpuByteBudget,
    pool: SlotPool<Delta, ChatEnd>,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    prefill_observer: std::sync::Mutex<Option<fin::PrefillObserver>>,
}

impl FixtureChat {
    fn new(cap: usize, slot_cap: usize) -> Self {
        let cfg = config();
        let shard = Arc::new(fixture_weights(&cfg));
        Self {
            cfg,
            shard,
            tok: Arc::new(QfnTokenizer::for_reduced_cpu(CODEBOOK)),
            policy: OperatorPolicy::new(
                MODEL,
                CONTEXT,
                RouteCapabilities {
                    base_context_limit: CONTEXT,
                    rope_scales: vec![RopeScale::X1],
                    qualified_aliases: vec![],
                },
            )
            .unwrap(),
            budget: CpuByteBudget::new(cap),
            pool: SlotPool::new(slot_cap, 2),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            prefill_observer: Default::default(),
        }
    }
}

impl ChatEngine for FixtureChat {
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
        let profile = self
            .policy
            .resolve(&request.model, request.context_limit, None)
            .map_err(super::start_error)?;
        let [user] = request.messages.as_slice() else {
            return Err(StartError::Invalid(
                "fixture accepts one user message".into(),
            ));
        };
        if user.role != Role::User {
            return Err(StartError::Invalid(
                "fixture accepts one user message".into(),
            ));
        }
        let prompt = self
            .tok
            .encode(&user.content)
            .map_err(StartError::Invalid)?;
        if prompt
            .iter()
            .any(|&id| u64::from(id) >= self.cfg.vocab_size)
        {
            return Err(StartError::Invalid(
                "text outside reduced vocabulary".into(),
            ));
        }
        let prompt_tokens = prompt.len();
        profile
            .check_budget(prompt_tokens, request.max_tokens)
            .map_err(super::start_error)?;
        let admission = ReducedAdmission::reserve(self.cfg, Arc::clone(&self.shard), &self.budget)
            .map_err(|err| StartError::Unavailable(err.to_string()))?;
        let tok = Arc::clone(&self.tok);
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let observe_prefill = self.prefill_observer.lock().unwrap().take();
        let events = self
            .pool
            .try_submit(move |slot| {
                let run = || {
                    let cpu = slot
                        .step(|| admission.bind())
                        .map_err(|err| err.to_string())?
                        .map_err(|err| err.to_string())?;
                    #[cfg(any(target_os = "macos", target_os = "linux"))]
                    if let Some(observe) = observe_prefill {
                        super::prefill::observe_steps(observe);
                    }
                    generate_after_bind(cpu, &tok, prompt, request.max_tokens, slot)
                };
                run().unwrap_or_else(ChatEnd::Failed)
            })
            .map_err(|err| match err {
                SubmitError::Full => StartError::Full,
                SubmitError::Spawn(err) => StartError::Unavailable(err.to_string()),
            })?;
        Ok(Generation {
            prompt_tokens,
            events,
        })
    }
}

struct Reference {
    prompt_tokens: usize,
    ids: [usize; OUTPUT_TOKENS],
    winner_before_final_id: Option<usize>,
    first_output_peak: usize,
    second_output_cost: usize,
}

impl Reference {
    fn run() -> Self {
        let reference = Self::for_prompt(PROMPT);
        assert_eq!(reference.prompt_tokens, PROMPT_TOKENS);
        assert_ne!(
            reference.winner_before_final_id,
            Some(reference.ids[0]),
            "last prompt ID must matter"
        );
        assert_ne!(
            reference.ids[0], reference.ids[1],
            "fixture must distinguish the two decode steps"
        );
        reference
    }

    fn for_prompt(prompt: &str) -> Self {
        // A fresh mapped shard and direct CPU, no slot, charge, cursor or serving code.
        let cfg = config();
        let shard = fixture_weights(&cfg);
        let mut cpu = bind_reduced(&cfg, &shard).unwrap();
        let prompt_tokens = prompt.len();
        assert!(prompt_tokens > 0);
        let mut logits = Vec::new();
        let mut peak = 0;
        let mut winner_before_final_id = None;
        for (position, byte) in prompt.bytes().enumerate() {
            if position > 0 && position == prompt_tokens - 1 {
                winner_before_final_id = Some(unique_winner(&logits));
            }
            let id = CODEBOOK.iter().position(|&b| b == byte).unwrap();
            peak = peak.max(cpu.next_step_state_bytes().unwrap());
            logits = cpu.step(id as u32).unwrap();
        }
        let mut ids = [0; OUTPUT_TOKENS];
        let mut costs = [0; OUTPUT_TOKENS];
        for (id, cost) in ids.iter_mut().zip(&mut costs) {
            *cost = cpu.next_step_state_bytes().unwrap();
            *id = unique_winner(&logits);
            logits = cpu.step(*id as u32).unwrap();
        }
        assert_eq!(cpu.position(), (prompt_tokens + OUTPUT_TOKENS) as u64);
        Self {
            prompt_tokens,
            ids,
            winner_before_final_id,
            first_output_peak: peak.max(costs[0]),
            second_output_cost: costs[1],
        }
    }

    // Independent, injective mapping over all three possible CPU IDs; neither
    // the fixture tokenizer nor serving is used to compute expected wire text.
    fn token_text(&self) -> [String; OUTPUT_TOKENS] {
        self.ids.map(|id| char::from(CODEBOOK[id]).to_string())
    }
}

fn unique_winner(logits: &[f32]) -> usize {
    assert_eq!(logits.len(), CODEBOOK.len());
    assert!(logits.iter().all(|v| v.is_finite()));
    (0..logits.len())
        .find(|&i| {
            logits
                .iter()
                .enumerate()
                .all(|(j, &other)| i == j || logits[i] > other)
        })
        .expect("fixture must have a unique greedy winner")
}

fn with_server<T>(engine: Arc<FixtureChat>, run: impl FnOnce(SocketAddr) -> T) -> T {
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let server = Server::bind("127.0.0.1:0".parse().unwrap(), engine).unwrap();
    let addr = server.local_addr().unwrap();
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let shutdown = StopOnDrop(&stop);
        let worker = scope.spawn(|| server.serve(&stop));
        let result = run(addr);
        drop(shutdown);
        worker.join().unwrap().unwrap();
        result
    })
}

fn begin_post(addr: SocketAddr, prompt: &str, stream: bool) -> io::Result<TcpStream> {
    let mut body = json!({
        "model": MODEL, "messages": [{"role":"user", "content": prompt}],
        "context_limit": prompt.len() + OUTPUT_TOKENS,
        "max_completion_tokens": OUTPUT_TOKENS, "temperature": 0, "stream": stream,
    });
    if stream {
        body["stream_options"] = json!({"include_usage": true});
    }
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.to_string().len(),
    );
    let mut socket = TcpStream::connect_timeout(&addr, WAIT)?;
    socket.set_write_timeout(Some(WAIT))?;
    socket.set_read_timeout(Some(WAIT))?;
    socket.write_all(request.as_bytes())?;
    Ok(socket)
}

fn read_post(addr: SocketAddr, prompt: &str, stream: bool) -> String {
    read_response(begin_post(addr, prompt, stream).unwrap())
}

fn read_response(mut socket: TcpStream) -> String {
    // Leave the write side open so EOF comes from the server's response close.
    let mut response = String::new();
    socket.read_to_string(&mut response).unwrap();
    response
}

fn post(cap: usize, stream: bool, expected_status: &str) -> String {
    let engine = Arc::new(FixtureChat::new(cap, 1));
    let response = with_server(Arc::clone(&engine), |addr| read_post(addr, PROMPT, stream));
    // The slot worker destroys the charged CPU before emitting the terminal.
    assert_eq!(engine.budget.used_bytes(), 0);
    response_body(&response, expected_status, stream).to_owned()
}

fn assert_headers(head: &str, expected_status: &str, content_type: &str) {
    let mut headers = head.split("\r\n");
    assert_eq!(headers.next(), Some(expected_status), "{head}");
    let headers: Vec<_> = headers.collect();
    assert!(headers.contains(&"Connection: close"));
    assert!(headers.contains(&content_type));
}

fn response_body<'a>(response: &'a str, expected_status: &str, sse: bool) -> &'a str {
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    if sse {
        assert_headers(head, expected_status, "Content-Type: text/event-stream");
    } else {
        assert_headers(head, expected_status, "Content-Type: application/json");
        let length = format!("Content-Length: {}", body.len());
        assert!(head.split("\r\n").any(|line| line == length));
    }
    body
}

fn sse_frames(body: &str) -> Vec<&str> {
    body.strip_suffix("\n\n")
        .unwrap()
        .split("\n\n")
        .map(|frame| frame.strip_prefix("data: ").unwrap())
        .collect()
}

fn assert_chunk(frame: &str, id: &str, delta: Value, finish: Value) {
    let chunk: Value = serde_json::from_str(frame).unwrap();
    assert_eq!(chunk["id"], id);
    assert_eq!(chunk["object"], "chat.completion.chunk");
    assert_eq!(chunk["model"], MODEL);
    assert_eq!(
        chunk["choices"],
        json!([{ "index": 0, "delta": delta, "finish_reason": finish }])
    );
    assert_eq!(chunk.get("usage"), Some(&Value::Null));
}

fn assert_role(frame: &str) -> String {
    let role: Value = serde_json::from_str(frame).unwrap();
    let id = role["id"].as_str().unwrap();
    assert!(!id.is_empty());
    assert_chunk(frame, id, json!({"role": "assistant"}), Value::Null);
    id.to_owned()
}

fn expected_usage(prompt_tokens: usize) -> Value {
    json!({"prompt_tokens": prompt_tokens, "completion_tokens": OUTPUT_TOKENS,
           "total_tokens": prompt_tokens + OUTPUT_TOKENS,
           "prompt_tokens_details": {"cached_tokens": 0}})
}

fn assert_success_stream(body: &str, reference: &Reference) -> String {
    let [first, second] = reference.token_text();
    let frames = sse_frames(body);
    let [role, token1, token2, finish, accounting, done] = frames.as_slice() else {
        panic!("wrong stream shape: {body}");
    };
    let id = assert_role(role);
    assert_chunk(
        token1,
        &id,
        json!({"reasoning_content": first}),
        Value::Null,
    );
    assert_chunk(
        token2,
        &id,
        json!({"reasoning_content": second}),
        Value::Null,
    );
    assert_chunk(finish, &id, json!({}), json!("length"));
    let accounting: Value = serde_json::from_str(accounting).unwrap();
    assert_eq!(accounting["id"], id);
    assert_eq!(accounting["object"], "chat.completion.chunk");
    assert_eq!(accounting["model"], MODEL);
    assert_eq!(accounting["choices"], json!([]));
    assert_eq!(accounting["usage"], expected_usage(reference.prompt_tokens));
    assert_eq!(*done, "[DONE]");
    id
}

#[test]
fn same_real_decode_in_stream_and_buffered_post() {
    // 33 real IDs require a pending 32-ID production chunk plus a final ID.
    assert_eq!(PREFILL_QUANTUM.get(), 32);
    let reference = Reference::run();
    let [first, second] = reference.token_text();
    eprintln!(
        "reference IDs {:?}, text {first}{second}, peaks {} / {}",
        reference.ids, reference.first_output_peak, reference.second_output_cost
    );
    let cap = reference
        .second_output_cost
        .max(reference.first_output_peak);
    assert_success_stream(&post(cap, true, "HTTP/1.1 200 OK"), &reference);

    let body = post(cap, false, "HTTP/1.1 200 OK");
    let response: Value = serde_json::from_str(&body).unwrap();
    assert!(!response["id"].as_str().unwrap().is_empty());
    assert_eq!(response["object"], "chat.completion");
    assert_eq!(response["model"], MODEL);
    assert_eq!(
        response["choices"],
        json!([{"index":0, "message": {"role":"assistant", "content":"", "reasoning_content": first + &second}, "finish_reason":"length"}])
    );
    assert_eq!(response["usage"], expected_usage(reference.prompt_tokens));
}

#[test]
fn second_materialization_growth_denied_after_first_commit() {
    let reference = Reference::run();
    let cap = reference.first_output_peak;
    let required = reference.second_output_cost;
    assert!(
        required > cap,
        "fixture must deny growth on the second output step"
    );
    let [first, _] = reference.token_text();
    let message = format!(
        "CPU step requires {required} sequence-state bytes, exceeding the engine limit of {cap}"
    );
    let error =
        json!({"error": {"message": message, "type": "server_error", "code": "generation_failed"}});

    let body = post(cap, true, "HTTP/1.1 200 OK");
    let frames = sse_frames(&body);
    let [role, token1, failure] = frames.as_slice() else {
        panic!("expected role, one committed token, and failure at EOF: {body}");
    };
    let role_json: Value = serde_json::from_str(role).unwrap();
    let id = role_json["id"].as_str().unwrap();
    assert_chunk(role, id, json!({"role": "assistant"}), Value::Null);
    assert_chunk(token1, id, json!({"reasoning_content": first}), Value::Null);
    assert_eq!(serde_json::from_str::<Value>(failure).unwrap(), error);
    let body = post(cap, false, "HTTP/1.1 500 Internal Server Error");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap(), error);
}
