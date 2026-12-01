//! API-01/API-04: normalize the Chat subset and deliver committed engine events.
use super::http::{Connection, HttpError, POLL};
use crate::request::{
    ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Message, Role, StartError,
};
use crate::slots::SlotEvent;
use serde_json::{Map, Value, json};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_TOKENS: usize = 256;
const MAX_TOKENS: u64 = 4096;
const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const GENERATION_BUDGET: Duration = Duration::from_secs(30 * 60);

pub(super) struct Chat {
    request: ChatRequest,
    stream: bool,
    include_usage: bool,
}

pub(super) fn decode(body: &[u8]) -> Result<Chat, HttpError> {
    let mut body: Map<String, Value> = serde_json::from_slice(body)
        .map_err(|_| HttpError::invalid("expected a valid JSON object"))?;
    let model = take_string(&mut body, "model")?;
    if model.trim().is_empty() || model.len() > 256 {
        return Err(HttpError::invalid(
            "model must be nonblank and at most 256 bytes",
        ));
    }
    let messages = match body.remove("messages") {
        Some(Value::Array(messages)) if (1..=2).contains(&messages.len()) => messages,
        _ => {
            return Err(HttpError::invalid(
                "messages must contain one user, optionally preceded by one system message",
            ));
        }
    };
    let count = messages.len();
    let mut parsed = Vec::with_capacity(count);
    for (i, message) in messages.into_iter().enumerate() {
        let Value::Object(mut message) = message else {
            return Err(HttpError::invalid("each message must be an object"));
        };
        let role = take_string(&mut message, "role")?;
        let role = match (i + 1 == count, role.as_str()) {
            (true, "user") => Role::User,
            (false, "system") => Role::System,
            _ => {
                return Err(HttpError::invalid(
                    "only [user] or [system, user] is supported",
                ));
            }
        };
        let content = take_string(&mut message, "content")?;
        reject_extra(&message, "message")?;
        parsed.push(Message { role, content });
    }
    let context_limit = body
        .remove("context_limit")
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| HttpError::invalid("context_limit must be a positive integer"))
        })
        .transpose()?;
    let max_tokens = match (
        body.remove("max_tokens"),
        body.remove("max_completion_tokens"),
    ) {
        (Some(_), Some(_)) => {
            return Err(HttpError::invalid(
                "use only one of max_tokens and max_completion_tokens",
            ));
        }
        (Some(raw), None) | (None, Some(raw)) => raw
            .as_u64()
            .filter(|n| (1..=MAX_TOKENS).contains(n))
            .ok_or_else(|| {
                HttpError::invalid("the output token limit must be an integer from 1 to 4096")
            })? as usize,
        (None, None) => DEFAULT_MAX_TOKENS,
    };
    if body
        .remove("temperature")
        .is_some_and(|temp| temp.as_f64() != Some(0.0))
    {
        return Err(HttpError::invalid(
            "only temperature=0 (greedy) is supported",
        ));
    }
    let stream = take_bool(&mut body, "stream")?;
    let include_usage = match body.remove("stream_options") {
        None => false,
        Some(Value::Object(mut options)) if stream => {
            let include = take_bool(&mut options, "include_usage")?;
            reject_extra(&options, "stream_options")?;
            include
        }
        Some(_) => {
            return Err(HttpError::invalid(
                "stream_options must be an object and requires stream=true",
            ));
        }
    };
    reject_extra(&body, "Chat")?;
    Ok(Chat {
        request: ChatRequest {
            model,
            messages: parsed,
            max_tokens,
            context_limit,
        },
        stream,
        include_usage,
    })
}

fn take_string(map: &mut Map<String, Value>, key: &str) -> Result<String, HttpError> {
    match map.remove(key) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(HttpError::invalid(format!("{key} must be a string"))),
    }
}

fn take_bool(map: &mut Map<String, Value>, key: &str) -> Result<bool, HttpError> {
    match map.remove(key) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(value),
        _ => Err(HttpError::invalid(format!("{key} must be a boolean"))),
    }
}

fn reject_extra(map: &Map<String, Value>, context: &str) -> Result<(), HttpError> {
    if let Some(key) = map.keys().next() {
        // Do not echo arbitrarily large client-provided field names into a response.
        let key: String = key.chars().take(64).collect();
        return Err(HttpError::invalid(format!(
            "unsupported {context} field {key:?}"
        )));
    }
    Ok(())
}

pub(super) fn complete(
    conn: &mut Connection<'_>,
    engine: &dyn ChatEngine,
    chat: Chat,
) -> io::Result<()> {
    let Chat {
        request,
        stream,
        include_usage,
    } = chat;
    let model = request.model.clone();
    let max_tokens = request.max_tokens;
    let result = engine.start(request);
    if !conn.is_live() {
        return Ok(());
    }
    let generation = match result {
        Ok(generation) => generation,
        Err(error) => return conn.error(&start_error(error)),
    };
    let mut events = generation.events;
    let meta = ResponseMeta::new(model, generation.prompt_tokens);
    let mut output = if stream {
        conn.start_sse()?;
        frame(
            conn,
            &meta.chunk(json!({"role":"assistant"}), None, include_usage),
        )?;
        Output::Stream { include_usage }
    } else {
        Output::Buffered {
            content: String::new(),
            reasoning: String::new(),
        }
    };
    let deadline = Instant::now() + GENERATION_BUDGET;
    let mut bytes = 0usize;
    loop {
        if !conn.is_live() {
            return Ok(());
        }
        let time_left = deadline.saturating_duration_since(Instant::now());
        if time_left.is_zero() {
            drop(events);
            return output.fail(
                conn,
                &HttpError::new(
                    504,
                    "engine did not finish within the generation deadline",
                    "generation_timeout",
                ),
            );
        }
        let event = match events.recv_timeout(time_left.min(POLL)) {
            Ok(event) => event,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                drop(events);
                return output.fail(
                    conn,
                    &HttpError::new(
                        500,
                        "engine closed without a terminal event",
                        "missing_terminal",
                    ),
                );
            }
        };
        if !conn.is_live() {
            return Ok(());
        }
        match event {
            SlotEvent::Delta(delta) => {
                bytes = bytes.saturating_add(delta_text(&delta).len());
                if bytes > MAX_OUTPUT_BYTES {
                    drop(events);
                    return output.fail(
                        conn,
                        &HttpError::new(
                            500,
                            "engine output exceeds the 8 MiB wire limit",
                            "output_too_large",
                        ),
                    );
                }
                output.deliver(conn, &meta, delta)?;
                events.ack();
            }
            SlotEvent::End(end) => {
                match end {
                    ChatEnd::Finished {
                        reason,
                        completion_tokens,
                    } => {
                        let count_matches_finish = match reason {
                            FinishReason::Length => completion_tokens == max_tokens,
                            FinishReason::Stop => completion_tokens <= max_tokens,
                        };
                        let Some(usage) = meta.usage(completion_tokens).filter(|_| {
                            count_matches_finish && (bytes == 0 || completion_tokens != 0)
                        }) else {
                            drop(events);
                            return output.fail(
                                conn,
                                &HttpError::new(
                                    500,
                                    "engine returned invalid token counts",
                                    "invalid_usage",
                                ),
                            );
                        };
                        output.finish(conn, &meta, reason, usage)?;
                    }
                    ChatEnd::Failed(message) => {
                        output.fail(conn, &HttpError::new(500, message, "generation_failed"))?;
                    }
                }
                events.ack();
                return Ok(());
            }
        }
    }
}

fn start_error(error: StartError) -> HttpError {
    match error {
        StartError::Invalid(message) => HttpError::invalid(message),
        StartError::UnknownModel => HttpError::new(404, "unknown model", "model_not_found"),
        StartError::StateTooLarge(msg) => HttpError::new(400, msg, "state_capacity_exceeded"),
        StartError::StateBusy(msg) => HttpError::new(429, msg, "state_capacity_busy"),
        StartError::Full => HttpError::new(429, "the inference slot is busy", "slot_full"),
        StartError::Unavailable(message) => HttpError::new(503, message, "model_unavailable"),
    }
}

fn delta_text(delta: &Delta) -> &str {
    match delta {
        Delta::Content(text) | Delta::Reasoning(text) => text,
    }
}

struct ResponseMeta {
    id: String,
    model: String,
    created: u64,
    prompt_tokens: usize,
}

impl ResponseMeta {
    fn new(model: String, prompt_tokens: usize) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let since_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let id = format!("chatcmpl-df-{:x}-{seq:x}", since_epoch.as_nanos());
        Self {
            id,
            model,
            created: since_epoch.as_secs(),
            prompt_tokens,
        }
    }

    fn usage(&self, completion: usize) -> Option<Value> {
        Some(
            json!({"prompt_tokens": self.prompt_tokens, "completion_tokens": completion,
            "total_tokens": self.prompt_tokens.checked_add(completion)?,
            "prompt_tokens_details": {"cached_tokens": 0}}),
        )
    }

    fn chunk(&self, delta: Value, finish: Option<&str>, include_usage: bool) -> Value {
        self.chunk_with_choices(
            json!([{"index": 0, "delta": delta, "finish_reason": finish}]),
            include_usage.then_some(Value::Null),
        )
    }

    fn chunk_with_choices(&self, choices: Value, usage: Option<Value>) -> Value {
        let mut chunk = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created,
            "model": self.model, "choices": choices});
        if let Some(usage) = usage {
            chunk["usage"] = usage;
        }
        chunk
    }
}

enum Output {
    Stream { include_usage: bool },
    Buffered { content: String, reasoning: String },
}

impl Output {
    fn deliver(
        &mut self,
        conn: &mut Connection<'_>,
        meta: &ResponseMeta,
        delta: Delta,
    ) -> io::Result<()> {
        match self {
            Self::Stream { include_usage } => {
                let delta = match delta {
                    Delta::Content(text) => json!({"content": text}),
                    Delta::Reasoning(text) => json!({"reasoning_content": text}),
                };
                frame(conn, &meta.chunk(delta, None, *include_usage))
            }
            Self::Buffered { content, reasoning } => {
                match delta {
                    Delta::Content(text) => content.push_str(&text),
                    Delta::Reasoning(text) => reasoning.push_str(&text),
                }
                Ok(())
            }
        }
    }

    fn finish(
        self,
        conn: &mut Connection<'_>,
        meta: &ResponseMeta,
        reason: FinishReason,
        usage: Value,
    ) -> io::Result<()> {
        let finish = match reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        };
        match self {
            Self::Stream { include_usage } => {
                frame(conn, &meta.chunk(json!({}), Some(finish), include_usage))?;
                if include_usage {
                    frame(conn, &meta.chunk_with_choices(json!([]), Some(usage)))?;
                }
                conn.write(b"data: [DONE]\n\n")
            }
            Self::Buffered { content, reasoning } => {
                let mut message = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = Value::String(reasoning);
                }
                conn.json(200, &json!({"id": meta.id, "object": "chat.completion", "created": meta.created,
                    "model": meta.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}))
            }
        }
    }

    fn fail(self, conn: &mut Connection<'_>, error: &HttpError) -> io::Result<()> {
        match self {
            Self::Stream { .. } => frame(conn, &error.value()),
            Self::Buffered { .. } => conn.error(error),
        }
    }
}

fn frame(conn: &mut Connection<'_>, value: &Value) -> io::Result<()> {
    conn.write(format!("data: {value}\n\n").as_bytes())
}
