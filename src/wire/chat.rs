//! API-01/API-04: normalize the Chat subset and deliver committed engine events.
use super::body::{reject_extra, take_bool, take_string};
use super::http::{Connection, HttpError, start_error};
use super::pump::{self, Delivery};
use crate::request::{ChatEngine, ChatRequest, Delta, FinishReason, Message, Role};
use serde_json::{Map, Value, json};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_TOKENS: usize = 256;
const MAX_TOKENS: u64 = 4096;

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
    let result = engine.start_with(request, conn.preflight());
    if !conn.is_live() {
        return Ok(());
    }
    let generation = match result {
        Ok(generation) => generation,
        Err(error) => return conn.error(&start_error(error)),
    };
    let meta = ResponseMeta::new(model, generation.prompt_tokens);
    pump::pump(
        conn,
        generation.events,
        max_tokens,
        Output {
            meta,
            include_usage,
            buffered: (!stream).then_some(Buffered::default()),
        },
    )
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

struct Output {
    meta: ResponseMeta,
    include_usage: bool,
    /// Present for non-streaming requests only.
    buffered: Option<Buffered>,
}

#[derive(Default)]
struct Buffered {
    content: String,
    reasoning: String,
}

impl Delivery for Output {
    fn begin(&mut self, conn: &mut Connection<'_>) -> io::Result<()> {
        if self.buffered.is_none() {
            conn.start_sse()?;
            frame(
                conn,
                &self
                    .meta
                    .chunk(json!({"role":"assistant"}), None, self.include_usage),
            )?;
        }
        Ok(())
    }

    fn delta(&mut self, conn: &mut Connection<'_>, delta: Delta) -> io::Result<()> {
        match &mut self.buffered {
            None => {
                let delta = match delta {
                    Delta::Content(text) => json!({"content": text}),
                    Delta::Reasoning(text) => json!({"reasoning_content": text}),
                };
                frame(conn, &self.meta.chunk(delta, None, self.include_usage))
            }
            Some(buffered) => {
                match delta {
                    Delta::Content(text) => buffered.content.push_str(&text),
                    Delta::Reasoning(text) => buffered.reasoning.push_str(&text),
                }
                Ok(())
            }
        }
    }

    fn finish(
        self,
        conn: &mut Connection<'_>,
        reason: FinishReason,
        completion_tokens: usize,
    ) -> io::Result<()> {
        let Some(usage) = self.meta.usage(completion_tokens) else {
            return self.fail(conn, &pump::invalid_usage());
        };
        let finish = match reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        };
        match self.buffered {
            None => {
                frame(
                    conn,
                    &self.meta.chunk(json!({}), Some(finish), self.include_usage),
                )?;
                if self.include_usage {
                    frame(conn, &self.meta.chunk_with_choices(json!([]), Some(usage)))?;
                }
                conn.write(b"data: [DONE]\n\n")
            }
            Some(Buffered { content, reasoning }) => {
                let mut message = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = Value::String(reasoning);
                }
                conn.json(200, &json!({"id": self.meta.id, "object": "chat.completion", "created": self.meta.created,
                    "model": self.meta.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}))
            }
        }
    }

    fn fail(self, conn: &mut Connection<'_>, error: &HttpError) -> io::Result<()> {
        match self.buffered {
            None => frame(conn, &error.value()),
            Some(_) => conn.error(error),
        }
    }
}

fn frame(conn: &mut Connection<'_>, value: &Value) -> io::Result<()> {
    conn.write(format!("data: {value}\n\n").as_bytes())
}
