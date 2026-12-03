//! API-03/API-04/API-05: local Anthropic Messages create and count.
//!
//! This route is unauthenticated and greedy. Thinking output is exposed as an
//! unsigned local reasoning block: the provider requires an integrity signature
//! that this binding cannot produce, so `signature` is empty and no
//! `signature_delta` is fabricated. A client must not treat it as verifiable
//! Anthropic reasoning.
use super::body::{reject_extra, take_bool, take_string, text_content};
use super::http::{Connection, HttpError, start_error};
use super::image::{self, Format};
use super::pump::{self, Delivery};
use crate::request::{
    ChatEngine, ChatRequest, Delta, FinishReason, ImageChat, ImagePrompt, Message, PromptRequest,
    Role,
};
use serde_json::{Map, Value, json};
use std::io;

const MAX_MODEL_BYTES: usize = 256;
/// The same integer range the Chat route admits.
const MAX_TOKENS: u64 = 4096;

/// The Anthropic versions this local route serves. `2023-06-01` accepts an
/// explicit greedy `temperature`; `2026-10-21` rejects sampling controls
/// outright, as the pinned provider contract requires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Version {
    V2023,
    V2026,
}

impl Version {
    pub(super) fn parse(value: &[u8]) -> Option<Self> {
        match value {
            b"2023-06-01" => Some(Self::V2023),
            b"2026-10-21" => Some(Self::V2026),
            _ => None,
        }
    }

    fn accepts_sampling(self) -> bool {
        matches!(self, Self::V2023)
    }
}

/// A decoded `POST /v1/messages` body.
pub(super) struct Create {
    pub(super) request: Prompt,
    pub(super) stream: bool,
}

pub(super) fn decode_create(version: Version, body: &[u8]) -> Result<Create, HttpError> {
    let (prompt, mut rest) = decode_envelope(body)?;
    let sampling = (
        rest.remove("temperature"),
        rest.remove("top_p"),
        rest.remove("top_k"),
    );
    if !version.accepts_sampling() && sampling != (None, None, None) {
        return Err(HttpError::invalid(
            "temperature, top_p and top_k are not accepted with anthropic-version 2026-10-21",
        ));
    }
    if sampling.1.is_some() || sampling.2.is_some() {
        return Err(HttpError::invalid(
            "only greedy sampling is supported on this route",
        ));
    }
    if sampling
        .0
        .is_some_and(|temperature| temperature.as_f64() != Some(0.0))
    {
        return Err(HttpError::invalid(
            "only temperature=0 (greedy) is supported",
        ));
    }
    let max_tokens = match rest.remove("max_tokens") {
        Some(raw) => raw
            .as_u64()
            .filter(|n| (1..=MAX_TOKENS).contains(n))
            .ok_or_else(|| HttpError::invalid("max_tokens must be an integer from 1 to 4096"))?
            as usize,
        None => return Err(HttpError::invalid("max_tokens is required")),
    };
    let stream = take_bool(&mut rest, "stream")?;
    reject_extra(&rest, "Messages")?;
    Ok(Create {
        request: Prompt {
            input: prompt,
            max_tokens,
        },
        stream,
    })
}

/// A count takes no sampling or generation field: both are rejected by name.
pub(super) fn decode_count(body: &[u8]) -> Result<Input, HttpError> {
    let (input, rest) = decode_envelope(body)?;
    reject_extra(&rest, "Messages count")?;
    Ok(input)
}

pub(super) enum Input {
    Text(PromptRequest),
    Image(ImagePrompt),
}

impl Input {
    pub(super) fn model(&self) -> &str {
        match self {
            Self::Text(input) => &input.model,
            Self::Image(input) => &input.model,
        }
    }
}

pub(super) struct Prompt {
    input: Input,
    max_tokens: usize,
}

impl Prompt {
    pub(super) fn model(&self) -> &str {
        self.input.model()
    }
}

/// Leave unsupported fields intact so each decoder rejects them by name.
fn decode_envelope(body: &[u8]) -> Result<(Input, Map<String, Value>), HttpError> {
    let mut body: Map<String, Value> = serde_json::from_slice(body)
        .map_err(|_| HttpError::invalid("expected a valid JSON object"))?;
    let model = take_string(&mut body, "model")?;
    if model.trim().is_empty() || model.len() > MAX_MODEL_BYTES {
        return Err(HttpError::invalid(
            "model must be nonblank and at most 256 bytes",
        ));
    }
    let system = match body.remove("system") {
        None => None,
        Some(value) => Some(text_content(value, "system", "text")?),
    };
    let (content, message) = user_content(body.remove("messages"))?;
    if image::has_image(&content, Format::Messages) {
        // Reject a combined tool+image request before decoding any Base64.
        if body.contains_key("tools") || body.contains_key("tool_choice") {
            return Err(HttpError::invalid("image input does not support tools"));
        }
        reject_extra(&message, "message")?;
        let user = image::parts(content, Format::Messages)?;
        return Ok((
            Input::Image(ImagePrompt {
                model,
                system,
                user,
            }),
            body,
        ));
    }
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = system {
        messages.push(Message {
            role: Role::System,
            content: system,
        });
    }
    let content = text_content(content, "content", "text")?;
    reject_extra(&message, "message")?;
    messages.push(Message {
        role: Role::User,
        content,
    });
    Ok((Input::Text(PromptRequest { model, messages }), body))
}

/// Exactly one user message whose content is a string or ordered text blocks
/// concatenated without separators before the shared renderer runs.
fn user_content(value: Option<Value>) -> Result<(Value, Map<String, Value>), HttpError> {
    let Some(Value::Array(mut messages)) = value else {
        return Err(HttpError::invalid(
            "messages must be an array with exactly one user message",
        ));
    };
    if messages.len() != 1 {
        return Err(HttpError::invalid(
            "messages must contain exactly one user message",
        ));
    }
    let Some(Value::Object(mut message)) = messages.pop() else {
        return Err(HttpError::invalid("each message must be an object"));
    };
    if take_string(&mut message, "role")? != "user" {
        return Err(HttpError::invalid(
            "only one user message is supported; use the top-level system field",
        ));
    }
    let Some(content) = message.remove("content") else {
        return Err(HttpError::invalid("content is required"));
    };
    Ok((content, message))
}

/// Prompt-only count through the engine's shared preflight hook. It never
/// admits a slot, charges state or constructs a second tokenizer.
pub(super) fn count(
    conn: &mut Connection<'_>,
    engine: &dyn ChatEngine,
    request: Input,
) -> io::Result<()> {
    let result = match request {
        Input::Text(request) => engine.count_tokens_with(request, conn.preflight()),
        Input::Image(request) => engine.count_image_tokens_with(request, conn.preflight()),
    };
    if !conn.is_live() {
        return Ok(());
    }
    match result {
        Ok(input_tokens) => conn.json(200, &json!({"input_tokens": input_tokens})),
        Err(error) => conn.error(&start_error(error)),
    }
}

/// Generation shares the Chat delivery loop and slot lifetime; only the framing
/// differs.
pub(super) fn create(
    conn: &mut Connection<'_>,
    engine: &dyn ChatEngine,
    request: Prompt,
    stream: bool,
) -> io::Result<()> {
    let model = request.model().to_owned();
    let max_tokens = request.max_tokens;
    let result = match request.input {
        Input::Text(request) => engine.start_with(
            ChatRequest {
                model: request.model,
                messages: request.messages,
                max_tokens,
                context_limit: None,
            },
            conn.preflight(),
        ),
        Input::Image(prompt) => engine.start_image_chat_with(
            ImageChat {
                prompt,
                max_tokens,
                context_limit: None,
            },
            conn.preflight(),
        ),
    };
    if !conn.is_live() {
        return Ok(());
    }
    let generation = match result {
        Ok(generation) => generation,
        Err(error) => return conn.error(&start_error(error)),
    };
    pump::pump(
        conn,
        generation.events,
        max_tokens,
        Projection {
            message_id: super::next_id("msg_"),
            model,
            prompt_tokens: generation.prompt_tokens,
            stream,
            blocks: Vec::new(),
            open: None,
            next_index: 0,
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Thinking,
    Text,
}

struct Block {
    kind: Kind,
    text: String,
}

#[derive(Clone, Copy)]
struct OpenBlock {
    index: usize,
    kind: Kind,
}

struct Projection {
    message_id: String,
    model: String,
    prompt_tokens: usize,
    stream: bool,
    /// Non-streaming accumulated blocks; empty while streaming.
    blocks: Vec<Block>,
    /// Streaming block state: the open block and the next unused index.
    open: Option<OpenBlock>,
    next_index: usize,
}

impl Projection {
    fn block_start(&self, index: usize, kind: Kind) -> Value {
        let content_block = match kind {
            Kind::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
            Kind::Text => json!({"type": "text", "text": ""}),
        };
        json!({"type": "content_block_start", "index": index, "content_block": content_block})
    }

    fn block_delta(index: usize, kind: Kind, text: &str) -> Value {
        let delta = match kind {
            Kind::Thinking => json!({"type": "thinking_delta", "thinking": text}),
            Kind::Text => json!({"type": "text_delta", "text": text}),
        };
        json!({"type": "content_block_delta", "index": index, "delta": delta})
    }

    fn block_value(block: &Block) -> Value {
        match block.kind {
            // Empty signature: locally generated reasoning, not signed provider
            // thinking that a client could replay for verification.
            Kind::Thinking => {
                json!({"type": "thinking", "thinking": block.text, "signature": ""})
            }
            Kind::Text => json!({"type": "text", "text": block.text}),
        }
    }
}

impl Delivery for Projection {
    fn begin(&mut self, conn: &mut Connection<'_>) -> io::Result<()> {
        if !self.stream {
            return Ok(());
        }
        conn.start_sse()?;
        conn.event(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": self.prompt_tokens, "output_tokens": 0},
                },
            }),
        )
    }

    fn delta(&mut self, conn: &mut Connection<'_>, delta: Delta) -> io::Result<()> {
        let (kind, text) = match delta {
            Delta::Reasoning(text) => (Kind::Thinking, text),
            Delta::Content(text) => (Kind::Text, text),
            // This route advertises no tools, so it never publishes a call.
            Delta::ToolCall(_) => {
                return Err(io::Error::other(
                    "tool call on a route that advertises no tools",
                ));
            }
        };
        // An empty delta publishes nothing and must not open a block: it would
        // otherwise multiply framing without consuming the text bound.
        if text.is_empty() {
            return Ok(());
        }
        let switching = match self.open {
            Some(open) => open.kind != kind,
            None => true,
        };
        if !self.stream {
            match self.blocks.last_mut() {
                Some(block) if block.kind == kind => block.text.push_str(&text),
                _ => self.blocks.push(Block { kind, text }),
            }
            return Ok(());
        }
        if switching {
            if let Some(open) = self.open {
                conn.event(
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": open.index}),
                )?;
            }
            let index = self.next_index;
            self.next_index += 1;
            self.open = Some(OpenBlock { index, kind });
            conn.event("content_block_start", &self.block_start(index, kind))?;
        }
        let index = match self.open {
            Some(open) => open.index,
            None => return Err(io::Error::other("content block was not opened")),
        };
        conn.event(
            "content_block_delta",
            &Self::block_delta(index, kind, &text),
        )
    }

    fn finish(
        self,
        conn: &mut Connection<'_>,
        reason: FinishReason,
        completion_tokens: usize,
    ) -> io::Result<()> {
        let stop_reason = match reason {
            FinishReason::Stop => "end_turn",
            FinishReason::Length => "max_tokens",
        };
        if self.stream {
            if let Some(open) = self.open {
                conn.event(
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": open.index}),
                )?;
            }
            conn.event(
                "message_delta",
                &json!({"type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                    "usage": {"output_tokens": completion_tokens}}),
            )?;
            return conn.event("message_stop", &json!({"type": "message_stop"}));
        }
        let content: Vec<Value> = self.blocks.iter().map(Self::block_value).collect();
        conn.json(
            200,
            &json!({"id": self.message_id, "type": "message", "role": "assistant",
                "model": self.model, "content": content,
                "stop_reason": stop_reason, "stop_sequence": null,
                "usage": {"input_tokens": self.prompt_tokens, "output_tokens": completion_tokens}}),
        )
    }

    fn fail(
        self,
        conn: &mut Connection<'_>,
        error: &HttpError,
        completion_tokens: Option<usize>,
    ) -> io::Result<()> {
        if !self.stream {
            return conn.error(error);
        }
        // A provider error is terminal; do not also emit a message_stop.
        let mut terminal = error.provider(None);
        if let Some(count) = completion_tokens {
            terminal["usage"] = json!({"input_tokens": self.prompt_tokens, "output_tokens": count});
        }
        conn.event("error", &terminal)
    }
}
