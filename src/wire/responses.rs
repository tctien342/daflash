//! API-02/API-04: text-only Responses create and input-token count.
//!
//! This is a local subset of the Responses surface: `input` is a string or one
//! user message item, `instructions` is the optional system turn, and there is
//! no store, tools, image, history or background execution. Output items keep
//! commit order; locally generated reasoning is published as `reasoning_text`
//! content, never as a summary or as encrypted thinking this binding cannot
//! produce. Every stream event names its type and carries a `sequence_number`.
use super::body::{reject_extra, take_bool, take_string, text_content};
use super::http::{Connection, HttpError, start_error};
use super::next_id;
use super::pump::{self, Delivery};
use crate::request::{ChatEngine, ChatRequest, Delta, FinishReason, Message, PromptRequest, Role};
use crate::serving::MODEL;
use serde_json::{Map, Value, json};
use std::io;
use std::time::{SystemTime, UNIX_EPOCH};

/// The Chat route's default and integer range.
const MAX_TOKENS: u64 = 4096;
const MAX_MODEL_BYTES: usize = 256;

/// A decoded `POST /v1/responses` body.
pub(super) struct Create {
    request: ChatRequest,
    stream: bool,
}

impl Create {
    pub(super) fn model(&self) -> &str {
        &self.request.model
    }
}

/// The fields both Responses targets share. Members neither target supports are
/// left in `rest` so each decoder can reject them by name.
struct Envelope {
    /// `null` and omitted are the same here: count falls back to the configured
    /// model, create rejects the request.
    model: Option<String>,
    messages: Vec<Message>,
    rest: Map<String, Value>,
}

fn decode_envelope(body: &[u8]) -> Result<Envelope, HttpError> {
    let mut body: Map<String, Value> = serde_json::from_slice(body)
        .map_err(|_| HttpError::invalid("expected a valid JSON object"))?;
    let model = match body.remove("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(id)) => {
            if id.trim().is_empty() || id.len() > MAX_MODEL_BYTES {
                return Err(HttpError::invalid(
                    "model must be nonblank and at most 256 bytes",
                ));
            }
            Some(id)
        }
        Some(_) => return Err(HttpError::invalid("model must be a string or null")),
    };
    let system = match body.remove("instructions") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text),
        Some(_) => return Err(HttpError::invalid("instructions must be a string or null")),
    };
    let input = body
        .remove("input")
        .ok_or_else(|| HttpError::invalid("input is required"))?;
    let user = input_message(input)?;
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = system {
        messages.push(Message {
            role: Role::System,
            content: system,
        });
    }
    messages.push(user);
    Ok(Envelope {
        model,
        messages,
        rest: body,
    })
}

/// A string is one user text input. An array carries exactly one user message
/// item whose `type` is optional and whose content is a string or ordered
/// `input_text` parts concatenated without separators before the shared
/// renderer runs. Assistant and system history, tools and media are rejected.
fn input_message(value: Value) -> Result<Message, HttpError> {
    match value {
        Value::String(content) => Ok(Message {
            role: Role::User,
            content,
        }),
        Value::Array(items) => one_user_item(items),
        _ => Err(HttpError::invalid(
            "input must be a string or an array with one user message item",
        )),
    }
}

fn one_user_item(mut items: Vec<Value>) -> Result<Message, HttpError> {
    if items.len() != 1 {
        return Err(HttpError::invalid(
            "input must contain exactly one user message item",
        ));
    }
    let Some(Value::Object(mut item)) = items.pop() else {
        return Err(HttpError::invalid("each input item must be an object"));
    };
    match item.remove("type") {
        None => {}
        Some(Value::String(kind)) if kind == "message" => {}
        Some(_) => {
            return Err(HttpError::invalid(
                "only one user message input item is supported",
            ));
        }
    }
    if take_string(&mut item, "role")? != "user" {
        return Err(HttpError::invalid(
            "only one user message input item is supported; use instructions for a system message",
        ));
    }
    let Some(content) = item.remove("content") else {
        return Err(HttpError::invalid("content is required"));
    };
    let content = text_content(content, "content", "input_text")?;
    reject_extra(&item, "input item")?;
    Ok(Message {
        role: Role::User,
        content,
    })
}

pub(super) fn decode_create(body: &[u8], default_max_tokens: usize) -> Result<Create, HttpError> {
    let Envelope {
        model,
        messages,
        mut rest,
    } = decode_envelope(body)?;
    let Some(model) = model else {
        return Err(HttpError::invalid("model is required"));
    };
    let max_tokens = match rest.remove("max_output_tokens") {
        Some(raw) => raw
            .as_u64()
            .filter(|n| (1..=MAX_TOKENS).contains(n))
            .ok_or_else(|| {
                HttpError::invalid("max_output_tokens must be an integer from 1 to 4096")
            })? as usize,
        None => default_max_tokens,
    };
    let stream = take_bool(&mut rest, "stream")?;
    reject_extra(&rest, "Responses")?;
    Ok(Create {
        request: ChatRequest {
            model,
            messages,
            max_tokens,
            context_limit: None,
        },
        stream,
    })
}

/// A count takes no generation or sampling field: they are rejected by name. An
/// omitted or null model counts against the configured model.
pub(super) fn decode_count(body: &[u8]) -> Result<PromptRequest, HttpError> {
    let Envelope {
        model,
        messages,
        rest,
    } = decode_envelope(body)?;
    reject_extra(&rest, "Responses count")?;
    Ok(PromptRequest {
        model: model.unwrap_or_else(|| MODEL.into()),
        messages,
    })
}

/// Prompt-only count through the engine's shared preflight hook: no admission,
/// no reserved output and no second tokenizer.
pub(super) fn count(
    conn: &mut Connection<'_>,
    engine: &dyn ChatEngine,
    request: PromptRequest,
) -> io::Result<()> {
    let result = engine.count_tokens_with(request, conn.preflight());
    if !conn.is_live() {
        return Ok(());
    }
    match result {
        Ok(input_tokens) => conn.json(
            200,
            &json!({"object": "response.input_tokens", "input_tokens": input_tokens}),
        ),
        Err(error) => conn.error(&start_error(error)),
    }
}

/// Generation shares the Chat delivery loop and slot lifetime; only the framing
/// differs.
pub(super) fn create(
    conn: &mut Connection<'_>,
    engine: &dyn ChatEngine,
    create: Create,
) -> io::Result<()> {
    let Create { request, stream } = create;
    let model = request.model.clone();
    let max_tokens = request.max_tokens;
    let instructions = request
        .messages
        .first()
        .filter(|message| message.role == Role::System)
        .map(|message| message.content.clone());
    let result = engine.start_with(request, conn.preflight());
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
            response_id: next_id("resp_"),
            created_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model,
            instructions,
            max_tokens,
            prompt_tokens: generation.prompt_tokens,
            stream,
            seq: 0,
            items: Vec::new(),
            open: None,
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Message,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    InProgress,
    Completed,
    Incomplete,
    Failed,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
        }
    }
}

/// An item's own terminal state. An item with no published terminal stays
/// `in_progress`; a terminal response reports it as `incomplete`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    InProgress,
    Completed,
    Incomplete,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
        }
    }
}

struct Item {
    id: String,
    kind: Kind,
    text: String,
    state: State,
}

fn part(kind: Kind, text: &str) -> Value {
    match kind {
        // This binding never produces citations or per-token log probabilities,
        // so both are reported empty rather than fabricated.
        Kind::Message => {
            json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
        }
        Kind::Reasoning => json!({"type": "reasoning_text", "text": text}),
    }
}

fn item_value(item: &Item) -> Value {
    match item.kind {
        Kind::Message => json!({"id": item.id, "type": "message", "status": item.state.name(),
            "role": "assistant", "content": [part(Kind::Message, &item.text)]}),
        // No summary is generated, so the required summary list stays empty.
        Kind::Reasoning => json!({"id": item.id, "type": "reasoning", "status": item.state.name(),
            "summary": [], "content": [part(Kind::Reasoning, &item.text)]}),
    }
}

/// An item that was only added has no content part yet: the separate
/// `response.content_part.added` event contributes it.
fn added_item_value(item: &Item) -> Value {
    let empty = Item {
        id: item.id.clone(),
        kind: item.kind,
        text: String::new(),
        state: State::InProgress,
    };
    let mut value = item_value(&empty);
    value["content"] = json!([]);
    value
}

struct Projection {
    response_id: String,
    created_at: u64,
    model: String,
    instructions: Option<String>,
    max_tokens: usize,
    prompt_tokens: usize,
    stream: bool,
    seq: u64,
    /// Committed items in output order; a buffered response reports these.
    items: Vec<Item>,
    /// The item receiving deltas. Closing it is what makes it final.
    open: Option<usize>,
}

impl Projection {
    /// Publish one named event with this stream's next sequence number.
    fn emit(&mut self, conn: &mut Connection<'_>, name: &str, mut event: Value) -> io::Result<()> {
        event["type"] = Value::String(name.into());
        event["sequence_number"] = json!(self.seq);
        self.seq += 1;
        conn.event(name, &event)
    }

    /// The response object shared by the create events and the terminal. Only
    /// the status and its terminal fields change.
    fn response(&self, status: Status, error: Option<Value>, usage: Option<Value>) -> Value {
        let output: Vec<Value> = self.items.iter().map(item_value).collect();
        json!({
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status.name(),
            "error": error,
            "incomplete_details": match status {
                Status::Incomplete => json!({"reason": "max_output_tokens"}),
                _ => Value::Null,
            },
            "instructions": self.instructions,
            "max_output_tokens": self.max_tokens,
            "model": self.model,
            "output": output,
            "usage": usage,
        })
    }

    fn usage(&self, completion: usize) -> Option<Value> {
        // No cache is consulted and the engine does not split reasoning from
        // text output, so only the counts it reports are published.
        Some(json!({"input_tokens": self.prompt_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": completion,
            "total_tokens": self.prompt_tokens.checked_add(completion)?}))
    }

    fn open_item(&mut self, conn: &mut Connection<'_>, kind: Kind) -> io::Result<usize> {
        let item = Item {
            id: next_id(match kind {
                Kind::Message => "msg_",
                Kind::Reasoning => "rs_",
            }),
            kind,
            text: String::new(),
            state: State::InProgress,
        };
        let added = added_item_value(&item);
        let empty_part = part(kind, "");
        let index = self.items.len();
        let item_id = item.id.clone();
        self.items.push(item);
        self.open = Some(index);
        if self.stream {
            self.emit(
                conn,
                "response.output_item.added",
                json!({"output_index": index, "item": added}),
            )?;
            self.emit(
                conn,
                "response.content_part.added",
                json!({"item_id": item_id, "output_index": index, "content_index": 0,
                    "part": empty_part}),
            )?;
        }
        Ok(index)
    }

    /// Publish the text, part and item terminals for the open item. An empty
    /// buffered item never reaches the wire, and closing is idempotent.
    fn close_open(&mut self, conn: &mut Connection<'_>, state: State) -> io::Result<()> {
        let Some(index) = self.open.take() else {
            return Ok(());
        };
        self.items[index].state = state;
        if !self.stream {
            return Ok(());
        }
        let (item_id, kind, text, done_item) = {
            let item = &self.items[index];
            (
                item.id.clone(),
                item.kind,
                item.text.clone(),
                item_value(item),
            )
        };
        let done_part = part(kind, &text);
        match kind {
            Kind::Message => self.emit(
                conn,
                "response.output_text.done",
                json!({"item_id": item_id, "output_index": index, "content_index": 0,
                    "text": text, "logprobs": []}),
            )?,
            Kind::Reasoning => self.emit(
                conn,
                "response.reasoning_text.done",
                json!({"item_id": item_id, "output_index": index, "content_index": 0,
                    "text": text}),
            )?,
        }
        self.emit(
            conn,
            "response.content_part.done",
            json!({"item_id": item_id, "output_index": index, "content_index": 0,
                "part": done_part}),
        )?;
        self.emit(
            conn,
            "response.output_item.done",
            json!({"output_index": index, "item": done_item}),
        )
    }
}

impl Delivery for Projection {
    fn begin(&mut self, conn: &mut Connection<'_>) -> io::Result<()> {
        if !self.stream {
            return Ok(());
        }
        conn.start_sse()?;
        let created = self.response(Status::InProgress, None, None);
        self.emit(conn, "response.created", json!({"response": created}))?;
        let in_progress = self.response(Status::InProgress, None, None);
        self.emit(
            conn,
            "response.in_progress",
            json!({"response": in_progress}),
        )
    }

    fn delta(&mut self, conn: &mut Connection<'_>, delta: Delta) -> io::Result<()> {
        let (kind, text) = match delta {
            Delta::Reasoning(text) => (Kind::Reasoning, text),
            Delta::Content(text) => (Kind::Message, text),
            // This route advertises no tools, so it never publishes a call.
            Delta::ToolCall(_) => {
                return Err(io::Error::other(
                    "tool call on a route that advertises no tools",
                ));
            }
        };
        // An empty delta publishes nothing and must not open an item: it would
        // otherwise multiply framing without consuming the text bound.
        if text.is_empty() {
            return Ok(());
        }
        if self
            .open
            .is_some_and(|index| self.items[index].kind != kind)
        {
            self.close_open(conn, State::Completed)?;
        }
        let index = match self.open {
            Some(index) => index,
            None => self.open_item(conn, kind)?,
        };
        self.items[index].text.push_str(&text);
        if !self.stream {
            return Ok(());
        }
        let item_id = self.items[index].id.clone();
        match kind {
            Kind::Message => self.emit(
                conn,
                "response.output_text.delta",
                json!({"item_id": item_id, "output_index": index, "content_index": 0,
                    "delta": text, "logprobs": []}),
            ),
            Kind::Reasoning => self.emit(
                conn,
                "response.reasoning_text.delta",
                json!({"item_id": item_id, "output_index": index, "content_index": 0,
                    "delta": text}),
            ),
        }
    }

    fn finish(
        mut self,
        conn: &mut Connection<'_>,
        reason: FinishReason,
        completion_tokens: usize,
    ) -> io::Result<()> {
        let Some(usage) = self.usage(completion_tokens) else {
            return self.fail(conn, &pump::invalid_usage(), None);
        };
        let status = match reason {
            FinishReason::Stop => Status::Completed,
            FinishReason::Length => Status::Incomplete,
        };
        // Only the open item is truncated by the output allowance; everything
        // already closed stays completed.
        let item_state = match status {
            Status::Incomplete => State::Incomplete,
            _ => State::Completed,
        };
        self.close_open(conn, item_state)?;
        if !self.stream {
            return conn.json(200, &self.response(status, None, Some(usage)));
        }
        let response = self.response(status, None, Some(usage));
        let name = match status {
            Status::Incomplete => "response.incomplete",
            _ => "response.completed",
        };
        self.emit(conn, name, json!({"response": response}))
    }

    fn fail(
        mut self,
        conn: &mut Connection<'_>,
        error: &HttpError,
        completion_tokens: Option<usize>,
    ) -> io::Result<()> {
        if !self.stream {
            return conn.error(error);
        }
        // One structured terminal: a failed stream never also emits a success
        // event or a sentinel. Closed items stay completed and the open one is
        // reported incomplete, without a done event for a failure.
        if let Some(index) = self.open.take() {
            self.items[index].state = State::Incomplete;
        }
        // The provider's failure code for an opened response is `server_error`;
        // the local code stays on the HTTP error envelope.
        let response = self.response(
            Status::Failed,
            Some(json!({"code": "server_error", "message": error.message()})),
            completion_tokens.and_then(|count| self.usage(count)),
        );
        self.emit(conn, "response.failed", json!({"response": response}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{QfnTokenizer, render_text_chat, text_chat_tokenizer};

    // Independent fixture oracle: ordinary ASCII text uses byte IDs, "aaa"
    // merges to 257, and the five turn markers and one think marker use fixed IDs.
    fn expected_ids() -> Vec<u32> {
        let reasoning = concat!(
            "system\nReasoning effort is set to xhigh. Please think carefully through the task, ",
            "validate key assumptions, consider plausible alternatives, and prioritize ",
            "correctness, consistency, and clarity in the final answer."
        );
        let mut ids = vec![248_045];
        ids.extend(reasoning.bytes().map(u32::from));
        ids.extend([248_046, 10, 248_045]);
        ids.extend(b"user\n".iter().copied().map(u32::from));
        ids.extend([257, 248_046, 10, 248_045]);
        ids.extend(b"assistant\n".iter().copied().map(u32::from));
        ids.extend([248_068, 10]);
        ids
    }

    #[test]
    fn text_input_uses_the_existing_renderer_and_independent_ids() {
        let tokenizer = text_chat_tokenizer();
        let user = Message {
            role: Role::User,
            content: " \taaa\n".into(),
        };
        let golden = expected_ids();
        assert_eq!(golden.len(), 239);
        assert_eq!(
            render_text_chat(&tokenizer, std::slice::from_ref(&user)).unwrap(),
            golden
        );

        for body in [
            br#"{"input":" \taaa\n"}"#.as_slice(),
            br#"{"model":null,"input":" \taaa\n"}"#,
            br#"{"model":"qwen3.8-flash-next","input":" \taaa\n"}"#,
        ] {
            let count = decode_count(body).unwrap();
            assert_eq!(count.messages, std::slice::from_ref(&user));
            assert_eq!(count.model, MODEL);
            assert_eq!(
                render_text_chat(&tokenizer, &count.messages).unwrap(),
                golden
            );
        }
        // The same input item form decodes to the same single user turn.
        let item = decode_count(
            br#"{"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":" \taaa\n"}]}]}"#,
        )
        .unwrap();
        assert_eq!(item.messages, [user]);
    }

    #[test]
    fn unsupported_input_and_fields_are_rejected_before_rendering() {
        for body in [
            br#"{"input":[{"role":"user","content":[{"type":"input_text","text":"aaa"}]},{"role":"user","content":"a"}]}"#.as_slice(),
            br#"{"input":[{"role":"assistant","content":"a"}]}"#,
            br#"{"input":[{"type":"function_call","role":"user","content":"a"}]}"#,
            br#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]}"#,
            br#"{"input":"a","instructions":17}"#,
            br#"{"input":"a","model":17}"#,
            br#"{"input":"a","store":true}"#,
            br#"{"input":"a","tools":[]}"#,
            br#"{"input":"a","previous_response_id":"resp_1"}"#,
        ] {
            assert_eq!(
                decode_count(body).err().unwrap().code(),
                "invalid_request",
                "{}",
                String::from_utf8_lossy(body)
            );
        }
        // Create requires a model and rejects generation fields it cannot honor.
        for body in [
            br#"{"input":"a"}"#.as_slice(),
            br#"{"model":null,"input":"a"}"#,
            br#"{"model":"m","input":"a","max_output_tokens":0}"#,
            br#"{"model":"m","input":"a","max_output_tokens":4097}"#,
            br#"{"model":"m","input":"a","stream":null}"#,
            br#"{"model":"m","input":"a","background":true}"#,
        ] {
            assert_eq!(
                decode_create(body, crate::config::DEFAULT_MAX_TOKENS)
                    .err()
                    .unwrap()
                    .code(),
                "invalid_request",
                "{}",
                String::from_utf8_lossy(body)
            );
        }
        // A tokenizer that cannot render the pinned template makes the accepted
        // shape fail in the renderer instead of the decoder.
        let unpinned = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let user = Message {
            role: Role::User,
            content: "aaa".into(),
        };
        assert!(render_text_chat(&unpinned, std::slice::from_ref(&user)).is_err());
    }
}
