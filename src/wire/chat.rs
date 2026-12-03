//! API-01/API-04: normalize the Chat subset and deliver committed engine events.
use super::body::{reject_extra, take_bool, take_string};
use super::http::{Connection, HttpError, start_error};
use super::image::{self, Format};
use super::pump::{self, Delivery};
#[cfg(test)]
use crate::request::{ChatEnd, Generation, Preflight, StartError};
use crate::request::{
    ChatEngine, ChatRequest, Delta, FinishReason, ImageChat, ImagePrompt, Message, Role, ToolCall,
    ToolChat, ToolChoice, ToolDefinition, ToolTurn,
};
use serde_json::{Map, Value, json};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_TOKENS: u64 = 4096;
/// One request advertises or answers at most this many definitions and calls.
const MAX_TOOLS: usize = 64;
const MAX_CALLS: usize = 8;
/// System, one user turn, one assistant turn and one result per call.
const MAX_TOOL_MESSAGES: usize = 16;

pub(super) struct Chat {
    prompt: Prompt,
    stream: bool,
    include_usage: bool,
}

impl Chat {
    pub(super) fn model_selector(&self) -> (&str, Option<usize>) {
        match &self.prompt {
            Prompt::Text(req) => (&req.model, req.context_limit),
            Prompt::Tools(req) => (&req.model, req.context_limit),
            Prompt::Image(req) => (&req.prompt.model, req.context_limit),
        }
    }
}

/// A tools request keeps its own shape: `ChatRequest` stays text-only, so this
/// is the one place that decides which engine entry point answers it.
enum Prompt {
    Text(ChatRequest),
    Tools(ToolChat),
    Image(ImageChat),
}

pub(super) fn decode(body: &[u8], default_max_tokens: usize) -> Result<Chat, HttpError> {
    let mut body: Map<String, Value> = serde_json::from_slice(body)
        .map_err(|_| HttpError::invalid("expected a valid JSON object"))?;
    let model = take_string(&mut body, "model")?;
    if model.trim().is_empty() || model.len() > 256 {
        return Err(HttpError::invalid(
            "model must be nonblank and at most 256 bytes",
        ));
    }
    let messages = match body.remove("messages") {
        Some(Value::Array(messages)) => messages,
        _ => {
            return Err(HttpError::invalid(
                "messages must contain one user, optionally preceded by one system message",
            ));
        }
    };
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
        (None, None) => default_max_tokens,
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
    let has_image = messages.iter().any(|message| {
        message
            .get("content")
            .is_some_and(|content| image::has_image(content, Format::Chat))
    });
    let wants_tools = tools_request(&body, &messages);
    let prompt = if has_image {
        if wants_tools {
            return Err(HttpError::invalid(
                "image input does not support tools or conversation history",
            ));
        }
        Prompt::Image(decode_image(model, messages, max_tokens, context_limit)?)
    } else if wants_tools {
        Prompt::Tools(decode_tools(
            &mut body,
            model,
            messages,
            max_tokens,
            context_limit,
        )?)
    } else {
        if !(1..=2).contains(&messages.len()) {
            return Err(HttpError::invalid(
                "messages must contain one user, optionally preceded by one system message",
            ));
        }
        Prompt::Text(decode_text(model, messages, max_tokens, context_limit)?)
    };
    reject_extra(&body, "Chat")?;
    Ok(Chat {
        prompt,
        stream,
        include_usage,
    })
}

/// A body that names tools, a tool choice or a tool history takes the tools
/// path; every other body keeps the text route and its rejections.
fn tools_request(body: &Map<String, Value>, messages: &[Value]) -> bool {
    body.contains_key("tools")
        || body.contains_key("tool_choice")
        || body.contains_key("parallel_tool_calls")
        || messages.iter().any(|message| {
            matches!(
                message.get("role").and_then(Value::as_str),
                Some("tool" | "assistant")
            )
        })
}

fn decode_image(
    model: String,
    messages: Vec<Value>,
    max_tokens: usize,
    context_limit: Option<usize>,
) -> Result<ImageChat, HttpError> {
    let (system, user) = match <[_; 2]>::try_from(messages) {
        Ok([system, user]) => (Some(system), user),
        Err(mut messages) if messages.len() == 1 => (None, messages.pop().unwrap()),
        Err(_) => {
            return Err(HttpError::invalid(
                "only [user] or [system, user] is supported",
            ));
        }
    };
    let system = system
        .map(|message| {
            let mut message = image::message(message, "system")?;
            let content = take_string(&mut message, "content")?;
            reject_extra(&message, "message")?;
            Ok(content)
        })
        .transpose()?;
    let mut message = image::message(user, "user")?;
    let content = message
        .remove("content")
        .ok_or_else(|| HttpError::invalid("content is required"))?;
    reject_extra(&message, "message")?;
    Ok(ImageChat {
        prompt: ImagePrompt {
            model,
            system,
            user: image::parts(content, Format::Chat)?,
        },
        max_tokens,
        context_limit,
    })
}

fn decode_text(
    model: String,
    messages: Vec<Value>,
    max_tokens: usize,
    context_limit: Option<usize>,
) -> Result<ChatRequest, HttpError> {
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
    Ok(ChatRequest {
        model,
        messages: parsed,
        max_tokens,
        context_limit,
    })
}

fn decode_tools(
    body: &mut Map<String, Value>,
    model: String,
    messages: Vec<Value>,
    max_tokens: usize,
    context_limit: Option<usize>,
) -> Result<ToolChat, HttpError> {
    let tools = match body.remove("tools") {
        None => Vec::new(),
        Some(Value::Array(items)) if !items.is_empty() && items.len() <= MAX_TOOLS => items
            .into_iter()
            .map(tool_definition)
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => {
            return Err(HttpError::invalid(
                "tools must be an array of one to 64 functions",
            ));
        }
    };
    let choice = decode_choice(body.remove("tool_choice"))?;
    match &choice {
        ToolChoice::Required | ToolChoice::Named(_) if tools.is_empty() => {
            return Err(HttpError::invalid(
                "a required or named tool choice needs at least one definition",
            ));
        }
        ToolChoice::Named(name) if !tools.iter().any(|tool| &tool.name == name) => {
            return Err(HttpError::invalid(
                "tool_choice names a function the request does not advertise",
            ));
        }
        _ => {}
    }
    let parallel_tool_calls = match body.remove("parallel_tool_calls") {
        None => true,
        Some(Value::Bool(flag)) => flag,
        Some(_) => return Err(HttpError::invalid("parallel_tool_calls must be a boolean")),
    };
    if messages.is_empty() || messages.len() > MAX_TOOL_MESSAGES {
        return Err(HttpError::invalid(
            "messages must hold one turn per step, at most 16",
        ));
    }
    let messages = messages
        .into_iter()
        .map(turn)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ToolChat {
        model,
        messages,
        max_tokens,
        context_limit,
        tools,
        choice,
        parallel_tool_calls,
    })
}

fn tool_definition(value: Value) -> Result<ToolDefinition, HttpError> {
    let Value::Object(mut tool) = value else {
        return Err(HttpError::invalid("each tool must be an object"));
    };
    if take_string(&mut tool, "type")? != "function" {
        return Err(HttpError::invalid("only function tools are supported"));
    }
    let Value::Object(mut function) = tool.remove("function").unwrap_or(Value::Null) else {
        return Err(HttpError::invalid(
            "a function tool must carry a function object",
        ));
    };
    reject_extra(&tool, "tool")?;
    let name = take_string(&mut function, "name")?;
    let description = match function.remove("description") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text),
        Some(_) => return Err(HttpError::invalid("a tool description must be a string")),
    };
    let parameters = match function.remove("parameters") {
        None | Some(Value::Null) => Value::Null,
        Some(parameters @ Value::Object(_)) => parameters,
        Some(_) => {
            return Err(HttpError::invalid(
                "tool parameters must be a JSON schema object",
            ));
        }
    };
    reject_extra(&function, "function")?;
    Ok(ToolDefinition {
        name,
        description,
        parameters,
    })
}

fn decode_choice(value: Option<Value>) -> Result<ToolChoice, HttpError> {
    match value {
        None => Ok(ToolChoice::Auto),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            _ => Err(HttpError::invalid(
                "tool_choice must be auto, none, required or a named function",
            )),
        },
        Some(Value::Object(mut choice)) => {
            if take_string(&mut choice, "type")? != "function" {
                return Err(HttpError::invalid(
                    "only a named function tool_choice is supported",
                ));
            }
            let Value::Object(mut function) = choice.remove("function").unwrap_or(Value::Null)
            else {
                return Err(HttpError::invalid("tool_choice must name a function"));
            };
            reject_extra(&choice, "tool_choice")?;
            let name = take_string(&mut function, "name")?;
            reject_extra(&function, "tool_choice function")?;
            Ok(ToolChoice::Named(name))
        }
        Some(_) => Err(HttpError::invalid(
            "tool_choice must be auto, none, required or a named function",
        )),
    }
}

fn turn(value: Value) -> Result<ToolTurn, HttpError> {
    let Value::Object(mut message) = value else {
        return Err(HttpError::invalid("each message must be an object"));
    };
    match take_string(&mut message, "role")?.as_str() {
        "system" => {
            let content = take_string(&mut message, "content")?;
            reject_extra(&message, "message")?;
            Ok(ToolTurn::System(content))
        }
        "user" => {
            let content = take_string(&mut message, "content")?;
            reject_extra(&message, "message")?;
            Ok(ToolTurn::User(content))
        }
        "assistant" => assistant_turn(&mut message),
        "tool" => {
            let call_id = take_string(&mut message, "tool_call_id")?;
            let content = take_string(&mut message, "content")?;
            reject_extra(&message, "message")?;
            Ok(ToolTurn::Result { call_id, content })
        }
        _ => Err(HttpError::invalid(
            "a tool request accepts system, user, assistant and tool messages",
        )),
    }
}

fn assistant_turn(message: &mut Map<String, Value>) -> Result<ToolTurn, HttpError> {
    let content = match message.remove("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text,
        Some(_) => {
            return Err(HttpError::invalid(
                "assistant content must be a string or null",
            ));
        }
    };
    let reasoning = match message.remove("reasoning_content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text,
        Some(_) => return Err(HttpError::invalid("reasoning_content must be a string")),
    };
    let calls = match message.remove("tool_calls") {
        Some(Value::Array(items)) if !items.is_empty() && items.len() <= MAX_CALLS => items
            .into_iter()
            .map(answered_call)
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(HttpError::invalid(
                "an assistant message must carry the calls it made",
            ));
        }
    };
    reject_extra(message, "message")?;
    Ok(ToolTurn::Assistant {
        content,
        reasoning,
        calls,
    })
}

/// A call the client sends back: its arguments arrive as the JSON text the
/// response published, never as an object.
fn answered_call(value: Value) -> Result<ToolCall, HttpError> {
    let Value::Object(mut call) = value else {
        return Err(HttpError::invalid("each tool call must be an object"));
    };
    let id = take_string(&mut call, "id")?;
    if let Some(kind) = call.remove("type")
        && kind != Value::String("function".into())
    {
        return Err(HttpError::invalid("only function tool calls are supported"));
    }
    let Value::Object(mut function) = call.remove("function").unwrap_or(Value::Null) else {
        return Err(HttpError::invalid(
            "a tool call must carry a function object",
        ));
    };
    reject_extra(&call, "tool call")?;
    let name = take_string(&mut function, "name")?;
    let arguments = match function.remove("arguments") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(arguments)) => arguments,
            _ => {
                return Err(HttpError::invalid(
                    "tool call arguments must be a JSON object",
                ));
            }
        },
        Some(_) => {
            return Err(HttpError::invalid(
                "tool call arguments must be a JSON string",
            ));
        }
    };
    reject_extra(&function, "function")?;
    Ok(ToolCall {
        id,
        name,
        arguments,
    })
}

pub(super) fn complete(
    conn: &mut Connection<'_>,
    engine: &dyn ChatEngine,
    chat: Chat,
) -> io::Result<()> {
    let Chat {
        prompt,
        stream,
        include_usage,
    } = chat;
    let (result, model, max_tokens) = match prompt {
        Prompt::Text(request) => {
            let model = request.model.clone();
            let max_tokens = request.max_tokens;
            (
                engine.start_plain_chat_with(request, conn.preflight()),
                model,
                max_tokens,
            )
        }
        Prompt::Image(request) => {
            let model = request.prompt.model.clone();
            let max_tokens = request.max_tokens;
            (
                engine.start_image_chat_with(request, conn.preflight()),
                model,
                max_tokens,
            )
        }
        Prompt::Tools(request) => {
            let model = request.model.clone();
            let max_tokens = request.max_tokens;
            (
                engine.start_tool_chat_with(request, conn.preflight()),
                model,
                max_tokens,
            )
        }
    };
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
            calls: 0,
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
    /// Calls published so far: their index and the `tool_calls` finish reason.
    calls: usize,
}

#[derive(Default)]
struct Buffered {
    content: String,
    reasoning: String,
    tool_calls: Vec<Value>,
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
                    Delta::ToolCall(call) => {
                        let call = tool_call_delta(self.calls, &call);
                        self.calls += 1;
                        json!({"tool_calls": [call]})
                    }
                };
                frame(conn, &self.meta.chunk(delta, None, self.include_usage))
            }
            Some(buffered) => {
                match delta {
                    Delta::Content(text) => buffered.content.push_str(&text),
                    Delta::Reasoning(text) => buffered.reasoning.push_str(&text),
                    Delta::ToolCall(call) => {
                        buffered.tool_calls.push(tool_call_value(&call));
                        self.calls += 1;
                    }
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
            return self.fail(conn, &pump::invalid_usage(), None);
        };
        // A turn that called functions ends with `tool_calls` unless the output
        // allowance cut it short.
        let finish = match (reason, self.calls) {
            (FinishReason::Length, _) => "length",
            (FinishReason::Stop, 0) => "stop",
            (FinishReason::Stop, _) => "tool_calls",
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
            Some(Buffered {
                content,
                reasoning,
                tool_calls,
            }) => {
                let mut message = json!({"role": "assistant"});
                if tool_calls.is_empty() {
                    message["content"] = Value::String(content);
                } else {
                    // A call-only turn reports null content, as the schema does.
                    message["content"] = if content.is_empty() {
                        Value::Null
                    } else {
                        Value::String(content)
                    };
                    message["tool_calls"] = Value::Array(tool_calls);
                }
                if !reasoning.is_empty() {
                    message["reasoning_content"] = Value::String(reasoning);
                }
                conn.json(200, &json!({"id": self.meta.id, "object": "chat.completion", "created": self.meta.created,
                    "model": self.meta.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}))
            }
        }
    }

    fn fail(
        self,
        conn: &mut Connection<'_>,
        error: &HttpError,
        completion_tokens: Option<usize>,
    ) -> io::Result<()> {
        if self.buffered.is_some() {
            return conn.error(error);
        }
        let mut terminal = error.value();
        if let Some(usage) = completion_tokens.and_then(|count| self.meta.usage(count)) {
            terminal["usage"] = usage;
        }
        frame(conn, &terminal)
    }
}

/// One streamed call: the chunk shape carries the position in the array.
fn tool_call_delta(index: usize, call: &ToolCall) -> Value {
    let mut value = tool_call_value(call);
    value["index"] = json!(index);
    value
}

/// One buffered call. It carries no `index`, so the object a client sends back is
/// exactly the one this route accepts as history.
fn tool_call_value(call: &ToolCall) -> Value {
    json!({
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments_json()},
    })
}

fn frame(conn: &mut Connection<'_>, value: &Value) -> io::Result<()> {
    conn.write(format!("data: {value}\n\n").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{render_tool_chat, text_chat_tokenizer};
    use crate::profiles::{OperatorPolicy, RopeScale, RouteCapabilities};
    use crate::slots::SlotPool;
    use crate::wire::Server;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    /// A real profile, renderer and tokenizer for the prompt, and one scripted job
    /// for the committed events. A tools request must never take the text route.
    struct ToolEngine {
        pool: SlotPool<Delta, ChatEnd>,
        /// The scripted events the first request publishes; later requests answer
        /// with an empty success so one fixture can serve several bodies.
        deltas: Mutex<Option<Vec<Delta>>>,
        chats: Mutex<Vec<ToolChat>>,
        policy: OperatorPolicy,
    }

    impl ToolEngine {
        fn new(job: Vec<Delta>) -> Self {
            let capabilities = RouteCapabilities {
                base_context_limit: 8192,
                rope_scales: vec![RopeScale::X1],
                qualified_aliases: vec![],
            };
            Self {
                pool: SlotPool::new(1, 2),
                deltas: Mutex::new(Some(job)),
                chats: Mutex::new(Vec::new()),
                policy: OperatorPolicy::new("local-test", 8192, capabilities).unwrap(),
            }
        }

        fn chats(&self) -> Vec<ToolChat> {
            self.chats.lock().unwrap().clone()
        }
    }

    impl ChatEngine for ToolEngine {
        fn start(&self, _request: ChatRequest) -> Result<Generation, StartError> {
            Err(StartError::Unavailable("text route".into()))
        }

        fn start_tool_chat_with(
            &self,
            request: ToolChat,
            _preflight: Preflight,
        ) -> Result<Generation, StartError> {
            let profile = self
                .policy
                .resolve("local-test", request.context_limit, None)
                .map_err(StartError::Profile)?;
            let prompt =
                render_tool_chat(&text_chat_tokenizer(), &request).map_err(StartError::Invalid)?;
            profile
                .check_budget(prompt.len(), request.max_tokens)
                .map_err(StartError::Profile)?;
            let deltas = self.deltas.lock().unwrap().take().unwrap_or_default();
            let events = self
                .pool
                .try_submit(move |slot| {
                    let committed = deltas.len();
                    for delta in deltas {
                        slot.commit(delta).unwrap();
                    }
                    ChatEnd::Finished {
                        reason: FinishReason::Stop,
                        completion_tokens: committed,
                    }
                })
                .map_err(|_| StartError::Full)?;
            self.chats.lock().unwrap().push(request);
            Ok(Generation {
                prompt_tokens: prompt.len(),
                events,
            })
        }
    }

    struct Harness {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl Harness {
        fn start(engine: Arc<ToolEngine>) -> Self {
            let server = Server::bind("127.0.0.1:0".parse().unwrap(), engine).unwrap();
            let addr = server.local_addr().unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            let handle = thread::spawn(move || server.serve(&flag).unwrap());
            Self {
                addr,
                stop,
                handle: Some(handle),
            }
        }

        fn post(&self, body: &Value) -> String {
            let body = body.to_string();
            let mut socket = TcpStream::connect(self.addr).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            socket.write_all(head.as_bytes()).unwrap();
            socket.write_all(body.as_bytes()).unwrap();
            let mut response = Vec::new();
            socket.read_to_end(&mut response).unwrap();
            String::from_utf8(response).unwrap()
        }
    }

    impl Drop for Harness {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                handle.join().unwrap();
            }
        }
    }

    fn tool(name: &str) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": "looks something up",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"],
                },
            },
        })
    }

    fn body() -> Value {
        json!({
            "model": "local-test",
            "messages": [{"role": "user", "content": "U"}],
            "tools": [tool("get_weather")],
            "max_tokens": 16,
            "stream": true,
        })
    }

    fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: arguments.as_object().cloned().unwrap(),
        }
    }

    /// The `data:` payloads of one SSE response, in order.
    fn frames(response: &str) -> Vec<Value> {
        response
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|payload| *payload != "[DONE]")
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect()
    }

    #[test]
    fn stream_publishes_one_delta_per_validated_call() {
        let engine = Arc::new(ToolEngine::new(vec![
            Delta::Content("looking".into()),
            Delta::ToolCall(call("call_a", "get_weather", json!({"city": "Paris"}))),
            Delta::ToolCall(call("call_b", "get_weather", json!({"days": 2}))),
        ]));
        let harness = Harness::start(Arc::clone(&engine));
        let response = harness.post(&body());
        let frames = frames(&response);
        assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(frames[1]["choices"][0]["delta"]["content"], "looking");
        assert_eq!(
            frames[2]["choices"][0]["delta"]["tool_calls"][0]["index"],
            0
        );
        assert_eq!(
            frames[2]["choices"][0]["delta"]["tool_calls"][0]["function"],
            json!({"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"})
        );
        assert_eq!(
            frames[3]["choices"][0]["delta"]["tool_calls"][0]["index"],
            1
        );
        assert_eq!(frames[4]["choices"][0]["finish_reason"], "tool_calls");
        assert!(response.ends_with("data: [DONE]\n\n"));

        let chats = engine.chats();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0].choice, ToolChoice::Auto);
        assert!(chats[0].parallel_tool_calls);
        assert_eq!(chats[0].tools[0].name, "get_weather");
    }

    #[test]
    fn buffered_response_carries_the_tool_calls_message() {
        let engine = Arc::new(ToolEngine::new(vec![Delta::ToolCall(call(
            "call_a",
            "get_weather",
            json!({"city": "Paris"}),
        ))]));
        let harness = Harness::start(engine);
        let request = json!({
            "model": "local-test",
            "messages": [{"role": "user", "content": "U"}],
            "tools": [tool("get_weather")],
            "max_tokens": 16,
        });
        let response = harness.post(&request);
        let payload = response.split("\r\n\r\n").nth(1).unwrap();
        let payload: Value = serde_json::from_str(payload).unwrap();
        let choice = &payload["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], Value::Null);
        assert_eq!(choice["message"]["tool_calls"][0]["id"], "call_a");
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"Paris\"}"
        );
    }

    #[test]
    fn a_published_message_roundtrips_as_history() {
        let engine = Arc::new(ToolEngine::new(vec![Delta::ToolCall(call(
            "call_a",
            "get_weather",
            json!({"city": "Paris"}),
        ))]));
        let harness = Harness::start(Arc::clone(&engine));
        let response = harness.post(&json!({
            "model": "local-test",
            "messages": [{"role": "user", "content": "U"}],
            "tools": [tool("get_weather")],
            "max_tokens": 16,
        }));
        let payload = response.split("\r\n\r\n").nth(1).unwrap();
        let payload: Value = serde_json::from_str(payload).unwrap();
        let message = payload["choices"][0]["message"].clone();
        // A buffered call carries no streaming index, so the client sends back
        // exactly what it was given.
        assert!(message["tool_calls"][0].get("index").is_none());
        let call_id = message["tool_calls"][0]["id"].as_str().unwrap().to_owned();

        let response = harness.post(&json!({
            "model": "local-test",
            "messages": [
                {"role": "user", "content": "U"},
                message,
                {"role": "tool", "tool_call_id": call_id, "content": "sunny"},
            ],
            "tools": [tool("get_weather")],
            "max_tokens": 16,
            "stream": true,
        }));
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let chats = engine.chats();
        assert_eq!(chats.len(), 2);
        let ToolTurn::Assistant { calls, .. } = &chats[1].messages[1] else {
            panic!("expected the assistant turn, got {:?}", chats[1].messages);
        };
        assert_eq!(calls[0].id, call_id);
        assert_eq!(calls[0].arguments["city"], json!("Paris"));
        assert_eq!(
            chats[1].messages[2],
            ToolTurn::Result {
                call_id: call_id.clone(),
                content: "sunny".into(),
            }
        );
    }

    #[test]
    fn choice_modes_scope_what_the_engine_advertises() {
        let engine = Arc::new(ToolEngine::new(Vec::new()));
        let harness = Harness::start(Arc::clone(&engine));
        let mut two = body();
        two["tools"] = json!([tool("get_weather"), tool("get_time")]);
        for choice in [
            json!("none"),
            json!("auto"),
            json!("required"),
            json!({"type": "function", "function": {"name": "get_time"}}),
        ] {
            two["tool_choice"] = choice;
            assert!(harness.post(&two).starts_with("HTTP/1.1 200"));
        }
        two["parallel_tool_calls"] = json!(false);
        assert!(harness.post(&two).starts_with("HTTP/1.1 200"));
        let chats = engine.chats();
        let advertised: Vec<Vec<&str>> = chats
            .iter()
            .map(|chat| {
                chat.advertised()
                    .into_iter()
                    .map(|tool| tool.name.as_str())
                    .collect()
            })
            .collect();
        assert_eq!(
            advertised,
            vec![
                vec![],
                vec!["get_weather", "get_time"],
                vec!["get_weather", "get_time"],
                vec!["get_time"],
                vec!["get_time"],
            ]
        );
        assert_eq!(chats[2].choice, ToolChoice::Required);
        assert!(chats[3].parallel_tool_calls);
        assert!(!chats[4].parallel_tool_calls);
    }

    #[test]
    fn next_turn_results_bind_to_the_prior_call_ids() {
        let engine = Arc::new(ToolEngine::new(Vec::new()));
        let harness = Harness::start(Arc::clone(&engine));
        let turn = json!({
            "model": "local-test",
            "messages": [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_a", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                }]},
                {"role": "tool", "tool_call_id": "call_a", "content": "sunny"},
            ],
            "tools": [tool("get_weather")],
            "max_tokens": 16,
            "stream": true,
        });
        assert!(harness.post(&turn).starts_with("HTTP/1.1 200"));
        let chat = engine.chats().last().cloned().unwrap();
        assert_eq!(chat.messages.len(), 3);
        assert_eq!(
            chat.messages[1],
            ToolTurn::Assistant {
                content: String::new(),
                reasoning: String::new(),
                calls: vec![call("call_a", "get_weather", json!({"city": "Paris"}))],
            }
        );

        // A result that answers no pending call never reaches the engine.
        let mut wrong = turn.clone();
        wrong["messages"][2]["tool_call_id"] = json!("other");
        let response = harness.post(&wrong);
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
        assert!(response.contains("does not answer"));
        assert_eq!(engine.chats().len(), 1);
    }

    #[test]
    fn malformed_tool_bodies_are_rejected_before_the_engine() {
        let engine = Arc::new(ToolEngine::new(Vec::new()));
        let harness = Harness::start(Arc::clone(&engine));
        let base = body();
        let mut cases = Vec::new();
        let mut tools_not_array = base.clone();
        tools_not_array["tools"] = json!("none");
        cases.push(tools_not_array);
        let mut hosted = base.clone();
        hosted["tools"] = json!([{"type": "web_search"}]);
        cases.push(hosted);
        let mut unknown_choice = base.clone();
        unknown_choice["tool_choice"] = json!("maybe");
        cases.push(unknown_choice);
        let mut named_missing = base.clone();
        named_missing["tool_choice"] = json!({"type": "function", "function": {"name": "x"}});
        cases.push(named_missing);
        let mut parallel = base.clone();
        parallel["parallel_tool_calls"] = json!("yes");
        cases.push(parallel);
        let mut required_empty = base.clone();
        required_empty["tools"] = json!([]);
        required_empty["tool_choice"] = json!("required");
        cases.push(required_empty);
        let mut assistant_without_calls = base.clone();
        assistant_without_calls["messages"] = json!([
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "hello"},
            {"role": "tool", "tool_call_id": "a", "content": "r"},
        ]);
        cases.push(assistant_without_calls);
        let mut result_without_id = base.clone();
        result_without_id["messages"] = json!([
            {"role": "user", "content": "U"},
            {"role": "tool", "content": "r"},
        ]);
        cases.push(result_without_id);
        for case in cases {
            let response = harness.post(&case);
            assert!(response.starts_with("HTTP/1.1 400"), "{case}: {response}");
        }
        assert!(engine.chats().is_empty());
    }

    #[test]
    fn a_body_without_tools_keeps_the_text_route() {
        let engine = Arc::new(ToolEngine::new(Vec::new()));
        let harness = Harness::start(engine);
        let response = harness.post(&json!({
            "model": "local-test",
            "messages": [{"role": "user", "content": "U"}],
            "max_tokens": 16,
        }));
        assert!(response.starts_with("HTTP/1.1 503"), "{response}");
    }
}
