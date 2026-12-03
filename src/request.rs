//! Transport-independent contracts for the first CPU target route.
mod image;
use crate::{profiles::ProfileError, slots::SlotReceiver};
pub use image::{ImageChat, ImagePart, ImagePrompt};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    /// Optional ceiling for the rendered prompt plus requested completion.
    pub context_limit: Option<usize>,
}

/// One client function a tool-enabled Chat request advertises. It is the
/// definition the pinned template renders, not a provider extension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDefinition {
    pub name: String,
    /// The client's description, if it sent one. The rendered tool object omits
    /// the key when it is absent, as the pinned template does.
    pub description: Option<String>,
    /// The declared parameter schema. A parameter type it names decides how a
    /// generated value is decoded; see [`ToolCall::arguments`].
    pub parameters: serde_json::Value,
}

/// What the client allows this response to call. `None` advertises no
/// definition at all, `Named` only its own, and `Required` advertises every
/// definition and may not answer without a call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

/// One function call the model emitted as a whole, validated frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// The identifier the answering result binds to.
    pub id: String,
    pub name: String,
    /// Advertised parameter values. A declared string stays the exact text the
    /// model wrote; every other declared type is the JSON value of that type.
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

impl ToolCall {
    /// The JSON object text an OpenAI client reads as `function.arguments`.
    pub fn arguments_json(&self) -> String {
        serde_json::Value::Object(self.arguments.clone()).to_string()
    }
}

/// One turn of a tool-enabled Chat request. `ChatRequest` keeps its text-only
/// fields, so a request that carries tools uses this shape instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolTurn {
    System(String),
    User(String),
    /// The assistant turn whose calls the following results answer. `reasoning`
    /// is the thinking block the pinned template replays for history.
    Assistant {
        content: String,
        reasoning: String,
        calls: Vec<ToolCall>,
    },
    /// One call result, bound to an earlier call by its identifier.
    Result {
        call_id: String,
        content: String,
    },
}

/// A tool-enabled Chat request: the text Chat fields plus the advertised
/// definitions, their choice policy and whether parallel calls are allowed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolChat {
    pub model: String,
    pub messages: Vec<ToolTurn>,
    pub max_tokens: usize,
    pub context_limit: Option<usize>,
    pub tools: Vec<ToolDefinition>,
    pub choice: ToolChoice,
    pub parallel_tool_calls: bool,
}

impl ToolChat {
    /// The definitions this request advertises: `Named` narrows to that one
    /// definition and `None` advertises nothing. The renderer and the
    /// generation policy both read this, so they cannot disagree.
    pub fn advertised(&self) -> Vec<&ToolDefinition> {
        match &self.choice {
            ToolChoice::None => Vec::new(),
            ToolChoice::Named(name) => self
                .tools
                .iter()
                .filter(|tool| &tool.name == name)
                .collect(),
            ToolChoice::Auto | ToolChoice::Required => self.tools.iter().collect(),
        }
    }
}

/// Prompt-only preflight input for token counting: no output allowance, no
/// sampling and no slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptRequest {
    pub model: String,
    pub messages: Vec<Message>,
}

/// A quality mode a client named with `X-Engine-Quality`. The M1 route is
/// lossless only: naming it selects no different path, and a binding rejects any
/// other value before the engine runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Lossless,
}

impl Quality {
    /// The exact value the extension accepts for this mode.
    pub fn name(self) -> &'static str {
        match self {
            Self::Lossless => "lossless",
        }
    }
}

/// The request controls a binding resolved before model resolution. `ChatRequest`
/// and `PromptRequest` keep their transport-independent fields, so an engine that
/// does not model these controls keeps the default `ChatEngine` methods.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Preflight {
    /// The absolute deadline the wire's ingress read started with. `None` is a
    /// direct call with no transport deadline.
    pub deadline: Option<Instant>,
    /// The quality the client asked for, or `None` when it sent no extension.
    pub quality: Option<Quality>,
}

impl Preflight {
    /// The ingress deadline has passed: do not resolve, render or reserve.
    pub fn expired(&self) -> bool {
        self.expired_at(Instant::now())
    }

    /// The same check against a supplied instant, so a caller can confirm the
    /// deadline still holds after a slow render without sleeping.
    pub fn expired_at(&self, now: Instant) -> bool {
        self.deadline.is_some_and(|deadline| now >= deadline)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    /// One whole validated call. A frame's bytes never reach `Content`, and a
    /// call is published only after its frame closed under the advertised schema.
    ToolCall(ToolCall),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ChatEnd {
    Finished {
        reason: FinishReason,
        completion_tokens: usize,
    },
    Failed(String),
    /// A failure after prefill with an authoritative public output frontier.
    FailedWithUsage {
        message: String,
        completion_tokens: usize,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum StartError {
    Invalid(String),
    /// The resolver's typed rejection. The binding maps the variant onto its own
    /// error schema; it never parses this message to pick a status.
    Profile(ProfileError),
    /// The request outlived its absolute ingress deadline before admission.
    Deadline,
    UnknownModel,
    Full,
    StateTooLarge(String),
    StateBusy(String),
    Unavailable(String),
}

pub struct Generation {
    pub prompt_tokens: usize,
    pub events: SlotReceiver<Delta, ChatEnd>,
}

/// What the loopback health route reports. The default engine was built before
/// its listener could serve, so it is already ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readiness {
    /// The listener is serving. Its health route is written by a live listener, so
    /// this holds in every response; a failed startup reports both stages false.
    pub live: bool,
    /// The renderer and tokenizer can count a prompt before the slot can run it.
    pub count_ready: bool,
    /// The checked canary passed: generation may start.
    pub text_ready: bool,
}

impl Readiness {
    pub const READY: Self = Self {
        live: true,
        count_ready: true,
        text_ready: true,
    };
}

pub trait ChatEngine: Send + Sync {
    /// Before returning a receiver, resolve the model, render the prompt, check the
    /// context budget and admit the slot. A dropped receiver cancels CPU execution.
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError>;

    /// Count the rendered prompt through the same model resolution, renderer and
    /// tokenizer as `start`, checking the prompt against the context ceiling
    /// without reserving output or admitting a slot. An implementation that does
    /// not share that preflight stays unavailable instead of guessing a count.
    fn count_tokens(&self, _request: PromptRequest) -> Result<usize, StartError> {
        Err(StartError::Unavailable(
            "token counting is not available for this engine".into(),
        ))
    }

    /// `start` with the controls the binding resolved. An engine that resolves
    /// profiles overrides this so the named quality and the ingress deadline reach
    /// its one preflight pass. The default refuses an already-expired deadline
    /// rather than dropping it, then calls `start`.
    fn start_with(
        &self,
        request: ChatRequest,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        self.start(request)
    }

    /// Plain Chat Completions, where an engine may opt into private mini-tools.
    /// Other text bindings keep using `start_with`; client tool requests take
    /// `start_tool_chat_with` even when their choice is `none`.
    fn start_plain_chat_with(
        &self,
        request: ChatRequest,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.start_with(request, preflight)
    }

    /// `start` for a request that carries client tools. An engine that renders
    /// the pinned tool template and parses its frames overrides this; the default
    /// refuses rather than dropping the tools and answering as plain text.
    fn start_tool_chat_with(
        &self,
        _request: ToolChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        Err(StartError::Unavailable(
            "tool calling is not available for this engine".into(),
        ))
    }

    /// Opt-in image generation. Engines that do not support media fail closed.
    fn start_image_chat_with(
        &self,
        _request: ImageChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        Err(StartError::Unavailable(
            "inline PNG input is not enabled".into(),
        ))
    }

    /// Count the full image prompt without encoding projected rows or admitting a slot.
    fn count_image_tokens_with(
        &self,
        _request: ImagePrompt,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        Err(StartError::Unavailable(
            "inline PNG input is not enabled".into(),
        ))
    }

    /// The counting counterpart of `start_with`: same resolution, renderer and
    /// tokenizer, plus the same request controls.
    fn count_tokens_with(
        &self,
        request: PromptRequest,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        self.count_tokens(request)
    }

    /// The readiness `GET /healthz` reports. An engine that finishes before its
    /// listener can serve is ready; one that builds beside the listener overrides
    /// this to publish its phases.
    fn readiness(&self) -> Readiness {
        Readiness::READY
    }

    /// A versioned observer snapshot of the serving engine. Direct embedders
    /// that do not own a producer report unavailable, not synthesized counters.
    fn engine_stats(&self) -> serde_json::Value {
        crate::telemetry::stats::unavailable()
    }

    /// Hold one decoded generation request until this engine may start it. The
    /// loopback binding calls this after body decode and before dispatch on the
    /// three generation routes; the two count routes and the health route never
    /// queue. `live` is false once the client disconnected or the server is
    /// stopping, so a queued request is not kept for a client that left.
    ///
    /// It answers how long the request actually waited, and the binding holds its
    /// ingress deadline still by exactly that much: time spent queued does not
    /// spend the engine preflight's remaining budget, and the deadline itself is
    /// never reset. `StartError::Full` means no admission seat or the bounded wait
    /// expired, which the binding reports as overload; `StartError::Unavailable`
    /// means startup failed and must not describe why. An engine with no startup
    /// phase waits for nothing.
    fn wait_for_startup(&self, _live: &dyn Fn() -> bool) -> Result<Duration, StartError> {
        Ok(Duration::ZERO)
    }
}
