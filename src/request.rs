//! Transport-independent, text-only contract for the first CPU target route.
use crate::slots::SlotReceiver;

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

#[derive(Debug, PartialEq, Eq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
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
}

#[derive(Debug, PartialEq, Eq)]
pub enum StartError {
    Invalid(String),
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

pub trait ChatEngine: Send + Sync {
    /// Before returning a receiver, resolve the model, render the prompt, check the
    /// context budget and admit the slot. A dropped receiver cancels CPU execution.
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError>;
}
