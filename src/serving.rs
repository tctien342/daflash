//! The first CPU Chat route. No simulator, fallback text or external inference service.
#[cfg(test)]
use crate::scheduler::CpuByteBudget;
use crate::{
    cpu::greedy,
    model::{OutputToken, QfnTokenizer, ToolFrame},
    pack::QfnPack,
    profiles::ProfileError,
    request::{
        ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, ImageChat, ImagePrompt,
        Preflight, PromptRequest, StartError, ToolCall, ToolChat, ToolChoice, ToolDefinition,
    },
    scheduler::CpuByteAdmissionError,
    slots::{SlotPool, SlotWriter, SubmitError},
    tools_media::{MiniBatchFrame, MiniBatchInput, MiniBatchRunner, ToolCallFrame},
};
#[cfg(test)]
use std::sync::Arc;
use std::{
    fmt::Display,
    num::NonZeroUsize,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

mod coordinator;
pub mod cpu_pools;
mod prefill;
pub(crate) mod session;
pub mod startup;
use coordinator::CpuCoordinator;
pub use cpu_pools::{CpuPoolConfig, CpuPoolSet, NumaPolicy, PoolGroup};
use prefill::{Prefill, Progress};
use session::{OwnedCpuSession, SessionError};

#[cfg(test)]
mod admission;
#[cfg(test)]
mod cpu_wire_tests;
#[cfg(test)]
mod mod04_readiness;
#[cfg(test)]
mod verification;

pub const MODEL: &str = "qwen3.8-flash-next";
/// Shared logical state cap, independent of weight snapshots and scratch RSS.
pub const DEFAULT_STATE_BUDGET_MIB: usize = 1024;

pub struct CpuChat(CpuCoordinator);

impl CpuChat {
    /// Do not bind a text-ready route on the strength of `inspect` alone. Exercise
    /// the complete scalar target before admitting the first request.
    pub fn prepare(pack: QfnPack, slots: usize, context_limit: usize) -> Result<Self, String> {
        Self::prepare_with_state_budget(pack, slots, context_limit, DEFAULT_STATE_BUDGET_MIB << 20)
    }

    pub fn prepare_with_state_budget(
        pack: QfnPack,
        slots: usize,
        context_limit: usize,
        state_budget_bytes: usize,
    ) -> Result<Self, String> {
        CpuCoordinator::prepare(pack, slots, context_limit, state_budget_bytes, None).map(Self)
    }
}

impl ChatEngine for CpuChat {
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
        self.0.offer(request, Preflight::default())
    }

    fn start_with(
        &self,
        request: ChatRequest,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.0.offer(request, preflight)
    }

    fn start_plain_chat_with(
        &self,
        request: ChatRequest,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        // Temporary development seam, default off. A production setting belongs
        // to Runtime's CLI/YAML startup configuration, not a wire field.
        match std::env::var_os("DAFLASH_MINI_TOOL_JOURNAL_DIR") {
            Some(directory) => self.0.offer_mini_chat(request, preflight, directory.into()),
            None => self.start_with(request, preflight),
        }
    }

    fn start_tool_chat_with(
        &self,
        request: ToolChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.0.offer_tool_chat(request, preflight)
    }

    fn start_image_chat_with(
        &self,
        request: ImageChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.0.offer_image_chat(request, preflight)
    }

    fn count_image_tokens_with(
        &self,
        request: ImagePrompt,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        self.0.count_image_tokens(request, preflight)
    }

    fn count_tokens(&self, request: PromptRequest) -> Result<usize, StartError> {
        self.0.count_tokens(request, Preflight::default())
    }

    fn count_tokens_with(
        &self,
        request: PromptRequest,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        self.0.count_tokens(request, preflight)
    }
}

// Q=0: never look at slots until position-zero bytes are charged. The
// ledger mutex is released before try_submit takes the pool mutex.
fn submit_immediate<A: Send + 'static, D: Send + 'static, E: Send + 'static>(
    pool: &SlotPool<D, E>,
    reserve: impl FnOnce() -> Result<A, SessionError>,
    run: impl FnOnce(A, &mut SlotWriter<D, E>) -> E + Send + 'static,
) -> Result<crate::slots::SlotReceiver<D, E>, StartError> {
    let admission = reserve().map_err(|e| match e {
        SessionError::Budget(CpuByteAdmissionError::TooLarge { .. }) => {
            StartError::StateTooLarge(e.to_string())
        }
        SessionError::Budget(CpuByteAdmissionError::Full { .. }) => {
            StartError::StateBusy(e.to_string())
        }
        _ => StartError::Unavailable(e.to_string()),
    })?;
    #[cfg(test)]
    mod04_readiness::observe(|| mod04_readiness::Event::Offer);
    pool.try_submit(move |slot| run(admission, slot))
        .map_err(|e| match e {
            SubmitError::Full => StartError::Full,
            SubmitError::Spawn(e) => StartError::Unavailable(e.to_string()),
        })
}

/// Keep the resolver's typed rejection for the binding, which owns its error
/// schema: a missing capability and a bad request are distinct variants, and no
/// caller has to re-derive a status from a message.
pub(crate) fn start_error(e: ProfileError) -> StartError {
    StartError::Profile(e)
}

type Writer = SlotWriter<Delta, ChatEnd>;

const PREFILL_QUANTUM: NonZeroUsize = NonZeroUsize::new(32).unwrap();

/// One response publishes at most this many calls (AUX-01's batch bound).
const MAX_TOOL_CALLS: usize = 8;

fn tool_call_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!("call_df_{:x}", NEXT.fetch_add(1, Ordering::Relaxed))
}

/// The calls one tool-enabled generation may publish. The advertised definitions
/// scope parameter decoding, the client's choice scopes the name and the count,
/// and `parallel` bounds how many frames may close.
struct ToolCalls {
    tools: Vec<ToolDefinition>,
    choice: ToolChoice,
    parallel: bool,
    frame: Option<ToolCallFrame>,
    calls: usize,
}

impl ToolCalls {
    fn new(chat: &ToolChat) -> Self {
        Self {
            tools: chat.advertised().into_iter().cloned().collect(),
            choice: chat.choice.clone(),
            parallel: chat.parallel_tool_calls,
            frame: None,
            calls: 0,
        }
    }

    fn is_open(&self) -> bool {
        self.frame.is_some()
    }

    /// A control marker inside a frame means the model left the format, so
    /// nothing it wrote after the marker may be published.
    fn check_idle(&self) -> Result<(), String> {
        match self.frame.is_some() {
            true => Err("a control marker interrupted a tool-call frame".into()),
            false => Ok(()),
        }
    }

    fn open(&mut self) -> Result<(), String> {
        if self.frame.is_some() {
            return Err("a tool-call frame opened inside another".into());
        }
        if self.choice == ToolChoice::None {
            return Err("this request allows no tool calls".into());
        }
        self.frame = Some(ToolCallFrame::default());
        Ok(())
    }

    fn push(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.frame
            .as_mut()
            .ok_or("tool-call bytes outside a frame")?
            .push(bytes)
            .map_err(|_| "a tool-call frame exceeds 8 KiB or is not valid UTF-8".to_string())
    }

    fn close(&mut self) -> Result<ToolCall, String> {
        let frame = self
            .frame
            .take()
            .ok_or("a tool-call frame closed without opening")?;
        if !self.parallel && self.calls > 0 {
            return Err("this request allows one tool call".into());
        }
        if self.calls == MAX_TOOL_CALLS {
            return Err("the response exceeded eight tool calls".into());
        }
        let (name, arguments) = frame.finish(&self.tools)?;
        if let ToolChoice::Named(named) = &self.choice
            && *named != name
        {
            return Err(format!("the request allows only the function {named:?}"));
        }
        self.calls += 1;
        Ok(ToolCall {
            id: tool_call_id(),
            name,
            arguments,
        })
    }

    /// The stream ended: an unclosed frame and a required call that never arrived
    /// are failures, not a shorter answer.
    fn finish(&self) -> Result<(), String> {
        if self.frame.is_some() {
            return Err("a tool-call frame did not close before the response ended".into());
        }
        match self.choice {
            ToolChoice::Required | ToolChoice::Named(_) if self.calls == 0 => {
                Err("this request requires a tool call but the model emitted none".into())
            }
            _ => Ok(()),
        }
    }
}

fn generate_tool_target<T: ChargedTarget>(
    cpu: T,
    tok: &impl TargetText,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
    mut calls: ToolCalls,
) -> Result<ChatEnd, String> {
    generate_with_tools(
        Prefill::new(prompt, cpu)?,
        tok,
        limit,
        slot,
        CallMode::Client(&mut calls),
    )
}

/// Physical context reserved in addition to the client output allowance. The
/// budget covers both sampled frame IDs and injected result/prefix IDs.
const MINI_PRIVATE_TOKENS: usize = 512;
const MINI_RESULT_TOKENS: usize = 128;
const MINI_ROUNDS: usize = 2;

/// Request-local mini-tool state. A plain answer that uses no private calls
/// leaves no journal behind.
struct MiniCalls<'tok> {
    tokenizer: &'tok QfnTokenizer,
    directory: PathBuf,
    runner: Option<MiniBatchRunner>,
    frame: Option<MiniBatchFrame>,
    spent: usize,
    rounds: usize,
}

impl<'tok> MiniCalls<'tok> {
    fn new(tokenizer: &'tok QfnTokenizer, directory: PathBuf) -> Self {
        Self {
            tokenizer,
            directory,
            runner: None,
            frame: None,
            spent: 0,
            rounds: 0,
        }
    }

    fn is_open(&self) -> bool {
        self.frame.is_some()
    }

    fn check_idle(&self) -> Result<(), String> {
        if self.is_open() {
            return Err("an unfinished private mini-tool frame was interrupted".into());
        }
        Ok(())
    }

    fn spend_frame_token(&mut self) -> Result<(), String> {
        // Leave room for the result before accepting the next frame ID.
        if self.spent >= MINI_PRIVATE_TOKENS - MINI_RESULT_TOKENS {
            return Err("private mini-tool context allowance exhausted".into());
        }
        self.spent += 1;
        Ok(())
    }

    fn open(&mut self, thinking: bool) -> Result<(), String> {
        self.check_idle()?;
        if !thinking {
            return Err("a private mini-tool frame is only allowed during thinking".into());
        }
        if self.rounds == MINI_ROUNDS {
            return Err("private mini-tool round allowance exhausted".into());
        }
        self.frame = Some(MiniBatchFrame::new());
        Ok(())
    }

    fn push(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.frame
            .as_mut()
            .ok_or("private mini-tool frame is not open")?
            .push(bytes)
            .map_err(|error| format!("private mini-tool frame refused: {}", error.code()))
    }

    fn close(&mut self, slot: &mut Writer, boundary: u64) -> Result<Vec<u32>, String> {
        let batch = self
            .frame
            .take()
            .ok_or("private mini-tool frame is not open")?
            .finish()
            .map_err(|error| format!("private mini-tool frame refused: {}", error.code()))?;
        let runner = match &mut self.runner {
            Some(runner) => runner,
            empty @ None => {
                let runner = slot
                    .step(|| MiniBatchRunner::create(&self.directory))
                    .map_err(|e| e.to_string())?
                    .map_err(|error| {
                        format!("private mini-tool journal unavailable: {}", error.code())
                    })?;
                empty.insert(runner)
            }
        };
        let unix_seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|value| i64::try_from(value.as_secs()).ok())
            .ok_or("private mini-tool clock is unavailable")?;
        // This synchronous job keeps the slot's generation while the journal
        // runs. A checked no-op tests ownership at each durable boundary.
        let result = runner
            .run(
                &batch,
                MiniBatchInput {
                    boundary,
                    unix_seconds,
                },
                || slot.step(|| ()).is_ok(),
            )
            .map_err(|error| format!("private mini-tool batch refused: {}", error.code()))?;
        let mut continuation = crate::model::render_mini_continuation(self.tokenizer, &result)?;
        if continuation.len() > MINI_RESULT_TOKENS {
            continuation = crate::model::render_mini_continuation(
                self.tokenizer,
                &serde_json::json!({"error": "result_too_large"}),
            )?;
        }
        if continuation.len() > MINI_RESULT_TOKENS {
            return Err("private mini-tool response allowance exhausted".into());
        }
        self.spent += continuation.len();
        self.rounds += 1;
        Ok(continuation)
    }
}

fn generate_mini_target<T: ChargedTarget>(
    cpu: T,
    tokenizer: &QfnTokenizer,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
    directory: PathBuf,
) -> Result<ChatEnd, String> {
    let mut mini = MiniCalls::new(tokenizer, directory);
    generate_with_tools(
        Prefill::new(prompt, cpu)?,
        tokenizer,
        limit,
        slot,
        CallMode::Mini(&mut mini),
    )
}

/// Admission chooses this mode once. A client's tool named `engine_mini_batch`
/// never enters the engine-owned namespace, even during thinking.
enum CallMode<'a, 'tok> {
    Text,
    Client(&'a mut ToolCalls),
    Mini(&'a mut MiniCalls<'tok>),
}

impl CallMode<'_, '_> {
    fn marker(&self, tok: &impl TargetText, id: u32) -> Option<ToolFrame> {
        match self {
            Self::Text => None,
            Self::Client(_) | Self::Mini(_) => tok.tool_frame(id),
        }
    }

    fn check_idle(&self) -> Result<(), String> {
        match self {
            Self::Text => Ok(()),
            Self::Client(calls) => calls.check_idle(),
            Self::Mini(calls) => calls.check_idle(),
        }
    }

    fn finish(&self) -> Result<(), String> {
        match self {
            Self::Client(calls) => calls.finish(),
            _ => self.check_idle(),
        }
    }

    /// Keep a frame out of the public byte stream until a committed close.
    fn take_bytes(&mut self, bytes: &[u8]) -> Result<bool, String> {
        match self {
            Self::Client(calls) if calls.is_open() => calls.push(bytes)?,
            Self::Mini(calls) if calls.is_open() => calls.push(bytes)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

trait ChargedTarget {
    type Error: Display;

    fn position(&self) -> u64;
    fn step(&mut self, id: u32) -> Result<Vec<f32>, Self::Error>;

    #[cfg(test)]
    fn kv_rows(&self) -> &[[f32; 4]] {
        &[]
    }
}

impl ChargedTarget for OwnedCpuSession {
    type Error = SessionError;

    fn position(&self) -> u64 {
        OwnedCpuSession::position(self)
    }

    fn step(&mut self, id: u32) -> Result<Vec<f32>, Self::Error> {
        OwnedCpuSession::step(self, id)
    }
}

trait TargetText {
    fn select(&self, logits: &[f32]) -> Option<u32>;
    fn classify(&self, id: u32) -> Option<OutputToken>;
    /// The reserved `<tool_call>` delimiter this ID names. Only the pinned codec
    /// answers; every other target keeps the text route's classification.
    fn tool_frame(&self, _id: u32) -> Option<ToolFrame> {
        None
    }
    fn text_bytes(&self, id: u32) -> Result<Vec<u8>, String>;
    fn starts_in_reasoning(&self) -> bool;

    fn decision(&self, logits: &[f32]) -> Result<(u32, OutputToken), String> {
        let id = self.select(logits).ok_or("no finite target decision")?;
        let kind = self.classify(id).ok_or_else(|| {
            format!("target selected unsupported control ID {id} on the text-only route")
        })?;
        Ok((id, kind))
    }
}

impl TargetText for QfnTokenizer {
    fn select(&self, logits: &[f32]) -> Option<u32> {
        greedy(logits)
    }

    fn classify(&self, id: u32) -> Option<OutputToken> {
        self.classify_output(id)
    }

    fn tool_frame(&self, id: u32) -> Option<ToolFrame> {
        QfnTokenizer::tool_frame(self, id)
    }

    fn text_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        self.decode_bytes(&[id])
    }

    fn starts_in_reasoning(&self) -> bool {
        true
    }
}

fn generate_for_target(
    cpu: impl ChargedTarget,
    tok: &impl TargetText,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    generate_from_prefill(Prefill::new(prompt, cpu)?, tok, limit, slot)
}

fn generate_from_prefill<T: ChargedTarget>(
    prefill: Prefill<T>,
    tok: &impl TargetText,
    limit: usize,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    generate_with_tools(prefill, tok, limit, slot, CallMode::Text)
}

/// One sampled ID's meaning: a committed text route token or a reserved frame
/// marker on a tool-enabled generation.
enum Step {
    Stop,
    /// `true` opens thinking, `false` closes it.
    Think(bool),
    Text,
    LiteralFrame(&'static [u8]),
    Frame(ToolFrame),
}

fn generate_with_tools<T: ChargedTarget>(
    mut prefill: Prefill<T>,
    tok: &impl TargetText,
    limit: usize,
    slot: &mut Writer,
    calls: CallMode<'_, '_>,
) -> Result<ChatEnd, String> {
    // Chunk boundaries are local to this worker; this isn't a scheduling yield.
    let (cpu, logits) = loop {
        match prefill.advance(slot, PREFILL_QUANTUM)? {
            Progress::Pending(next) => prefill = next,
            Progress::Complete { cpu, logits } => break (cpu, logits),
        }
    };
    generate_from_prompt_tail((cpu, logits), tok, limit, slot, calls)
}

fn generate_from_prompt_tail(
    (cpu, logits): (impl ChargedTarget, Vec<f32>),
    tok: &impl TargetText,
    limit: usize,
    slot: &mut Writer,
    calls: CallMode<'_, '_>,
) -> Result<ChatEnd, String> {
    crate::telemetry::serving::decode();
    let is_mini = matches!(calls, CallMode::Mini(_));
    let mut committed = 0;
    match decode_with_tools(cpu, logits, tok, limit, slot, calls, &mut committed) {
        Err(message) if is_mini => Ok(ChatEnd::FailedWithUsage {
            message,
            completion_tokens: committed,
        }),
        result => result,
    }
}

fn decode_with_tools<T: ChargedTarget>(
    mut cpu: T,
    mut logits: Vec<f32>,
    tok: &impl TargetText,
    limit: usize,
    slot: &mut Writer,
    mut calls: CallMode<'_, '_>,
    committed: &mut usize,
) -> Result<ChatEnd, String> {
    let mut output = OutputText {
        reasoning: tok.starts_in_reasoning(),
        pending: Vec::new(),
    };
    // Text right after a closed frame is the format's separator, not answer text.
    let mut after_call = false;
    while *committed < limit {
        let id = tok.select(&logits).ok_or("no finite target decision")?;
        let step = match calls.marker(tok, id) {
            // Outside thinking these are public text on the mini route. Retire
            // the original ID and count it once, not once per spelling byte.
            Some(frame) if matches!(calls, CallMode::Mini(_)) && !output.reasoning => {
                Step::LiteralFrame(match frame {
                    ToolFrame::Open => b"<tool_call>",
                    ToolFrame::Close => b"</tool_call>",
                })
            }
            Some(frame) => Step::Frame(frame),
            None => match tok.classify(id) {
                Some(OutputToken::Stop) => Step::Stop,
                Some(OutputToken::ThinkStart) => Step::Think(true),
                Some(OutputToken::ThinkEnd) => Step::Think(false),
                Some(OutputToken::Text) => Step::Text,
                None => {
                    return Err(format!(
                        "target selected unsupported control ID {id} on the text-only route"
                    ));
                }
            },
        };
        if matches!(step, Step::Stop) {
            output.flush(slot)?;
            calls.finish()?;
            return Ok(ChatEnd::Finished {
                reason: FinishReason::Stop,
                completion_tokens: *committed,
            });
        }
        let private = match &mut calls {
            CallMode::Mini(mini) if mini.is_open() || matches!(step, Step::Frame(_)) => {
                mini.spend_frame_token()?;
                true
            }
            _ => false,
        };
        // Keep materialized state at the same frontier as published tokens. A
        // canceled CPU call owns its old session until it returns; its logits
        // and its state cannot become a different request's output/checkpoint.
        drop(logits);
        #[cfg(test)]
        let before = cpu.position();
        logits = slot
            .step(|| cpu.step(id))
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        #[cfg(test)]
        mod04_readiness::observe(|| mod04_readiness::Event::FeedbackRetired {
            id,
            before,
            after: cpu.position(),
            row: logits.clone(),
            kv: cpu.kv_rows().to_vec(),
        });
        match step {
            Step::Stop => unreachable!(),
            Step::Frame(ToolFrame::Open) => {
                output.flush(slot)?;
                match &mut calls {
                    CallMode::Client(client) => client.open()?,
                    CallMode::Mini(mini) => mini.open(output.reasoning)?,
                    CallMode::Text => unreachable!("text cannot classify a frame marker"),
                }
                after_call = false;
            }
            Step::Frame(ToolFrame::Close) => {
                match &mut calls {
                    CallMode::Client(client) => {
                        let call = client.close()?;
                        slot.commit(Delta::ToolCall(call))
                            .map_err(|e| e.to_string())?;
                        after_call = true;
                    }
                    CallMode::Mini(mini) => {
                        // The close token has retired. Store the batch before
                        // appending its result to this same slot's frontier.
                        let boundary = cpu.position();
                        let continuation = mini.close(slot, boundary)?;
                        for token in continuation {
                            drop(logits);
                            logits = slot
                                .step(|| cpu.step(token))
                                .map_err(|e| e.to_string())?
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    CallMode::Text => unreachable!("text cannot classify a frame marker"),
                }
            }
            Step::Think(thinking) => {
                calls.check_idle()?;
                if let Some(delta) = output.switch_reasoning(thinking) {
                    slot.commit(delta).map_err(|e| e.to_string())?;
                }
            }
            Step::Text | Step::LiteralFrame(_) => {
                let decoded;
                let bytes = if let Step::LiteralFrame(bytes) = step {
                    bytes
                } else {
                    decoded = tok.text_bytes(id)?;
                    &decoded
                };
                if !calls.take_bytes(bytes)?
                    && !(after_call && bytes.iter().all(u8::is_ascii_whitespace))
                {
                    after_call = false;
                    if let Some(text) = output.push(bytes, false) {
                        #[cfg(test)]
                        mod04_readiness::observe(|| mod04_readiness::Event::BeforeCommit {
                            id,
                            position: cpu.position(),
                        });
                        let outcome = slot.commit(text);
                        #[cfg(test)]
                        mod04_readiness::observe(|| mod04_readiness::Event::Commit { id, outcome });
                        outcome.map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        // Same successful non-stop token frontier as completion usage. A text
        // commit that fails above does not advance it; SSE can coalesce tokens.
        if !private {
            *committed += 1;
            crate::telemetry::serving::output();
        }
    }
    output.flush(slot)?;
    calls.finish()?;
    Ok(ChatEnd::Finished {
        reason: FinishReason::Length,
        completion_tokens: limit,
    })
}

// Existing reduced wire and PLE fixtures borrow the concrete QFN codec.
#[cfg(test)]
fn generate_after_bind(
    cpu: OwnedCpuSession,
    tokenizer: &QfnTokenizer,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    generate_for_target(cpu, tokenizer, prompt, limit, slot)
}

#[cfg(test)]
pub(crate) fn generate_disk_ple_for_test(
    pack: Arc<crate::pack::disk_ple::CachedDiskPlePack>,
    budget: &CpuByteBudget,
    tokenizer: &QfnTokenizer,
    prompt: Vec<u32>,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    let cpu = slot
        .step(|| session::bind_disk_ple_for_test(pack, budget))
        .map_err(|e| e.to_string())??;
    generate_after_bind(cpu, tokenizer, prompt, 1, slot)
}

struct OutputText {
    reasoning: bool,
    pending: Vec<u8>,
}

impl OutputText {
    /// Materialize one non-stop decision without owning transport credit.
    fn materialize(
        &mut self,
        tok: &impl TargetText,
        id: u32,
        kind: OutputToken,
    ) -> Result<Option<Delta>, String> {
        match kind {
            OutputToken::Stop => unreachable!("stop has no feedback row"),
            OutputToken::ThinkStart | OutputToken::ThinkEnd => {
                Ok(self.switch_reasoning(matches!(kind, OutputToken::ThinkStart)))
            }
            OutputToken::Text => Ok(self.push(&tok.text_bytes(id)?, false)),
        }
    }

    fn switch_reasoning(&mut self, reasoning: bool) -> Option<Delta> {
        let delta = self.push(&[], true);
        self.reasoning = reasoning;
        delta
    }

    fn flush(&mut self, slot: &mut Writer) -> Result<(), String> {
        if let Some(text) = self.push(&[], true) {
            slot.commit(text).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    // UTF-8 can cross BPE token boundaries. Keep only a potentially valid
    // trailing code point; replacement behavior matches decoding concatenated bytes.
    fn push(&mut self, bytes: &[u8], finish: bool) -> Option<Delta> {
        self.pending.extend_from_slice(bytes);
        let mut start = 0;
        let mut out = String::new();
        while start < self.pending.len() {
            let tail = &self.pending[start..];
            match std::str::from_utf8(tail) {
                Ok(s) => {
                    out.push_str(s);
                    start = self.pending.len();
                }
                Err(e) => {
                    out.push_str(
                        std::str::from_utf8(&tail[..e.valid_up_to()]).expect("valid prefix"),
                    );
                    start += e.valid_up_to();
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{fffd}');
                            start += n;
                        }
                        None if finish => {
                            out.push('\u{fffd}');
                            start = self.pending.len();
                        }
                        None => break,
                    }
                }
            }
        }
        self.pending.drain(..start);
        if out.is_empty() {
            None
        } else if self.reasoning {
            Some(Delta::Reasoning(out))
        } else {
            Some(Delta::Content(out))
        }
    }
}

#[cfg(test)]
pub(crate) use tests::script_mini_for_wire;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{EOT_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID};
    use crate::slots::SlotEvent;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;
    #[test]
    fn committed_utf8_spans_bpe_boundaries_and_flushes_once() {
        let mut out = OutputText {
            reasoning: true,
            pending: vec![],
        };
        assert_eq!(out.push(&[0xf0, 0x9f], false), None);
        assert_eq!(
            out.push(&[0x9a, 0x80], false),
            Some(Delta::Reasoning("🚀".into()))
        );
        out.reasoning = false;
        assert_eq!(
            out.push(&[b'!', 0xff, 0xe2], false),
            Some(Delta::Content("!�".into()))
        );
        assert_eq!(out.push(&[], true), Some(Delta::Content("\u{fffd}".into())));
        assert_eq!(out.push(&[], true), None);
    }

    const FRAME: &str = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
</function>\n";

    fn definition(name: &str) -> ToolDefinition {
        ToolDefinition {
            name: name.into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
        }
    }

    fn tool_calls(choice: ToolChoice, parallel: bool) -> ToolCalls {
        ToolCalls::new(&ToolChat {
            model: "local".into(),
            messages: Vec::new(),
            max_tokens: 1,
            context_limit: None,
            tools: vec![definition("get_weather"), definition("other")],
            choice,
            parallel_tool_calls: parallel,
        })
    }

    fn close(calls: &mut ToolCalls, body: &str) -> Result<ToolCall, String> {
        calls.open()?;
        calls.push(body.as_bytes())?;
        calls.close()
    }

    #[test]
    fn a_required_choice_may_not_finish_without_a_call() {
        let mut one = tool_calls(ToolChoice::Required, true);
        assert!(one.finish().unwrap_err().contains("requires a tool call"));
        assert_eq!(close(&mut one, FRAME).unwrap().name, "get_weather");
        one.finish().unwrap();
    }

    #[test]
    fn a_single_call_limit_never_publishes_a_second() {
        let mut one = tool_calls(ToolChoice::Auto, false);
        close(&mut one, FRAME).unwrap();
        let error = close(&mut one, FRAME).unwrap_err();
        assert!(error.contains("one tool call"), "{error}");
        one.finish().unwrap();
    }

    #[test]
    fn a_named_choice_advertises_and_accepts_only_that_function() {
        let mut one = tool_calls(ToolChoice::Named("other".into()), true);
        let error = close(&mut one, FRAME).unwrap_err();
        assert!(error.contains("was not advertised"), "{error}");
        assert!(one.finish().is_err());

        let mut none = tool_calls(ToolChoice::None, true);
        assert!(none.open().unwrap_err().contains("no tool calls"));
        assert!(none.finish().is_ok());
    }

    #[test]
    fn an_unclosed_frame_and_an_unknown_name_fail_closed() {
        let mut one = tool_calls(ToolChoice::Auto, true);
        one.open().unwrap();
        one.push(b"\n<function=get_weather>\n").unwrap();
        assert!(one.finish().unwrap_err().contains("did not close"));
        assert!(one.close().is_err());

        let mut unknown = tool_calls(ToolChoice::Auto, true);
        let error = close(&mut unknown, &FRAME.replace("get_weather", "other_name")).unwrap_err();
        assert!(error.contains("was not advertised"), "{error}");
    }

    /// A scripted target: the loop consumes committed token IDs, so a fixture can
    /// hand it frame markers and one-byte pieces exactly as a decode would.
    struct ScriptedCpu {
        position: u64,
        stepped: Option<std::sync::Arc<std::sync::Mutex<Vec<u32>>>>,
    }

    impl ChargedTarget for ScriptedCpu {
        type Error = String;

        fn position(&self) -> u64 {
            self.position
        }

        fn step(&mut self, id: u32) -> Result<Vec<f32>, String> {
            self.position += 1;
            if let Some(stepped) = &self.stepped {
                stepped.lock().unwrap().push(id);
            }
            Ok(vec![0.0])
        }
    }

    struct ScriptedText {
        ids: Vec<u32>,
        at: AtomicUsize,
        tokenizer: QfnTokenizer,
    }

    impl TargetText for ScriptedText {
        fn select(&self, _logits: &[f32]) -> Option<u32> {
            let at = self.at.fetch_add(1, Ordering::SeqCst);
            self.ids.get(at).copied()
        }

        fn classify(&self, id: u32) -> Option<OutputToken> {
            self.tokenizer.classify_output(id)
        }

        fn tool_frame(&self, id: u32) -> Option<ToolFrame> {
            self.tokenizer.tool_frame(id)
        }

        fn text_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
            self.tokenizer.decode_bytes(&[id])
        }

        fn starts_in_reasoning(&self) -> bool {
            false
        }
    }

    /// Use the real mini decoder and slot, but script QFN's choices so wire
    /// fixtures can check all projections without opening a pack.
    pub(crate) fn script_mini_for_wire(
        slot: &mut Writer,
        directory: PathBuf,
        after_thinking: bool,
        body: &str,
    ) -> ChatEnd {
        let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let mut ids = vec![crate::model::THINK_START_ID];
        ids.extend(tokenizer.encode("thinking").unwrap());
        if after_thinking {
            ids.push(crate::model::THINK_END_ID);
        }
        ids.push(TOOL_CALL_OPEN_ID);
        ids.extend(tokenizer.encode(body).unwrap());
        if after_thinking {
            ids.push(TOOL_CALL_CLOSE_ID);
            ids.extend(tokenizer.encode(" answer").unwrap());
        }
        ids.push(EOT_ID);
        let limit = ids.len();
        let tok = ScriptedText {
            ids,
            at: AtomicUsize::new(0),
            tokenizer,
        };
        let mut mini = MiniCalls::new(&tok.tokenizer, directory);
        let cpu = ScriptedCpu {
            position: 0,
            stepped: None,
        };
        generate_with_tools(
            Prefill::new(vec![0, 2], cpu).unwrap(),
            &tok,
            limit,
            slot,
            CallMode::Mini(&mut mini),
        )
        .unwrap()
    }

    /// Drive the tool-enabled loop over one scripted token list through the real
    /// slot pool, then answer its committed events and terminal.
    fn run_script(ids: Vec<u32>, calls: ToolCalls) -> (Vec<Delta>, ChatEnd) {
        let limit = ids.len();
        let tok = ScriptedText {
            ids,
            at: AtomicUsize::new(0),
            tokenizer: QfnTokenizer::for_reduced_cpu(*b"ABC"),
        };
        let pool = SlotPool::<Delta, ChatEnd>::new(1, 8);
        let mut events = pool
            .try_submit(move |slot| {
                let mut calls = calls;
                generate_with_tools(
                    Prefill::new(
                        vec![0, 2],
                        ScriptedCpu {
                            position: 0,
                            stepped: None,
                        },
                    )
                    .unwrap(),
                    &tok,
                    limit,
                    slot,
                    CallMode::Client(&mut calls),
                )
                .unwrap_or_else(ChatEnd::Failed)
            })
            .unwrap();
        let mut deltas = Vec::new();
        loop {
            match events.recv_timeout(Duration::from_secs(5)).unwrap() {
                SlotEvent::Delta(delta) => {
                    deltas.push(delta);
                    events.ack();
                }
                SlotEvent::End(end) => return (deltas, end),
            }
        }
    }

    #[test]
    fn prompt_tail_drives_decode_without_replaying_the_prompt() {
        use std::sync::{Arc, Mutex};

        let trace = Arc::new(Mutex::new(Vec::new()));
        let cpu = ScriptedCpu {
            position: 33,
            stepped: Some(Arc::clone(&trace)),
        };
        let pool = SlotPool::<Delta, ChatEnd>::new(1, 8);
        let mut events = pool
            .try_submit(move |slot| {
                let tok = QfnTokenizer::for_reduced_cpu(*b"ABC");
                generate_from_prompt_tail(
                    (cpu, vec![0.0, 1.0, -1.0]),
                    &tok,
                    1,
                    slot,
                    CallMode::Text,
                )
                .unwrap_or_else(ChatEnd::Failed)
            })
            .unwrap();
        assert!(matches!(
            events.recv_timeout(Duration::from_secs(5)).unwrap(),
            SlotEvent::Delta(Delta::Reasoning(text)) if text == "B"
        ));
        events.ack();
        assert!(matches!(
            events.recv_timeout(Duration::from_secs(5)).unwrap(),
            SlotEvent::End(ChatEnd::Finished {
                reason: FinishReason::Length,
                completion_tokens: 1
            })
        ));
        assert_eq!(*trace.lock().unwrap(), [1]);
    }

    #[test]
    fn a_private_batch_injects_only_model_input_and_excludes_private_output_usage() {
        use crate::model::{
            THINK_END_ID, THINK_START_ID, TOOL_RESPONSE_CLOSE_ID, TOOL_RESPONSE_OPEN_ID,
        };
        use std::sync::{Arc, Mutex};

        // A new trusted directory, not an HTTP/client-supplied path or identity.
        let directory =
            std::env::temp_dir().join(format!("daflash-private-serving-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(directory.clone());
        let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let body = concat!(
            "\n<function=engine_mini_batch>\n<parameter=items>\n",
            r#"[{"id":1,"tool":"calculator","arguments":{"expression":"8*9"}},{"id":2,"tool":"calculator","arguments":{"expression":"$1/4"}}]"#,
            "\n</parameter>\n</function>\n",
        );
        let mut ids = vec![THINK_START_ID, TOOL_CALL_OPEN_ID];
        ids.extend(tokenizer.encode(body).unwrap());
        ids.extend([TOOL_CALL_CLOSE_ID, THINK_END_ID]);
        ids.extend(tokenizer.encode("OK").unwrap());
        ids.push(EOT_ID);
        let trace = Arc::new(Mutex::new(Vec::new()));
        let cpu = ScriptedCpu {
            position: 0,
            stepped: Some(Arc::clone(&trace)),
        };
        let pool = SlotPool::<Delta, ChatEnd>::new(1, 8);
        let mut events = pool
            .try_submit(move |slot| {
                let tok = ScriptedText {
                    ids,
                    at: AtomicUsize::new(0),
                    tokenizer,
                };
                let mut mini = MiniCalls::new(&tok.tokenizer, directory);
                generate_with_tools(
                    Prefill::new(vec![0, 2], cpu).unwrap(),
                    &tok,
                    8,
                    slot,
                    CallMode::Mini(&mut mini),
                )
                .unwrap_or_else(ChatEnd::Failed)
            })
            .unwrap();
        let mut text = String::new();
        loop {
            let event = events.recv_timeout(Duration::from_secs(5)).unwrap();
            events.ack();
            match event {
                SlotEvent::Delta(Delta::Content(chunk)) => text.push_str(&chunk),
                SlotEvent::Delta(delta) => {
                    panic!("private data reached the public slot: {delta:?}")
                }
                SlotEvent::End(end) => {
                    assert!(
                        matches!(
                            end,
                            ChatEnd::Finished {
                                reason: FinishReason::Stop,
                                completion_tokens: 4
                            }
                        ),
                        "{end:?}"
                    );
                    break;
                }
            }
        }
        assert_eq!(text, "OK");
        let ids = trace.lock().unwrap();
        let at = |marker| ids.iter().position(|id| *id == marker).unwrap();
        assert!(at(TOOL_CALL_CLOSE_ID) < at(TOOL_RESPONSE_OPEN_ID));
        let after_result = &ids[at(TOOL_RESPONSE_CLOSE_ID) + 1..];
        let resumed = after_result
            .iter()
            .position(|id| *id == THINK_START_ID)
            .unwrap();
        assert!(after_result[resumed + 1..].contains(&THINK_END_ID));
        let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let bytes = tokenizer
            .decode_bytes(&ids[at(TOOL_RESPONSE_OPEN_ID) + 1..at(TOOL_RESPONSE_CLOSE_ID)])
            .unwrap();
        let payload = std::str::from_utf8(&bytes).unwrap();
        assert!(
            serde_json::from_str::<serde_json::Value>(payload).is_ok(),
            "{payload}"
        );
        assert!(
            payload.contains("72") && payload.contains("18"),
            "{payload}"
        );
        assert_eq!(std::fs::read_dir(&_cleanup.0).unwrap().count(), 1);
    }

    #[test]
    fn a_client_function_named_like_the_engine_batch_stays_client_owned() {
        let name = crate::tools_media::ENGINE_MINI_BATCH;
        let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let mut ids = vec![TOOL_CALL_OPEN_ID];
        ids.extend(
            tokenizer
                .encode(&FRAME.replace("get_weather", name))
                .unwrap(),
        );
        ids.extend([TOOL_CALL_CLOSE_ID, EOT_ID]);
        let mut calls = tool_calls(ToolChoice::Named(name.into()), true);
        calls.tools = vec![definition(name)];
        let (deltas, end) = run_script(ids, calls);
        let [Delta::ToolCall(call)] = deltas.as_slice() else {
            panic!("expected a client tool delta: {deltas:?}")
        };
        assert_eq!(call.name, name);
        assert!(matches!(
            end,
            ChatEnd::Finished {
                reason: FinishReason::Stop,
                ..
            }
        ));
    }

    #[test]
    fn a_scripted_frame_split_across_bytes_publishes_one_call() {
        let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let body = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
</function>\n";
        // Each byte is its own token, so every delimiter spans several pushes.
        let mut ids = tokenizer.encode("ab").unwrap();
        ids.push(TOOL_CALL_OPEN_ID);
        ids.extend(tokenizer.encode(body).unwrap());
        ids.push(TOOL_CALL_CLOSE_ID);
        ids.push(EOT_ID);

        let (deltas, end) = run_script(ids, tool_calls(ToolChoice::Auto, true));
        // One byte per token, so the content arrives as one delta per token and
        // the whole call arrives once, after its frame closed.
        let text: String = deltas
            .iter()
            .filter_map(|delta| match delta {
                Delta::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "ab", "{deltas:?}");
        let calls: Vec<&ToolCall> = deltas
            .iter()
            .filter_map(|delta| match delta {
                Delta::ToolCall(call) => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "{deltas:?}");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments["city"],
            serde_json::Value::String("Paris".into())
        );
        assert!(matches!(
            end,
            ChatEnd::Finished {
                reason: FinishReason::Stop,
                ..
            }
        ));
    }

    #[test]
    fn the_same_spelling_in_ordinary_tokens_never_opens_a_frame() {
        let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
        let text = "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>";
        let mut ids = tokenizer.encode(text).unwrap();
        ids.push(EOT_ID);

        let (deltas, end) = run_script(ids, tool_calls(ToolChoice::Auto, true));
        let rendered: String = deltas
            .iter()
            .filter_map(|delta| match delta {
                Delta::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(rendered, text);
        assert!(
            !deltas
                .iter()
                .any(|delta| matches!(delta, Delta::ToolCall(_)))
        );
        assert!(matches!(
            end,
            ChatEnd::Finished {
                reason: FinishReason::Stop,
                ..
            }
        ));
    }
}
