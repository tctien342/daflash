//! The first CPU Chat route. No simulator, fallback text or external inference service.
#[cfg(test)]
use crate::scheduler::CpuByteBudget;
use crate::{
    cpu::greedy,
    model::{OutputToken, QfnTokenizer, ToolFrame},
    pack::QfnPack,
    profiles::ProfileError,
    request::{
        ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, Preflight,
        PromptRequest, StartError, ToolCall, ToolChat, ToolChoice, ToolDefinition,
    },
    scheduler::CpuByteAdmissionError,
    slots::{SlotPool, SlotWriter, SubmitError},
    tools_media::ToolCallFrame,
};
#[cfg(test)]
use std::sync::Arc;
use std::{
    fmt::Display,
    num::NonZeroUsize,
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

    fn start_tool_chat_with(
        &self,
        request: ToolChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        self.0.offer_tool_chat(request, preflight)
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
        Some(&mut calls),
    )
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
    generate_with_tools(prefill, tok, limit, slot, None)
}

/// One sampled ID's meaning: a committed text route token or a reserved frame
/// marker on a tool-enabled generation.
enum Step {
    Stop,
    /// `true` opens thinking, `false` closes it.
    Think(bool),
    Text,
    Frame(ToolFrame),
}

fn generate_with_tools<T: ChargedTarget>(
    mut prefill: Prefill<T>,
    tok: &impl TargetText,
    limit: usize,
    slot: &mut Writer,
    mut tools: Option<&mut ToolCalls>,
) -> Result<ChatEnd, String> {
    // Chunk boundaries are local to this worker; this isn't a scheduling yield.
    let (mut cpu, mut logits) = loop {
        match prefill.advance(slot, PREFILL_QUANTUM)? {
            Progress::Pending(next) => prefill = next,
            Progress::Complete { cpu, logits } => break (cpu, logits),
        }
    };
    crate::telemetry::serving::decode();
    let mut output = OutputText {
        reasoning: tok.starts_in_reasoning(),
        pending: Vec::new(),
    };
    // Text right after a closed frame is the format's separator, not answer text.
    let mut after_call = false;
    for committed in 0..limit {
        let id = tok.select(&logits).ok_or("no finite target decision")?;
        // Only a tool-enabled generation may spend a reserved frame marker; every
        // other route keeps refusing one as an unsupported control.
        let step = match tools.as_ref().and_then(|_| tok.tool_frame(id)) {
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
            if let Some(calls) = tools.as_deref() {
                calls.finish()?;
            }
            return Ok(ChatEnd::Finished {
                reason: FinishReason::Stop,
                completion_tokens: committed,
            });
        }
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
                let calls = tools
                    .as_deref_mut()
                    .ok_or("a tool frame opened on the text-only route")?;
                output.flush(slot)?;
                calls.open()?;
                after_call = false;
            }
            Step::Frame(ToolFrame::Close) => {
                let calls = tools
                    .as_deref_mut()
                    .ok_or("a tool frame closed on the text-only route")?;
                let call = calls.close()?;
                slot.commit(Delta::ToolCall(call))
                    .map_err(|e| e.to_string())?;
                after_call = true;
            }
            Step::Think(thinking) => {
                if let Some(calls) = tools.as_deref() {
                    calls.check_idle()?;
                }
                output.flush(slot)?;
                output.reasoning = thinking;
            }
            Step::Text => {
                let bytes = tok.text_bytes(id)?;
                if let Some(calls) = tools.as_deref_mut().filter(|calls| calls.is_open()) {
                    // A frame's bytes are parsed into a call, never published.
                    calls.push(&bytes)?;
                } else if !(after_call && bytes.iter().all(u8::is_ascii_whitespace)) {
                    after_call = false;
                    if let Some(text) = output.push(&bytes, false) {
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
        crate::telemetry::serving::output();
    }
    output.flush(slot)?;
    if let Some(calls) = tools.as_deref() {
        calls.finish()?;
    }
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
    }

    impl ChargedTarget for ScriptedCpu {
        type Error = String;

        fn position(&self) -> u64 {
            self.position
        }

        fn step(&mut self, _id: u32) -> Result<Vec<f32>, String> {
            self.position += 1;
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
                    Prefill::new(vec![0, 2], ScriptedCpu { position: 0 }).unwrap(),
                    &tok,
                    limit,
                    slot,
                    Some(&mut calls),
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
