//! The first CPU Chat route. No simulator, fallback text or external inference service.
use crate::{
    cpu::greedy,
    model::{self, OutputToken, QfnTokenizer},
    pack::QfnPack,
    profiles::{OperatorPolicy, ProfileError, RopeScale, RouteCapabilities},
    request::{ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, StartError},
    scheduler::{CpuByteAdmissionError, CpuByteBudget},
    slots::{SlotPool, SlotWriter, SubmitError},
};
use std::{num::NonZeroUsize, sync::Arc};

mod prefill;
pub(crate) mod session;
use prefill::{Prefill, Progress};
use session::{CpuAdmission, OwnedCpuSession, SessionError};

#[cfg(test)]
mod admission;
#[cfg(test)]
mod cpu_wire_tests;
#[cfg(test)]
mod verification;

pub const MODEL: &str = "qwen3.8-flash-next";
/// Shared logical state cap, independent of weight snapshots and scratch RSS.
pub const DEFAULT_STATE_BUDGET_MIB: usize = 1024;

pub struct CpuChat {
    pack: Arc<QfnPack>,
    tokenizer: Arc<QfnTokenizer>,
    policy: OperatorPolicy,
    state_budget: CpuByteBudget,
    pool: SlotPool<Delta, ChatEnd>,
}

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
        if slots == 0
            || context_limit == 0
            || context_limit as u64 > pack.schema().config.context_length
        {
            return Err("invalid slot count or CPU native context limit".into());
        }
        let policy = OperatorPolicy::new(
            MODEL,
            context_limit,
            RouteCapabilities {
                base_context_limit: context_limit,
                rope_scales: vec![RopeScale::X1],
                qualified_aliases: Vec::new(),
            },
        )
        .map_err(|e| e.to_string())?;
        let tokenizer = QfnTokenizer::from_metadata(pack.metadata())?;
        let state_budget = CpuByteBudget::new(state_budget_bytes);
        let pack = Arc::new(pack);
        let mut canary = CpuAdmission::reserve(Arc::clone(&pack), &state_budget)
            .map_err(|e| e.to_string())?
            .bind()
            .map_err(|e| e.to_string())?;
        let logits = canary
            .step(model::END_OF_TEXT_ID)
            .map_err(|e| e.to_string())?;
        if logits.len() as u64 != pack.schema().config.vocab_size || greedy(&logits).is_none() {
            return Err("CPU startup canary did not return finite vocabulary logits".into());
        }
        drop(canary);
        Ok(Self {
            pack,
            tokenizer: Arc::new(tokenizer),
            policy,
            state_budget,
            pool: SlotPool::new(slots, 2),
        })
    }
}

impl ChatEngine for CpuChat {
    fn start(&self, request: ChatRequest) -> Result<Generation, StartError> {
        let profile = self
            .policy
            .resolve(&request.model, request.context_limit, None)
            .map_err(start_error)?;
        let prompt = model::render_text_chat(&self.tokenizer, &request.messages)
            .map_err(StartError::Invalid)?;
        let prompt_tokens = prompt.len();
        profile
            .check_budget(prompt_tokens, request.max_tokens)
            .map_err(start_error)?;
        let tokenizer = Arc::clone(&self.tokenizer);
        let events = submit_immediate(
            &self.pool,
            || CpuAdmission::reserve(Arc::clone(&self.pack), &self.state_budget),
            move |admission, slot| {
                generate(admission, &tokenizer, prompt, request.max_tokens, slot)
                    .unwrap_or_else(ChatEnd::Failed)
            },
        )?;
        Ok(Generation {
            prompt_tokens,
            events,
        })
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
    pool.try_submit(move |slot| run(admission, slot))
        .map_err(|e| match e {
            SubmitError::Full => StartError::Full,
            SubmitError::Spawn(e) => StartError::Unavailable(e.to_string()),
        })
}

fn start_error(e: ProfileError) -> StartError {
    match e {
        ProfileError::UnknownModel | ProfileError::UnqualifiedAlias { .. } => {
            StartError::UnknownModel
        }
        ProfileError::UnsupportedRopeScale { .. } => StartError::Unavailable(e.to_string()),
        _ => StartError::Invalid(e.to_string()),
    }
}

type Writer = SlotWriter<Delta, ChatEnd>;

const PREFILL_QUANTUM: NonZeroUsize = NonZeroUsize::new(32).unwrap();

fn generate(
    admission: CpuAdmission,
    tok: &QfnTokenizer,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    let cpu = slot
        .step(|| admission.bind())
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    generate_after_bind(cpu, tok, prompt, limit, slot)
}

fn generate_after_bind(
    cpu: OwnedCpuSession,
    tok: &QfnTokenizer,
    prompt: Vec<u32>,
    limit: usize,
    slot: &mut Writer,
) -> Result<ChatEnd, String> {
    let mut prefill = Prefill::new(prompt, cpu)?;
    // Chunk boundaries are local to this worker; this isn't a scheduling yield.
    let (mut cpu, mut logits) = loop {
        match prefill.advance(slot, PREFILL_QUANTUM)? {
            Progress::Pending(next) => prefill = next,
            Progress::Complete { cpu, logits } => break (cpu, logits),
        }
    };
    let mut output = OutputText {
        reasoning: true,
        pending: Vec::new(),
    };
    for committed in 0..limit {
        let id = greedy(&logits).ok_or("no finite target decision")?;
        let kind = tok.classify_output(id).ok_or_else(|| {
            format!("target selected unsupported control ID {id} on the text-only route")
        })?;
        if matches!(kind, OutputToken::Stop) {
            output.flush(slot)?;
            return Ok(ChatEnd::Finished {
                reason: FinishReason::Stop,
                completion_tokens: committed,
            });
        }
        // Keep materialized state at the same frontier as published tokens. A
        // canceled CPU call owns its old session until it returns; its logits
        // and its state cannot become a different request's output/checkpoint.
        drop(logits);
        logits = slot
            .step(|| cpu.step(id))
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        match kind {
            OutputToken::Stop => unreachable!(),
            OutputToken::ThinkStart | OutputToken::ThinkEnd => {
                output.flush(slot)?;
                output.reasoning = matches!(kind, OutputToken::ThinkStart);
            }
            OutputToken::Text => {
                let bytes = tok.decode_bytes(&[id])?;
                if let Some(text) = output.push(&bytes, false) {
                    slot.commit(text).map_err(|e| e.to_string())?;
                }
            }
        }
    }
    output.flush(slot)?;
    Ok(ChatEnd::Finished {
        reason: FinishReason::Length,
        completion_tokens: limit,
    })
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
        assert_eq!(out.push(&[], true), Some(Delta::Content("�".into())));
        assert_eq!(out.push(&[], true), None);
    }
}
