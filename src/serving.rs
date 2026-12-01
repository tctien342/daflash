//! The first CPU Chat route. No simulator, fallback text or external inference service.
#[cfg(test)]
use crate::scheduler::CpuByteBudget;
use crate::{
    cpu::greedy,
    model::{OutputToken, QfnTokenizer},
    pack::QfnPack,
    profiles::ProfileError,
    request::{
        ChatEnd, ChatEngine, ChatRequest, Delta, FinishReason, Generation, Preflight,
        PromptRequest, StartError,
    },
    scheduler::CpuByteAdmissionError,
    slots::{SlotPool, SlotWriter, SubmitError},
};
#[cfg(test)]
use std::sync::Arc;
use std::{fmt::Display, num::NonZeroUsize};

mod coordinator;
mod prefill;
pub(crate) mod session;
pub mod startup;
use coordinator::CpuCoordinator;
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
        CpuCoordinator::prepare(pack, slots, context_limit, state_budget_bytes).map(Self)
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
    mut prefill: Prefill<T>,
    tok: &impl TargetText,
    limit: usize,
    slot: &mut Writer,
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
    for committed in 0..limit {
        let id = tok.select(&logits).ok_or("no finite target decision")?;
        let kind = tok.classify(id).ok_or_else(|| {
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
        match kind {
            OutputToken::Stop => unreachable!(),
            OutputToken::ThinkStart | OutputToken::ThinkEnd => {
                output.flush(slot)?;
                output.reasoning = matches!(kind, OutputToken::ThinkStart);
            }
            OutputToken::Text => {
                let bytes = tok.text_bytes(id)?;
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
        // Same successful non-stop token frontier as completion usage. A text
        // commit that fails above does not advance it; SSE can coalesce tokens.
        crate::telemetry::serving::output();
    }
    output.flush(slot)?;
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
