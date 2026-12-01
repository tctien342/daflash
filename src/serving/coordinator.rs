//! Readiness and immediate admission for the pinned CPU text route.
use super::{
    ChargedTarget, MODEL, TargetText, Writer, generate_for_target,
    session::{CpuAdmission, OwnedCpuSession, SessionError},
    start_error, submit_immediate,
};
use crate::{
    cpu::greedy,
    model::{self, QfnTokenizer},
    pack::QfnPack,
    profiles::{OperatorPolicy, RopeScale, RouteCapabilities},
    request::{ChatEnd, ChatRequest, Delta, Generation, Message, StartError},
    scheduler::CpuByteBudget,
    slots::SlotPool,
};
use std::{fmt::Display, sync::Arc};

#[cfg(test)]
use super::mod04_readiness::{self, ChargedMoe, Event, MoeAdmission, MoeReadyError, RetainedP2};
#[cfg(test)]
use crate::slots::InstallProposal;
#[cfg(test)]
use crate::{cpu::mod04_moe::BoundMoeV1, loader::VerifiedRevision};

const OUTPUT_CREDIT: usize = 2;

/// Ready only after checking the tokenizer and executing the CPU canary.
pub(super) struct CpuCoordinator {
    family: ReadyFamily,
    policy: OperatorPolicy,
    state_budget: CpuByteBudget,
    pool: SlotPool<Delta, ChatEnd>,
    #[cfg(test)]
    retained: Option<RetainedP2>,
}

enum ReadyFamily {
    Qfn {
        pack: Arc<QfnPack>,
        tokenizer: Arc<QfnTokenizer>,
    },
    #[cfg(test)]
    Moe(Arc<BoundMoeV1>),
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum MoeOfferError {
    UnsupportedMtp,
    Start(StartError),
}

#[cfg(test)]
pub(super) enum MoeIntent {
    TargetOnly,
    Mtp,
}

#[cfg(test)]
pub(super) const MOE_MODEL: &str = "mod04-moe-v1";

impl CpuCoordinator {
    pub(super) fn prepare(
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
        let policy = native_policy(context_limit)?;
        let tokenizer = QfnTokenizer::from_metadata(pack.metadata())?;
        let state_budget = CpuByteBudget::new(state_budget_bytes);
        let pack = Arc::new(pack);
        check_startup_canary(
            || {
                CpuAdmission::reserve(Arc::clone(&pack), &state_budget)
                    .map_err(|e| e.to_string())?
                    .bind()
                    .map_err(|e| e.to_string())
            },
            model::END_OF_TEXT_ID,
            pack.schema().config.vocab_size,
        )?;
        Ok(Self {
            family: ReadyFamily::Qfn {
                pack,
                tokenizer: Arc::new(tokenizer),
            },
            policy,
            state_budget,
            pool: SlotPool::new(slots, OUTPUT_CREDIT),
            #[cfg(test)]
            retained: None,
        })
    }

    #[cfg(test)]
    pub(super) fn prepare_moe(
        revision: VerifiedRevision,
        state_budget_bytes: usize,
    ) -> Result<(Self, Arc<crate::slots::ReuseNotice>), MoeReadyError> {
        let model = Arc::new(mod04_readiness::bind(revision)?);
        mod04_readiness::observe(|| Event::ModelBound(model.revision_id().into()));
        let policy =
            cpu_policy(MOE_MODEL, model.native_context()).map_err(MoeReadyError::Startup)?;
        let state_budget = CpuByteBudget::new(state_budget_bytes);
        mod04_readiness::observe(|| Event::CanaryEntered);
        check_canary(
            || {
                let admission = MoeAdmission::reserve(Arc::clone(&model), &state_budget)
                    .map_err(|e| e.to_string())?;
                Ok(admission.bind())
            },
            model.canary_id(),
            model.vocabulary_size(),
            |logits| logits.iter().all(|value| value.is_finite()),
        )
        .map_err(MoeReadyError::Startup)?;
        let mut pool = SlotPool::new(1, OUTPUT_CREDIT);
        let reuse = pool.observe_reuse();
        let ready = Self {
            family: ReadyFamily::Moe(model),
            policy,
            state_budget,
            pool,
            retained: None,
        };
        mod04_readiness::observe(|| Event::Ready {
            charged: ready.state_budget.used_bytes(),
        });
        Ok((ready, reuse))
    }

    #[cfg(test)]
    pub(super) fn offer_moe(
        &self,
        request: ChatRequest,
        intent: MoeIntent,
    ) -> Result<Generation, MoeOfferError> {
        if matches!(intent, MoeIntent::Mtp) {
            return Err(MoeOfferError::UnsupportedMtp);
        }
        self.offer(request).map_err(MoeOfferError::Start)
    }

    #[cfg(test)]
    pub(super) fn charged_bytes(&self) -> usize {
        self.state_budget.used_bytes()
    }

    #[cfg(test)]
    pub(super) fn pool_for_occupancy(&self) -> &SlotPool<Delta, ChatEnd> {
        &self.pool
    }

    #[cfg(test)]
    pub(super) fn offer_moe_p2(&self, request: ChatRequest) -> Result<Generation, StartError> {
        let ReadyFamily::Moe(model) = &self.family else {
            return Err(StartError::UnknownModel);
        };
        self.launch_moe(model, request, mod04_readiness::continue_p2)
    }

    #[cfg(test)]
    pub(super) fn offer_moe_seal(
        &self,
        request: ChatRequest,
        retention: CpuByteBudget,
        hold_old: impl FnOnce(RetainedP2, &Arc<()>, &mut Writer) -> Result<(), String> + Send + 'static,
    ) -> Result<Generation, StartError> {
        let ReadyFamily::Moe(model) = &self.family else {
            return Err(StartError::UnknownModel);
        };
        self.launch_moe(model, request, move |cpu, _, prompt, _, slot| {
            let (cursor, retained) = mod04_readiness::retain_p2(cpu, prompt, slot, &retention)?;
            let entry = retained.entry().clone();
            // Keep the source session charged through old-job retirement, even
            // after the coordinator has received its separate immutable seal.
            hold_old(retained, &entry, slot)?;
            drop(cursor);
            Err("retained p2 fixture only seals on the old job".into())
        })
    }

    #[cfg(test)]
    pub(super) fn retain_moe_p2(&mut self, retained: RetainedP2) {
        assert!(self.retained.is_none());
        self.retained = Some(retained);
    }

    #[cfg(test)]
    pub(super) fn release_retained_moe_p2(&mut self) -> bool {
        if !self.retained.as_mut().is_some_and(RetainedP2::returned) {
            return false;
        }
        drop(self.retained.take());
        true
    }

    #[cfg(test)]
    pub(super) fn offer_moe_retained(
        &mut self,
        request: ChatRequest,
        stale: &mut Option<InstallProposal<Delta, ChatEnd>>,
    ) -> Result<Generation, StartError> {
        let ReadyFamily::Moe(model) = &self.family else {
            return Err(StartError::UnknownModel);
        };
        let CheckedOffer { prompt, limit } = check_offer(&self.policy, request, |messages| {
            model.render(messages).map_err(|e| e.to_string())
        })?;
        let retained = self
            .retained
            .as_mut()
            .filter(|entry| entry.matches(model, &prompt, limit))
            .ok_or_else(|| StartError::Invalid("no compatible retained p2 entry".into()))?;
        if stale.is_none() {
            return Err(StartError::Invalid("fixture needs a prior proposal".into()));
        }
        let prompt_tokens = prompt.len();
        let observer = mod04_readiness::observer();
        let events = submit_immediate(
            &self.pool,
            || {
                mod04_readiness::observe(|| Event::ReserveEntered);
                let admission = MoeAdmission::reserve(Arc::clone(model), &self.state_budget)?;
                mod04_readiness::observe(|| Event::Reserved(self.state_budget.used_bytes()));
                // Checkout is single-use and goes into the admitted closure.
                // Full/spawn failure drops both the closure's loan and the charge.
                Ok((
                    admission,
                    retained.checkout(),
                    stale.take().expect("validated proposal"),
                ))
            },
            move |(admission, checkout, stale), slot| {
                let _observer = mod04_readiness::install(observer);
                mod04_readiness::continue_retained_p2(
                    admission, checkout, stale, prompt, limit, slot,
                )
                .unwrap_or_else(ChatEnd::Failed)
            },
        )?;
        Ok(Generation {
            prompt_tokens,
            events,
        })
    }

    #[cfg(test)]
    fn launch_moe(
        &self,
        model: &Arc<BoundMoeV1>,
        request: ChatRequest,
        run: impl FnOnce(
            ChargedMoe,
            &BoundMoeV1,
            Vec<u32>,
            usize,
            &mut Writer,
        ) -> Result<ChatEnd, String>
        + Send
        + 'static,
    ) -> Result<Generation, StartError> {
        let checked = check_offer(&self.policy, request, |messages| {
            model.render(messages).map_err(|e| e.to_string())
        })?;
        launch_with(
            &self.pool,
            Arc::clone(model),
            checked,
            || {
                mod04_readiness::observe(|| Event::ReserveEntered);
                let reservation = MoeAdmission::reserve(Arc::clone(model), &self.state_budget)?;
                mod04_readiness::observe(|| Event::Reserved(self.state_budget.used_bytes()));
                Ok(reservation)
            },
            |admission| Ok::<_, std::convert::Infallible>(admission.bind()),
            run,
        )
    }

    pub(super) fn offer(&self, request: ChatRequest) -> Result<Generation, StartError> {
        match &self.family {
            ReadyFamily::Qfn { pack, tokenizer } => {
                let checked = check_offer(&self.policy, request, |messages| {
                    model::render_text_chat(tokenizer, messages)
                })?;
                launch_offer(
                    &self.pool,
                    Arc::clone(tokenizer),
                    checked,
                    || CpuAdmission::reserve(Arc::clone(pack), &self.state_budget),
                    CpuAdmission::bind,
                )
            }
            #[cfg(test)]
            ReadyFamily::Moe(model) => {
                self.launch_moe(model, request, |cpu, tok, prompt, limit, slot| {
                    generate_for_target(cpu, tok, prompt, limit, slot)
                })
            }
        }
    }
}

fn native_policy(context_limit: usize) -> Result<OperatorPolicy, String> {
    cpu_policy(MODEL, context_limit)
}

fn cpu_policy(model: &str, context_limit: usize) -> Result<OperatorPolicy, String> {
    OperatorPolicy::new(
        model,
        context_limit,
        RouteCapabilities {
            base_context_limit: context_limit,
            rope_scales: vec![RopeScale::X1],
            qualified_aliases: Vec::new(),
        },
    )
    .map_err(|e| e.to_string())
}

fn check_startup_canary(
    bind: impl FnOnce() -> Result<OwnedCpuSession, String>,
    token: u32,
    vocab: u64,
) -> Result<(), String> {
    check_canary(bind, token, vocab, |logits| greedy(logits).is_some())
}

fn check_canary<T: ChargedTarget>(
    bind: impl FnOnce() -> Result<T, String>,
    token: u32,
    vocab: u64,
    row_ok: impl FnOnce(&[f32]) -> bool,
) -> Result<(), String> {
    let mut canary = bind()?;
    let logits = canary.step(token).map_err(|e| e.to_string())?;
    if logits.len() as u64 != vocab || !row_ok(&logits) {
        return Err("CPU startup canary did not return finite vocabulary logits".into());
    }
    drop(canary);
    Ok(())
}

struct CheckedOffer {
    prompt: Vec<u32>,
    limit: usize,
}

fn check_offer(
    policy: &OperatorPolicy,
    request: ChatRequest,
    render: impl FnOnce(&[Message]) -> Result<Vec<u32>, String>,
) -> Result<CheckedOffer, StartError> {
    let profile = policy
        .resolve(&request.model, request.context_limit, None)
        .map_err(start_error)?;
    let prompt = render(&request.messages).map_err(StartError::Invalid)?;
    profile
        .check_budget(prompt.len(), request.max_tokens)
        .map_err(start_error)?;
    Ok(CheckedOffer {
        prompt,
        limit: request.max_tokens,
    })
}

fn launch_offer<A: Send + 'static, T: ChargedTarget, E: Display>(
    pool: &SlotPool<Delta, ChatEnd>,
    tokenizer: Arc<impl TargetText + Send + Sync + 'static>,
    checked: CheckedOffer,
    reserve: impl FnOnce() -> Result<A, SessionError>,
    bind: impl FnOnce(A) -> Result<T, E> + Send + 'static,
) -> Result<Generation, StartError> {
    launch_with(
        pool,
        tokenizer,
        checked,
        reserve,
        bind,
        |cpu, tok, prompt, limit, slot| generate_for_target(cpu, tok, prompt, limit, slot),
    )
}

fn launch_with<
    A: Send + 'static,
    T: ChargedTarget,
    E: Display,
    C: TargetText + Send + Sync + 'static,
>(
    pool: &SlotPool<Delta, ChatEnd>,
    tokenizer: Arc<C>,
    checked: CheckedOffer,
    reserve: impl FnOnce() -> Result<A, SessionError>,
    bind: impl FnOnce(A) -> Result<T, E> + Send + 'static,
    generate: impl FnOnce(T, &C, Vec<u32>, usize, &mut Writer) -> Result<ChatEnd, String>
    + Send
    + 'static,
) -> Result<Generation, StartError> {
    let CheckedOffer { prompt, limit } = checked;
    let prompt_tokens = prompt.len();
    #[cfg(test)]
    let observer = mod04_readiness::observer();
    let events = submit_immediate(pool, reserve, move |admission, slot| {
        #[cfg(test)]
        let _observer = mod04_readiness::install(observer);
        let run = || {
            let cpu = slot
                .step(|| bind(admission))
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            generate(cpu, tokenizer.as_ref(), prompt, limit, slot)
        };
        run().unwrap_or_else(ChatEnd::Failed)
    })?;
    Ok(Generation {
        prompt_tokens,
        events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cpu::{
            CpuError,
            charged_session_tests::bind_reduced,
            next_step_state_bytes,
            tests::{fixture_config, fixture_weights},
        },
        loader::VerifiedShard,
        model::{Attention, QfnConfig},
        request::{FinishReason, Role},
        scheduler::CpuByteAdmissionError,
        serving::session::reduced::ReducedAdmission,
        slots::{SlotEvent, SubmitError},
    };
    use std::{
        cell::Cell,
        sync::mpsc::{RecvTimeoutError, sync_channel},
        time::Duration,
    };

    const PROMPT: &str = "ACACACACACACACACACACACACACACACAAC";
    const INITIAL: usize = 6_564;
    const FIRST: usize = 7_180;
    const WAIT: Duration = Duration::from_secs(10);

    struct Fixture {
        cfg: QfnConfig,
        weights: Arc<VerifiedShard>,
        tokenizer: Arc<QfnTokenizer>,
        policy: OperatorPolicy,
    }

    impl Fixture {
        fn new() -> Self {
            let mut cfg = fixture_config();
            cfg.context_length = 35;
            cfg.layers[3] = Attention::Qsa {
                compression_ratio: 3,
            };
            cfg.qsa.indexer_top_k = 3;
            Self {
                cfg,
                weights: Arc::new(fixture_weights(&cfg)),
                tokenizer: Arc::new(QfnTokenizer::for_reduced_cpu(*b"ABC")),
                policy: native_policy(35).unwrap(),
            }
        }

        fn reserve(&self, budget: &CpuByteBudget) -> Result<ReducedAdmission, SessionError> {
            ReducedAdmission::reserve(self.cfg, Arc::clone(&self.weights), budget)
        }

        fn render(&self, messages: &[Message]) -> Result<Vec<u32>, String> {
            assert_eq!(
                messages,
                [Message {
                    role: Role::User,
                    content: PROMPT.into()
                }]
            );
            let ids = self.tokenizer.encode(&messages[0].content)?;
            assert_eq!(ids, [[0, 2].repeat(15).as_slice(), &[0, 0, 2]].concat());
            Ok(ids)
        }

        fn check(&self, request: ChatRequest) -> Result<CheckedOffer, StartError> {
            check_offer(&self.policy, request, |messages| self.render(messages))
        }

        fn canary(
            &self,
            budget: &CpuByteBudget,
            token: u32,
            binds: &Cell<usize>,
        ) -> Result<(), String> {
            check_startup_canary(
                || {
                    let admission = self.reserve(budget).map_err(|e| e.to_string())?;
                    assert_eq!(budget.used_bytes(), INITIAL);
                    binds.set(binds.get() + 1);
                    let cpu = admission.bind().map_err(|e| e.to_string())?;
                    assert_eq!(cpu.position(), 0);
                    Ok(cpu)
                },
                token,
                self.cfg.vocab_size,
            )
        }
    }

    fn request() -> ChatRequest {
        ChatRequest {
            model: MODEL.into(),
            messages: vec![Message {
                role: Role::User,
                content: PROMPT.into(),
            }],
            max_tokens: 1,
            context_limit: Some(34),
        }
    }

    fn preflight(fixture: &Fixture) {
        let budget = CpuByteBudget::new(FIRST);
        let pool = SlotPool::new(1, OUTPUT_CREDIT);
        let renders = Cell::new(0);
        let reserves = Cell::new(0);
        let offer = |request, render_error: Option<&str>| {
            check_offer(&fixture.policy, request, |messages| {
                renders.set(renders.get() + 1);
                if let Some(error) = render_error {
                    return Err(error.into());
                }
                fixture.render(messages)
            })
            .and_then(|checked| {
                launch_offer(
                    &pool,
                    Arc::clone(&fixture.tokenizer),
                    checked,
                    || {
                        reserves.set(reserves.get() + 1);
                        fixture.reserve(&budget)
                    },
                    |_| -> Result<OwnedCpuSession, super::super::session::BindError> {
                        panic!("invalid offer bound a graph")
                    },
                )
            })
        };
        let invalid_model = ChatRequest {
            model: "unknown".into(),
            ..request()
        };
        assert_eq!(
            offer(invalid_model, None).err(),
            Some(StartError::UnknownModel)
        );
        assert_eq!(renders.get(), 0);
        assert_eq!(
            offer(request(), Some("renderer rejected the input")).err(),
            Some(StartError::Invalid("renderer rejected the input".into()))
        );
        assert_eq!(renders.get(), 1);
        let overflow = ChatRequest {
            context_limit: Some(33),
            ..request()
        };
        let expected = crate::profiles::ProfileError::TokenBudgetExceeded {
            required: 34,
            limit: 33,
        };
        assert_eq!(
            offer(overflow, None).err(),
            Some(StartError::Invalid(expected.to_string()))
        );
        assert_eq!(renders.get(), 2);
        assert_eq!(reserves.get(), 0);
        assert_eq!(budget.used_bytes(), 0);
    }

    fn contention_and_reuse(
        fixture: &Fixture,
        cap: usize,
        contender: StartError,
        charged: Option<usize>,
    ) {
        let budget = CpuByteBudget::new(cap);
        let canary_binds = Cell::new(0);
        fixture.canary(&budget, 0, &canary_binds).unwrap();
        assert_eq!(canary_binds.get(), 1);
        assert_eq!(budget.used_bytes(), 0);
        let mut pool = SlotPool::new(1, OUTPUT_CREDIT);
        let reuse = pool.observe_reuse();
        let (bound, observed) = sync_channel(1);
        // Declared after the pool, so unwind disconnects the held bind before pool cleanup joins it.
        let (release, wait) = sync_channel(1);
        let mut first = launch_offer(
            &pool,
            Arc::clone(&fixture.tokenizer),
            fixture.check(request()).unwrap(),
            || fixture.reserve(&budget),
            move |admission| -> Result<OwnedCpuSession, super::super::session::BindError> {
                let cpu = admission.bind()?;
                bound.try_send(cpu.position()).unwrap();
                wait.recv_timeout(WAIT).expect("finish the held bind grant");
                Ok(cpu)
            },
        )
        .unwrap();
        assert_eq!(observed.recv_timeout(WAIT).unwrap(), 0);
        assert_eq!(budget.used_bytes(), INITIAL);
        let observed_debit = Cell::new(None);
        let attempts = Cell::new(0);
        let denied = launch_offer(
            &pool,
            Arc::clone(&fixture.tokenizer),
            fixture.check(request()).unwrap(),
            || {
                attempts.set(attempts.get() + 1);
                let admission = fixture.reserve(&budget)?;
                observed_debit.set(Some(budget.used_bytes()));
                Ok(admission)
            },
            |_: ReducedAdmission| -> Result<OwnedCpuSession, super::super::session::BindError> {
                panic!("refused contender bound a graph")
            },
        );
        assert_eq!(denied.err(), Some(contender));
        assert_eq!(attempts.get(), 1);
        assert_eq!(observed_debit.get(), charged);
        assert_eq!(budget.used_bytes(), INITIAL);

        let seen = reuse.revision().unwrap();
        first.events.cancel();
        assert_eq!(
            first.events.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
        assert_eq!(budget.used_bytes(), INITIAL);
        assert_eq!(reuse.revision(), Some(seen));
        assert!(matches!(
            pool.try_submit(|_| panic!("detached grant has not retired")),
            Err(SubmitError::Full)
        ));
        release.try_send(()).unwrap();
        reuse
            .wait_after(seen, WAIT)
            .expect("retire the detached bind and return its permit");
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(
            first.events.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );

        // The actual worker must retire its final feedback before trying to
        // enqueue B. The controller holds that worker at the pre-enqueue point.
        let (feedback, observed_feedback) = sync_channel(2);
        let (allow_commit, commit_gate) = sync_channel(1);
        let commit_gate = std::sync::Mutex::new(commit_gate);
        let observer = Arc::new(move |event| match event {
            Event::FeedbackRetired {
                id, before, after, ..
            } => {
                feedback.try_send((id, before, after)).unwrap();
            }
            Event::BeforeCommit { id, position } => {
                feedback.try_send((id, position, position)).unwrap();
                commit_gate
                    .lock()
                    .unwrap()
                    .recv_timeout(WAIT)
                    .expect("release QFN enqueue");
            }
            _ => {}
        });
        let installed = mod04_readiness::install(Some(observer));
        // Reuse the same pool, with a fresh position-zero CPU graph and the same lease-free input.
        let mut next = launch_offer(
            &pool,
            Arc::clone(&fixture.tokenizer),
            fixture.check(request()).unwrap(),
            || fixture.reserve(&budget),
            |admission| -> Result<OwnedCpuSession, super::super::session::BindError> {
                let cpu = admission.bind()?;
                assert_eq!(cpu.position(), 0);
                Ok(cpu)
            },
        )
        .unwrap();
        drop(installed);
        assert_eq!(observed_feedback.recv_timeout(WAIT).unwrap(), (1, 33, 34));
        assert_eq!(observed_feedback.recv_timeout(WAIT).unwrap(), (1, 34, 34));
        assert_eq!(budget.used_bytes(), FIRST);
        assert_eq!(
            next.events.recv_timeout(Duration::ZERO),
            Err(RecvTimeoutError::Timeout),
            "B must not be visible before the checked commit"
        );
        allow_commit.try_send(()).unwrap();
        assert_eq!(
            next.events.recv_timeout(WAIT),
            Ok(SlotEvent::Delta(Delta::Reasoning("B".into())))
        );
        next.events.ack();
        let end = next.events.recv_timeout(WAIT).unwrap();
        let SlotEvent::End(ChatEnd::Finished {
            reason: FinishReason::Length,
            completion_tokens,
        }) = end
        else {
            panic!("unexpected ending: {end:?}")
        };
        assert_eq!(
            (
                next.prompt_tokens,
                completion_tokens,
                next.prompt_tokens + completion_tokens
            ),
            (33, 1, 34)
        );
        assert_eq!(budget.used_bytes(), 0);
        assert!(matches!(
            pool.try_submit(|_| panic!("End holds the slot until ACK")),
            Err(SubmitError::Full)
        ));
        next.events.ack();
        assert_eq!(
            next.events.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn ready_cpu_route_keeps_byte_first_admission_and_commit() {
        let fixture = Fixture::new();
        assert_eq!(next_step_state_bytes(&fixture.cfg, 0).unwrap(), INITIAL);
        assert_eq!(next_step_state_bytes(&fixture.cfg, 33).unwrap(), FIRST);
        assert_eq!(super::super::PREFILL_QUANTUM.get(), 32);
        let mut reference = bind_reduced(&fixture.cfg, &fixture.weights).unwrap();
        let mut row = Vec::new();
        for byte in PROMPT.bytes() {
            row = reference
                .step(match byte {
                    b'A' => 0,
                    b'C' => 2,
                    _ => unreachable!(),
                })
                .unwrap();
        }
        assert_eq!(reference.position(), 33);
        assert_eq!(row.len(), 3);
        assert!(row.iter().all(|value| value.is_finite()));
        assert!(row[1] > row[0] && row[1] > row[2]);
        assert!(
            reference
                .step(1)
                .unwrap()
                .iter()
                .all(|value| value.is_finite())
        );
        assert_eq!(reference.position(), 34);
        drop(reference);

        let binds = Cell::new(0);
        let too_small = CpuByteBudget::new(INITIAL - 1);
        assert_eq!(
            fixture.canary(&too_small, 0, &binds),
            Err(CpuByteAdmissionError::TooLarge {
                required_bytes: INITIAL,
                limit_bytes: INITIAL - 1
            }
            .to_string())
        );
        assert_eq!(binds.get(), 0);
        assert_eq!(too_small.used_bytes(), 0);
        let bad_canary = CpuByteBudget::new(INITIAL);
        assert_eq!(
            fixture.canary(&bad_canary, 3, &binds),
            Err(CpuError::InvalidToken {
                token_id: 3,
                vocab_size: 3
            }
            .to_string())
        );
        assert_eq!(binds.get(), 1);
        assert_eq!(bad_canary.used_bytes(), 0);

        preflight(&fixture);
        contention_and_reuse(
            &fixture,
            FIRST,
            StartError::StateBusy(
                CpuByteAdmissionError::Full {
                    additional_bytes: INITIAL,
                    available_bytes: FIRST - INITIAL,
                }
                .to_string(),
            ),
            None,
        );
        contention_and_reuse(&fixture, INITIAL * 2, StartError::Full, Some(INITIAL * 2));
    }
}
