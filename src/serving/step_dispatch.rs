//! One dispatcher per QFN text route (SCH-05). A slot owns a single actor;
//! only this thread advances it or publishes. CPU workers borrow graphs only
//! for a synchronous wave. Neither the inbox nor a slot lock covers inference.
use super::{CheckedOffer, CpuAdmission, OwnedCpuSession, SessionError};
use crate::serving::session::BindError;
use crate::{
    model::{OutputToken, QfnTokenizer},
    request::{ChatEnd, Delta, FinishReason, Generation, StartError},
    scheduler::{
        CpuByteAdmissionError,
        ragged::{
            RaggedStep, ReadySlot, ReadyWork, RowKind, SlotKey, StepPlanner, StepRow, StepTarget,
        },
    },
    serving::{OutputText, TargetText, Writer},
    slots::{SlotEvent, SlotGrant, SlotPool, SlotWake, SubmitError, TryPublishError},
    telemetry::{
        serving::RequestObservation,
        stats::{Event, Stats, StepReport},
    },
};
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[path = "step_dispatch/wave.rs"]
mod wave;
use wave::{CpuRowOutcome, CpuStepRow};
type Grant = SlotGrant<Delta, ChatEnd>;

type StatsOffer = Option<(Stats, Instant)>;

#[derive(Default)]
struct Inbox {
    pending: Vec<Incoming>,
    stopped: bool,
}

struct Shared {
    inbox: Mutex<Inbox>,
    wake: Arc<SlotWake>,
}

impl Shared {
    fn stop(&self) {
        let pending = {
            let mut inbox = self.inbox.lock().unwrap();
            inbox.stopped = true;
            std::mem::take(&mut inbox.pending)
        };
        drop(pending);
        self.wake.notify();
    }
}

pub(super) struct Dispatcher {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Dispatcher {
    pub(super) fn spawn(
        slots: usize,
        target: StepTarget,
        seed: Duration,
        stats: Option<Stats>,
    ) -> Result<Self, String> {
        let shared = Arc::new(Shared {
            inbox: Mutex::new(Inbox::default()),
            wake: Arc::new(SlotWake::default()),
        });
        let worker = Arc::clone(&shared);
        let thread = thread::Builder::new()
            .name("daflash-cpu-steps".into())
            .spawn(move || {
                run(
                    worker,
                    StepPlanner::new(target, seed.max(Duration::from_nanos(1)), slots),
                    stats,
                )
            })
            .map_err(|e| format!("cannot start the CPU step dispatcher: {e}"))?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    pub(super) fn submit(
        &self,
        pool: &SlotPool<Delta, ChatEnd>,
        tokenizer: Arc<QfnTokenizer>,
        checked: CheckedOffer,
        reserve: impl FnOnce() -> Result<CpuAdmission, SessionError>,
        observation: StatsOffer,
    ) -> Result<Generation, StartError> {
        // Q=0: charge before checking slots; no CPUs or graph are allocated
        // before the claim. Pending admissions are bounded by claimed slots.
        let admission = reserve().map_err(|error| match &error {
            SessionError::Budget(CpuByteAdmissionError::TooLarge { .. }) => {
                StartError::StateTooLarge(error.to_string())
            }
            SessionError::Budget(CpuByteAdmissionError::Full { .. }) => {
                StartError::StateBusy(error.to_string())
            }
            _ => StartError::Unavailable(error.to_string()),
        })?;
        let (writer, events) = pool
            .try_claim_writer(Arc::clone(&self.shared.wake))
            .map_err(|e| match e {
                SubmitError::Full => StartError::Full,
                SubmitError::Spawn(e) => StartError::Unavailable(e.to_string()),
            })?;
        let prompt_tokens = checked.prompt.len();
        let mut inbox = self.shared.inbox.lock().unwrap();
        if inbox.stopped {
            return Err(StartError::Unavailable(
                "CPU step dispatcher has stopped".into(),
            ));
        }
        inbox.pending.push(Incoming {
            admission,
            writer,
            tokenizer,
            checked,
            observation,
        });
        drop(inbox);
        self.shared.wake.notify();
        Ok(Generation {
            prompt_tokens,
            events,
        })
    }
}

impl Drop for Dispatcher {
    fn drop(&mut self) {
        self.shared.stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Incoming {
    admission: CpuAdmission,
    writer: Writer,
    tokenizer: Arc<QfnTokenizer>,
    checked: CheckedOffer,
    observation: StatsOffer,
}

struct Actor {
    // On every drop the graph (and its state charge) retires before End stats
    // and before the slot writer makes the old lease reusable.
    cpu: Option<OwnedCpuSession>,
    observation: Option<RequestObservation>,
    writer: Writer,
    tokenizer: Arc<QfnTokenizer>,
    prompt: Vec<u32>,
    logits: Option<Vec<f32>>,
    limit: usize,
    committed: usize,
    output: OutputText,
    flush: Option<Delta>,
    end: Option<ChatEnd>,
    age: u64,
}

impl Actor {
    fn bind(
        writer: Writer,
        tokenizer: Arc<QfnTokenizer>,
        checked: CheckedOffer,
        observation: StatsOffer,
        age: u64,
        bind: impl FnOnce() -> Result<OwnedCpuSession, BindError>,
    ) -> Option<Self> {
        let grant = writer.try_grant().ok()??;
        let observation = observation.map(|(stats, started)| {
            RequestObservation::begin(stats, started, checked.prompt.len())
        });
        let result = bind();
        if grant.complete(None).is_err() {
            drop(result);
            return None;
        }
        let (cpu, end) = match result {
            Ok(cpu) => (Some(cpu), None),
            Err(e) => (None, Some(ChatEnd::Failed(e.to_string()))),
        };
        let reasoning = tokenizer.starts_in_reasoning();
        let mut actor = Self {
            cpu,
            observation,
            writer,
            tokenizer,
            prompt: checked.prompt,
            logits: None,
            limit: checked.limit,
            committed: 0,
            output: OutputText {
                reasoning,
                pending: Vec::new(),
            },
            flush: None,
            end: None,
            age,
        };
        if let Some(end) = end {
            actor.close(end);
        }
        Some(actor)
    }

    fn close(&mut self, end: ChatEnd) {
        if matches!(end, ChatEnd::Finished { .. }) {
            self.flush = self.output.push(&[], true);
        }
        self.cpu = None;
        self.logits = None;
        self.observation = None;
        self.end = Some(end);
    }

    fn finish(&mut self, reason: FinishReason) {
        self.close(ChatEnd::Finished {
            reason,
            completion_tokens: self.committed,
        });
    }

    /// Return true when the actor can be removed. An undeliverable receipt
    /// never blocks peers and retains no engine state or byte charge.
    fn deliver_end(&mut self) -> bool {
        if !self.writer.is_active() {
            return true;
        }
        if let Some(delta) = self.flush.take() {
            match self.writer.try_publish(SlotEvent::Delta(delta)) {
                Ok(()) => {}
                Err(TryPublishError::NoCredit(SlotEvent::Delta(delta))) => {
                    self.flush = Some(delta);
                    return false;
                }
                Err(TryPublishError::NoCredit(SlotEvent::End(_))) => unreachable!(),
                Err(TryPublishError::Closed) => return true,
            }
        }
        if let Some(end) = self.end.take() {
            match self.writer.try_publish(SlotEvent::End(end)) {
                Ok(()) | Err(TryPublishError::Closed) => return true,
                Err(TryPublishError::NoCredit(SlotEvent::End(end))) => self.end = Some(end),
                Err(TryPublishError::NoCredit(SlotEvent::Delta(_))) => unreachable!(),
            }
        }
        false
    }

    fn ready(&mut self, slot: SlotKey, grant: Grant) -> Option<(ReadySlot, Scheduled)> {
        let position = self.cpu.as_ref()?.position();
        let choice = if let Some(logits) = &self.logits {
            match self.tokenizer.decision(logits) {
                Ok((_, OutputToken::Stop)) => {
                    if grant.complete(None).is_ok() {
                        self.finish(FinishReason::Stop);
                    }
                    return None;
                }
                Ok((id, kind)) => Some((id, kind)),
                Err(e) => {
                    drop(grant);
                    self.close(ChatEnd::Failed(e));
                    return None;
                }
            }
        } else {
            None
        };
        let work = match choice {
            Some(_) => ReadyWork::Decode,
            None => ReadyWork::Prefill {
                remaining: NonZeroUsize::new(self.prompt.len() - position as usize)
                    .expect("pending prefill has another row"),
            },
        };
        Some((
            ReadySlot {
                slot,
                position,
                work,
                age: self.age,
            },
            Scheduled {
                first_grant: Some(grant),
                choice,
            },
        ))
    }

    fn prefill_result(&mut self, grant: Grant, logits: Option<Vec<f32>>) -> bool {
        if grant.complete(None).is_err() {
            return false;
        }
        if let Some(obs) = &self.observation {
            obs.fresh_prefill();
        }
        if let Some(logits) = logits {
            self.logits = Some(logits);
            if let Some(obs) = &self.observation {
                obs.decode();
            }
        }
        true
    }

    fn decode_result(
        &mut self,
        grant: Grant,
        id: u32,
        kind: OutputToken,
        logits: Option<Vec<f32>>,
    ) -> bool {
        let delta = match self.output.materialize(self.tokenizer.as_ref(), id, kind) {
            Ok(delta) => delta,
            Err(e) => {
                drop(grant);
                self.close(ChatEnd::Failed(e));
                return false;
            }
        };
        match grant.complete(delta) {
            Ok(()) => {}
            Err(TryPublishError::Closed) => return false,
            Err(TryPublishError::NoCredit(_)) => {
                // Exclusive publication makes this unreachable under the slot
                // contract. Never schedule on an advanced but unpublished graph.
                self.close(ChatEnd::Failed(
                    "CPU decode lost its granted output credit".into(),
                ));
                return false;
            }
        }
        self.committed += 1;
        if let Some(obs) = &self.observation {
            obs.output();
        }
        if self.committed == self.limit {
            self.finish(FinishReason::Length);
        } else {
            self.logits = logits;
        }
        true
    }
}

struct Scheduled {
    first_grant: Option<Grant>,
    choice: Option<(u32, OutputToken)>,
}

fn run(shared: Arc<Shared>, mut planner: StepPlanner, stats: Option<Stats>) {
    struct CloseInbox<'a>(&'a Shared);
    impl Drop for CloseInbox<'_> {
        fn drop(&mut self) {
            self.0.stop();
        }
    }
    let _close = CloseInbox(&shared);
    let mut actors = BTreeMap::new();
    let mut age = 0u64;
    loop {
        // Capture before consuming any work or scanning credit. An admission,
        // detach or returned credit in the scan-to-wait gap changes this value.
        let generation = shared.wake.generation();
        let pending = {
            let mut inbox = shared.inbox.lock().unwrap();
            if inbox.stopped {
                return;
            }
            std::mem::take(&mut inbox.pending)
        };
        for Incoming {
            admission,
            writer,
            tokenizer,
            checked,
            observation,
        } in pending
        {
            let (slot, epoch) = writer.key();
            if let Some(actor) = Actor::bind(writer, tokenizer, checked, observation, age, || {
                admission.bind()
            }) {
                let old = actors.insert(SlotKey(slot, epoch), actor);
                debug_assert!(old.is_none());
                age = age
                    .checked_add(1)
                    .expect("CPU request admission order exhausted");
            }
        }
        let (plan, mut scheduled) = plan_step(&mut actors, &planner);
        if plan.rows().is_empty() {
            // Pure stop decisions can create terminal receipts during the
            // scan without compute. Offer those before falling asleep.
            actors.retain(|_, actor| !actor.deliver_end());
            shared.wake.wait_after(generation);
            continue;
        }
        execute(
            &plan,
            &mut planner,
            &mut actors,
            &mut scheduled,
            stats.as_ref(),
            wave::step_rows,
        );
    }
}

fn plan_step(
    actors: &mut BTreeMap<SlotKey, Actor>,
    planner: &StepPlanner,
) -> (RaggedStep, BTreeMap<SlotKey, Scheduled>) {
    let mut ready = Vec::new();
    let mut scheduled = BTreeMap::new();
    actors.retain(|&key, actor| {
        if actor.deliver_end() {
            return false;
        }
        if actor.end.is_none()
            && let Ok(Some(grant)) = actor.writer.try_grant()
            && let Some((row, work)) = actor.ready(key, grant)
        {
            ready.push(row);
            scheduled.insert(key, work);
        }
        true
    });
    // A spare seat can fill during inference. Give the inbox a turn after
    // this wave so a newly arrived prompt does not sit behind a prefill tail.
    // Count all bound actors, including those not ready to spend a credit.
    let plan = if actors.len() < planner.slot_limit() {
        planner.plan_one_wave(&ready)
    } else {
        planner.plan(&ready)
    };
    (plan, scheduled)
}

fn execute(
    plan: &RaggedStep,
    planner: &mut StepPlanner,
    actors: &mut BTreeMap<SlotKey, Actor>,
    scheduled: &mut BTreeMap<SlotKey, Scheduled>,
    stats: Option<&Stats>,
    mut joined_step: impl FnMut(
        &mut [CpuStepRow<'_, '_>],
    ) -> Result<Vec<CpuRowOutcome>, wave::BatchReject>,
) {
    let began = Instant::now();
    let (mut retired_decode, mut retired_prefill, mut waves) = (0, 0, 0);
    for rows in plan.waves() {
        // Borrow each graph once, in ordinal order; all loans return before
        // serving retires any grant.
        let (ran, results) = run_wave(rows, actors, scheduled, &mut joined_step);
        if !ran.is_empty() {
            waves += 1;
        }
        if ran.len() == rows.len()
            && results
                .iter()
                .all(|x| matches!(x, CpuRowOutcome::Committed { .. }))
        {
            // Only the joined computation below is timed, not previous waves,
            // output materialization, admission, or HTTP events.
            planner.record_wave(ran.len(), ran.elapsed);
        }
        for (issued, result) in ran.rows.into_iter().zip(results) {
            let actor = actors.get_mut(&issued.row.slot).expect("issued live actor");
            match result {
                CpuRowOutcome::Committed {
                    position_after,
                    logits,
                } if position_after == issued.row.position + 1 => match issued.row.kind {
                    RowKind::Prefill => {
                        retired_prefill += usize::from(actor.prefill_result(issued.grant, logits))
                    }
                    RowKind::Decode => {
                        let (id, kind) = scheduled[&issued.row.slot]
                            .choice
                            .expect("one choice per decode row");
                        retired_decode +=
                            usize::from(actor.decode_result(issued.grant, id, kind, logits));
                    }
                },
                outcome => {
                    drop(issued.grant);
                    actor.close(ChatEnd::Failed(match outcome {
                        CpuRowOutcome::Failed(e) => e.to_string(),
                        CpuRowOutcome::Poisoned | CpuRowOutcome::Committed { .. } => {
                            "CPU row could not be retired".into()
                        }
                    }));
                }
            }
        }
    }
    if let Some(stats) = stats {
        let decode_rows = plan
            .rows()
            .iter()
            .filter(|row| row.kind == RowKind::Decode)
            .count();
        stats.emit(Event::Step(StepReport {
            decode_rows,
            prefill_rows: plan.rows().len() - decode_rows,
            retired_decode_rows: retired_decode,
            retired_prefill_rows: retired_prefill,
            waves,
            estimate: plan.estimate,
            elapsed: began.elapsed(),
            target: planner.target(),
        }));
    }
}

struct Issued {
    row: StepRow,
    grant: Grant,
}

fn run_wave(
    rows: &[StepRow],
    actors: &mut BTreeMap<SlotKey, Actor>,
    scheduled: &mut BTreeMap<SlotKey, Scheduled>,
    joined_step: impl FnOnce(&mut [CpuStepRow<'_, '_>]) -> Result<Vec<CpuRowOutcome>, wave::BatchReject>,
) -> (JoinedWave, Vec<CpuRowOutcome>) {
    let mut eligible: Vec<_> = actors
        .iter_mut()
        .filter_map(|(key, actor)| {
            rows.iter()
                .position(|r| r.slot == *key)
                .map(|ordinal| (ordinal, actor))
        })
        .collect();
    eligible.sort_unstable_by_key(|(ordinal, _)| *ordinal);
    let mut issued = Vec::with_capacity(eligible.len());
    let mut inputs = Vec::with_capacity(eligible.len());
    let mut failed = Vec::new();
    for (ordinal, actor) in eligible {
        let row = rows[ordinal];
        let work = scheduled.get_mut(&row.slot).expect("planned ready slot");
        let grant = match work.first_grant.take() {
            Some(grant) => grant,
            None => match actor.writer.try_grant() {
                Ok(Some(grant)) => grant,
                _ => continue,
            },
        };
        if !grant.is_active() {
            continue;
        }
        let Some(cpu) = &mut actor.cpu else {
            continue;
        };
        if cpu.position() != row.position {
            drop(grant);
            failed.push((row.slot, "CPU row does not match its actor frontier".into()));
            continue;
        }
        let (token, keep_logits) = match row.kind {
            RowKind::Prefill => (
                actor.prompt[row.position as usize],
                row.position as usize + 1 == actor.prompt.len(),
            ),
            RowKind::Decode => {
                let (id, _) = work.choice.expect("one choice per decode row");
                actor.logits = None;
                (id, actor.committed + 1 < actor.limit)
            }
        };
        match cpu.loan_row() {
            Ok(cpu) => {
                inputs.push(CpuStepRow {
                    cpu,
                    expected_position: row.position,
                    token,
                    keep_logits,
                });
                issued.push(Issued { row, grant });
            }
            Err(e) => {
                drop(grant);
                failed.push((row.slot, e.to_string()));
            }
        }
    }
    let began = Instant::now();
    let results = if inputs.is_empty() {
        Vec::new()
    } else {
        joined_step(&mut inputs)
            .ok()
            .filter(|results| results.len() == issued.len())
            .unwrap_or_else(|| (0..issued.len()).map(|_| CpuRowOutcome::Poisoned).collect())
    };
    let elapsed = began.elapsed();
    drop(inputs);
    for (key, error) in failed {
        actors
            .get_mut(&key)
            .expect("granted actor")
            .close(ChatEnd::Failed(error));
    }
    (
        JoinedWave {
            rows: issued,
            elapsed,
        },
        results,
    )
}

struct JoinedWave {
    rows: Vec<Issued>,
    elapsed: Duration,
}

impl JoinedWave {
    fn len(&self) -> usize {
        self.rows.len()
    }
    fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

#[cfg(test)]
#[path = "step_dispatch/tests.rs"]
mod tests;
