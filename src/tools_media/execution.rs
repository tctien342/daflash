//! AUX-01/04: fixture-only execution of already classified private call batches.
//!
//! A batch arrives here as decided calls: the caller reserved each logical call
//! ID and classified the arguments from committed tokens. Nothing in this module
//! scans text, renders a template or emits a public payload. It decides which
//! allowlisted tool runs, evaluates the batch in order against earlier numeric
//! results, and keeps one request-scoped journal so a replayed call reuses its
//! stored outcome instead of running again.
//!
//! The journal is request-scoped; its batch borrows the scratchpad of the
//! session named in that scope, so two sessions cannot share entries. Request
//! settings (temperature, reasoning effort) are the journal's own fields. A
//! journal built with `new` records nothing outside memory; `open` adds the
//! session's durable log, where a reservation, completion, replay link and
//! uncertain state are each synced before the caller can act on them (AUX-04).
//! A log that fails is fenced: the journal then answers neither a replay nor a
//! dispatch until it is opened again. A process that stops leaves at most a
//! reserved entry, and reopening turns it into an uncertain one that is never
//! retried automatically. A stored numeric
//! result is republished on replay, and the datetime result is derived from the
//! request's clock, which is not part of the argument digest, so a replay after
//! the clock moved keeps the exact time.

use super::calculator::{self, CalcError, Rational};
use super::datetime;
use super::helpers::{self, HelperError, RequestSettings, Scratchpad};
#[cfg(test)]
use super::journal::Fault;
use super::journal::{Log, LogError};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

/// AUX-01 allows at most eight calls per batch. A larger batch is refused whole
/// before anything runs, so its items cannot leave partial effects behind.
pub(super) const MAX_BATCH_ITEMS: usize = 8;

/// One private call carries a bounded argument object. The private envelope
/// checks its canonical bytes against this before the journal digests them, and
/// the journal checks the same bound again for a direct caller.
pub(super) const MAX_ARGUMENT_BYTES: usize = 4096;

/// AUX-03 bounds one regex call by input size, cost and deadline. The pattern
/// and text caps live in `helpers`; this is the time one item may spend.
const REGEX_BUDGET: Duration = Duration::from_millis(50);

/// The fixture allowlist. A name outside it is not dispatchable at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum Tool {
    Calculator,
    Datetime,
    Regex,
    ScratchpadPut,
    ScratchpadGet,
    SetTemperature,
    SetReasoningEffort,
    RuntimeStatus,
}

impl Tool {
    const ALL: [Self; 8] = [
        Self::Calculator,
        Self::Datetime,
        Self::Regex,
        Self::ScratchpadPut,
        Self::ScratchpadGet,
        Self::SetTemperature,
        Self::SetReasoningEffort,
        Self::RuntimeStatus,
    ];

    /// The input name one call uses; every tool takes a flat argument object.
    fn name(self) -> &'static str {
        match self {
            Self::Calculator => "calculator",
            Self::Datetime => "datetime",
            Self::Regex => "regex",
            Self::ScratchpadPut => "scratchpad_put",
            Self::ScratchpadGet => "scratchpad_get",
            Self::SetTemperature => "set_temperature",
            Self::SetReasoningEffort => "set_reasoning_effort",
            Self::RuntimeStatus => "runtime_status",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tool| tool.name() == name)
    }
}

/// Which automatic helpers one request may call (AUX-03). Calculator, datetime
/// and regex are gated by the allowlist alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Capabilities {
    pub(super) scratchpad: bool,
    pub(super) request_settings: bool,
    pub(super) runtime_status: bool,
}

impl Capabilities {
    pub(super) const ALL: Self = Self {
        scratchpad: true,
        request_settings: true,
        runtime_status: true,
    };

    fn allows(self, tool: Tool) -> bool {
        match tool {
            Tool::ScratchpadPut | Tool::ScratchpadGet => self.scratchpad,
            Tool::SetTemperature | Tool::SetReasoningEffort => self.request_settings,
            Tool::RuntimeStatus => self.runtime_status,
            Tool::Calculator | Tool::Datetime | Tool::Regex => true,
        }
    }
}

/// One already classified call. The ID is unique per request/session and stays
/// the same across replays of the same logical call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Call<'a> {
    pub(super) id: u64,
    pub(super) tool: &'a str,
    pub(super) arguments: &'a [u8],
}

/// What the caller knows about the input behind a batch: the boundary it was
/// committed at and the clock this request reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RequestInput {
    /// The committed input boundary an effort or temperature change takes effect
    /// at. It comes from the input, not from this journal's generation.
    pub(super) boundary: u64,
    pub(super) unix_seconds: i64,
}

/// A typed result. Nothing here is a rendered template or a wire payload.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) enum ToolResult {
    /// The exact rational, rendered here; the record keeps the value itself.
    Number(String),
    /// The exact time the request's clock falls on in the requested zone.
    Time(String),
    /// A regex verdict.
    Matches(bool),
    /// The session version a scratchpad write produced.
    ScratchpadVersion(u64),
    /// A scratchpad lookup: the session version and value, or nothing stored.
    Stored(Option<(u64, String)>),
    /// Accepted temperature and the boundary it applies from.
    Temperature {
        #[serde(with = "float_bits")]
        temperature: f64,
        boundary: u64,
    },
    /// Accepted reasoning effort and the boundary it applies from.
    Effort { effort: String, boundary: u64 },
    /// The runtime probe's opaque report.
    Status(String),
}

/// Why one call failed. An item-local failure ends only that call, so items
/// that do not depend on it still run (AUX-02); a batch-level refusal is
/// returned as the batch error instead, after nothing ran.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) enum CallError {
    /// The batch names a tool the allowlist does not contain.
    UnknownTool(String),
    /// The request did not enable this automatic helper.
    ToolNotEnabled(Tool),
    /// The batch was handed another session's scratchpad.
    SessionMismatch,
    /// The raw arguments are larger than one private call may carry.
    ArgumentLimit,
    /// More than eight calls: the whole batch is refused and nothing ran.
    BatchTooLarge,
    /// `advance_generation` was asked for a generation that is not later.
    StaleGeneration,
    /// This ID is already recorded for another tool or another argument digest.
    MismatchedIdentity,
    /// Recovery found the call pending: its effect may already have happened.
    Uncertainty,
    /// The same ID names two items in one ordered batch.
    AmbiguousId(u64),
    /// The arguments are not the flat object this tool declares.
    InvalidArguments,
    /// The calculator refused the expression.
    Calculation(CalcError),
    /// A helper refused the call.
    Helper(HelperError),
    /// Another owner holds this session's log.
    StorageBusy,
    /// The retained entries cannot be replayed, so this journal holds no state.
    JournalCorrupt,
    /// The log failed. Nothing further may run or be published for this request.
    StorageFailed,
}

impl CallError {
    /// A failed or unusable log ends the batch: later items must neither run nor
    /// look successful, because their records cannot be written.
    pub(super) fn is_fatal(&self) -> bool {
        matches!(
            self,
            Self::StorageBusy | Self::JournalCorrupt | Self::StorageFailed
        )
    }
}

impl From<LogError> for CallError {
    fn from(error: LogError) -> Self {
        match error {
            LogError::Locked => Self::StorageBusy,
            LogError::Corrupt => Self::JournalCorrupt,
            LogError::Failed => Self::StorageFailed,
        }
    }
}

/// One call's outcome, in the batch's original order.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Outcome {
    pub(super) id: u64,
    pub(super) result: Result<ToolResult, CallError>,
}

/// Why a batch stopped before it could publish every outcome. Cancellation is
/// not an item failure: the caller lost the request, so nothing may be rendered.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum BatchStop {
    /// The owner gave the request up between items. Records already stored stay
    /// durable and a later generation reuses them.
    Cancelled,
    /// The journal or the batch itself refused to continue.
    Refused(CallError),
}

impl From<CallError> for BatchStop {
    fn from(error: CallError) -> Self {
        Self::Refused(error)
    }
}

/// A stored outcome and the exact value a later item may reference.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Completion {
    pub(super) result: Result<ToolResult, CallError>,
    pub(super) number: Option<Rational>,
}

impl Completion {
    fn result(result: ToolResult) -> Self {
        Self {
            result: Ok(result),
            number: None,
        }
    }

    fn failed(error: CallError) -> Self {
        Self {
            result: Err(error),
            number: None,
        }
    }
}

/// One session's scratchpad, tagged with the session that owns it. A batch
/// checks the tag against its journal's scope, so two sessions cannot share
/// entries by accident.
#[derive(Default)]
pub(super) struct SessionScratchpad {
    pub(super) session: u64,
    pub(super) entries: Scratchpad,
}

/// Who owns a journal: one session may run several requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Scope {
    pub(super) session: u64,
    pub(super) request: u64,
}

/// The first phase of one call: a stored outcome to reuse, or a fresh
/// reservation whose effect the caller must run and then store.
pub(super) enum Start {
    /// The record already holds this call's identity; its effect must not run again.
    Replay(Completion),
    /// Reserved as pending, with its argument object already checked.
    Reserved(Tool, serde_json::Value),
}

#[derive(Clone, Debug, PartialEq)]
enum State {
    /// Reserved before the effect ran. A restart leaves this behind.
    Pending,
    /// The stored outcome, written before the caller sees it.
    Completed(Completion),
    /// A pending call found at recovery: the effect may have happened.
    Uncertain,
}

struct Record {
    tool: Tool,
    digest: [u8; 32],
    /// The generation that produced this record. Replays keep it.
    origin: u64,
    /// Later generations that reused the record instead of rerunning the call.
    linked: Vec<u64>,
    state: State,
}

/// One durable transition of the session's log.
///
/// Each entry names its session and request, so entries of other requests in
/// the same file are replayed and validated rather than mistaken for this one's.
/// The argument digest is the exact-byte SHA-256 the fixture already uses, and a
/// numeric reference is the calculator's canonical form, so a reopened journal
/// answers a later item with the same exact value.
#[derive(serde::Serialize, serde::Deserialize)]
enum Ledger {
    /// Written and synced before the call's effect may run.
    Reserve {
        session: u64,
        request: u64,
        id: u64,
        tool: Tool,
        digest: [u8; 32],
        generation: u64,
    },
    /// Written and synced before the outcome is visible to anything else.
    ///
    /// A numeric result is stored once, as the calculator's canonical text inside
    /// `result`; the exact value a later item may reference is parsed back from
    /// it, so the two cannot disagree.
    Complete {
        session: u64,
        request: u64,
        id: u64,
        result: Result<ToolResult, CallError>,
    },
    /// A later generation reused this record instead of rerunning the call.
    Link {
        session: u64,
        request: u64,
        id: u64,
        generation: u64,
    },
    /// A reservation found at open: its effect may already have happened.
    Uncertain { session: u64, request: u64, id: u64 },
}

impl Ledger {
    /// The session, request and call this entry belongs to.
    fn scope(&self) -> (u64, u64, u64) {
        match *self {
            Self::Reserve {
                session,
                request,
                id,
                ..
            }
            | Self::Complete {
                session,
                request,
                id,
                ..
            }
            | Self::Link {
                session,
                request,
                id,
                ..
            }
            | Self::Uncertain {
                session,
                request,
                id,
            } => (session, request, id),
        }
    }
}

/// One request's execution journal. A single owner writes it.
pub(super) struct ExecutionJournal {
    scope: Scope,
    generation: u64,
    capabilities: Capabilities,
    /// Request-local: neither value is shared with another request.
    settings: RequestSettings,
    calls: BTreeMap<u64, Record>,
    /// The session's durable log. `None` keeps this record in memory only.
    log: Option<Log>,
}

/// What one batch may touch: the values its earlier items returned, the session
/// scratchpad it borrows, and the committed input it was assembled from.
struct Batch<'a> {
    published: BTreeMap<u64, Rational>,
    scratchpad: &'a mut Scratchpad,
    input: RequestInput,
}

impl ExecutionJournal {
    /// A journal that keeps its records in memory only, as long as this owner.
    pub(super) fn new(scope: Scope, generation: u64, capabilities: Capabilities) -> Self {
        Self {
            scope,
            generation,
            capabilities,
            settings: RequestSettings::default(),
            calls: BTreeMap::new(),
            log: None,
        }
    }

    /// Open the session's durable log and recover this request's records from it.
    ///
    /// Every entry in the file is validated in file order, including entries of
    /// other requests in the same session, before this request's are kept. A
    /// reservation no writer completed belongs to a process that stopped, so it
    /// becomes uncertain durably here: its effect may already have run.
    pub(super) fn open(
        directory: &Path,
        scope: Scope,
        generation: u64,
        capabilities: Capabilities,
    ) -> Result<Self, CallError> {
        let (log, payloads) = Log::open(directory, scope.session)?;
        Self::from_log(log, payloads, scope, generation, capabilities)
    }

    /// Create a fresh session log that no other writer shares, then start this
    /// request in it. The session ID comes from the engine, not from a client,
    /// and the exclusive create is what keeps the file out of another owner's
    /// reach.
    pub(super) fn create(
        directory: &Path,
        scope: Scope,
        generation: u64,
        capabilities: Capabilities,
    ) -> Result<Self, CallError> {
        let (log, payloads) = Log::create(directory, scope.session)?;
        Self::from_log(log, payloads, scope, generation, capabilities)
    }

    fn from_log(
        log: Log,
        payloads: Vec<Vec<u8>>,
        scope: Scope,
        generation: u64,
        capabilities: Capabilities,
    ) -> Result<Self, CallError> {
        let mut journal = Self {
            scope,
            generation,
            capabilities,
            settings: RequestSettings::default(),
            calls: BTreeMap::new(),
            log: Some(log),
        };
        journal.replay(&payloads)?;
        Ok(journal)
    }

    pub(super) fn scope(&self) -> Scope {
        self.scope
    }

    /// The generation this journal writes and replays against.
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    /// The temperature and effort this request asked for.
    pub(super) fn settings(&self) -> &RequestSettings {
        &self.settings
    }

    /// Move to a later generation. Records are kept: reuse depends only on the
    /// call ID and its identity, so a new generation links to the old record
    /// instead of clearing it (AUX-04).
    pub(super) fn advance_generation(&mut self, next: u64) -> Result<(), CallError> {
        if next <= self.generation {
            return Err(CallError::StaleGeneration);
        }
        self.generation = next;
        Ok(())
    }

    /// One recovery pass after a restart. A call that was still pending may have
    /// run, so it becomes uncertain and is never retried automatically.
    pub(super) fn recover(&mut self) {
        for record in self.calls.values_mut() {
            if matches!(record.state, State::Pending) {
                record.state = State::Uncertain;
            }
        }
    }

    /// The stored outcome for one call, without running anything.
    pub(super) fn completed(&self, id: u64) -> Option<&Result<ToolResult, CallError>> {
        match &self.calls.get(&id)?.state {
            State::Completed(completion) => Some(&completion.result),
            State::Pending | State::Uncertain => None,
        }
    }

    /// The generation a record was produced in and the later generations that
    /// reused it. `None` before any call with that ID was reserved.
    pub(super) fn lineage(&self, id: u64) -> Option<(u64, &[u64])> {
        self.calls
            .get(&id)
            .map(|record| (record.origin, record.linked.as_slice()))
    }

    /// Evaluate one already classified batch in order.
    ///
    /// A batch of more than eight calls is refused whole, and so is any ID that
    /// appears twice: neither occurrence runs or publishes a value. Otherwise
    /// every item yields an outcome, including after a failed item, and only a
    /// successfully returned numeric result can be referenced by a later item.
    pub(super) fn run_batch(
        &mut self,
        calls: &[Call<'_>],
        scratchpad: &mut SessionScratchpad,
        input: RequestInput,
    ) -> Result<Vec<Outcome>, CallError> {
        match self.run_batch_gated(calls, scratchpad, input, &mut || true) {
            Ok(outcomes) => Ok(outcomes),
            Err(BatchStop::Cancelled) => unreachable!("an ungated batch is never cancelled"),
            Err(BatchStop::Refused(error)) => Err(error),
        }
    }

    /// Evaluate a batch while the owner still holds the request.
    ///
    /// `should_continue` is polled before the first item, before every later
    /// item and after the last one. A refusal or cancellation returns no
    /// outcomes at all, so a caller can never publish a partial batch; the
    /// records already committed stay durable for a later generation to reuse.
    pub(super) fn run_batch_gated(
        &mut self,
        calls: &[Call<'_>],
        scratchpad: &mut SessionScratchpad,
        input: RequestInput,
        should_continue: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<Outcome>, BatchStop> {
        // A fenced log answers nothing, not even a replay of a stored outcome.
        self.check_healthy()?;
        if calls.len() > MAX_BATCH_ITEMS {
            return Err(CallError::BatchTooLarge.into());
        }
        if scratchpad.session != self.scope.session {
            return Err(CallError::SessionMismatch.into());
        }
        let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
        for call in calls {
            *counts.entry(call.id).or_default() += 1;
        }
        // Nothing has run yet: an owner that stopped here leaves no effect at all.
        if !should_continue() {
            return Err(BatchStop::Cancelled);
        }
        // Per-batch numeric references: an ID from an earlier batch is not visible.
        let mut batch = Batch {
            published: BTreeMap::new(),
            scratchpad: &mut scratchpad.entries,
            input,
        };
        let mut outcomes = Vec::with_capacity(calls.len());
        for call in calls {
            // The owner is checked before each effect, so a request that was
            // given up cannot reserve or run another item.
            if !should_continue() {
                return Err(BatchStop::Cancelled);
            }
            let result = if counts[&call.id] > 1 {
                Err(CallError::AmbiguousId(call.id))
            } else {
                self.run_call(call, &mut batch)
            };
            // A failed or unusable log ends the batch: no later item may run and
            // no earlier outcome may look like a result that can be published.
            if result.as_ref().is_err_and(CallError::is_fatal) {
                return Err(result.expect_err("a fatal item is an error").into());
            }
            outcomes.push(Outcome {
                id: call.id,
                result,
            });
        }
        // A batch whose last record is durable is still not published when the
        // owner was lost before the caller could see it; a replay reuses it.
        if !should_continue() {
            return Err(BatchStop::Cancelled);
        }
        Ok(outcomes)
    }

    fn run_call(
        &mut self,
        call: &Call<'_>,
        batch: &mut Batch<'_>,
    ) -> Result<ToolResult, CallError> {
        let completion = match self.begin(call)? {
            Start::Replay(completion) => completion,
            Start::Reserved(tool, arguments) => {
                let completion = self.dispatch(tool, &arguments, batch);
                // AUX-04: the record is stored and synced before the caller can
                // see the result. An effect whose record could not be written may
                // already have happened, so it becomes uncertain, never retried.
                if let Err(error) = self.commit(call.id, &completion) {
                    if let Some(record) = self.calls.get_mut(&call.id) {
                        record.state = State::Uncertain;
                    }
                    return Err(error);
                }
                completion
            }
        };
        // A stored exact value answers later references in this batch; the
        // expression is not evaluated again.
        if let Some(number) = &completion.number {
            batch.published.insert(call.id, number.clone());
        }
        completion.result
    }

    /// Resolve a call, check its arguments and reserve it before any effect runs.
    ///
    /// A record with the same identity is reused and linked to this generation.
    /// A different tool or argument digest is refused even in a new generation,
    /// so a reused ID never answers a different call. `run_call` uses this as its
    /// first phase; a call reserved and never stored is exactly the state a
    /// process that stops before writing its result leaves for `recover`. With a
    /// log, the reservation and the replay link are each synced before they are
    /// visible, so a later reopen sees what this caller acted on. A durable call
    /// that stays uncertain also records the generation that reused it, without
    /// ever resolving the call.
    pub(super) fn begin(&mut self, call: &Call<'_>) -> Result<Start, CallError> {
        self.check_healthy()?;
        // Bound the raw bytes before hashing or dispatching them.
        if call.arguments.len() > MAX_ARGUMENT_BYTES {
            return Err(CallError::ArgumentLimit);
        }
        let tool = Tool::from_name(call.tool)
            .ok_or_else(|| CallError::UnknownTool(call.tool.to_owned()))?;
        if !self.capabilities.allows(tool) {
            return Err(CallError::ToolNotEnabled(tool));
        }
        // Every tool takes a flat object; serde also accepts a positional array.
        let arguments: serde_json::Value =
            serde_json::from_slice(call.arguments).map_err(|_| CallError::InvalidArguments)?;
        if !arguments.is_object() {
            return Err(CallError::InvalidArguments);
        }
        let digest: [u8; 32] = Sha256::digest(call.arguments).into();
        let generation = self.generation;
        match self.calls.get(&call.id) {
            Some(record) => {
                if record.tool != tool || record.digest != digest {
                    return Err(CallError::MismatchedIdentity);
                }
                match record.state.clone() {
                    State::Completed(completion) => {
                        // Only a generation that has not reused this record yet is
                        // a new link; replaying inside one generation writes nothing.
                        self.link(call.id, generation)?;
                        Ok(Start::Replay(completion))
                    }
                    State::Pending | State::Uncertain => {
                        // Neither state is retried: the effect may already have run.
                        // A durable record still notes that this logical call reached
                        // the new generation, so a reopen sees the reuse; an
                        // in-memory journal keeps the fixture's empty lineage.
                        if self.log.is_some() {
                            self.link(call.id, generation)?;
                        }
                        Err(CallError::Uncertainty)
                    }
                }
            }
            None => {
                self.append(&Ledger::Reserve {
                    session: self.scope.session,
                    request: self.scope.request,
                    id: call.id,
                    tool,
                    digest,
                    generation,
                })?;
                self.calls.insert(
                    call.id,
                    Record {
                        tool,
                        digest,
                        origin: generation,
                        linked: Vec::new(),
                        state: State::Pending,
                    },
                );
                Ok(Start::Reserved(tool, arguments))
            }
        }
    }

    /// Note that this logical call reached `generation`, durably first when there
    /// is a log. A generation the record already carries writes nothing.
    fn link(&mut self, id: u64, generation: u64) -> Result<(), CallError> {
        let record = self.calls.get(&id).expect("a linked record is present");
        if record.origin == generation || record.linked.contains(&generation) {
            return Ok(());
        }
        let (session, request) = (self.scope.session, self.scope.request);
        self.append(&Ledger::Link {
            session,
            request,
            id,
            generation,
        })?;
        self.calls
            .get_mut(&id)
            .expect("the linked record is present")
            .link(generation);
        Ok(())
    }

    /// Refuse to work through a log that failed: its retained tail is unknown, so
    /// a stored outcome could be published without a durable record behind it.
    fn check_healthy(&self) -> Result<(), CallError> {
        match self.log.as_ref() {
            Some(log) if log.is_fenced() => Err(CallError::StorageFailed),
            _ => Ok(()),
        }
    }

    /// Store one outcome, durably first, before anything can see it.
    fn commit(&mut self, id: u64, completion: &Completion) -> Result<(), CallError> {
        self.append(&Ledger::Complete {
            session: self.scope.session,
            request: self.scope.request,
            id,
            result: completion.result.clone(),
        })?;
        self.calls
            .get_mut(&id)
            .expect("a reserved record is pending")
            .state = State::Completed(completion.clone());
        Ok(())
    }

    /// Append one transition and sync it. Without a log this record lives only in
    /// memory, exactly as the fixture did before durable recovery.
    fn append(&mut self, entry: &Ledger) -> Result<(), CallError> {
        let Some(log) = self.log.as_mut() else {
            return Ok(());
        };
        let payload = serde_json::to_vec(entry).map_err(|_| CallError::StorageFailed)?;
        log.append(&payload).map_err(CallError::from)
    }

    /// Rebuild the records one file describes, then keep this request's own.
    fn replay(&mut self, payloads: &[Vec<u8>]) -> Result<(), CallError> {
        // Every entry is validated in file order, including those of other
        // requests: a damaged history fails closed instead of being filtered out.
        let mut records: BTreeMap<(u64, u64), Record> = BTreeMap::new();
        // The last generation each request has reached, reservations and links
        // alike, so a reopen behind a retained history is refused below.
        let mut reached: BTreeMap<u64, u64> = BTreeMap::new();
        for payload in payloads {
            let entry: Ledger =
                serde_json::from_slice(payload).map_err(|_| CallError::JournalCorrupt)?;
            let (session, request, id) = entry.scope();
            if session != self.scope.session {
                return Err(CallError::JournalCorrupt);
            }
            match entry {
                Ledger::Reserve {
                    tool,
                    digest,
                    generation,
                    ..
                } => {
                    if reached.get(&request).is_some_and(|last| generation < *last) {
                        return Err(CallError::JournalCorrupt);
                    }
                    reached.insert(request, generation);
                    let record = Record {
                        tool,
                        digest,
                        origin: generation,
                        linked: Vec::new(),
                        state: State::Pending,
                    };
                    if records.insert((request, id), record).is_some() {
                        return Err(CallError::JournalCorrupt);
                    }
                }
                Ledger::Complete { result, .. } => {
                    let record = records
                        .get_mut(&(request, id))
                        .ok_or(CallError::JournalCorrupt)?;
                    // Only a reservation can be completed, and only once.
                    if !matches!(record.state, State::Pending) {
                        return Err(CallError::JournalCorrupt);
                    }
                    // The exact reference value comes from the one stored result.
                    let number = match &result {
                        Ok(ToolResult::Number(text)) => {
                            Some(Rational::from_canonical(text).ok_or(CallError::JournalCorrupt)?)
                        }
                        _ => None,
                    };
                    record.state = State::Completed(Completion { result, number });
                }
                Ledger::Link { generation, .. } => {
                    let record = records
                        .get_mut(&(request, id))
                        .ok_or(CallError::JournalCorrupt)?;
                    // Any reserved call can be used by a later generation that has
                    // not used it yet, and never behind the request's own progress.
                    // An uncertain call records its reuse without ever resolving.
                    if generation <= record.origin
                        || record.linked.contains(&generation)
                        || reached.get(&request).is_some_and(|last| generation < *last)
                    {
                        return Err(CallError::JournalCorrupt);
                    }
                    reached.insert(request, generation);
                    record.link(generation);
                }
                Ledger::Uncertain { .. } => {
                    let record = records
                        .get_mut(&(request, id))
                        .ok_or(CallError::JournalCorrupt)?;
                    if !matches!(record.state, State::Pending) {
                        return Err(CallError::JournalCorrupt);
                    }
                    record.state = State::Uncertain;
                }
            }
        }
        // A writer cannot resume behind what this request already reached.
        if reached
            .get(&self.scope.request)
            .is_some_and(|last| self.generation < *last)
        {
            return Err(CallError::JournalCorrupt);
        }
        // A reservation no writer completed is uncertain, because its effect may
        // have run. Record that before this request may reuse or refuse the ID.
        for (&(request, id), record) in records.iter_mut() {
            if matches!(record.state, State::Pending) {
                self.append(&Ledger::Uncertain {
                    session: self.scope.session,
                    request,
                    id,
                })?;
                record.state = State::Uncertain;
            }
        }
        self.calls = records
            .into_iter()
            .filter(|((request, _), _)| *request == self.scope.request)
            .map(|((_, id), record)| (id, record))
            .collect();
        Ok(())
    }

    /// Test hook: let `appends` writes through, then fault the next append.
    #[cfg(test)]
    pub(super) fn fail_appends_after(&mut self, appends: usize, fault: Fault) {
        if let Some(log) = self.log.as_mut() {
            log.fail_appends_after(appends, fault);
        }
    }

    fn dispatch(
        &mut self,
        tool: Tool,
        arguments: &serde_json::Value,
        batch: &mut Batch<'_>,
    ) -> Completion {
        match self.evaluate(tool, arguments, batch) {
            Ok(completion) => completion,
            Err(error) => Completion::failed(error),
        }
    }

    fn evaluate(
        &mut self,
        tool: Tool,
        arguments: &serde_json::Value,
        batch: &mut Batch<'_>,
    ) -> Result<Completion, CallError> {
        match tool {
            Tool::Calculator => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    expression: String,
                }
                let Arguments { expression } = parse(arguments)?;
                // Only an earlier item of this batch can answer a reference.
                let value =
                    calculator::calculate(&expression, |id| batch.published.get(&id).cloned())
                        .map_err(CallError::Calculation)?;
                Ok(Completion {
                    result: Ok(ToolResult::Number(value.to_string())),
                    number: Some(value),
                })
            }
            Tool::Datetime => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    zone: String,
                }
                let Arguments { zone } = parse(arguments)?;
                datetime::datetime(&zone, batch.input.unix_seconds)
                    .map(ToolResult::Time)
                    .map(Completion::result)
                    .map_err(CallError::Helper)
            }
            Tool::Regex => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    pattern: String,
                    text: String,
                }
                let Arguments { pattern, text } = parse(arguments)?;
                let deadline = Instant::now() + REGEX_BUDGET;
                helpers::regex_is_match(&pattern, &text, deadline)
                    .map(ToolResult::Matches)
                    .map(Completion::result)
                    .map_err(CallError::Helper)
            }
            Tool::ScratchpadPut => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    key: String,
                    value: String,
                }
                let Arguments { key, value } = parse(arguments)?;
                batch
                    .scratchpad
                    .put(&key, &value)
                    .map(ToolResult::ScratchpadVersion)
                    .map(Completion::result)
                    .map_err(CallError::Helper)
            }
            Tool::ScratchpadGet => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    key: String,
                }
                let Arguments { key } = parse(arguments)?;
                Ok(Completion::result(ToolResult::Stored(
                    batch
                        .scratchpad
                        .get(&key)
                        .map(|(version, value)| (version, value.to_owned())),
                )))
            }
            Tool::SetTemperature => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    temperature: f64,
                }
                let Arguments { temperature } = parse(arguments)?;
                self.settings
                    .set_temperature(temperature)
                    .map_err(CallError::Helper)?;
                Ok(Completion::result(ToolResult::Temperature {
                    temperature,
                    boundary: batch.input.boundary,
                }))
            }
            Tool::SetReasoningEffort => {
                #[derive(serde::Deserialize)]
                struct Arguments {
                    effort: String,
                }
                let Arguments { effort } = parse(arguments)?;
                self.settings
                    .set_reasoning_effort(&effort)
                    .map_err(CallError::Helper)?;
                Ok(Completion::result(ToolResult::Effort {
                    effort,
                    boundary: batch.input.boundary,
                }))
            }
            Tool::RuntimeStatus => Ok(Completion::result(ToolResult::Status(
                helpers::runtime_status().to_owned(),
            ))),
        }
    }
}

impl Record {
    /// Note that a later generation reused this record instead of rerunning it.
    fn link(&mut self, generation: u64) {
        if generation != self.origin && !self.linked.contains(&generation) {
            self.linked.push(generation);
        }
    }
}

fn parse<T: DeserializeOwned>(arguments: &serde_json::Value) -> Result<T, CallError> {
    T::deserialize(arguments).map_err(|_| CallError::InvalidArguments)
}

/// An `f64` as its exact bits. JSON's decimal form would not carry every value a
/// client can pass as a temperature, and a journal must not move them.
mod float_bits {
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        temperature: &f64,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(temperature.to_bits())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        Ok(f64::from_bits(u64::deserialize(deserializer)?))
    }
}
