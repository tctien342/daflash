//! AUX-01/04: the private `engine_mini_batch` envelope and its orchestrator.
//!
//! Serving classifies the reserved `<tool_call>` markers; the bytes between
//! them arrive here and are checked as one whole envelope before any call is
//! reserved or run. Nothing in this file scans text, renders a template or
//! returns model bytes: a refused frame yields a fixed code, and a checked batch
//! yields only the typed JSON body the renderer templates later.
//!
//! One request owns the runner. Its journal is the session's durable log, so a
//! committed item survives a restart: a later generation reuses the recorded
//! outcome instead of running the call again, and a batch that was cancelled
//! after a commit leaves that record for the replay without publishing or
//! injecting anything from the cancelled attempt.

use super::calculator::CalcError;
use super::execution::{
    BatchStop, Call, CallError, Capabilities, ExecutionJournal, MAX_ARGUMENT_BYTES,
    MAX_BATCH_ITEMS, Outcome, RequestInput, Scope, SessionScratchpad, ToolResult,
};
use super::frames::{self, ToolCallFrame};
use super::helpers::HelperError;
use super::text::Bounds;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;

/// The one private function this grammar admits, as the template writes it.
pub(crate) const ENGINE_MINI_BATCH: &str = "engine_mini_batch";

/// The generation a freshly created request starts in.
const FIRST_GENERATION: u64 = 1;

/// Why a whole private frame was refused before anything ran. The codes are
/// stable and carry no frame text, so an error body can name the refusal without
/// repeating what the model wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnvelopeError {
    FrameTooLarge,
    InvalidUtf8,
    MalformedFrame,
    UnknownFunction,
    ItemCount,
    InvalidItem,
    ArgumentTooLarge,
    DuplicateId,
}

impl EnvelopeError {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::FrameTooLarge => "frame_too_large",
            Self::InvalidUtf8 => "invalid_utf8",
            Self::MalformedFrame => "malformed_frame",
            Self::UnknownFunction => "unknown_function",
            Self::ItemCount => "item_count",
            Self::InvalidItem => "invalid_item",
            Self::ArgumentTooLarge => "argument_too_large",
            Self::DuplicateId => "duplicate_id",
        }
    }

    /// One fixed description for a log or an item-scoped error.
    pub(crate) fn context(self) -> &'static str {
        match self {
            Self::FrameTooLarge => "private batch frame exceeds its byte bound",
            Self::InvalidUtf8 => "private batch frame is not valid UTF-8",
            Self::MalformedFrame => {
                "private batch frame does not match the engine_mini_batch grammar"
            }
            Self::UnknownFunction => "private frame names a function other than engine_mini_batch",
            Self::ItemCount => "private batch must carry one to eight items",
            Self::InvalidItem => "private batch item is not {id,tool,arguments}",
            Self::ArgumentTooLarge => "private batch item arguments exceed their byte bound",
            Self::DuplicateId => "private batch repeats a call id",
        }
    }
}

impl From<Bounds> for EnvelopeError {
    fn from(bounds: Bounds) -> Self {
        match bounds {
            Bounds::TooLarge => Self::FrameTooLarge,
            Bounds::InvalidUtf8 => Self::InvalidUtf8,
        }
    }
}

/// One checked call: its identity, registry name and the canonical argument
/// bytes the journal digests. The bytes come from the parsed object, so two
/// spellings of one object map to one record.
struct MiniItem {
    id: u64,
    tool: String,
    arguments: Vec<u8>,
}

/// One item as the frame spells it. The field set is exact, and every nested
/// value is read by `StrictValue`, so a repeated key cannot silently replace the
/// one before it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawItem {
    id: u64,
    tool: String,
    arguments: StrictValue,
}

/// A JSON value that refuses a repeated object key. `serde_json`'s own `Value`
/// keeps the last occurrence, which would let an ambiguous item decide which
/// argument is real after the envelope was supposedly checked.
struct StrictValue(Value);

impl<'de> serde::Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = StrictValue;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value without a repeated object key")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::Bool(value)))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::from(value)))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::from(value)))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::from(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::from(value)))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::from(value)))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element::<StrictValue>()? {
            values.push(value.0);
        }
        Ok(StrictValue(Value::Array(values)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut object = Map::new();
        while let Some((key, value)) = map.next_entry::<String, StrictValue>()? {
            if object.insert(key, value.0).is_some() {
                return Err(de::Error::custom("a JSON object repeats a key"));
            }
        }
        Ok(StrictValue(Value::Object(object)))
    }
}

/// An already classified frame's checked contents. Parsing has no effect.
pub(crate) struct MiniBatch {
    items: Vec<MiniItem>,
}

impl MiniBatch {
    fn calls(&self) -> Vec<Call<'_>> {
        self.items
            .iter()
            .map(|item| Call {
                id: item.id,
                tool: &item.tool,
                arguments: &item.arguments,
            })
            .collect()
    }

    /// Check the whole envelope: one exact function, one `items` parameter, and
    /// an ordered array of one to eight items with unique positive IDs.
    fn parse(body: &str) -> Result<Self, EnvelopeError> {
        let (function, rest) =
            frames::scan_function(body).map_err(|_| EnvelopeError::MalformedFrame)?;
        if function != ENGINE_MINI_BATCH {
            return Err(EnvelopeError::UnknownFunction);
        }
        let mut parameters = frames::Parameters::new(rest);
        let mut items = None;
        while let Some(parameter) = parameters.read() {
            let (key, text) = parameter.map_err(|_| EnvelopeError::MalformedFrame)?;
            // Exactly one parameter, and it is the item array. A second name
            // would make the envelope ambiguous about which array is the batch.
            if key != "items" {
                return Err(EnvelopeError::MalformedFrame);
            }
            items = Some(text);
        }
        parameters
            .finish()
            .map_err(|_| EnvelopeError::MalformedFrame)?;
        let items = items.ok_or(EnvelopeError::MalformedFrame)?;
        // Read the whole array strictly before anything else looks at it: a
        // repeated key inside an item or its arguments is ambiguous and refuses
        // the frame whole, rather than letting the last spelling win.
        let items = match serde_json::from_str::<StrictValue>(items)
            .map_err(|_| EnvelopeError::MalformedFrame)?
            .0
        {
            Value::Array(items) => items,
            _ => return Err(EnvelopeError::MalformedFrame),
        };
        if items.is_empty() || items.len() > MAX_BATCH_ITEMS {
            return Err(EnvelopeError::ItemCount);
        }
        let mut calls = Vec::with_capacity(items.len());
        let mut ids = BTreeSet::new();
        for item in items {
            let RawItem {
                id,
                tool,
                arguments,
            } = serde_json::from_value(item).map_err(|_| EnvelopeError::InvalidItem)?;
            if id == 0 || tool.is_empty() {
                return Err(EnvelopeError::InvalidItem);
            }
            let Value::Object(arguments) = arguments.0 else {
                return Err(EnvelopeError::InvalidItem);
            };
            let arguments =
                serde_json::to_vec(&arguments).map_err(|_| EnvelopeError::InvalidItem)?;
            if arguments.len() > MAX_ARGUMENT_BYTES {
                return Err(EnvelopeError::ArgumentTooLarge);
            }
            // A repeated ID would run two items under one record: ambiguous.
            if !ids.insert(id) {
                return Err(EnvelopeError::DuplicateId);
            }
            calls.push(MiniItem {
                id,
                tool,
                arguments,
            });
        }
        Ok(Self { items: calls })
    }
}

/// A bounded sink for the inner bytes of one committed private frame. It reuses
/// the client frame's collector, so a frame split across chunks is validated as
/// it arrives and checked as a whole only when it closes.
#[derive(Default)]
pub(crate) struct MiniBatchFrame {
    frame: ToolCallFrame,
}

impl MiniBatchFrame {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push(&mut self, chunk: &[u8]) -> Result<(), EnvelopeError> {
        self.frame.push(chunk).map_err(EnvelopeError::from)
    }

    /// Close the frame and check the whole envelope. No call has run.
    pub(crate) fn finish(self) -> Result<MiniBatch, EnvelopeError> {
        let body = self.frame.into_body().map_err(EnvelopeError::from)?;
        MiniBatch::parse(&body)
    }
}

/// The request-supplied context a batch needs: the committed input boundary a
/// result applies at and the clock the request reads. Both are trusted inputs,
/// never parsed from the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MiniBatchInput {
    pub(crate) boundary: u64,
    pub(crate) unix_seconds: i64,
}

/// Why a checked batch produced no body. Nothing here carries frame text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchError {
    /// The owner stopped before the caller could publish; committed records
    /// stay durable for a later generation to reuse.
    Cancelled,
    /// The batch could not start or continue; the code is stable.
    Refused(&'static str),
}

impl BatchError {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Refused(code) => code,
        }
    }
}

fn refused(error: CallError) -> BatchError {
    BatchError::Refused(error_code(&error))
}

/// One request's private batch executor. It owns the session's durable journal
/// and the empty session scratchpad; the capability flags never enable the
/// helpers this slice excludes, so a call to one is an item-local error.
pub(crate) struct MiniBatchRunner {
    journal: ExecutionJournal,
    scratchpad: SessionScratchpad,
}

impl MiniBatchRunner {
    /// Start a fresh request under engine-generated session and request IDs.
    ///
    /// The session log is created exclusively under that random name, so nothing
    /// a client supplied can name this file, and an existing file is never
    /// opened as a new scope.
    pub(crate) fn create(directory: &Path) -> Result<Self, BatchError> {
        let (session, request) = random_scope()?;
        let scope = Scope { session, request };
        let journal =
            ExecutionJournal::create(directory, scope, FIRST_GENERATION, Capabilities::default())
                .map_err(refused)?;
        Ok(Self::with_journal(journal, session))
    }

    /// Reopen a known scope for recovery or replay. Both IDs and the generation
    /// are trusted caller inputs; this path is not reachable from a client ID.
    pub(crate) fn open(
        directory: &Path,
        session: u64,
        request: u64,
        generation: u64,
    ) -> Result<Self, BatchError> {
        let journal = ExecutionJournal::open(
            directory,
            Scope { session, request },
            generation,
            Capabilities::default(),
        )
        .map_err(refused)?;
        Ok(Self::with_journal(journal, session))
    }

    fn with_journal(journal: ExecutionJournal, session: u64) -> Self {
        Self {
            journal,
            scratchpad: SessionScratchpad {
                session,
                ..SessionScratchpad::default()
            },
        }
    }

    pub(crate) fn session(&self) -> u64 {
        self.journal.scope().session
    }

    pub(crate) fn request(&self) -> u64 {
        self.journal.scope().request
    }

    pub(crate) fn generation(&self) -> u64 {
        self.journal.generation()
    }

    /// Move to a later generation. A stored outcome is reused and linked to it.
    pub(crate) fn advance_generation(&mut self, next: u64) -> Result<(), BatchError> {
        self.journal.advance_generation(next).map_err(refused)
    }

    /// Run one checked batch and return the JSON body the renderer templates.
    ///
    /// `still_owned` is the serving caller's synchronous ownership gate. It is
    /// polled before the batch starts, before every item and after the last
    /// commit; when it says the request was given up, the call returns
    /// `Cancelled` and no body at all. Items already committed stay durable, so
    /// a replay in a later generation reuses them instead of running them again.
    pub(crate) fn run(
        &mut self,
        batch: &MiniBatch,
        input: MiniBatchInput,
        mut still_owned: impl FnMut() -> bool,
    ) -> Result<Value, BatchError> {
        if !still_owned() {
            return Err(BatchError::Cancelled);
        }
        let calls = batch.calls();
        let outcomes = self
            .journal
            .run_batch_gated(
                &calls,
                &mut self.scratchpad,
                RequestInput {
                    boundary: input.boundary,
                    unix_seconds: input.unix_seconds,
                },
                &mut still_owned,
            )
            .map_err(|stop| match stop {
                BatchStop::Cancelled => BatchError::Cancelled,
                BatchStop::Refused(error) => refused(error),
            })?;
        Ok(body(&outcomes))
    }
}

/// Two nonzero IDs from the kernel's random source. The engine owns them; no
/// client value reaches a session file name or a request scope.
fn random_scope() -> Result<(u64, u64), BatchError> {
    let mut bytes = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .map_err(|_| BatchError::Refused("random_unavailable"))?;
    let mut ids = [0u64; 2];
    for (id, chunk) in ids.iter_mut().zip(bytes.chunks_exact(8)) {
        *id = u64::from_le_bytes(chunk.try_into().expect("eight random bytes"));
    }
    if ids.contains(&0) {
        return Err(BatchError::Refused("random_unavailable"));
    }
    Ok((ids[0], ids[1]))
}

/// The bounded outcome body: at most eight items, each carrying one typed value
/// or one stable error code. Nothing else crosses this boundary.
fn body(outcomes: &[Outcome]) -> Value {
    let items = outcomes.iter().map(item).collect();
    let mut body = Map::new();
    body.insert("items".into(), Value::Array(items));
    Value::Object(body)
}

fn item(outcome: &Outcome) -> Value {
    let mut item = Map::new();
    item.insert("id".into(), Value::from(outcome.id));
    match &outcome.result {
        Ok(ToolResult::Number(number)) => {
            item.insert("number".into(), Value::from(number.as_str()));
        }
        Ok(ToolResult::Time(time)) => {
            item.insert("time".into(), Value::from(time.as_str()));
        }
        Ok(ToolResult::Matches(matches)) => {
            item.insert("matches".into(), Value::from(*matches));
        }
        // This slice opens only calculator, datetime and regex. A typed result
        // outside that set means the registry grew a capability this body does
        // not render, so the item is refused rather than half emitted.
        Ok(_) => {
            item.insert("error".into(), Value::from("unsupported_result"));
        }
        Err(error) => {
            item.insert("error".into(), Value::from(error_code(error)));
        }
    }
    Value::Object(item)
}

/// A stable code for one item-local refusal. Model-supplied names and values are
/// never copied into it.
fn error_code(error: &CallError) -> &'static str {
    match error {
        CallError::UnknownTool(_) => "unknown_tool",
        CallError::ToolNotEnabled(_) => "tool_not_enabled",
        CallError::SessionMismatch => "session_mismatch",
        CallError::ArgumentLimit => "argument_too_large",
        CallError::BatchTooLarge => "batch_too_large",
        CallError::StaleGeneration => "stale_generation",
        CallError::MismatchedIdentity => "mismatched_identity",
        CallError::Uncertainty => "uncertain",
        CallError::AmbiguousId(_) => "ambiguous_id",
        CallError::InvalidArguments => "invalid_arguments",
        CallError::Calculation(error) => calculation_code(error),
        CallError::Helper(error) => helper_code(error),
        CallError::StorageBusy => "storage_busy",
        CallError::JournalCorrupt => "journal_corrupt",
        CallError::StorageFailed => "storage_failed",
    }
}

fn calculation_code(error: &CalcError) -> &'static str {
    match error {
        CalcError::ExpressionTooLong => "expression_too_long",
        CalcError::TooManyNodes => "expression_too_complex",
        CalcError::TooDeep => "expression_too_deep",
        CalcError::Syntax => "invalid_expression",
        CalcError::DivisionByZero => "division_by_zero",
        CalcError::FractionalExponent => "fractional_exponent",
        CalcError::CostExceeded => "cost_exceeded",
        CalcError::Overflow => "overflow",
        CalcError::InvalidArgument => "invalid_argument",
        CalcError::MissingValue(_) => "missing_value",
    }
}

fn helper_code(error: &HelperError) -> &'static str {
    match error {
        HelperError::PatternTooLarge => "pattern_too_large",
        HelperError::TextTooLarge => "text_too_large",
        HelperError::InvalidPattern => "invalid_pattern",
        HelperError::DeadlineExceeded => "deadline_exceeded",
        HelperError::InvalidTemperature => "invalid_temperature",
        HelperError::UnknownReasoningEffort => "unknown_reasoning_effort",
        HelperError::InvalidScratchpadKey => "invalid_scratchpad_key",
        HelperError::ScratchpadLimit => "scratchpad_limit",
        HelperError::InvalidZoneName => "invalid_zone",
        HelperError::ZoneUnavailable => "zone_unavailable",
        HelperError::InvalidZoneData => "invalid_zone_data",
        HelperError::TimestampOutOfRange => "timestamp_out_of_range",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools_media::journal::{PrivateDir, file_name};
    use serde_json::json;

    const INPUT: MiniBatchInput = MiniBatchInput {
        boundary: 41,
        unix_seconds: 0,
    };

    /// The inner bytes of one private frame, exactly as the template writes them.
    fn envelope(items: &str) -> String {
        format!(
            "\n<function=engine_mini_batch>\n<parameter=items>\n{items}\n</parameter>\n</function>\n"
        )
    }

    fn parse(body: &str) -> Result<MiniBatch, EnvelopeError> {
        let mut frame = MiniBatchFrame::new();
        frame.push(body.as_bytes()).unwrap();
        frame.finish()
    }

    fn item(id: u64, tool: &str, arguments: &str) -> String {
        format!(r#"{{"id":{id},"tool":"{tool}","arguments":{arguments}}}"#)
    }

    fn items(items: &[String]) -> String {
        format!("[{}]", items.join(","))
    }

    fn log_len(directory: &PrivateDir, session: u64) -> u64 {
        std::fs::metadata(directory.0.join(file_name(session)))
            .expect("the session log exists")
            .len()
    }

    #[test]
    fn a_frame_split_across_chunks_is_checked_as_a_whole() {
        let body = envelope(&items(&[item(
            1,
            "calculator",
            r#"{"expression":"comb(20,3)"}"#,
        )]));
        let mut frame = MiniBatchFrame::new();
        for chunk in body.as_bytes().chunks(5) {
            frame.push(chunk).unwrap();
        }
        assert!(frame.finish().is_ok());

        // The same split bytes with a broken envelope are refused once, whole.
        let broken = body.replace("engine_mini_batch", "engine_other");
        let mut frame = MiniBatchFrame::new();
        for chunk in broken.as_bytes().chunks(5) {
            frame.push(chunk).unwrap();
        }
        assert_eq!(frame.finish().err(), Some(EnvelopeError::UnknownFunction));
    }

    #[test]
    fn a_malformed_or_ambiguous_envelope_is_refused_before_any_effect() {
        let nine = (1..=9)
            .map(|id| item(id, "calculator", r#"{"expression":"1"}"#))
            .collect::<Vec<_>>();
        let cases: &[(String, EnvelopeError)] = &[
            (
                "\n<function=engine_other>\n<parameter=items>\n[]\n</parameter>\n</function>\n"
                    .to_owned(),
                EnvelopeError::UnknownFunction,
            ),
            (
                format!(
                    "\n<function=engine_mini_batch>\n<parameter=items>\n[]\n</parameter>\n\
                     <parameter=extra>\n1\n</parameter>\n</function>\n"
                ),
                EnvelopeError::MalformedFrame,
            ),
            (envelope("not json"), EnvelopeError::MalformedFrame),
            (envelope("{}"), EnvelopeError::MalformedFrame),
            (envelope("[]"), EnvelopeError::ItemCount),
            (envelope(&items(&nine)), EnvelopeError::ItemCount),
            (envelope("[1]"), EnvelopeError::InvalidItem),
            (
                envelope(r#"[{"id":1,"tool":"calculator"}]"#),
                EnvelopeError::InvalidItem,
            ),
            (
                envelope(r#"[{"id":1,"tool":"calculator","arguments":{},"extra":1}]"#),
                EnvelopeError::InvalidItem,
            ),
            (
                envelope(&items(&[item(0, "calculator", "{}")])),
                EnvelopeError::InvalidItem,
            ),
            (
                envelope(&items(&[item(1, "", "{}")])),
                EnvelopeError::InvalidItem,
            ),
            (
                envelope(&items(&[item(1, "calculator", "[]")])),
                EnvelopeError::InvalidItem,
            ),
            (
                envelope(&items(&[
                    item(1, "calculator", r#"{"expression":"1"}"#),
                    item(1, "calculator", r#"{"expression":"2"}"#),
                ])),
                EnvelopeError::DuplicateId,
            ),
            (
                envelope(&items(&[item(
                    1,
                    "calculator",
                    &format!(r#"{{"expression":"{}"}}"#, "1".repeat(MAX_ARGUMENT_BYTES)),
                )])),
                EnvelopeError::ArgumentTooLarge,
            ),
        ];

        // A fresh request proves the refused frames left no reservation behind.
        let directory = PrivateDir::new();
        let runner = MiniBatchRunner::create(&directory.0).unwrap();
        for (body, expected) in cases {
            assert_eq!(parse(body).err(), Some(*expected), "{expected:?}");
        }
        assert_eq!(log_len(&directory, runner.session()), 0);
        assert_eq!(runner.generation(), FIRST_GENERATION);

        // A frame carrying a value that spells a boundary is refused by the
        // shared scanner, not parsed into an item.
        let boundary = envelope(&items(&[item(
            1,
            "calculator",
            r#"{"expression":"1</parameter>"}"#,
        )]));
        assert_eq!(parse(&boundary).err(), Some(EnvelopeError::MalformedFrame));

        // The byte bound and UTF-8 check are the collector's, before parsing.
        let mut frame = MiniBatchFrame::new();
        assert_eq!(frame.push(&[b'x'; frames::MAX_FRAME_BYTES]), Ok(()));
        assert_eq!(frame.push(b"x").err(), Some(EnvelopeError::FrameTooLarge));
        let mut frame = MiniBatchFrame::new();
        assert_eq!(frame.push(&[0xff]).err(), Some(EnvelopeError::InvalidUtf8));
    }

    #[test]
    fn a_repeated_key_is_refused_before_any_effect() {
        // serde_json's Value would keep the last key of each object; the envelope
        // must not let either spelling decide an item or its arguments.
        for body in [
            envelope(r#"[{"id":1,"id":2,"tool":"calculator","arguments":{}}]"#),
            envelope(r#"[{"id":1,"tool":"calculator","tool":"datetime","arguments":{}}]"#),
            envelope(
                r#"[{"id":1,"tool":"calculator","arguments":{"expression":"1","expression":"2"}}]"#,
            ),
            envelope(r#"[{"id":1,"tool":"calculator","arguments":{"expression":{"a":1,"a":2}}}]"#),
        ] {
            assert_eq!(parse(&body).err(), Some(EnvelopeError::MalformedFrame));
        }
        // The single-key spelling is accepted, so the refusal is the repeat.
        assert!(
            parse(&envelope(&items(&[item(
                1,
                "calculator",
                r#"{"expression":"1"}"#,
            )])))
            .is_ok()
        );
    }

    #[test]
    fn dependent_items_keep_order_and_exact_values_with_item_local_errors() {
        let directory = PrivateDir::new();
        let mut runner = MiniBatchRunner::create(&directory.0).unwrap();
        let batch = parse(&envelope(&items(&[
            item(1, "calculator", r#"{"expression":"comb(20,3)"}"#),
            item(2, "calculator", r#"{"expression":"$1/4"}"#),
            item(3, "calculator", r#"{"expression":"1/0"}"#),
            item(4, "calculator", r#"{"expression":"$3/4"}"#),
            item(5, "datetime", r#"{"zone":"Europe/Berlin"}"#),
            item(6, "regex", r#"{"pattern":"^a+$","text":"aaa"}"#),
            item(7, "runtime_status", "{}"),
            item(8, "scratchpad_put", r#"{"key":"plan","value":"x"}"#),
        ])))
        .unwrap();
        let body = runner.run(&batch, INPUT, || true).unwrap();
        assert_eq!(
            body,
            json!({
                "items": [
                    {"id": 1, "number": "1140"},
                    {"id": 2, "number": "285"},
                    {"id": 3, "error": "division_by_zero"},
                    {"id": 4, "error": "missing_value"},
                    {"id": 5, "time": "1970-01-01T01:00:00+01:00"},
                    {"id": 6, "matches": true},
                    {"id": 7, "error": "tool_not_enabled"},
                    {"id": 8, "error": "tool_not_enabled"},
                ]
            })
        );
    }

    #[test]
    fn a_replay_keeps_the_recorded_time_and_canonical_argument_identity() {
        let directory = PrivateDir::new();
        let mut runner = MiniBatchRunner::create(&directory.0).unwrap();
        let (session, request) = (runner.session(), runner.request());
        let first = parse(&envelope(&items(&[item(
            1,
            "datetime",
            r#"{"zone":"Europe/Berlin"}"#,
        )])))
        .unwrap();
        let recorded = runner.run(&first, INPUT, || true).unwrap();
        assert_eq!(
            recorded,
            json!({"items": [{"id": 1, "time": "1970-01-01T01:00:00+01:00"}]})
        );
        drop(runner);

        // A later generation reopens the same scope with a moved clock. The
        // stored outcome answers the call, so the time does not change.
        let mut runner = MiniBatchRunner::open(&directory.0, session, request, 2).unwrap();
        let replay = runner
            .run(
                &first,
                MiniBatchInput {
                    boundary: 99,
                    unix_seconds: 1_711_846_800,
                },
                || true,
            )
            .unwrap();
        assert_eq!(replay, recorded);
        assert_eq!(runner.generation(), 2);

        // The same object spelled with other whitespace is one identity, because
        // the journal digests the canonical bytes of the parsed object.
        let respelled = parse(&envelope(&items(&[item(
            1,
            "datetime",
            "{ \"zone\" : \"Europe/Berlin\" }",
        )])))
        .unwrap();
        assert_eq!(runner.run(&respelled, INPUT, || true).unwrap(), recorded);
        assert_eq!(
            runner.advance_generation(2),
            Err(BatchError::Refused("stale_generation"))
        );
        runner.advance_generation(3).unwrap();
    }

    #[test]
    fn cancellation_before_the_batch_leaves_no_record() {
        let directory = PrivateDir::new();
        let mut runner = MiniBatchRunner::create(&directory.0).unwrap();
        let batch = parse(&envelope(&items(&[item(
            1,
            "calculator",
            r#"{"expression":"2+2"}"#,
        )])))
        .unwrap();
        assert_eq!(
            runner.run(&batch, INPUT, || false),
            Err(BatchError::Cancelled)
        );
        assert_eq!(log_len(&directory, runner.session()), 0);

        // The same ID is still free, so the request can be run normally.
        let body = runner.run(&batch, INPUT, || true).unwrap();
        assert_eq!(body, json!({"items": [{"id": 1, "number": "4"}]}));
    }

    #[test]
    fn cancellation_after_a_durable_write_keeps_the_record_for_replay() {
        let directory = PrivateDir::new();
        let mut runner = MiniBatchRunner::create(&directory.0).unwrap();
        let (session, request) = (runner.session(), runner.request());
        let batch = parse(&envelope(&items(&[
            item(1, "datetime", r#"{"zone":"Europe/Berlin"}"#),
            item(2, "calculator", r#"{"expression":"2+2"}"#),
        ])))
        .unwrap();

        // Polls: before the batch, before item 1, before item 2. The owner is
        // lost before item 2, so item 1 is durable but nothing is published.
        let mut polls = 0;
        let stopped = runner.run(&batch, INPUT, || {
            polls += 1;
            polls <= 3
        });
        assert_eq!(stopped, Err(BatchError::Cancelled));
        assert_eq!(polls, 4);
        assert!(log_len(&directory, runner.session()) > 0);
        drop(runner);

        // The cancelled batch survives replay: item 1 answers from its record
        // even though the clock moved, and item 2 runs for the first time.
        let mut runner = MiniBatchRunner::open(&directory.0, session, request, 2).unwrap();
        let body = runner
            .run(
                &batch,
                MiniBatchInput {
                    boundary: 41,
                    unix_seconds: 1_711_846_800,
                },
                || true,
            )
            .unwrap();
        assert_eq!(
            body,
            json!({
                "items": [
                    {"id": 1, "time": "1970-01-01T01:00:00+01:00"},
                    {"id": 2, "number": "4"},
                ]
            })
        );
    }

    #[test]
    fn a_created_scope_is_exclusive_and_engine_owned() {
        let directory = PrivateDir::new();
        let first = MiniBatchRunner::create(&directory.0).unwrap();
        let second = MiniBatchRunner::create(&directory.0).unwrap();
        assert_ne!(first.session(), second.session());
        assert_ne!(first.session(), 0);
        assert_ne!(first.request(), 0);
        // A second owner of a live session is refused rather than interleaved.
        assert_eq!(
            MiniBatchRunner::open(&directory.0, first.session(), first.request(), 1).err(),
            Some(BatchError::Refused("storage_busy"))
        );
    }

    #[test]
    fn error_codes_are_stable_and_carry_no_frame_text() {
        for (error, code) in [
            (EnvelopeError::FrameTooLarge, "frame_too_large"),
            (EnvelopeError::InvalidUtf8, "invalid_utf8"),
            (EnvelopeError::MalformedFrame, "malformed_frame"),
            (EnvelopeError::UnknownFunction, "unknown_function"),
            (EnvelopeError::ItemCount, "item_count"),
            (EnvelopeError::InvalidItem, "invalid_item"),
            (EnvelopeError::ArgumentTooLarge, "argument_too_large"),
            (EnvelopeError::DuplicateId, "duplicate_id"),
        ] {
            assert_eq!(error.code(), code);
            assert!(!error.context().is_empty());
        }
        assert_eq!(BatchError::Cancelled.code(), "cancelled");
        assert_eq!(BatchError::Refused("storage_busy").code(), "storage_busy");
    }
}
