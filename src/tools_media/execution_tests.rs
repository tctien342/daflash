//! AUX-01/04 fixtures for the batch executor: order, references, the registry
//! and replay across generations.

use super::calculator::CalcError;
use super::execution::{
    Call, CallError, Capabilities, ExecutionJournal, Outcome, RequestInput, Scope,
    SessionScratchpad, Start, Tool, ToolResult,
};
use super::helpers::HelperError;
use super::journal::{Fault, PrivateDir, file_name, frame};
use std::io::Write;

const SCOPE: Scope = Scope {
    session: 7,
    request: 3,
};

const INPUT: RequestInput = RequestInput {
    boundary: 41,
    unix_seconds: 0,
};

fn session() -> SessionScratchpad {
    SessionScratchpad {
        session: SCOPE.session,
        ..SessionScratchpad::default()
    }
}

fn call<'a>(id: u64, tool: &'a str, arguments: &'a str) -> Call<'a> {
    Call {
        id,
        tool,
        arguments: arguments.as_bytes(),
    }
}

/// A journal over the session's durable log, as a restarted process opens it.
fn durable(directory: &PrivateDir, scope: Scope, generation: u64) -> ExecutionJournal {
    ExecutionJournal::open(&directory.0, scope, generation, Capabilities::ALL)
        .expect("the fixture log opens")
}

#[test]
fn later_items_reference_an_earlier_returned_number() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let outcomes = journal
        .run_batch(
            &[
                call(1, "calculator", r#"{"expression":"comb(20,3)"}"#),
                call(2, "calculator", r#"{"expression":"$1/4"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(
        outcomes,
        vec![
            Outcome {
                id: 1,
                result: Ok(ToolResult::Number("1140".to_owned())),
            },
            Outcome {
                id: 2,
                result: Ok(ToolResult::Number("285".to_owned())),
            },
        ]
    );
}

#[test]
fn a_replayed_number_answers_a_later_reference_without_reevaluating() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let expression = call(1, "calculator", r#"{"expression":"comb(20,3)"}"#);
    let first = journal
        .run_batch(&[expression], &mut scratchpad, INPUT)
        .unwrap();
    assert_eq!(first[0].result, Ok(ToolResult::Number("1140".to_owned())));

    journal.advance_generation(2).unwrap();
    let outcomes = journal
        .run_batch(
            &[
                expression,
                call(2, "calculator", r#"{"expression":"$1/4"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    // The stored value answers the reference even though item 1 never ran again.
    assert_eq!(outcomes[0].result, first[0].result);
    assert_eq!(outcomes[1].result, Ok(ToolResult::Number("285".to_owned())));
    assert_eq!(journal.lineage(1), Some((1, [2].as_slice())));
}

#[test]
fn a_failed_item_ends_only_its_dependents() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let outcomes = journal
        .run_batch(
            &[
                call(1, "calculator", r#"{"expression":"1/0"}"#),
                call(2, "calculator", r#"{"expression":"$1/4"}"#),
                call(3, "calculator", r#"{"expression":"2+2"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(
        outcomes[0].result,
        Err(CallError::Calculation(CalcError::DivisionByZero))
    );
    assert_eq!(
        outcomes[1].result,
        Err(CallError::Calculation(CalcError::MissingValue(1)))
    );
    assert_eq!(outcomes[2].result, Ok(ToolResult::Number("4".to_owned())));
    // A failed item is recorded as a failure and publishes no reference.
    assert!(matches!(journal.completed(2), Some(Err(_))));
}

#[test]
fn the_registry_and_capabilities_decide_what_runs() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::default());
    let outcomes = journal
        .run_batch(
            &[
                call(1, "shell", "{}"),
                call(2, "scratchpad_get", r#"{"key":"plan"}"#),
                call(3, "calculator", r#"{"expression":"1+1"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(
        outcomes[0].result,
        Err(CallError::UnknownTool("shell".to_owned()))
    );
    assert_eq!(
        outcomes[1].result,
        Err(CallError::ToolNotEnabled(Tool::ScratchpadGet))
    );
    // The tools outside the capability flags stay allowlisted.
    assert_eq!(outcomes[2].result, Ok(ToolResult::Number("2".to_owned())));
    // A refused call reserves nothing, so it cannot shadow a later legitimate one.
    assert_eq!(journal.lineage(2), None);
}

#[test]
fn an_oversized_batch_is_refused_before_any_effect() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let mut calls = vec![call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#)];
    calls.extend((2..=9).map(|id| call(id, "runtime_status", "{}")));
    assert_eq!(
        journal.run_batch(&calls, &mut scratchpad, INPUT),
        Err(CallError::BatchTooLarge)
    );
    assert_eq!(scratchpad.entries.get("plan"), None);
    assert_eq!(journal.completed(1), None);

    // Exactly eight still runs, and the refused batch left nothing behind.
    let outcomes = journal
        .run_batch(&calls[..8], &mut scratchpad, INPUT)
        .unwrap();
    assert_eq!(outcomes.len(), 8);
    assert_eq!(
        scratchpad.entries.get("plan").map(|(_, value)| value),
        Some("x")
    );
}

#[test]
fn arguments_are_bounded_and_must_be_an_object() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let long = format!(r#"{{"expression":"{}"}}"#, "1".repeat(4096));
    let outcomes = journal
        .run_batch(
            &[
                call(1, "calculator", &long),
                call(2, "calculator", r#"["1+1"]"#),
                call(3, "calculator", r#"{"expression":"1+1"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(outcomes[0].result, Err(CallError::ArgumentLimit));
    // serde would accept a positional array; the fixture takes objects only.
    assert_eq!(outcomes[1].result, Err(CallError::InvalidArguments));
    assert_eq!(outcomes[2].result, Ok(ToolResult::Number("2".to_owned())));
}

#[test]
fn a_reused_id_with_another_identity_is_refused_in_any_generation() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    journal
        .run_batch(
            &[call(1, "calculator", r#"{"expression":"2+2"}"#)],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    journal.advance_generation(2).unwrap();
    let other_arguments = journal
        .run_batch(
            &[call(1, "calculator", r#"{"expression":"2+3"}"#)],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    let other_tool = journal
        .run_batch(&[call(1, "runtime_status", "{}")], &mut scratchpad, INPUT)
        .unwrap();
    assert_eq!(
        other_arguments[0].result,
        Err(CallError::MismatchedIdentity)
    );
    assert_eq!(other_tool[0].result, Err(CallError::MismatchedIdentity));
    // The original record still answers the identity it was created for.
    assert_eq!(
        journal.completed(1),
        Some(&Ok(ToolResult::Number("4".to_owned())))
    );
}

#[test]
fn a_pending_call_at_recovery_becomes_uncertain_and_never_reruns() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    assert!(matches!(
        journal.begin(&put),
        Ok(Start::Reserved(Tool::ScratchpadPut, _))
    ));

    // Recovery after a stop before the result was written.
    journal.recover();
    assert_eq!(journal.begin(&put).err(), Some(CallError::Uncertainty));
    assert_eq!(journal.completed(1), None);
    assert_eq!(scratchpad.entries.get("plan"), None);
    assert_eq!(scratchpad.entries.version(), 0);

    // A new generation does not turn an uncertain effect into a retry.
    journal.advance_generation(2).unwrap();
    let outcomes = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(outcomes[0].result, Err(CallError::Uncertainty));
    assert_eq!(scratchpad.entries.version(), 0);
    assert_eq!(journal.lineage(1), Some((1, [].as_slice())));
}

#[test]
fn a_completed_side_effect_is_stored_once_and_reused_across_generations() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    let first = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(first[0].result, Ok(ToolResult::ScratchpadVersion(1)));
    assert_eq!(journal.completed(1), Some(&first[0].result));

    journal.advance_generation(2).unwrap();
    // Recovery after the result was written leaves the completed record alone.
    journal.recover();
    let replay = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(replay[0].result, first[0].result);
    // The effect ran once and the record kept its original generation.
    assert_eq!(scratchpad.entries.version(), 1);
    assert_eq!(journal.lineage(1), Some((1, [2].as_slice())));
    assert_eq!(
        journal.advance_generation(2),
        Err(CallError::StaleGeneration)
    );
}

#[test]
fn the_recorded_time_is_reused_when_the_clock_moves() {
    if !std::path::Path::new("/usr/share/zoneinfo/UTC").exists() {
        // No zoneinfo database on this host: datetime reports that instead.
        return;
    }
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let at = call(1, "datetime", r#"{"zone":"UTC"}"#);
    let first = journal.run_batch(&[at], &mut scratchpad, INPUT).unwrap();
    assert_eq!(
        first[0].result,
        Ok(ToolResult::Time("1970-01-01T00:00:00+00:00".to_owned()))
    );

    journal.advance_generation(2).unwrap();
    let moved = RequestInput {
        unix_seconds: 1_711_846_800,
        ..INPUT
    };
    let replay = journal.run_batch(&[at], &mut scratchpad, moved).unwrap();
    // The recorded conversion is exact and the clock is not part of the identity.
    assert_eq!(replay[0].result, first[0].result);
    assert_eq!(journal.lineage(1), Some((1, [2].as_slice())));
}

#[test]
fn an_effort_change_keeps_the_committed_boundary_it_took_effect_at() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let effort = call(1, "set_reasoning_effort", r#"{"effort":"high"}"#);
    let first = journal
        .run_batch(&[effort], &mut scratchpad, INPUT)
        .unwrap();
    assert_eq!(
        first[0].result,
        Ok(ToolResult::Effort {
            effort: "high".to_owned(),
            boundary: INPUT.boundary,
        })
    );
    assert_eq!(journal.settings().reasoning_effort(), Some("high"));

    // A later generation replay reports the boundary it already took effect at.
    journal.advance_generation(2).unwrap();
    let later = RequestInput {
        boundary: 99,
        ..INPUT
    };
    let replay = journal
        .run_batch(&[effort], &mut scratchpad, later)
        .unwrap();
    assert_eq!(replay[0].result, first[0].result);
}

#[test]
fn temperature_is_request_local_while_the_scratchpad_follows_the_session() {
    let mut scratchpad = session();
    let mut first = ExecutionJournal::new(
        Scope {
            session: 7,
            request: 1,
        },
        1,
        Capabilities::ALL,
    );
    first
        .run_batch(
            &[
                call(1, "set_temperature", r#"{"temperature":0.5}"#),
                call(2, "scratchpad_put", r#"{"key":"plan","value":"v"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(first.settings().temperature(), Some(0.5));
    assert_eq!(scratchpad.entries.get("plan"), Some((1, "v")));

    // The next request of the same session starts with no settings but sees the
    // entries: temperature is request-local and the scratchpad is session-scoped.
    let next = Scope {
        session: 7,
        request: 2,
    };
    let mut second = ExecutionJournal::new(next, 1, Capabilities::ALL);
    assert_eq!(second.settings().temperature(), None);
    assert_eq!(second.scope(), next);
    let outcomes = second
        .run_batch(
            &[call(1, "scratchpad_get", r#"{"key":"plan"}"#)],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(
        outcomes[0].result,
        Ok(ToolResult::Stored(Some((1, "v".to_owned()))))
    );
}

#[test]
fn another_session_scratchpad_is_refused_rather_than_shared() {
    let mut mine = session();
    let mut theirs = SessionScratchpad {
        session: SCOPE.session + 1,
        ..SessionScratchpad::default()
    };
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"v"}"#);
    assert_eq!(
        journal.run_batch(&[put], &mut theirs, INPUT),
        Err(CallError::SessionMismatch)
    );
    assert_eq!(theirs.entries.version(), 0);
    assert_eq!(journal.completed(1), None);

    let outcomes = journal.run_batch(&[put], &mut mine, INPUT).unwrap();
    assert_eq!(outcomes[0].result, Ok(ToolResult::ScratchpadVersion(1)));
}

#[test]
fn neither_occurrence_of_a_duplicate_id_runs_or_publishes() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let outcomes = journal
        .run_batch(
            &[
                call(1, "calculator", r#"{"expression":"2+2"}"#),
                call(1, "calculator", r#"{"expression":"2+2"}"#),
                call(2, "calculator", r#"{"expression":"$1*2"}"#),
                call(3, "scratchpad_put", r#"{"key":"plan","value":"v"}"#),
                call(3, "scratchpad_put", r#"{"key":"plan","value":"v"}"#),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(outcomes[0].result, Err(CallError::AmbiguousId(1)));
    assert_eq!(outcomes[1].result, Err(CallError::AmbiguousId(1)));
    // No value was published, so a dependent item reports a missing value.
    assert_eq!(
        outcomes[2].result,
        Err(CallError::Calculation(CalcError::MissingValue(1)))
    );
    // Neither occurrence of the duplicated side effect ran.
    assert_eq!(outcomes[3].result, Err(CallError::AmbiguousId(3)));
    assert_eq!(outcomes[4].result, Err(CallError::AmbiguousId(3)));
    assert_eq!(scratchpad.entries.version(), 0);
    assert_eq!(journal.completed(3), None);
}

#[test]
fn helper_failures_and_malformed_arguments_stay_with_their_item() {
    let mut scratchpad = session();
    let mut journal = ExecutionJournal::new(SCOPE, 1, Capabilities::ALL);
    let outcomes = journal
        .run_batch(
            &[
                call(1, "regex", r#"{"pattern":"^a+$","text":"aaa"}"#),
                call(2, "regex", r#"{"pattern":"(","text":"a"}"#),
                call(3, "calculator", r#"{"expression":1}"#),
                call(4, "runtime_status", "{}"),
            ],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(outcomes[0].result, Ok(ToolResult::Matches(true)));
    assert_eq!(
        outcomes[1].result,
        Err(CallError::Helper(HelperError::InvalidPattern))
    );
    assert_eq!(outcomes[2].result, Err(CallError::InvalidArguments));
    assert_eq!(
        outcomes[3].result,
        Ok(ToolResult::Status("unavailable".to_owned()))
    );
}

#[test]
fn a_reopened_log_answers_with_the_exact_recorded_values() {
    if !std::path::Path::new("/usr/share/zoneinfo/UTC").exists() {
        // No zoneinfo database on this host: datetime reports that instead.
        return;
    }
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let at = call(1, "datetime", r#"{"zone":"UTC"}"#);
    let comb = call(2, "calculator", r#"{"expression":"comb(20,3)"}"#);
    {
        let mut journal = durable(&directory, SCOPE, 1);
        let outcomes = journal
            .run_batch(&[at, comb], &mut scratchpad, INPUT)
            .unwrap();
        assert_eq!(
            outcomes[0].result,
            Ok(ToolResult::Time("1970-01-01T00:00:00+00:00".to_owned()))
        );
        assert_eq!(
            outcomes[1].result,
            Ok(ToolResult::Number("1140".to_owned()))
        );
    }

    // The restarted request reads another clock and reuses both stored outcomes.
    let moved = RequestInput {
        boundary: 99,
        unix_seconds: 1_711_846_800,
    };
    let mut journal = durable(&directory, SCOPE, 2);
    let outcomes = journal
        .run_batch(
            &[at, comb, call(3, "calculator", r#"{"expression":"$2/4"}"#)],
            &mut scratchpad,
            moved,
        )
        .unwrap();
    assert_eq!(outcomes[0].result, journal.completed(1).cloned().unwrap());
    assert_eq!(
        outcomes[0].result,
        Ok(ToolResult::Time("1970-01-01T00:00:00+00:00".to_owned()))
    );
    // The stored exact value, not its text, answers the reference.
    assert_eq!(outcomes[2].result, Ok(ToolResult::Number("285".to_owned())));
    assert_eq!(journal.lineage(2), Some((1, [2].as_slice())));
}

#[test]
fn a_same_generation_replay_writes_no_link() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    {
        let mut journal = durable(&directory, SCOPE, 1);
        journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    }
    let mut journal = durable(&directory, SCOPE, 1);
    let outcomes = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(outcomes[0].result, Ok(ToolResult::ScratchpadVersion(1)));
    // Reuse inside the producing generation is not a new generation to record.
    assert_eq!(journal.lineage(1), Some((1, [].as_slice())));
}

#[test]
fn a_reserved_call_reopened_before_its_result_is_uncertain_and_never_reruns() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    let path = directory.0.join(file_name(SCOPE.session));
    {
        let mut journal = durable(&directory, SCOPE, 1);
        // The reservation is synced, the effect runs, and storing its outcome
        // fails there: a process that dies with an effect nobody recorded.
        journal.fail_appends_after(1, Fault::Write);
        assert_eq!(
            journal.run_batch(&[put], &mut scratchpad, INPUT),
            Err(CallError::StorageFailed)
        );
        assert_eq!(scratchpad.entries.version(), 1);
        // A fenced handle runs and publishes nothing further.
        assert_eq!(
            journal.run_batch(&[call(2, "runtime_status", "{}")], &mut scratchpad, INPUT),
            Err(CallError::StorageFailed)
        );
        assert_eq!(scratchpad.entries.version(), 1);
    }
    // The completion was cut short at end of file; the reservation is intact.
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&frame(b"completion")[..9])
        .unwrap();

    let mut journal = durable(&directory, SCOPE, 2);
    assert_eq!(journal.completed(1), None);
    assert_eq!(journal.begin(&put).err(), Some(CallError::Uncertainty));
    // The logical call reached this generation even though it stays unresolvable.
    assert_eq!(journal.lineage(1), Some((1, [2].as_slice())));

    // Reopening again keeps the uncertain state and its recorded reuse: no second
    // effect, no retry and no repeated link.
    drop(journal);
    let mut journal = durable(&directory, SCOPE, 2);
    assert_eq!(journal.begin(&put).err(), Some(CallError::Uncertainty));
    assert_eq!(journal.lineage(1), Some((1, [2].as_slice())));
    assert_eq!(scratchpad.entries.version(), 1);

    // The repaired tail takes a new entry, which a later reopen still finds.
    let outcomes = journal
        .run_batch(&[call(2, "runtime_status", "{}")], &mut scratchpad, INPUT)
        .unwrap();
    assert_eq!(
        outcomes[0].result,
        Ok(ToolResult::Status("unavailable".to_owned()))
    );
    drop(journal);
    let mut journal = durable(&directory, SCOPE, 2);
    assert_eq!(
        journal.completed(2),
        Some(&Ok(ToolResult::Status("unavailable".to_owned())))
    );
    assert_eq!(journal.begin(&put).err(), Some(CallError::Uncertainty));
    assert_eq!(scratchpad.entries.version(), 1);
}

#[test]
fn a_log_keeps_sessions_requests_and_identities_apart() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    {
        let mut journal = durable(&directory, SCOPE, 1);
        journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
        // One writer holds a session's log.
        assert_eq!(
            ExecutionJournal::open(&directory.0, SCOPE, 1, Capabilities::ALL).err(),
            Some(CallError::StorageBusy)
        );
    }

    // Another request of the same session reads only its own scope.
    let other = Scope {
        request: SCOPE.request + 1,
        ..SCOPE
    };
    let mut other_journal = durable(&directory, other, 1);
    assert_eq!(other_journal.completed(1), None);
    assert_eq!(other_journal.lineage(1), None);
    let outcomes = other_journal
        .run_batch(
            &[call(1, "calculator", r#"{"expression":"2+2"}"#)],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(outcomes[0].result, Ok(ToolResult::Number("4".to_owned())));
    drop(other_journal);

    // Another session files its entries in its own log.
    let elsewhere = Scope {
        session: SCOPE.session + 1,
        ..SCOPE
    };
    let elsewhere_journal = durable(&directory, elsewhere, 1);
    assert_eq!(elsewhere_journal.completed(1), None);
    assert_eq!(elsewhere_journal.lineage(1), None);
    drop(elsewhere_journal);

    // The same ID under another argument digest is refused after reopening.
    let mut journal = durable(&directory, SCOPE, 2);
    let outcomes = journal
        .run_batch(
            &[call(1, "scratchpad_put", r#"{"key":"plan","value":"y"}"#)],
            &mut scratchpad,
            INPUT,
        )
        .unwrap();
    assert_eq!(outcomes[0].result, Err(CallError::MismatchedIdentity));
    assert_eq!(scratchpad.entries.get("plan"), Some((1, "x")));
}

#[test]
fn a_failed_reservation_dispatches_nothing() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    {
        let mut journal = durable(&directory, SCOPE, 1);
        // The reservation itself cannot be written, so no effect may run.
        journal.fail_appends_after(0, Fault::Write);
        assert_eq!(
            journal.run_batch(
                &[put, call(2, "runtime_status", "{}")],
                &mut scratchpad,
                INPUT
            ),
            Err(CallError::StorageFailed)
        );
        assert_eq!(scratchpad.entries.version(), 0);
        assert_eq!(journal.completed(1), None);
        // A later item cannot be reserved through the same fenced handle.
        assert_eq!(
            journal
                .begin(&call(3, "calculator", r#"{"expression":"1+1"}"#))
                .err(),
            Some(CallError::StorageFailed)
        );
    }
    // Nothing was retained, so the call is reserved for the first time here.
    let mut journal = durable(&directory, SCOPE, 1);
    assert_eq!(journal.completed(1), None);
    assert_eq!(journal.lineage(1), None);
    assert!(matches!(
        journal.begin(&put),
        Ok(Start::Reserved(Tool::ScratchpadPut, _))
    ));
}

#[test]
fn a_damaged_or_regressed_log_is_refused_on_open() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    {
        let mut journal = durable(&directory, SCOPE, 1);
        journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
        journal.advance_generation(4).unwrap();
        journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    }
    // A writer cannot reopen behind the generation this request already reached.
    assert_eq!(
        ExecutionJournal::open(&directory.0, SCOPE, 3, Capabilities::ALL).err(),
        Some(CallError::JournalCorrupt)
    );
    // The intact history opens, and damage inside a retained entry is refused
    // rather than skipped.
    assert!(ExecutionJournal::open(&directory.0, SCOPE, 4, Capabilities::ALL).is_ok());
    let path = directory.0.join(file_name(SCOPE.session));
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[20] ^= 0xff;
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        ExecutionJournal::open(&directory.0, SCOPE, 4, Capabilities::ALL).err(),
        Some(CallError::JournalCorrupt)
    );
}

#[test]
fn a_completion_whose_sync_failed_replays_without_a_second_effect() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    {
        let mut journal = durable(&directory, SCOPE, 1);
        // The reservation is synced, the frame carrying the outcome reaches the
        // file, and its sync does not return success.
        journal.fail_appends_after(1, Fault::Sync);
        assert_eq!(
            journal.run_batch(&[put], &mut scratchpad, INPUT),
            Err(CallError::StorageFailed)
        );
        // Nothing is published through a handle whose tail is not durable.
        assert_eq!(journal.completed(1), None);
        assert_eq!(scratchpad.entries.version(), 1);
    }
    // The retained completion is intact, so it answers the replay: the effect
    // happened once and is not repeated, and the call is not uncertain.
    let mut journal = durable(&directory, SCOPE, 2);
    assert_eq!(
        journal.completed(1),
        Some(&Ok(ToolResult::ScratchpadVersion(1)))
    );
    let outcomes = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(outcomes[0].result, Ok(ToolResult::ScratchpadVersion(1)));
    assert_eq!(journal.lineage(1), Some((1, [2].as_slice())));
    assert_eq!(scratchpad.entries.version(), 1);
}

#[test]
fn a_reopened_temperature_keeps_its_exact_bits() {
    fn temperature(result: &Result<ToolResult, CallError>) -> f64 {
        match result {
            Ok(ToolResult::Temperature { temperature, .. }) => *temperature,
            other => panic!("expected a temperature, got {other:?}"),
        }
    }

    let directory = PrivateDir::new();
    let mut scratchpad = session();
    // `0.25` is exactly what JSON's own parse produces; the longer text is a
    // different `f64` from `0.3` and must stay that one through the journal.
    let plain = call(1, "set_temperature", r#"{"temperature":0.25}"#);
    let awkward = call(
        2,
        "set_temperature",
        r#"{"temperature":0.30000000000000004}"#,
    );
    assert_eq!(
        serde_json::from_str::<f64>("0.25").unwrap().to_bits(),
        0.25f64.to_bits()
    );
    let (first, second) = {
        let mut journal = durable(&directory, SCOPE, 1);
        let outcomes = journal
            .run_batch(&[plain, awkward], &mut scratchpad, INPUT)
            .unwrap();
        (outcomes[0].result.clone(), outcomes[1].result.clone())
    };
    assert_ne!(temperature(&second).to_bits(), 0.3f64.to_bits());

    let journal = durable(&directory, SCOPE, 2);
    for (id, result) in [(1, first), (2, second)] {
        let reopened = journal.completed(id).cloned().unwrap();
        assert_eq!(
            temperature(&reopened).to_bits(),
            temperature(&result).to_bits()
        );
        assert_eq!(reopened, result);
    }
}

#[test]
fn a_fenced_journal_neither_replays_nor_dispatches() {
    let directory = PrivateDir::new();
    let mut scratchpad = session();
    let put = call(1, "scratchpad_put", r#"{"key":"plan","value":"x"}"#);
    let mut journal = durable(&directory, SCOPE, 1);
    let first = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(first[0].result, Ok(ToolResult::ScratchpadVersion(1)));

    // A failed append fences the log, and a replay needs no append at all: it must
    // still be refused, because the retained tail is no longer known.
    journal.fail_appends_after(0, Fault::Write);
    assert_eq!(
        journal.run_batch(
            &[call(2, "calculator", r#"{"expression":"1+1"}"#)],
            &mut scratchpad,
            INPUT
        ),
        Err(CallError::StorageFailed)
    );
    assert_eq!(
        journal.run_batch(&[put], &mut scratchpad, INPUT),
        Err(CallError::StorageFailed)
    );
    assert_eq!(journal.begin(&put).err(), Some(CallError::StorageFailed));
    assert_eq!(scratchpad.entries.version(), 1);

    // Reopening the intact history serves the stored outcome again.
    drop(journal);
    let mut journal = durable(&directory, SCOPE, 1);
    let outcomes = journal.run_batch(&[put], &mut scratchpad, INPUT).unwrap();
    assert_eq!(outcomes[0].result, first[0].result);
    assert_eq!(scratchpad.entries.version(), 1);
}
