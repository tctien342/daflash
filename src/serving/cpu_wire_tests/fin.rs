//! Mac loopback FIN during a real reduced CPU prefill grant (API-01/04,
//! SLT-01/03/04, SCH-03/05).
use super::{
    FixtureChat, PREFILL_QUANTUM, PROMPT, PROMPT_TOKENS, Reference, WAIT, assert_headers,
    assert_role, assert_success_stream, begin_post, config, read_post, response_body,
};
use crate::{cpu::next_step_state_bytes, serving::prefill::StepPhase};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read},
    net::{Shutdown, TcpStream},
    sync::{Arc, mpsc::sync_channel},
};

pub(super) type PrefillObserver = Box<dyn FnMut(StepPhase, u64) + Send>;

const HELD_POSITION: u64 = 31; // The last token in the first chunk, before it runs.
const NEXT_POSITION: u64 = HELD_POSITION + 1;

pub(super) fn read_role(client: &mut BufReader<TcpStream>) -> String {
    let mut head = String::new();
    loop {
        let mut line = String::new();
        assert_ne!(client.read_line(&mut line).unwrap(), 0, "EOF in headers");
        if line == "\r\n" {
            break;
        }
        head.push_str(&line);
    }
    assert_headers(
        head.strip_suffix("\r\n").unwrap(),
        "HTTP/1.1 200 OK",
        "Content-Type: text/event-stream",
    );
    let mut role = String::new();
    client.read_line(&mut role).unwrap();
    let mut separator = String::new();
    client.read_line(&mut separator).unwrap();
    assert_eq!(separator, "\n", "expected only one assistant-role frame");
    assert_role(
        role.strip_prefix("data: ")
            .unwrap()
            .strip_suffix('\n')
            .unwrap(),
    )
}

pub(super) fn assert_slot_full(response: &str) {
    let body = response_body(response, "HTTP/1.1 429 Too Many Requests", false);
    assert_eq!(
        serde_json::from_str::<Value>(body).unwrap(),
        json!({"error": {
            "message": "the inference slot is busy", "type": "rate_limit_error", "code": "slot_full"
        }})
    );
}

#[test]
fn fin_during_granted_prefill_holds_charge_and_allows_same_slot_reuse() {
    assert_eq!(NEXT_POSITION as usize, PREFILL_QUANTUM.get());
    assert_eq!(NEXT_POSITION as usize + 1, PROMPT_TOKENS);
    let reference = Reference::run();
    let cfg = config();
    let cost = |position| next_step_state_bytes(&cfg, position).unwrap();
    let precharge = cost(0);
    let before_charge = (0..HELD_POSITION).map(cost).max().unwrap();
    let after_charge = before_charge.max(cost(HELD_POSITION));
    let cap = (after_charge + precharge)
        .max(reference.first_output_peak)
        .max(reference.second_output_cost);
    let engine = Arc::new(FixtureChat::new(cap, 1));
    let (trace, observed) = sync_channel(1);
    let (release, gate) = sync_channel(1);
    let mut at_gate = false;
    *engine.prefill_observer.lock().unwrap() = Some(Box::new(move |phase, position| {
        at_gate |= (phase, position) == (StepPhase::Before, HELD_POSITION);
        if at_gate {
            trace.try_send((phase, position)).expect("prefill trace");
            // Both observations are inside SlotWriter::step; no pool or channel lock is held.
            gate.recv_timeout(WAIT).expect("release prefill grant");
        }
    }));

    super::with_server(Arc::clone(&engine), move |addr| {
        // The closure owns the gate sender, so unwind disconnects it before server join.
        let mut client = BufReader::new(begin_post(addr, PROMPT, true).unwrap());
        assert_eq!(
            observed.recv_timeout(WAIT).unwrap(),
            (StepPhase::Before, HELD_POSITION)
        );
        let canceled_id = read_role(&mut client);
        assert_eq!(engine.budget.used_bytes(), before_charge);

        client.get_ref().shutdown(Shutdown::Write).unwrap();
        // Use the same reader so even an extra byte already buffered is detected.
        assert_eq!(client.read(&mut [0u8; 1]).expect("server EOF after FIN"), 0);
        let grant = engine
            .pool
            .draining_grant(0)
            .expect("detached grant at EOF");
        assert_eq!(engine.budget.used_bytes(), before_charge);

        release.try_send(()).unwrap();
        assert_eq!(
            observed.recv_timeout(WAIT).unwrap(),
            (StepPhase::After, NEXT_POSITION)
        );
        assert!(
            grant.still_in_flight(),
            "the original grant must still be held"
        );
        let held = engine.budget.used_bytes();
        assert_eq!(held, after_charge);
        assert!(engine.budget.limit_bytes() - held >= precharge);

        // A distinct, valid streaming POST gets one JSON response instead of SSE/200.
        assert_slot_full(&read_post(addr, "C", true));
        assert_eq!(engine.budget.used_bytes(), held);
        assert!(grant.still_in_flight());

        release.try_send(()).unwrap();
        drop(release);
        // No grant after the held one, including decode: one bind and 32 prefill steps.
        assert_eq!(grant.wait_retired(WAIT), Some(1 + NEXT_POSITION));
        assert_eq!(engine.budget.used_bytes(), 0);

        let recovered = read_post(addr, PROMPT, true);
        let recovered = response_body(&recovered, "HTTP/1.1 200 OK", true);
        assert_ne!(assert_success_stream(recovered, &reference), canceled_id);
        assert_eq!(engine.budget.used_bytes(), 0);
        eprintln!(
            "FIN at {HELD_POSITION}->{NEXT_POSITION}, charge {before_charge}->{held}->0 (cap {cap}, precharge {precharge}), retired grants {}, HTTP 429 then 200, oracle IDs {:?}",
            1 + NEXT_POSITION,
            reference.ids,
        );
    });
}
