//! Mac loopback isolation under a shared four-slot CPU budget (SLT-01/02/04, SCH-03/06).
use super::{
    FixtureChat, PROMPT, Reference, WAIT, assert_success_stream, begin_post, config,
    fin::{assert_slot_full, read_role},
    read_post, read_response, response_body, with_server,
};
use crate::{cpu::next_step_state_bytes, serving::prefill::StepPhase};
use std::{
    collections::HashSet,
    io::{BufReader, Read},
    net::{Shutdown, SocketAddr, TcpStream},
    sync::{
        Arc,
        mpsc::{SyncSender, sync_channel},
    },
    thread::{self, ThreadId},
};

const SLOTS: usize = 4;
const CANCELLED: usize = 1;
const ORIGINALS: [&str; SLOTS] = [
    PROMPT,
    "ACABACBBACCACABCC",
    "ACACACACACAA",
    "BACBACBACBACBACBACBACBA",
];
const FIFTH: &str = "C";
const FRESH: &str = "BBACABA";

struct HeldStream {
    socket: TcpStream,
    resume: SyncSender<()>,
    worker: ThreadId,
}

impl HeldStream {
    fn open(engine: &FixtureChat, addr: SocketAddr, prompt: &str, position: u64) -> Self {
        let (trace, observed) = sync_channel(1);
        let (resume, gate) = sync_channel(1);
        // The next request to reach submission takes this observer. Do not
        // register another or open another client until this worker enters its grant.
        let old = engine
            .prefill_observer
            .lock()
            .unwrap()
            .replace(Box::new(move |phase, pos| {
                if (phase, pos) == (StepPhase::Before, position) {
                    trace
                        .try_send(thread::current().id())
                        .expect("prefill grant trace");
                    gate.recv_timeout(WAIT).expect("release prefill grant");
                }
            }));
        assert!(old.is_none(), "previous observer was not consumed");
        let socket = begin_post(addr, prompt, true).unwrap();
        let worker = observed.recv_timeout(WAIT).expect("enter prefill grant");
        Self {
            socket,
            resume,
            worker,
        }
    }

    fn finish(self, reference: &Reference) -> String {
        self.resume.try_send(()).unwrap();
        let response = read_response(self.socket);
        assert_success_stream(response_body(&response, "HTTP/1.1 200 OK", true), reference)
    }
}

#[test]
fn four_live_requests_share_budget_and_survive_peer_fin() {
    let survivor_indices: Vec<_> = (0..SLOTS).filter(|&i| i != CANCELLED).collect();
    // Every wire request sends a context ceiling of its byte prompt length + two IDs.
    assert_eq!(
        ORIGINALS
            .map(str::len)
            .into_iter()
            .collect::<HashSet<_>>()
            .len(),
        SLOTS
    );
    let references = ORIGINALS.map(Reference::for_prompt);
    let fresh_reference = Reference::for_prompt(FRESH);
    let survivor_ids: Vec<_> = survivor_indices
        .iter()
        .map(|&i| references[i].ids)
        .collect();
    assert_eq!(
        survivor_ids.iter().collect::<HashSet<_>>().len(),
        survivor_indices.len(),
        "fixture cannot discriminate survivor token routing: {survivor_ids:?}"
    );

    let cfg = config();
    let cost = |position| next_step_state_bytes(&cfg, position).unwrap();
    let precharge = cost(0);
    // Hold before the last prompt step. Each live session retains its own
    // high-water reservation for the steps it actually completed.
    let held_position = |prompt: &str| (prompt.len() - 1) as u64;
    let charge_at = |position| (0..position).map(cost).max().unwrap_or(precharge);
    let positions = ORIGINALS.map(held_position);
    let charges = positions.map(charge_at);
    assert_eq!(charges.into_iter().collect::<HashSet<_>>().len(), SLOTS);
    let four_held: usize = charges.iter().sum();
    let survivors_held = four_held - charges[CANCELLED];
    // Budget exactly enough for the held charges plus the fifth initial
    // precharge; a byte-budget rejection cannot account for its 429.
    let cap = four_held + precharge;
    let engine = Arc::new(FixtureChat::new(cap, SLOTS));

    with_server(Arc::clone(&engine), |addr| {
        let mut live = Vec::with_capacity(SLOTS);
        let mut workers = HashSet::new();
        let mut expected_used = 0;
        for i in 0..SLOTS {
            let job = HeldStream::open(&engine, addr, ORIGINALS[i], positions[i]);
            assert!(
                workers.insert(job.worker),
                "each grant needs its own live worker"
            );
            expected_used += charges[i];
            assert_eq!(engine.budget.used_bytes(), expected_used, "after grant {i}");
            live.push(job);
        }
        assert_eq!(engine.budget.limit_bytes() - four_held, precharge);
        assert_slot_full(&read_post(addr, FIFTH, true));
        assert_eq!(engine.budget.used_bytes(), four_held);

        let cancelled = live.remove(CANCELLED);
        let mut client = BufReader::new(cancelled.socket);
        let cancelled_id = read_role(&mut client);
        client.get_ref().shutdown(Shutdown::Write).unwrap();
        assert_eq!(client.read(&mut [0u8; 1]).expect("server EOF after FIN"), 0);
        // FIN was sent only on this connection. Capture the exact detached grant
        // before releasing its worker, with none of the survivor gates opened.
        let mut detached = (0..SLOTS).filter_map(|slot| engine.pool.draining_grant(slot));
        let grant = detached.next().expect("FIN detached a still-held grant");
        assert!(detached.next().is_none());
        assert!(grant.still_in_flight());
        assert_eq!(engine.budget.used_bytes(), four_held);

        cancelled.resume.try_send(()).unwrap();
        // Exactly one bind plus the prompt grants through the cancelled step.
        let retired = 1 + positions[CANCELLED] + 1;
        assert_eq!(grant.wait_retired(WAIT), Some(retired));
        assert_eq!(engine.budget.used_bytes(), survivors_held);

        // This is the first admission after retirement, with the three original
        // grants continuously held. Only the cancelled slot can be reused.
        let fresh_position = held_position(FRESH);
        let fresh = HeldStream::open(&engine, addr, FRESH, fresh_position);
        assert!(workers.insert(fresh.worker));
        let replacement_held = survivors_held + charge_at(fresh_position);
        assert_eq!(engine.budget.used_bytes(), replacement_held);
        let fresh_id = fresh.finish(&fresh_reference);
        assert_eq!(engine.budget.used_bytes(), survivors_held);
        let mut stream_ids = HashSet::from([cancelled_id]);
        assert!(stream_ids.insert(fresh_id));

        // Open survivor gates only now. Each must deliver its own role, both
        // reasoning deltas, length, usage, DONE and EOF on its original socket.
        let mut remaining = survivors_held;
        for (job, i) in live.into_iter().zip(survivor_indices) {
            assert!(stream_ids.insert(job.finish(&references[i])));
            remaining -= charges[i];
            assert_eq!(
                engine.budget.used_bytes(),
                remaining,
                "after EOF for original {i}"
            );
        }
        assert_eq!(engine.budget.used_bytes(), 0);
        eprintln!(
            "held charges {charges:?} = {four_held} (cap {cap}, precharge {precharge}); fifth 429 slot_full; FIN EOF before release; {retired} grants retired; survivors {survivors_held}, replacement {replacement_held}, survivors {survivors_held}, final 0; survivor oracle IDs {survivor_ids:?}, replacement {:?}",
            fresh_reference.ids,
        );
    });
}
