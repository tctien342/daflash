use super::{Event, Observer, install};
use crate::{
    loader::verified_revision::{ShardPin, VerifiedRevision},
    request::{ChatEnd, ChatRequest, Delta, FinishReason, Generation, Message, Role, StartError},
    scheduler::{CpuByteAdmissionError, CpuByteBudget},
    serving::coordinator::{CpuCoordinator, MOE_MODEL, MoeIntent, MoeOfferError},
    slots::{InstallRefusal, SlotCancelled, SlotEvent, SubmitError},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel},
    },
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(10);
const START: usize = 16;
const FIRST: usize = 96;
const FINAL: usize = 112;
const IDS: [u32; 7] = [0, 1, 2, 1, 3, 1, 1];
const P7_HASH: &str = "578bcf72e22d749334b5f3314b26cdcf00cb6a6aa08ca7b176cfbe4fcfbfb31e";

struct Fixture {
    label: &'static str,
    file: &'static str,
    sha: &'static str,
    revision: &'static str,
}

const A: Fixture = Fixture {
    label: "A",
    file: "moe-v1-a.gguf",
    sha: "cbd19c101de8bf6ce53bb8bc57a359395bfebe89a39723ca79a4bec72adce78e",
    revision: "4f19eb6698164d5eed012fdf92dab859d1fe0ae517b58f8745431830c709f4ef",
};
const B: Fixture = Fixture {
    label: "B",
    file: "moe-v1-b.gguf",
    sha: "c257307ba39a743e752fce64a6af44d7f7cb6c9fc5918b5d2c47fbedea18591a",
    revision: "eedfcc586a37b68f7dec06db0e23fe85c79b246b945e7b6f643279e55c04cbc6",
};

impl Fixture {
    fn authenticate(&self, root: &Path) -> VerifiedRevision {
        fn digest(hex: &str) -> [u8; 32] {
            assert_eq!(hex.len(), 64);
            std::array::from_fn(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
        }
        let pin = ShardPin {
            path: &root.join(self.file),
            len: 2672,
            sha256: digest(self.sha),
        };
        let verified =
            VerifiedRevision::open(&[pin], 2672).expect("authenticate v1 synthetic GGUF");
        assert_eq!(verified.revision(), digest(self.revision));
        verified
    }
}

#[derive(Clone, Default)]
struct Record(Arc<Mutex<Vec<Event>>>);

impl Record {
    fn observer(&self) -> Observer {
        let events = Arc::clone(&self.0);
        Arc::new(move |event| events.lock().unwrap().push(event))
    }

    fn take(&self) -> Vec<Event> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

fn request() -> ChatRequest {
    ChatRequest {
        model: MOE_MODEL.into(),
        messages: vec![Message {
            role: Role::User,
            content: "aba".into(),
        }],
        max_tokens: 2,
        context_limit: Some(7),
    }
}

fn ready(
    root: &Path,
    fixture: &Fixture,
    cap: usize,
) -> (CpuCoordinator, Arc<crate::slots::ReuseNotice>) {
    let record = Record::default();
    let _observe = install(Some(record.observer()));
    let (engine, reuse) = CpuCoordinator::prepare_moe(fixture.authenticate(root), cap).unwrap();
    assert_eq!(
        record.take(),
        [
            Event::ModelBound(fixture.revision.into()),
            Event::CanaryEntered,
            Event::SessionBound(fixture.revision.into()),
            Event::MoeStepEntered { id: 0, position: 0 },
            Event::GuardReleased {
                revision: fixture.revision.into(),
                charged: 0
            },
            Event::Ready { charged: 0 },
        ]
    );
    assert_eq!(engine.charged_bytes(), 0);
    assert_eq!(
        engine.offer_moe(request(), MoeIntent::Mtp).err(),
        Some(MoeOfferError::UnsupportedMtp)
    );
    assert!(
        record.take().is_empty(),
        "explicit MTP never reaches real reserve/offer"
    );
    assert_eq!(engine.charged_bytes(), 0);
    (engine, reuse)
}

fn offer(engine: &CpuCoordinator, observer: Observer) -> Generation {
    let _observe = install(Some(observer));
    engine.offer_moe(request(), MoeIntent::TargetOnly).unwrap()
}

fn accept_a(generation: &mut Generation) {
    assert_eq!(
        generation.events.recv_timeout(WAIT),
        Ok(SlotEvent::Delta(Delta::Content("a".into())))
    );
    generation.events.ack();
}

fn end(generation: &mut Generation, expected: ChatEnd) {
    assert_eq!(
        generation.events.recv_timeout(WAIT),
        Ok(SlotEvent::End(expected))
    );
    generation.events.ack();
    assert_eq!(
        generation.events.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
}

fn length(generation: &mut Generation) {
    assert_eq!(generation.prompt_tokens, 5);
    end(
        generation,
        ChatEnd::Finished {
            reason: FinishReason::Length,
            completion_tokens: 2,
        },
    );
    assert_eq!(generation.prompt_tokens + 2, 7);
}

fn steps(events: &[Event], expected: &[u32]) {
    let actual: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::MoeStepEntered { id, position } => Some((*id, *position)),
            _ => None,
        })
        .collect();
    assert_eq!(
        actual,
        expected.iter().copied().zip(0_u64..).collect::<Vec<_>>()
    );
}

fn causal_commit_order(events: &[Event], first: bool, second: Option<Result<(), SlotCancelled>>) {
    let observed: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::FeedbackRetired {
                id, before, after, ..
            } => Some((0, *id, *before, *after, None)),
            Event::BeforeCommit { id, position } => Some((1, *id, *position, *position, None)),
            Event::Commit { id, outcome } => Some((2, *id, 0, 0, Some(*outcome))),
            _ => None,
        })
        .collect();
    let mut expected = Vec::new();
    for (before, outcome) in [(5, first.then_some(Ok(()))), (6, second)] {
        if let Some(outcome) = outcome {
            let after = before + 1;
            expected.extend([
                (0, 1, before, after, None),
                (1, 1, after, after, None),
                (2, 1, 0, 0, Some(outcome)),
            ]);
        }
    }
    assert_eq!(observed, expected);
}

fn assert_released(events: &[Event], fixture: &Fixture) {
    assert_eq!(
        events.last(),
        Some(&Event::GuardReleased {
            revision: fixture.revision.into(),
            charged: 0
        })
    );
}

fn compare(actual: &[f32], expected: &[Value]) {
    assert_eq!(actual.len(), expected.len());
    for (&got, want) in actual.iter().zip(expected) {
        let want = want.as_f64().unwrap();
        assert!(got.is_finite() && want.is_finite());
        assert!(
            (f64::from(got) - want).abs() <= 1e-5 + 1e-5 * want.abs(),
            "got {got}, want {want}"
        );
    }
}

fn check_live_final(events: &[Event], oracle: &Value, fixture: &Fixture) {
    check_live_p7(events, &oracle["revisions"][fixture.label]["cold"]);
}

fn check_live_p7(events: &[Event], expected: &Value) {
    let final_rows: Vec<_> = events
        .iter()
        .filter(|event| matches!(event, Event::FeedbackRetired { after: 7, .. }))
        .collect();
    let [live] = final_rows.as_slice() else {
        panic!("one actual final retirement");
    };
    let Event::FeedbackRetired {
        id,
        before,
        after,
        row,
        kv,
    } = live
    else {
        unreachable!()
    };
    assert_eq!((*id, *before, *after), (1, 6, 7));
    assert_eq!(*after, expected["next_position"].as_u64().unwrap());
    compare(row, expected["final_row"]["logits"].as_array().unwrap());
    assert_eq!(row.len(), 5);
    let pairs = expected["ordered_kv"].as_array().unwrap();
    assert_eq!(kv.len(), 7);
    assert_eq!(kv.len(), pairs.len());
    for (actual, pair) in kv.iter().zip(pairs) {
        let pair = pair.as_array().unwrap();
        assert_eq!(pair.len(), 2);
        compare(&actual[..2], pair[0].as_array().unwrap());
        compare(&actual[2..], pair[1].as_array().unwrap());
    }
}

fn success(root: &Path, fixture: &Fixture, oracle: &Value) {
    let (engine, _) = ready(root, fixture, FINAL);
    let record = Record::default();
    let mut generation = offer(&engine, record.observer());
    accept_a(&mut generation);
    accept_a(&mut generation);
    length(&mut generation);
    let events = record.take();
    assert_eq!(
        events[..4],
        [
            Event::ReserveEntered,
            Event::Reserved(START),
            Event::Offer,
            Event::SessionBound(fixture.revision.into())
        ]
    );
    steps(&events, &IDS);
    causal_commit_order(&events, true, Some(Ok(())));
    check_live_final(&events, oracle, fixture);
    assert_released(&events, fixture);
    assert_eq!(engine.charged_bytes(), 0);
}

fn denied(root: &Path) {
    let (engine, _) = ready(root, &A, FINAL - 1);
    let record = Record::default();
    let mut generation = offer(&engine, record.observer());
    accept_a(&mut generation);
    let debit = CpuByteAdmissionError::TooLarge {
        required_bytes: FINAL,
        limit_bytes: FINAL - 1,
    };
    end(&mut generation, ChatEnd::Failed(debit.to_string()));
    let events = record.take();
    steps(&events, &IDS[..6]);
    causal_commit_order(&events, true, None);
    let denied: Vec<_> = events
        .iter()
        .filter(|event| matches!(event, Event::DebitDenied { .. }))
        .collect();
    assert_eq!(
        denied,
        [&Event::DebitDenied {
            position: 6,
            error: debit
        }]
    );
    assert_released(&events, &A);
    assert_eq!(engine.charged_bytes(), 0);
}

fn detached(root: &Path, oracle: &Value) {
    let (engine, reuse) = ready(root, &A, FINAL + START);
    let record = Record::default();
    let worker = record.observer();
    let (paused, entered) = sync_channel(1);
    // The sender drops before the pool on unwind; even otherwise the wait is bounded.
    let (release, gate) = sync_channel(1);
    let gate = Mutex::new(gate);
    let observer = Arc::new(move |event| {
        let final_commit = event == (Event::BeforeCommit { id: 1, position: 7 });
        worker(event);
        if final_commit {
            paused.try_send(()).unwrap();
            gate.lock()
                .unwrap()
                .recv_timeout(WAIT)
                .expect("release final commit gate");
        }
    });
    let mut old = offer(&engine, observer);
    accept_a(&mut old);
    entered
        .recv_timeout(WAIT)
        .expect("hold after p7 retirement and before commit");
    assert!(record.0.lock().unwrap().iter().any(|event| matches!(
        event,
        Event::FeedbackRetired {
            id: 1,
            before: 6,
            after: 7,
            ..
        }
    )));
    assert_eq!(
        old.events.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Timeout)
    );
    let seen = reuse.revision().unwrap();
    old.events.cancel();
    assert_eq!(
        old.events.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(engine.charged_bytes(), FINAL);
    assert!(
        !record
            .0
            .lock()
            .unwrap()
            .iter()
            .any(|event| matches!(event, Event::GuardReleased { .. }))
    );

    let contender = Record::default();
    let installed = install(Some(contender.observer()));
    assert_eq!(
        engine.offer_moe(request(), MoeIntent::TargetOnly).err(),
        Some(MoeOfferError::Start(StartError::Full))
    );
    drop(installed);
    assert_eq!(
        contender.take(),
        [
            Event::ReserveEntered,
            Event::Reserved(FINAL + START),
            Event::Offer
        ]
    );
    assert_eq!(engine.charged_bytes(), FINAL);
    assert_eq!(reuse.revision(), Some(seen));
    release.try_send(()).unwrap();
    reuse
        .wait_after(seen, WAIT)
        .expect("original detached worker drained");
    let events = record.take();
    steps(&events, &IDS);
    check_live_final(&events, oracle, &A);
    causal_commit_order(&events, true, Some(Err(SlotCancelled)));
    assert_released(&events, &A);
    assert_eq!(
        old.events.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!(engine.charged_bytes(), 0);

    let record = Record::default();
    let mut fresh = offer(&engine, record.observer());
    accept_a(&mut fresh);
    accept_a(&mut fresh);
    length(&mut fresh);
    let events = record.take();
    steps(&events, &IDS);
    causal_commit_order(&events, true, Some(Ok(())));
    assert_released(&events, &A);
    assert_eq!(engine.charged_bytes(), 0);
}

const OVERLAP: usize = 120;

fn offer_p2(engine: &CpuCoordinator, observer: Observer) -> Generation {
    let _observe = install(Some(observer));
    engine.offer_moe_p2(request()).unwrap()
}

fn assert_p2_copy(events: &[Event], oracle: &Value, fixture: &Fixture) {
    let copies: Vec<_> = events
        .iter()
        .filter(|event| matches!(event, Event::P2PrivateCopy { .. }))
        .collect();
    let [
        Event::P2PrivateCopy {
            charged,
            distinct,
            equal,
            row_bits,
        },
    ] = copies.as_slice()
    else {
        panic!("expected exactly one actual p2 copy: {copies:?}");
    };
    assert_eq!((*charged, *distinct, *equal), (OVERLAP, true, true));
    let expected = oracle["revisions"][fixture.label]["checkpoint"]["ordered_kv"]
        .as_array()
        .unwrap();
    assert_eq!(expected.len(), 2);
    for (bits, want) in row_bits.iter().zip(expected) {
        let row = bits.map(f32::from_bits);
        let pair = want.as_array().unwrap();
        assert_eq!(pair.len(), 2);
        compare(&row[..2], pair[0].as_array().unwrap());
        compare(&row[2..], pair[1].as_array().unwrap());
    }
}

fn assert_p2_sources(events: &[Event]) {
    let sources: Vec<_> = events
        .iter()
        .filter(|event| matches!(event, Event::P2Source { .. } | Event::P2Sealed { .. }))
        .collect();
    assert_eq!(
        sources,
        [
            &Event::P2Source { charged: 32 },
            &Event::P2Sealed { charged: 72 }
        ]
    );
}

fn p2_success(root: &Path, fixture: &Fixture, oracle: &Value) {
    let (engine, _) = ready(root, fixture, OVERLAP);
    let record = Record::default();
    let mut generation = offer_p2(&engine, record.observer());
    accept_a(&mut generation);
    accept_a(&mut generation);
    length(&mut generation);
    let events = record.take();
    assert_p2_sources(&events);
    assert_p2_copy(&events, oracle, fixture);
    steps(&events, &IDS);
    let boundary: Vec<_> = events
        .iter()
        .filter(|event| {
            matches!(
                event,
                Event::MoeStepEntered { .. }
                    | Event::P2Source { .. }
                    | Event::P2Sealed { .. }
                    | Event::P2CopyEntered
                    | Event::P2Retirement(_)
                    | Event::P2Handoff { .. }
            )
        })
        .cloned()
        .collect();
    let mut expected = vec![
        Event::MoeStepEntered { id: 0, position: 0 },
        Event::MoeStepEntered { id: 1, position: 1 },
        Event::P2Source { charged: 32 },
        Event::P2Sealed { charged: 72 },
        Event::P2CopyEntered,
        Event::P2Retirement(Ok(())),
        Event::P2Handoff { charged: 48 },
    ];
    expected.extend(
        IDS[2..]
            .iter()
            .copied()
            .zip(2_u64..)
            .map(|(id, position)| Event::MoeStepEntered { id, position }),
    );
    assert_eq!(
        boundary, expected,
        "only the accepted child processes the original suffix"
    );
    causal_commit_order(&events, true, Some(Ok(())));
    check_live_p7(&events, &oracle["revisions"][fixture.label]["restored"]);
    assert_released(&events, fixture);
    assert_eq!(engine.charged_bytes(), 0);
}

fn p2_denied(root: &Path) {
    let (engine, _) = ready(root, &A, OVERLAP - 1);
    let record = Record::default();
    let mut generation = offer_p2(&engine, record.observer());
    let error = CpuByteAdmissionError::Full {
        additional_bytes: 48,
        available_bytes: 47,
    };
    end(&mut generation, ChatEnd::Failed(error.to_string()));
    let events = record.take();
    steps(&events, &IDS[..2]);
    assert_p2_sources(&events);
    assert!(events.contains(&Event::P2Denied {
        error,
        charged: 72,
        source_intact: true
    }));
    assert!(!events.iter().any(|event| matches!(
        event,
        Event::P2CopyEntered | Event::P2PrivateCopy { .. } | Event::P2Handoff { .. }
    )));
    causal_commit_order(&events, false, None);
    assert_released(&events, &A);
    assert_eq!(engine.charged_bytes(), 0);
}

fn p2_detached(root: &Path, oracle: &Value) {
    let (engine, reuse) = ready(root, &A, OVERLAP);
    let record = Record::default();
    let worker = record.observer();
    let (copied, waiting) = sync_channel(1);
    let (release, gate) = sync_channel(1);
    let gate = Mutex::new(gate);
    let observer = Arc::new(move |event| {
        let holds_install = matches!(event, Event::P2PrivateCopy { .. });
        worker(event);
        if holds_install {
            copied.try_send(()).unwrap();
            // Sender drop on controller unwind releases the held grant. The
            // fallback timeout bounds even an unexpected blocked pool claim.
            gate.lock()
                .unwrap()
                .recv_timeout(WAIT)
                .expect("release p2 install grant");
        }
    });
    let mut old = offer_p2(&engine, observer);
    waiting
        .recv_timeout(WAIT)
        .expect("private p2 child exists inside install grant");
    assert_eq!(
        old.events.recv_timeout(Duration::ZERO),
        Err(RecvTimeoutError::Timeout)
    );
    let seen = reuse.revision().unwrap();
    old.events.cancel();
    assert_eq!(engine.charged_bytes(), OVERLAP);
    assert_eq!(
        old.events.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );

    // Probe the real pool without asking the full ledger for another debit.
    // Move the release sender *inside* the scope, so a failed assertion drops
    // it before the scope joins even an unexpectedly admitted probe.
    std::thread::scope(|scope| {
        let release = release;
        let pool = engine.pool_for_occupancy();
        let (sent, result) = sync_channel(1);
        let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let probe_ran = Arc::clone(&ran);
        scope.spawn(move || {
            let full = matches!(
                pool.try_submit(move |_| {
                    probe_ran.store(true, std::sync::atomic::Ordering::Relaxed);
                    ChatEnd::Failed("occupancy probe must never run".into())
                }),
                Err(SubmitError::Full)
            );
            sent.try_send(full).unwrap();
        });
        assert!(
            result
                .recv_timeout(WAIT / 2)
                .expect("pool answered during held install")
        );
        assert!(!ran.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(engine.charged_bytes(), OVERLAP);
        assert_eq!(reuse.revision(), Some(seen));
        release.try_send(()).unwrap();
    });
    reuse
        .wait_after(seen, WAIT)
        .expect("canceled p2 install and worker drained");
    let events = record.take();
    assert_p2_sources(&events);
    assert_p2_copy(&events, oracle, &A);
    steps(&events, &IDS[..2]);
    assert!(events.contains(&Event::P2Retirement(Err(SlotCancelled))));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::P2Handoff { .. }))
    );
    causal_commit_order(&events, false, None);
    assert_released(&events, &A);
    assert_eq!(engine.charged_bytes(), 0);
    assert_eq!(
        old.events.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );

    // A notice is only a hint: the real charged request must acquire this pool.
    let record = Record::default();
    let mut fresh = offer(&engine, record.observer());
    accept_a(&mut fresh);
    accept_a(&mut fresh);
    length(&mut fresh);
    let events = record.take();
    steps(&events, &IDS);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::P2CopyEntered))
    );
    causal_commit_order(&events, true, Some(Ok(())));
    assert_released(&events, &A);
    assert_eq!(engine.charged_bytes(), 0);
}

#[test]
fn moe_p2_seal_restore_continues_to_p7_without_replay() {
    let fixture =
        PathBuf::from(std::env::var_os("DAFLASH_MOD04_FIXTURE_DIR").expect("pinned GGUF root"));
    let p7 = std::env::var_os("DAFLASH_MOD04_P7_EXPECTATIONS").expect("pinned p2/p7 JSON path");
    let bytes = std::fs::read(p7).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), P7_HASH);
    let oracle: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(oracle["consumed_ids"], serde_json::json!(IDS));
    assert_eq!(oracle["restore_only_suffix"], serde_json::json!(&IDS[2..]));
    p2_success(&fixture, &A, &oracle);
    p2_success(&fixture, &B, &oracle);
    p2_denied(&fixture);
    p2_detached(&fixture, &oracle);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetainedArm {
    Success,
    BeforeIssue,
    AfterIssue,
    BeforeRetirement,
    BeforeCommit,
}

struct RetainedPause {
    reached: Receiver<Event>,
    release: SyncSender<()>,
}

fn retained_pause(matches: fn(&Event) -> bool) -> (RetainedPause, Observer) {
    let (reached, events) = sync_channel(1);
    let (release, resume) = sync_channel(1);
    let resume = Mutex::new(resume);
    let pause = Arc::new(move |event| {
        if matches(&event) {
            reached.try_send(event).expect("one planned pause");
            resume
                .lock()
                .unwrap()
                .recv_timeout(WAIT)
                .expect("release retained pause");
        }
    });
    (
        RetainedPause {
            reached: events,
            release,
        },
        pause,
    )
}

fn assert_occupied(engine: &CpuCoordinator) {
    assert!(matches!(
        engine
            .pool_for_occupancy()
            .try_submit(|_| panic!("undrained worker released its slot")),
        Err(SubmitError::Full)
    ));
}

fn retained_arm(root: &Path, oracle: &Value, arm: RetainedArm) {
    let (mut engine, reuse) = ready(root, &A, OVERLAP);
    let retention = CpuByteBudget::new(40);
    let (sealed, seal) = sync_channel(1);
    let (proposed, proposal) = sync_channel(1);
    let (release_old, old_wait) = sync_channel(1);
    let (retired_old, old_retirement) = sync_channel(1);
    let old_record = Record::default();
    let mut old = {
        let _observe = install(Some(old_record.observer()));
        engine
            .offer_moe_seal(
                request(),
                retention.clone(),
                move |retained, entry, slot| {
                    sealed.try_send(retained).ok().expect("send retired seal");
                    let result = slot.install_step(entry, |turn| {
                        proposed
                            .try_send(turn.proposal())
                            .ok()
                            .expect("old reservation proposal");
                        old_wait.recv_timeout(WAIT).expect("release old turn");
                    });
                    retired_old.try_send(result).unwrap();
                    result.map_err(|error| error.to_string())
                },
            )
            .unwrap()
    };
    engine.retain_moe_p2(
        seal.recv_timeout(WAIT)
            .expect("accepted sealing retirement"),
    );
    let stale = proposal
        .recv_timeout(WAIT)
        .ok()
        .expect("real old reservation");
    assert_eq!((retention.used_bytes(), engine.charged_bytes()), (40, 32));
    let before = reuse.revision().unwrap();
    old.events.cancel();
    assert_occupied(&engine);
    assert_eq!(
        old.events.recv_timeout(WAIT),
        Err(RecvTimeoutError::Disconnected)
    );
    assert_eq!((retention.used_bytes(), engine.charged_bytes()), (40, 32));
    release_old.try_send(()).unwrap();
    assert_eq!(
        old_retirement.recv_timeout(WAIT).unwrap(),
        Err(SlotCancelled)
    );
    assert!(
        reuse.wait_after(before, WAIT).is_some(),
        "source session drained"
    );
    assert_eq!((retention.used_bytes(), engine.charged_bytes()), (40, 0));
    steps(&old_record.take(), &[0, 1]);

    let mut stale = Some(stale);
    if arm == RetainedArm::Success {
        // A valid MoE request with a different prompt is not the retained key.
        // The slot is empty, so capacity cannot hide a wrong hit.
        let mut miss = request();
        miss.messages[0].content = "baa".into();
        let miss_record = Record::default();
        let _observe = install(Some(miss_record.observer()));
        assert!(matches!(
            engine.offer_moe_retained(miss, &mut stale),
            Err(StartError::Invalid(reason)) if reason == "no compatible retained p2 entry"
        ));
        assert!(
            miss_record.take().is_empty(),
            "miss must not reserve or offer"
        );
        assert!(stale.is_some());
        assert_eq!((retention.used_bytes(), engine.charged_bytes()), (40, 0));
    }

    let (first_charge, pause): (_, fn(&Event) -> bool) = match arm {
        RetainedArm::Success => (FINAL, |event| {
            matches!(event, Event::BeforeCommit { position: 7, .. })
        }),
        RetainedArm::BeforeIssue => (16, |event| *event == Event::RetainedBeforeIssue),
        RetainedArm::AfterIssue => (16, |event| *event == Event::RetainedIssued),
        RetainedArm::BeforeRetirement => {
            (64, |event| matches!(event, Event::RetainedCopied { .. }))
        }
        RetainedArm::BeforeCommit => (FIRST, |event| {
            matches!(event, Event::BeforeCommit { position: 6, .. })
        }),
    };
    let (first, pause) = retained_pause(pause);
    let (cleanup, cleanup_gate) =
        retained_pause(|event| matches!(event, Event::RetainedRollback { .. }));
    let record = Record::default();
    let after_old = reuse.revision().unwrap();
    let mut replacement = {
        let record = record.observer();
        let _observe = install(Some(Arc::new(move |event| {
            record(event.clone());
            pause(event.clone());
            cleanup_gate(event);
        })));
        engine
            .offer_moe_retained(request(), &mut stale)
            .expect("real reused-slot admission")
    };
    assert!(stale.is_none(), "the admitted job owns the actual proposal");
    if arm == RetainedArm::Success {
        accept_a(&mut replacement);
    }
    let observed = first
        .reached
        .recv_timeout(WAIT)
        .expect("ordered retained pause");
    assert_eq!(
        (retention.used_bytes(), engine.charged_bytes()),
        (40, first_charge)
    );
    assert!(
        !engine.release_retained_moe_p2(),
        "checked-out seal is still charged"
    );
    assert_occupied(&engine);
    if arm != RetainedArm::Success {
        replacement.events.cancel();
        assert_eq!(
            replacement.events.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
    }
    first.release.try_send(()).unwrap();

    if matches!(
        arm,
        RetainedArm::BeforeIssue | RetainedArm::AfterIssue | RetainedArm::BeforeRetirement
    ) {
        let cleanup_event = cleanup
            .reached
            .recv_timeout(WAIT)
            .expect("failed turn rolled back locally");
        assert_eq!(
            cleanup_event,
            Event::RetainedRollback {
                storage_destroyed: arm != RetainedArm::BeforeIssue,
                charged: START,
            }
        );
        // Local child refund is not worker retirement or retained-loan return.
        assert_eq!(
            (retention.used_bytes(), engine.charged_bytes()),
            (40, START)
        );
        assert_occupied(&engine);
        assert!(!engine.release_retained_moe_p2());
        assert_eq!(reuse.revision(), Some(after_old));
        cleanup.release.try_send(()).unwrap();
    }
    if arm == RetainedArm::Success {
        accept_a(&mut replacement);
        length(&mut replacement);
    } else {
        assert_eq!(
            replacement.events.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
    }
    assert!(
        reuse.wait_after(after_old, WAIT).is_some(),
        "replacement drained"
    );
    assert_eq!((retention.used_bytes(), engine.charged_bytes()), (40, 0));
    assert!(
        engine.release_retained_moe_p2(),
        "sole loan returned before release"
    );
    assert_eq!(retention.used_bytes(), 0);

    let events = record.take();
    let events_matching = |want: &Event| events.iter().filter(|event| *event == want).count();
    assert_eq!(events_matching(&Event::RetainedStale(START)), 1);
    assert_eq!(events_matching(&Event::RetainedBeforeIssue), 1);
    let private = usize::from(arm != RetainedArm::BeforeIssue);
    for event in [
        Event::RetainedIssued,
        Event::RetainedPrechecked,
        Event::RetainedDebited(64),
        Event::RetainedCopied {
            disjoint: true,
            equal: true,
        },
    ] {
        assert_eq!(
            events_matching(&event),
            private,
            "one allowed private effect: {event:?}"
        );
    }
    assert_eq!(
        events_matching(&Event::RetainedRefused(InstallRefusal::Detached)),
        1 - private
    );
    let completed = matches!(arm, RetainedArm::Success | RetainedArm::BeforeCommit);
    let retired = if completed {
        Ok(())
    } else {
        Err(SlotCancelled)
    };
    assert_eq!(events_matching(&Event::RetainedRetired(retired)), 1);
    assert_eq!(
        events_matching(&Event::RetainedHandoff(48)),
        usize::from(completed)
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::SessionBound(_)))
    );
    let positions: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::MoeStepEntered { id, position } => Some((*id, *position)),
            _ => None,
        })
        .collect();
    let commits: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::Commit { id, outcome } => Some((*id, *outcome)),
            _ => None,
        })
        .collect();
    match arm {
        RetainedArm::Success => {
            assert_eq!(observed, Event::BeforeCommit { id: 1, position: 7 });
            assert_eq!(positions, [(2, 2), (1, 3), (3, 4), (1, 5), (1, 6)]);
            assert_eq!(commits, [(1, Ok(())), (1, Ok(()))]);
            check_live_p7(&events, &oracle["revisions"][A.label]["restored"]);
        }
        RetainedArm::BeforeCommit => {
            assert_eq!(observed, Event::BeforeCommit { id: 1, position: 6 });
            assert_eq!(positions, [(2, 2), (1, 3), (3, 4), (1, 5)]);
            assert_eq!(commits, [(1, Err(SlotCancelled))]);
        }
        _ => {
            assert!(positions.is_empty());
            assert!(commits.is_empty());
        }
    }
}

#[test]
fn retained_p2_install_uses_current_grant_and_preserves_custody() {
    let root =
        PathBuf::from(std::env::var_os("DAFLASH_MOD04_FIXTURE_DIR").expect("pinned GGUF root"));
    let p7 = std::env::var_os("DAFLASH_MOD04_P7_EXPECTATIONS").expect("pinned p2/p7 JSON path");
    let bytes = std::fs::read(p7).expect("read independent oracle");
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), P7_HASH);
    let oracle: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(oracle["consumed_ids"], serde_json::json!(IDS));
    for arm in [
        RetainedArm::Success,
        RetainedArm::BeforeIssue,
        RetainedArm::AfterIssue,
        RetainedArm::BeforeRetirement,
        RetainedArm::BeforeCommit,
    ] {
        retained_arm(&root, &oracle, arm);
    }
}

#[test]
fn ready_moe_materializes_and_commits_before_drain() {
    let fixture =
        PathBuf::from(std::env::var_os("DAFLASH_MOD04_FIXTURE_DIR").expect("pinned GGUF root"));
    let p7 = std::env::var_os("DAFLASH_MOD04_P7_EXPECTATIONS").expect("pinned p7 JSON path");
    let bytes = std::fs::read(p7).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), P7_HASH);
    let oracle: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(oracle["sampled_ids"], serde_json::json!([1, 1]));
    assert_eq!(oracle["consumed_ids"], serde_json::json!(IDS));
    assert_eq!(oracle["emitted_text"], "aa");
    assert_eq!(oracle["fixture_sha256"]["A"], A.sha);
    assert_eq!(oracle["fixture_sha256"]["B"], B.sha);
    success(&fixture, &A, &oracle);
    success(&fixture, &B, &oracle);
    denied(&fixture);
    detached(&fixture, &oracle);
}
