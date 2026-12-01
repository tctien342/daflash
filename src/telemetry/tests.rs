use super::{replay::*, *};

mod slot_adapter;

fn n(value: u64) -> Seq {
    Seq::new(value).unwrap()
}

fn journal(cap: usize) -> Journal {
    Journal::new(NonZeroUsize::new(cap).unwrap())
}

fn lease(worker: usize, generation: u64, slot: usize, epoch: u64) -> Lease {
    Lease {
        worker: Worker {
            id: worker,
            generation: n(generation),
        },
        slot,
        epoch: n(epoch),
    }
}

fn attempt(lease: Lease, seq: u64) -> Attempt {
    Attempt { lease, seq: n(seq) }
}

fn record(journal: &mut Journal, events: impl IntoIterator<Item = Event>) {
    for event in events {
        journal.record(event);
    }
}

fn capture(events: &[Event]) -> Capture {
    let mut journal = journal(events.len().max(1));
    record(&mut journal, events.iter().copied());
    journal.seal()
}

#[test]
fn lost_generation_and_stale_callbacks_do_not_advance_reused_or_peer_slots() {
    use Event::*;
    let old = lease(0, 1, 0, 1);
    let new = lease(0, 2, 0, 2);
    let peer = lease(1, 1, 1, 1);
    let affected = lease(0, 1, 2, 1);
    let (o, p, a, r, next) = (
        attempt(old, 1),
        attempt(peer, 1),
        attempt(affected, 1),
        attempt(new, 1),
        attempt(new, 2),
    );
    let mut events = vec![
        WorkerReady(old.worker),
        WorkerReady(peer.worker),
        Open(old),
        Open(peer),
        Open(affected),
        Start(o),
        Start(p),
        Start(a),
        WorkerLost(old.worker),
    ];
    // Loss fences both leases for that worker, even before either cancels.
    for ticket in [o, a] {
        let mut invalid = events.clone();
        invalid.push(Finish(ticket, Completion::Accepted));
        assert_eq!(
            replay(&capture(&invalid)),
            Err(ReplayError::Inconsistent {
                ordinal: invalid.len()
            })
        );
    }
    events.extend([
        Finish(p, Completion::Accepted),
        Publish {
            attempt: p,
            id: n(1),
        },
        Cancel(old),
        Finish(o, Completion::Rejected),
        Retire(old),
        Finish(a, Completion::Rejected),
        Cancel(affected),
        Retire(affected),
        WorkerReady(new.worker),
        Open(new),
        Start(r),
    ]);
    for ticket in [
        o,
        attempt(lease(0, 1, 0, 2), 1),
        attempt(lease(0, 2, 0, 1), 1),
    ] {
        let mut invalid = events.clone();
        invalid.push(Finish(ticket, Completion::Accepted));
        assert!(replay(&capture(&invalid)).is_err());
    }
    events.extend([
        Finish(o, Completion::Rejected),
        Finish(r, Completion::Accepted),
        Start(next),
        Finish(r, Completion::Rejected),
        Finish(next, Completion::Accepted),
        Publish {
            attempt: r,
            id: n(1),
        },
        Publish {
            attempt: next,
            id: n(2),
        },
    ]);
    let capture = capture(&events);
    let report = replay(&capture).unwrap();
    assert_eq!(replay(&capture).unwrap(), report);
    assert_eq!(
        report[&old],
        Frontier {
            detached: true,
            retired: true,
            rejected_callbacks: 2,
            worker_lost: true,
            ..Default::default()
        }
    );
    assert_eq!(
        report[&affected],
        Frontier {
            detached: true,
            retired: true,
            rejected_callbacks: 1,
            worker_lost: true,
            ..Default::default()
        }
    );
    assert_eq!(
        report[&new],
        Frontier {
            computed: 2,
            last_accepted: Some(n(2)),
            published: 2,
            rejected_callbacks: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        report[&peer],
        Frontier {
            computed: 1,
            last_accepted: Some(n(1)),
            published: 1,
            ..Default::default()
        }
    );
}

#[test]
fn slot_epoch_fences_late_callback_even_when_worker_generation_does_not_change() {
    use Event::*;
    let old = lease(0, 1, 0, 1);
    let next = lease(0, 1, 0, 2);
    let old_attempt = attempt(old, 1);
    let next_attempt = attempt(next, 1);
    let mut events = vec![
        WorkerReady(old.worker),
        Open(old),
        Start(old_attempt),
        Cancel(old),
        Finish(old_attempt, Completion::Rejected),
        Retire(old),
        Open(next),
        Start(next_attempt),
        Finish(old_attempt, Completion::Rejected),
    ];
    let report = replay(&capture(&events)).unwrap();
    assert_eq!(
        report[&next],
        Frontier {
            in_flight: Some(n(1)),
            ..Default::default()
        }
    );
    events.push(Finish(next_attempt, Completion::Accepted));
    events.push(Publish {
        attempt: next_attempt,
        id: n(1),
    });
    let report = replay(&capture(&events)).unwrap();
    assert_eq!(report[&old].computed, 0);
    assert_eq!(
        report[&next],
        Frontier {
            computed: 1,
            last_accepted: Some(n(1)),
            published: 1,
            ..Default::default()
        }
    );
}

#[test]
fn inconsistent_frontier_transitions_are_rejected() {
    use Event::*;
    let l = lease(0, 1, 0, 1);
    let a = attempt(l, 1);
    let b = attempt(l, 2);
    let pub1 = Publish {
        attempt: a,
        id: n(1),
    };
    let pub2 = Publish {
        attempt: b,
        id: n(2),
    };
    let dequeue = Dequeue { lease: l, id: n(1) };
    let ack = AckCalled { lease: l, id: n(1) };
    let accepted = Finish(a, Completion::Accepted);
    let failed = Finish(a, Completion::Failed);
    let rejected = Finish(a, Completion::Rejected);
    let next = lease(0, 1, 0, 2);
    let prefix = [WorkerReady(l.worker), Open(l), Start(a)];
    for tail in [
        &[accepted, accepted][..], // duplicate claiming success
        &[rejected],               // a live reservation cannot be discarded as stale
        &[Cancel(l), Retire(l)],   // outstanding grant not drained
        &[Cancel(l), Start(b)],
        &[Cancel(l), Open(next)],
        &[Cancel(l), accepted],
        &[accepted, Cancel(l), pub1],
        &[failed, pub1],
        &[accepted, pub1, pub1],
        &[accepted, pub1, dequeue, ack, ack],
        &[accepted, pub1, dequeue, Retire(l)],
        &[accepted, pub1, dequeue, Cancel(l), ack],
        &[accepted, Start(b), Finish(b, Completion::Accepted), pub2],
    ] {
        let events = [prefix.as_slice(), tail].concat();
        assert_eq!(
            replay(&capture(&events)),
            Err(ReplayError::Inconsistent {
                ordinal: events.len()
            }),
            "{tail:?}"
        );
    }
}

#[test]
fn incomplete_capture_never_returns_a_frontier() {
    use Event::*;
    let l = lease(0, 1, 0, 1);
    let a = attempt(l, 1);
    let ready = WorkerReady(l.worker);
    let open = Open(l);
    let start = Start(a);
    let finish = Finish(a, Completion::Accepted);
    let publish = Publish {
        attempt: a,
        id: n(1),
    };
    let dequeue = Dequeue { lease: l, id: n(1) };
    let ack = AckCalled { lease: l, id: n(1) };
    for events in [
        &[open][..],
        &[ready, start],
        &[ready, open, finish],
        &[ready, open, Finish(a, Completion::Rejected)], // never issued, not known stale
        &[ready, open, start, publish],
        &[ready, open, start, finish, dequeue],
        &[ready, open, start, finish, publish, ack],
    ] {
        assert_eq!(
            replay(&capture(events)),
            Err(ReplayError::MissingEvidence {
                ordinal: events.len()
            }),
            "{events:?}"
        );
    }
    let events = [ready, open, start, finish, publish, dequeue, ack, Retire(l)];
    let mut bounded = journal(events.len());
    record(&mut bounded, events);
    bounded.record(WorkerLost(l.worker));
    bounded.record(WorkerReady(lease(0, 2, 0, 2).worker));
    let bounded = bounded.seal();
    assert_eq!(bounded.records.len(), events.len());
    assert_eq!(bounded.records.last().unwrap().event, Retire(l));
    assert_eq!(replay(&bounded), Err(ReplayError::Dropped { count: 2 }));

    let mut gap = capture(&events);
    gap.records[3].ordinal += 1;
    assert_eq!(
        replay(&gap),
        Err(ReplayError::MissingEvidence { ordinal: 4 })
    );
    assert_eq!(
        replay(&capture(&[])),
        Err(ReplayError::MissingEvidence { ordinal: 1 })
    );
}
