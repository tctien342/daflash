use super::*;
use sha2::{Digest, Sha256};

const EPOCH: Epoch = Epoch(41);
const CALL: CallKey = CallKey {
    epoch: EPOCH,
    id: CallId(7),
};

fn committed(
    journal: &mut Journal,
    key: CallKey,
    frame: PrivateFrame<'_>,
) -> Result<(), Rejection> {
    journal.apply(key, Provenance::Committed, frame)
}

fn send(journal: &mut Journal, frame: PrivateFrame<'_>) -> Result<(), Rejection> {
    committed(journal, CALL, frame)
}

#[test]
fn split_utf8_ignores_rejected_prefix_and_stale_reused_id() {
    let old = CallKey {
        epoch: Epoch(40),
        ..CALL
    };
    let mut journal = Journal::new(old.epoch);
    committed(&mut journal, old, PrivateFrame::Begin).unwrap();
    committed(&mut journal, old, PrivateFrame::Arguments(b"{}")).unwrap();
    committed(&mut journal, old, PrivateFrame::Finish).unwrap();
    assert_eq!(journal.receipt(old), Some(&FixtureResult::Accepted));

    journal.advance_epoch(EPOCH).unwrap();
    assert_eq!(journal.receipt(old), None);
    assert_eq!(journal.receipt(CALL), None);
    assert_eq!(journal.advance_epoch(EPOCH), Err(Rejection::StaleEpoch));
    for frame in [
        PrivateFrame::Begin,
        PrivateFrame::Arguments(b"rejected prefix"),
        PrivateFrame::Finish,
    ] {
        assert_eq!(
            journal.apply(CALL, Provenance::Rejected, frame),
            Err(Rejection::Uncommitted)
        );
    }
    assert!(journal.calls.is_empty());

    send(&mut journal, PrivateFrame::Begin).unwrap();
    send(&mut journal, PrivateFrame::Arguments(b"{\"label\":\"\xc3")).unwrap();
    for frame in [
        PrivateFrame::Arguments(b"\xff"),
        PrivateFrame::Cancel,
        PrivateFrame::Finish,
    ] {
        assert_eq!(
            committed(&mut journal, old, frame),
            Err(Rejection::StaleEpoch)
        );
    }
    assert_eq!(
        journal.apply(CALL, Provenance::Rejected, PrivateFrame::Arguments(b"\xff")),
        Err(Rejection::Uncommitted)
    );
    assert_eq!(
        journal.apply(
            CALL,
            Provenance::Speculative,
            PrivateFrame::Arguments(b"\xff")
        ),
        Err(Rejection::Uncommitted)
    );
    send(&mut journal, PrivateFrame::Arguments(b"\xa9\"}")).unwrap();
    assert_eq!(journal.receipt(CALL), None);
    assert_eq!(
        journal.apply(CALL, Provenance::Speculative, PrivateFrame::Finish),
        Err(Rejection::Uncommitted)
    );
    assert_eq!(journal.receipt(CALL), None);

    send(&mut journal, PrivateFrame::Finish).unwrap();
    assert_eq!(journal.receipt(CALL), Some(&FixtureResult::Accepted));
    let Entry::Completed(record) = journal.calls.get(&CALL.id).unwrap() else {
        panic!("finish must store the completed record before receipt lookup");
    };
    let expected: [u8; 32] = Sha256::digest("{\"label\":\"é\"}").into();
    assert_eq!(record.argument_digest, expected);
    assert_eq!(journal.receipt(old), None);
}

#[test]
fn duplicate_finish_keeps_one_immutable_receipt() {
    let mut journal = Journal::new(EPOCH);
    assert_eq!(
        send(&mut journal, PrivateFrame::Finish),
        Err(Rejection::UnknownCall)
    );
    send(&mut journal, PrivateFrame::Begin).unwrap();
    send(&mut journal, PrivateFrame::Arguments(br#"{"fixture":1}"#)).unwrap();
    send(&mut journal, PrivateFrame::Finish).unwrap();
    let Entry::Completed(record) = &journal.calls[&CALL.id] else {
        panic!("expected stored receipt");
    };
    let digest = record.argument_digest;

    for _ in 0..3 {
        send(&mut journal, PrivateFrame::Finish).unwrap();
    }
    assert_eq!(
        send(&mut journal, PrivateFrame::Begin),
        Err(Rejection::Closed)
    );
    assert_eq!(
        send(&mut journal, PrivateFrame::Arguments(br#"{"fixture":2}"#)),
        Err(Rejection::Closed)
    );
    assert_eq!(
        send(&mut journal, PrivateFrame::Cancel),
        Err(Rejection::Closed)
    );
    assert_eq!(journal.calls.len(), 1);
    let Entry::Completed(record) = &journal.calls[&CALL.id] else {
        panic!("replay must retain the completed record");
    };
    assert_eq!(record.argument_digest, digest);
    assert_eq!(journal.receipt(CALL), Some(&FixtureResult::Accepted));
}

#[test]
fn malformed_or_partial_arguments_close_the_call_without_a_receipt() {
    let deep = format!("{{\"a\":{}0{}}}", "[".repeat(200), "]".repeat(200));
    let cases: &[(&[u8], Result<(), Rejection>, Rejection)] = &[
        (b"", Ok(()), Rejection::InvalidJson),
        (b"{", Ok(()), Rejection::InvalidJson),
        (b"{\"a\":\"\xc3", Ok(()), Rejection::InvalidUtf8),
        (
            b"{\"a\":\"\xc3x",
            Err(Rejection::InvalidUtf8),
            Rejection::Closed,
        ),
        (b"\t[]", Err(Rejection::InvalidJson), Rejection::Closed),
        (
            b"example: {}",
            Err(Rejection::InvalidJson),
            Rejection::Closed,
        ),
        (br#"{"key":}"#, Ok(()), Rejection::InvalidJson),
        (b"{} {}", Ok(()), Rejection::InvalidJson),
        (deep.as_bytes(), Ok(()), Rejection::InvalidJson),
    ];

    for &(bytes, append_result, finish_error) in cases {
        let mut journal = Journal::new(EPOCH);
        send(&mut journal, PrivateFrame::Begin).unwrap();
        assert_eq!(
            send(&mut journal, PrivateFrame::Arguments(bytes)),
            append_result
        );
        assert_eq!(journal.receipt(CALL), None);
        assert_eq!(send(&mut journal, PrivateFrame::Finish), Err(finish_error));
        assert_eq!(
            send(&mut journal, PrivateFrame::Begin),
            Err(Rejection::Closed)
        );
        assert_eq!(
            send(&mut journal, PrivateFrame::Finish),
            Err(Rejection::Closed)
        );
        assert!(matches!(journal.calls[&CALL.id], Entry::Invalid));
        assert_eq!(journal.receipt(CALL), None);
    }
}

#[test]
fn cancellation_blocks_both_buffered_and_late_frames() {
    let mut journal = Journal::new(EPOCH);
    send(&mut journal, PrivateFrame::Begin).unwrap();
    send(&mut journal, PrivateFrame::Arguments(b"{}")).unwrap();
    send(&mut journal, PrivateFrame::Cancel).unwrap();
    send(&mut journal, PrivateFrame::Cancel).unwrap();

    let early = CallKey {
        id: CallId(8),
        ..CALL
    };
    committed(&mut journal, early, PrivateFrame::Cancel).unwrap();
    for non_advancing in [EPOCH, Epoch(40)] {
        assert_eq!(
            journal.advance_epoch(non_advancing),
            Err(Rejection::StaleEpoch)
        );
    }
    for key in [CALL, early] {
        for frame in [
            PrivateFrame::Begin,
            PrivateFrame::Arguments(b"{}"),
            PrivateFrame::Finish,
        ] {
            assert_eq!(committed(&mut journal, key, frame), Err(Rejection::Closed));
        }
        assert!(matches!(journal.calls[&key.id], Entry::Cancelled));
        assert_eq!(journal.receipt(key), None);
    }
}

#[test]
fn duplicate_begin_cannot_splice_two_attempts() {
    let mut journal = Journal::new(EPOCH);
    send(&mut journal, PrivateFrame::Begin).unwrap();
    send(&mut journal, PrivateFrame::Arguments(b"{")).unwrap();
    assert_eq!(
        send(&mut journal, PrivateFrame::Begin),
        Err(Rejection::AlreadyBegun)
    );
    assert_eq!(
        send(&mut journal, PrivateFrame::Arguments(b"}")),
        Err(Rejection::Closed)
    );
    assert_eq!(
        send(&mut journal, PrivateFrame::Finish),
        Err(Rejection::Closed)
    );
    assert_eq!(journal.receipt(CALL), None);
}

#[test]
fn same_key_does_not_share_state_across_request_owned_journals() {
    let mut first = Journal::new(EPOCH);
    let mut second = Journal::new(EPOCH);
    send(&mut first, PrivateFrame::Begin).unwrap();
    send(&mut second, PrivateFrame::Begin).unwrap();
    send(&mut first, PrivateFrame::Arguments(b"{}")).unwrap();
    send(&mut second, PrivateFrame::Arguments(b"{")).unwrap();
    send(&mut first, PrivateFrame::Finish).unwrap();
    assert_eq!(first.receipt(CALL), Some(&FixtureResult::Accepted));
    assert_eq!(second.receipt(CALL), None);
    assert_eq!(
        send(&mut second, PrivateFrame::Finish),
        Err(Rejection::InvalidJson)
    );
    assert_eq!(second.receipt(CALL), None);
}

#[test]
fn enforces_byte_and_call_caps_without_evicting_receipts() {
    use super::arguments::MAX_ARGUMENT_BYTES;

    let mut journal = Journal::new(EPOCH);
    let spaces = vec![b' '; MAX_ARGUMENT_BYTES - 2];
    send(&mut journal, PrivateFrame::Begin).unwrap();
    send(&mut journal, PrivateFrame::Arguments(&spaces)).unwrap();
    send(&mut journal, PrivateFrame::Arguments(b"{}")).unwrap();
    send(&mut journal, PrivateFrame::Finish).unwrap();

    let overflow = CallKey {
        id: CallId(8),
        ..CALL
    };
    committed(&mut journal, overflow, PrivateFrame::Begin).unwrap();
    committed(&mut journal, overflow, PrivateFrame::Arguments(&spaces)).unwrap();
    assert_eq!(
        committed(&mut journal, overflow, PrivateFrame::Arguments(b" {}")),
        Err(Rejection::ArgumentLimit)
    );
    assert_eq!(
        committed(&mut journal, overflow, PrivateFrame::Finish),
        Err(Rejection::Closed)
    );
    assert_eq!(journal.receipt(overflow), None);

    for n in 0..(MAX_CALLS - 2) as u64 {
        let key = CallKey {
            id: CallId(100 + n),
            ..CALL
        };
        committed(&mut journal, key, PrivateFrame::Begin).unwrap();
    }
    let excess = CallKey {
        id: CallId(200),
        ..CALL
    };
    let future = CallKey {
        epoch: Epoch(42),
        ..CALL
    };
    assert_eq!(
        committed(&mut journal, future, PrivateFrame::Begin),
        Err(Rejection::StaleEpoch)
    );
    assert_eq!(
        committed(&mut journal, excess, PrivateFrame::Begin),
        Err(Rejection::CallLimit)
    );
    assert_eq!(
        committed(&mut journal, excess, PrivateFrame::Cancel),
        Err(Rejection::CallLimit)
    );
    assert_eq!(journal.receipt(CALL), Some(&FixtureResult::Accepted));
    assert_eq!(journal.calls.len(), MAX_CALLS);
}
