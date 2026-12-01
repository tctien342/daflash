use super::*;
use std::{sync::mpsc, thread, time::Duration};

fn source() -> Arc<Vec<u8>> {
    Arc::new(vec![0x10, 0xe2, 0x00, 0x7f, 0xf5, 0x60, 0x43])
}

fn key() -> TransferKey {
    TransferKey {
        revision: [0x77; 32],
        source: HostSpan {
            domain: 1,
            allocation: 4,
            generation: 8,
            layout: 12,
            offset: 1,
        },
        destination: HostSpan {
            domain: 2,
            allocation: 5,
            generation: 9,
            layout: 13,
            offset: 21,
        },
        len: 4,
    }
}

#[test]
fn one_real_copy_survives_first_waiter_cancel_and_refunds_after_final_reader() {
    let mut owner = HostTransfers::new(4);
    let source = source();
    let weak = Arc::downgrade(&source);
    let first = owner.request(key(), &source).unwrap();
    let second = owner.request(key(), &source).unwrap();
    assert!(first.lease.poll().is_none());
    assert!(second.lease.poll().is_none());
    assert!(second.fence.is_none());
    assert_eq!(owner.used_bytes(), 4);
    let first_fence = first.fence.unwrap();

    drop(first.lease);
    drop(source);
    assert!(weak.upgrade().is_some(), "the producer owns the source");
    assert_eq!(owner.used_bytes(), 4);
    assert_eq!(
        owner.signal(&first_fence, Ok(())),
        Signal::Copied { bytes: 4 }
    );
    assert!(weak.upgrade().is_none(), "success drains the source");
    assert_eq!(second.lease.wait(), Ok(&[0xe2, 0x00, 0x7f, 0xf5][..]));
    assert_eq!(
        owner.signal(&first_fence, Err(CompletionError::SourceUnavailable)),
        Signal::Ignored
    );
    assert_eq!(second.lease.poll(), Some(Ok(&[0xe2, 0x00, 0x7f, 0xf5][..])));
    assert_eq!(owner.used_bytes(), 4);
    drop(second.lease);
    assert_eq!(owner.used_bytes(), 0, "a retained fence owns no bytes");
}

#[test]
fn ready_joins_share_one_allocation_and_a_reader_can_outlive_owner() {
    let mut owner = HostTransfers::new(4);
    let source = source();
    let first = owner.request(key(), &source).unwrap();
    let fence = first.fence.unwrap();
    assert_eq!(owner.signal(&fence, Ok(())), Signal::Copied { bytes: 4 });
    let ready = owner.request(key(), &source).unwrap();
    assert!(ready.fence.is_none());
    assert_eq!(
        first.lease.wait().unwrap().as_ptr(),
        ready.lease.wait().unwrap().as_ptr(),
        "ready readers share the already copied allocation"
    );
    assert_ne!(
        ready.lease.wait().unwrap().as_ptr(),
        source[key().source.offset..].as_ptr(),
        "the output is not a view into source backing"
    );
    drop(first.lease);
    assert_eq!(owner.used_bytes(), 4);
    let mut other = key();
    other.destination.offset += 1;
    assert_eq!(
        owner.request(other, &source).err(),
        Some(RequestError::Budget {
            needed: 4,
            available: 0
        })
    );
    drop(owner);
    drop(source);
    assert_eq!(ready.lease.wait(), Ok(&[0xe2, 0x00, 0x7f, 0xf5][..]));
}

#[test]
fn rejects_overflow_empty_bounds_and_pressure_without_retaining_denied_backing() {
    let mut owner = HostTransfers::new(5);
    let held = source();
    let held_weak = Arc::downgrade(&held);
    let busy = owner.request(key(), &held).unwrap();
    drop(held);
    let candidate = source();
    let weak = Arc::downgrade(&candidate);
    let mut other = key();
    other.destination.offset += 1;
    assert_eq!(
        owner.request(other, &candidate).err(),
        Some(RequestError::Budget {
            needed: 4,
            available: 1
        })
    );
    for (invalid, error) in [
        (TransferKey { len: 0, ..other }, RequestError::EmptyRange),
        (
            TransferKey {
                source: HostSpan {
                    offset: usize::MAX,
                    ..other.source
                },
                ..other
            },
            RequestError::SourceRange,
        ),
        (
            TransferKey {
                source: HostSpan {
                    offset: 4,
                    ..other.source
                },
                ..other
            },
            RequestError::SourceRange,
        ),
        (
            TransferKey {
                destination: HostSpan {
                    offset: usize::MAX,
                    ..other.destination
                },
                ..other
            },
            RequestError::DestinationRange,
        ),
    ] {
        assert_eq!(owner.request(invalid, &candidate).err(), Some(error));
    }
    drop(candidate);
    assert!(weak.upgrade().is_none());
    assert_eq!(owner.used_bytes(), 4);
    assert_eq!(owner.fills.len(), 1);
    drop(busy.lease);
    assert_eq!(owner.used_bytes(), 4, "no waiter does not mean completed");
    assert!(held_weak.upgrade().is_some());
    let busy_fence = busy.fence.unwrap();
    assert_eq!(
        owner.signal(&busy_fence, Ok(())),
        Signal::Copied { bytes: 4 }
    );
    assert!(
        held_weak.upgrade().is_none(),
        "orphan success drains source"
    );
    assert_eq!(owner.used_bytes(), 0, "orphan success refunds staging");
    assert!(
        owner.fills.is_empty(),
        "orphan success publishes no residency"
    );
    assert_eq!(owner.signal(&busy_fence, Ok(())), Signal::Ignored);

    let next = owner.request(other, &source()).unwrap();
    assert!(next.fence.is_some(), "denied request set no pending state");
    assert_eq!(owner.used_bytes(), 4);
}

#[test]
fn unrepresentable_staging_reservation_rolls_back_its_charge() {
    let tiny = HostTransfers::new(4);
    // The same impossible size is denied for budget, before the allocator can reject it.
    assert_eq!(
        Staging::reserve(&tiny.budget, usize::MAX).err(),
        Some(RequestError::Budget {
            needed: usize::MAX,
            available: 4
        })
    );
    assert_eq!(tiny.used_bytes(), 0);

    let wide = HostTransfers::new(usize::MAX);
    // Vec's isize::MAX ceiling rejects this without mapping any memory.
    assert_eq!(
        Staging::reserve(&wide.budget, usize::MAX).err(),
        Some(RequestError::Allocation)
    );
    assert_eq!(wide.used_bytes(), 0);
    let reserved = Staging::reserve(&wide.budget, 4).unwrap();
    assert_eq!(wide.used_bytes(), 4);
    drop(reserved);
    assert_eq!(wide.used_bytes(), 0);
}

#[test]
fn every_identity_dimension_separates_fills() {
    let base = key();
    let source = source();
    let mut variants = vec![TransferKey {
        revision: [0x44; 32],
        ..base
    }];
    variants.push(TransferKey {
        len: base.len - 1,
        ..base
    });

    let changes: [fn(&mut HostSpan); 5] = [
        |end| end.domain += 1,
        |end| end.allocation += 1,
        |end| end.generation += 1,
        |end| end.layout += 1,
        |end| end.offset += 1,
    ];
    for change in changes {
        let mut src = base;
        change(&mut src.source);
        variants.push(src);
        let mut dst = base;
        change(&mut dst.destination);
        variants.push(dst);
    }
    let mut owner = HostTransfers::new((variants.len() + 1) * base.len);
    let fill = owner.request(base, &source).unwrap();
    let distinct: Vec<_> = variants
        .iter()
        .map(|&variant| (variant, owner.request(variant, &source).unwrap()))
        .collect();
    assert_eq!(
        owner.signal(&fill.fence.unwrap(), Ok(())),
        Signal::Copied { bytes: base.len }
    );
    for (variant, admission) in &distinct {
        assert!(
            admission.lease.poll().is_none(),
            "base fence reached {variant:?}"
        );
        let start = variant.source.offset;
        let end = start + variant.len;
        assert_eq!(
            owner.signal(admission.fence.as_ref().unwrap(), Ok(())),
            Signal::Copied { bytes: variant.len }
        );
        assert_eq!(admission.lease.wait(), Ok(&source[start..end]));
    }
    assert_eq!(
        owner.used_bytes(),
        base.len + variants.iter().map(|key| key.len).sum::<usize>()
    );
    drop(distinct);
    drop(fill.lease);
    assert_eq!(owner.used_bytes(), 0);
}

#[test]
fn claiming_same_key_with_different_backing_never_joins() {
    let mut owner = HostTransfers::new(4);
    let original = source();
    let conflicting = Arc::new(vec![0xff; 7]);
    let first = owner.request(key(), &original).unwrap();
    assert_eq!(
        owner.request(key(), &conflicting).err(),
        Some(RequestError::SourceConflict)
    );
    let fence = first.fence.unwrap();
    assert_eq!(owner.signal(&fence, Ok(())), Signal::Copied { bytes: 4 });
    drop(original);
    assert_eq!(
        owner.request(key(), &conflicting).err(),
        Some(RequestError::SourceConflict),
        "published identity remains bound while a result lease exists"
    );
    assert_eq!(first.lease.wait(), Ok(&[0xe2, 0x00, 0x7f, 0xf5][..]));
    drop(first.lease);
    assert_eq!(owner.used_bytes(), 0);
}

#[test]
fn terminal_failure_wakes_a_waiter_refunds_and_allows_retry_with_same_key() {
    let mut owner = HostTransfers::new(4);
    let source = source();
    let first = owner.request(key(), &source).unwrap();
    let join = owner.request(key(), &source).unwrap();
    let old = first.fence.unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        assert!(join.lease.poll().is_none());
        entered_tx.send(()).unwrap();
        done_tx.send(join.lease.wait().map(|_| ())).unwrap();
    });
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let failure = CompletionError::SourceUnavailable;
    assert_eq!(owner.signal(&old, Err(failure)), Signal::Failed(failure));
    assert_eq!(
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        Err(failure)
    );
    waiter.join().unwrap();
    assert_eq!(first.lease.poll(), Some(Err(failure)));
    assert_eq!(owner.used_bytes(), 0);

    let retry = owner.request(key(), &source).unwrap();
    let new = retry.fence.unwrap();
    assert_eq!(owner.signal(&old, Ok(())), Signal::Ignored);
    assert_eq!(owner.used_bytes(), 4);
    assert!(retry.lease.poll().is_none());
    assert_eq!(owner.signal(&new, Ok(())), Signal::Copied { bytes: 4 });
    assert_eq!(retry.lease.wait(), Ok(&source[1..5]));
}

#[test]
fn old_generation_and_foreign_fences_do_not_touch_new_work() {
    let source = source();
    let mut owner = HostTransfers::new(4);
    let old = owner.request(key(), &source).unwrap();
    let old_fence = old.fence.unwrap();
    assert_eq!(
        owner.signal(&old_fence, Err(CompletionError::GenerationRetired)),
        Signal::Failed(CompletionError::GenerationRetired)
    );
    let mut next = key();
    next.source.generation += 1;
    next.destination.generation += 1;
    let replacement = owner.request(next, &source).unwrap();
    let new_fence = replacement.fence.unwrap();
    let mut another_owner = HostTransfers::new(4);
    let foreign = another_owner.request(next, &source).unwrap();
    let foreign_fence = foreign.fence.unwrap();
    assert_eq!(owner.signal(&foreign_fence, Ok(())), Signal::Ignored);
    assert_eq!(owner.signal(&old_fence, Ok(())), Signal::Ignored);
    assert_eq!(owner.used_bytes(), 4);
    assert_eq!(another_owner.used_bytes(), 4);
    assert!(replacement.lease.poll().is_none());
    assert!(foreign.lease.poll().is_none());
    assert_eq!(old.lease.wait(), Err(CompletionError::GenerationRetired));
    assert_eq!(
        owner.signal(&new_fence, Ok(())),
        Signal::Copied { bytes: 4 }
    );
    assert_eq!(replacement.lease.wait(), Ok(&source[1..5]));
}

#[test]
fn owner_shutdown_signals_pending_waiters_and_drains_source() {
    let source = source();
    let weak = Arc::downgrade(&source);
    let mut owner = HostTransfers::new(4);
    let admission = owner.request(key(), &source).unwrap();
    drop(source);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        assert!(admission.lease.poll().is_none());
        entered_tx.send(()).unwrap();
        done_tx.send(admission.lease.wait().map(|_| ())).unwrap();
    });
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    drop(owner);
    assert_eq!(
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        Err(CompletionError::OwnerDropped)
    );
    waiter.join().unwrap();
    assert!(weak.upgrade().is_none());
}
