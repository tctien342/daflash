use super::{ChargedInput, Decision, Gate, Limits, OfferSeq, Probe, Reject, Retired};

impl<P> Gate<P> {
    fn offer<G>(
        &mut self,
        input: ChargedInput<P>,
        now: u64,
        revision: u64,
        probe: impl FnOnce(&P) -> Probe<G>,
    ) -> Decision<P, G> {
        self.offer_deferred(input, now, revision, &mut Retired(None), |p, _| probe(p))
    }

    fn advance<G>(
        &mut self,
        id: OfferSeq,
        now: u64,
        revision: u64,
        probe: impl FnOnce(&P) -> Probe<G>,
    ) -> Decision<P, G> {
        self.advance_deferred(id, now, revision, &mut Retired(None), |p, _| probe(p))
    }

    fn cancel(&mut self, id: OfferSeq) -> bool {
        self.cancel_deferred(id, &mut Retired(None))
    }

    fn close(&mut self) {
        self.close_deferred(&mut Retired(None));
    }
}
use Decision::{Granted, Rejected, Waiting};
use std::{cell::Cell, num::NonZeroU64};

fn limits(count: usize, bytes: usize) -> Limits {
    Limits {
        count,
        bytes,
        wait_ticks: NonZeroU64::new(5).unwrap(),
    }
}

fn input<P>(payload: P, bytes: usize) -> ChargedInput<P> {
    ChargedInput { payload, bytes }
}

fn waiting<P, G>(decision: Decision<P, G>) -> OfferSeq {
    let Waiting(id) = decision else {
        panic!("offer must wait")
    };
    id
}

fn no_slot<P>(_: &P) -> Probe<()> {
    Probe::NoSlot
}

fn must_not_probe<P>(_: &P) -> Probe<()> {
    panic!("barged or re-probed")
}

fn ledger<P>(gate: &Gate<P>) -> (usize, usize) {
    (gate.len(), gate.queued_bytes())
}

#[test]
fn waits_two_in_ingress_order_without_barging() {
    let mut gate = Gate::new(limits(2, 7));
    let available = Cell::new(4_u8);
    let probe = |_: &char| match available.get() {
        0 => Probe::NoSlot,
        n => {
            available.set(n - 1);
            Probe::Claim(())
        }
    };
    for p in ['A', 'B', 'C', 'D'] {
        assert_eq!(gate.offer(input(p, 1), 0, 0, probe), Granted(p, ()));
    }
    let Waiting(e) = gate.offer(input('E', 3), 1, 0, probe) else {
        panic!("E must wait; immediate refusal is the red baseline");
    };
    let f = waiting(gate.offer(input('F', 4), 1, 0, must_not_probe));
    assert_eq!(available.get(), 0);
    assert_eq!(ledger(&gate), (2, 7));
    assert_eq!(
        gate.offer(input('G', 1), 1, 0, must_not_probe),
        Rejected(Reject::QueueFull),
    );

    available.set(1);
    assert_eq!(gate.advance(f, 2, 1, must_not_probe), Waiting(f));
    assert_eq!(
        gate.offer(input('H', 1), 2, 1, must_not_probe),
        Rejected(Reject::QueueFull),
    );
    assert_eq!(ledger(&gate), (2, 7)); // Both waiters still live at E's claim.
    assert_eq!(gate.advance(e, 2, 1, probe), Granted('E', ()));
    assert_eq!(ledger(&gate), (1, 4));
    // There is now room in the pending queue and a second release. H still
    // has to link behind F rather than spend the free slot.
    available.set(1);
    let h = waiting(gate.offer(input('H', 1), 3, 2, must_not_probe));
    assert_eq!(
        gate.advance(e, 3, 2, must_not_probe),
        Rejected(Reject::Gone)
    );
    assert_eq!(gate.advance(h, 3, 2, must_not_probe), Waiting(h));
    assert_eq!(gate.advance(f, 3, 2, probe), Granted('F', ()));
    assert_eq!(
        gate.advance(f, 3, 2, must_not_probe),
        Rejected(Reject::Gone)
    );
    assert!(gate.cancel(h));
    assert_eq!(ledger(&gate), (0, 0));
    assert_eq!(available.get(), 0);
}

#[test]
fn count_bytes_and_disabled_are_independent() {
    for (count, bytes) in [(2, 6), (1, 7)] {
        let mut gate = Gate::new(limits(count, bytes));
        let e = waiting(gate.offer(input('E', 3), 0, 0, no_slot));
        assert_eq!(
            gate.offer(input('F', 4), 0, 0, must_not_probe),
            Rejected(Reject::QueueFull),
        );
        assert_eq!(ledger(&gate), (1, 3));
        assert!(gate.cancel(e));
        assert_eq!(ledger(&gate), (0, 0));
        // Bq applies only to pending input, not a directly granted request.
        assert_eq!(
            gate.offer(input('G', bytes + 1), 0, 1, |_| Probe::Claim(9)),
            Granted('G', 9),
        );
        assert_eq!(
            gate.offer(input('H', bytes + 1), 0, 1, no_slot),
            Rejected(Reject::QueueFull),
        );
        assert_eq!(ledger(&gate), (0, 0));
    }

    let mut disabled = Gate::new(limits(0, 0));
    assert_eq!(
        disabled.offer(input('E', usize::MAX), u64::MAX, 0, no_slot),
        Rejected(Reject::ImmediateFull),
    );
    assert_eq!(
        disabled.offer(input('F', 1), u64::MAX, 0, |_| Probe::<()>::ByteBusy),
        Rejected(Reject::ByteBusy),
    );
    assert_eq!(
        disabled.offer(input('G', 1), u64::MAX, 0, |_| Probe::Claim(9)),
        Granted('G', 9),
    );
    assert_eq!(ledger(&disabled), (0, 0));
    assert_eq!(disabled.drain_expired().next(), None);

    let mut huge = Gate::new(limits(2, usize::MAX));
    let e = waiting(huge.offer(input('E', usize::MAX), 0, 0, no_slot));
    assert_eq!(
        huge.offer(input('F', 1), 0, 0, must_not_probe),
        Rejected(Reject::QueueFull),
    );
    assert_eq!(ledger(&huge), (1, usize::MAX));
    assert!(huge.cancel(e));
    assert_eq!(ledger(&huge), (0, 0));
}

#[test]
fn retire_exact_id_on_cancel_expiry_or_close() {
    for (advance_at, expected) in [
        (4, Granted('E', ())),
        (5, Rejected(Reject::Expired)),
        (6, Rejected(Reject::Expired)),
    ] {
        let mut gate = Gate::new(limits(1, 1));
        let e = waiting(gate.offer(input('E', 1), 0, 0, no_slot));
        let calls = Cell::new(0);
        assert_eq!(
            gate.advance(e, advance_at, 1, |_| {
                calls.set(calls.get() + 1);
                Probe::Claim(())
            }),
            expected
        );
        assert_eq!(calls.get(), usize::from(advance_at == 4));
        assert_eq!(gate.drain_expired().next(), None); // Direct reason delivered only once.
        assert_eq!(
            gate.advance(e, advance_at, 1, must_not_probe),
            Rejected(Reject::Gone)
        );
        assert_eq!(ledger(&gate), (0, 0));
    }

    let mut gate = Gate::new(limits(3, 12));
    let e = waiting(gate.offer(input('E', 3), 0, 0, no_slot));
    let f = waiting(gate.offer(input('F', 4), 1, 0, must_not_probe));
    let g = waiting(gate.offer(input('G', 5), 2, 0, must_not_probe));
    assert!(gate.cancel(f)); // Cancel a follower without changing order.
    assert!(!gate.cancel(f));
    assert_eq!(ledger(&gate), (2, 8));
    // E never calls advance; G's decision at E's deadline retires E and
    // takes the newly reusable slot, including when E and G saw revision 0.
    assert_eq!(gate.advance(g, 5, 1, |_| Probe::Claim(8)), Granted('G', 8));
    assert!(gate.drain_expired().eq([e]));
    assert_eq!(gate.drain_expired().next(), None);
    assert_eq!(ledger(&gate), (0, 0));
    let h = waiting(gate.offer(input('H', 4), 5, 1, no_slot));
    let i = waiting(gate.offer(input('I', 7), 5, 1, must_not_probe));
    assert!(!gate.cancel(e));
    assert_eq!(
        gate.advance(e, 5, 1, must_not_probe),
        Rejected(Reject::Gone)
    );
    assert_eq!(gate.advance(i, 6, 2, must_not_probe), Waiting(i));
    gate.close();
    gate.close();
    assert_eq!(ledger(&gate), (0, 0));
    assert!(!gate.cancel(h));
    assert_eq!(
        gate.advance(i, 6, 2, must_not_probe),
        Rejected(Reject::Stopped)
    );
    assert_eq!(
        gate.offer(input('J', 1), 6, 2, must_not_probe),
        Rejected(Reject::Stopped)
    );
}

#[test]
fn retries_only_after_capacity_or_head_change() {
    let mut gate = Gate::new(limits(2, 2));
    let polls = Cell::new(0);
    let outcome = Cell::new(0);
    let probe = |_: &char| {
        polls.set(polls.get() + 1);
        match outcome.get() {
            0 => Probe::NoSlot,
            1 => Probe::ByteBusy,
            _ => Probe::Claim(()),
        }
    };
    let e = waiting(gate.offer(input('E', 1), 0, 0, probe));
    let f = waiting(gate.offer(input('F', 1), 0, 0, probe));
    for _ in 0..2 {
        assert_eq!(gate.advance(e, 1, 0, probe), Waiting(e));
        assert_eq!(gate.advance(f, 1, 0, probe), Waiting(f));
    }
    assert_eq!(polls.get(), 1, "duplicate revision must not probe");
    assert_eq!(gate.advance(e, 2, 1, probe), Waiting(e));
    assert_eq!(gate.advance(e, 2, 1, probe), Waiting(e));
    assert_eq!(gate.advance(e, 2, 0, probe), Waiting(e));
    assert_eq!(polls.get(), 2);
    outcome.set(1);
    assert_eq!(gate.advance(e, 3, 2, probe), Rejected(Reject::ByteBusy));
    assert_eq!(polls.get(), 3);
    assert_eq!(ledger(&gate), (1, 1));
    outcome.set(2);
    assert_eq!(gate.advance(f, 3, 2, probe), Granted('F', ()));
    assert_eq!(polls.get(), 4);
    assert_eq!(ledger(&gate), (0, 0));

    // A final representable revision does not wrap to 0. Expiry still runs
    // when all later hints are stale.
    outcome.set(0);
    let g = waiting(gate.offer(input('G', 1), 4, u64::MAX, probe));
    assert_eq!(gate.advance(g, 8, 0, must_not_probe), Waiting(g));
    assert_eq!(
        gate.advance(g, 9, u64::MAX, must_not_probe),
        Rejected(Reject::Expired),
    );
    assert_eq!(polls.get(), 5);
    assert_eq!(ledger(&gate), (0, 0));
}

#[test]
fn sequence_and_clock_exhaustion_fail_before_probe_or_charge() {
    let mut gate = Gate::new(limits(2, 2));
    gate.last_id = u64::MAX - 1;
    let last = waiting(gate.offer(input('E', 1), 10, 0, no_slot));
    assert_eq!(last, OfferSeq(u64::MAX));
    assert_eq!(
        gate.offer(input('F', 1), 10, 1, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    assert_eq!(
        gate.advance(last, 9, 1, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    assert_eq!(ledger(&gate), (1, 1));
    assert_eq!(
        gate.advance(last, 11, 1, |_| Probe::Claim(())),
        Granted('E', ())
    );
    assert_eq!(
        gate.offer(input('G', 1), 11, 1, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    assert_eq!(ledger(&gate), (0, 0));
    assert_eq!(gate.drain_expired().next(), None);

    let mut gate = Gate::new(limits(1, 1));
    let e = waiting(gate.offer(input('E', 1), u64::MAX - 5, 0, no_slot));
    assert_eq!(
        gate.offer(input('F', 1), u64::MAX - 6, 1, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    assert_eq!(
        gate.offer(input('F', 1), u64::MAX - 4, 1, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    assert_eq!(ledger(&gate), (1, 1));
    assert_eq!(
        gate.advance(e, u64::MAX, 1, must_not_probe),
        Rejected(Reject::Expired),
    );
    assert_eq!(ledger(&gate), (0, 0));
}

#[test]
fn opportunistic_expiry_effects_are_bounded_and_not_overwritten() {
    let mut gate = Gate::new(limits(2, 2));
    let e = waiting(gate.offer(input('E', 1), 0, 0, no_slot));
    let f = waiting(gate.offer(input('F', 1), 0, 0, must_not_probe));
    // A late producer retires both tied offers and reuses the freed input
    // budget in the same transition, while retaining Q ID-only effects.
    let g = waiting(gate.offer(input('G', 2), 5, 1, no_slot));
    assert_eq!(ledger(&gate), (1, 2));
    assert_eq!(
        gate.offer(input('H', 1), 6, 1, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    {
        let mut effects = gate.drain_expired();
        assert_eq!(effects.next(), Some(e));
    } // Dropping a partially consumed iterator does not discard F's effect.
    assert_eq!(
        gate.advance(g, 6, 2, must_not_probe),
        Rejected(Reject::Unavailable),
    );
    assert_eq!(ledger(&gate), (1, 2));
    assert!(gate.drain_expired().eq([f]));
    assert_eq!(gate.drain_expired().next(), None);
    for expired in [e, f] {
        assert!(!gate.cancel(expired));
        assert_eq!(
            gate.advance(expired, 6, 2, must_not_probe),
            Rejected(Reject::Gone),
        );
    }
    assert_eq!(ledger(&gate), (1, 2));
    assert_eq!(
        gate.advance(g, 6, 2, |_| Probe::Claim(())),
        Granted('G', ()),
    );
    assert_eq!(ledger(&gate), (0, 0));

    let e = waiting(gate.offer(input('E', 2), 7, 2, no_slot));
    let f = waiting(gate.offer(input('F', 2), 12, 2, no_slot));
    assert_eq!(ledger(&gate), (1, 2));
    assert!(gate.drain_expired().eq([e]));
    assert!(gate.cancel(f));
    assert_eq!(ledger(&gate), (0, 0));
}

#[test]
fn drop_and_refund_once_without_touching_other_payloads() {
    struct CountDrop<'a>(&'a Cell<usize>);
    impl Drop for CountDrop<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    let (drops_e, drops_f, drops_g, drops_h) =
        (Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0));
    let mut gate = Gate::new(limits(2, 7));
    let e = waiting(gate.offer(input(CountDrop(&drops_e), 3), 0, 0, no_slot));
    let f = waiting(gate.offer(input(CountDrop(&drops_f), 4), 1, 0, must_not_probe));
    assert!(matches!(
        gate.offer(input(CountDrop(&drops_g), 1), 1, 0, must_not_probe),
        Rejected(Reject::QueueFull),
    ));
    assert_eq!((drops_e.get(), drops_f.get(), drops_g.get()), (0, 0, 1));
    assert_eq!(ledger(&gate), (2, 7));

    // Cancel is recorded before the release/retry at E's exact deadline.
    assert!(gate.cancel(e));
    assert!(!gate.cancel(e));
    assert!(matches!(
        gate.advance(e, 5, 1, must_not_probe),
        Rejected(Reject::Gone)
    ));
    assert_eq!((drops_e.get(), drops_f.get(), drops_g.get()), (1, 0, 1));
    assert_eq!(ledger(&gate), (1, 4));
    assert!(matches!(
        gate.advance(f, 5, 1, |_| Probe::<()>::Unavailable),
        Rejected(Reject::Unavailable),
    ));
    assert!(matches!(
        gate.advance(f, 5, 1, must_not_probe),
        Rejected(Reject::Gone)
    ));
    assert_eq!((drops_e.get(), drops_f.get(), drops_g.get()), (1, 1, 1));
    assert_eq!(ledger(&gate), (0, 0));

    let h = waiting(gate.offer(input(CountDrop(&drops_h), 7), 5, 1, no_slot));
    let Granted(payload, ()) = gate.advance(h, 5, 2, |_| Probe::Claim(())) else {
        panic!("the surviving grant must transfer its input");
    };
    assert_eq!(drops_h.get(), 0);
    assert_eq!(ledger(&gate), (0, 0));
    drop(payload);
    assert_eq!(drops_h.get(), 1);

    let h = waiting(gate.offer(input(CountDrop(&drops_h), 7), 5, 2, no_slot));
    assert!(matches!(
        gate.advance(h, 10, 3, must_not_probe),
        Rejected(Reject::Expired),
    ));
    assert_eq!(drops_h.get(), 2);
    assert_eq!(ledger(&gate), (0, 0));

    let stale = waiting(gate.offer(input(CountDrop(&drops_h), 7), 10, 3, no_slot));
    let _ = waiting(gate.offer(input(CountDrop(&drops_h), 7), 15, 3, no_slot));
    assert_eq!(drops_h.get(), 3); // Not held until the expiry ID is delivered.
    assert_eq!(ledger(&gate), (1, 7));
    assert!(gate.drain_expired().eq([stale]));
    assert!(!gate.cancel(stale));
    assert_eq!(drops_h.get(), 3);
    assert_eq!(ledger(&gate), (1, 7));

    gate.close();
    assert_eq!(drops_h.get(), 4);
    assert_eq!(ledger(&gate), (0, 0));
    drop(gate);
    assert_eq!(drops_h.get(), 4);
}
