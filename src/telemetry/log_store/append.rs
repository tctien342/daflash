//! Test-only frame encoding and accounting for one serialized writer.

use super::catalog::{Catalog, Charge, Identity, Retirement, Segment, VerifiedCurrent};
use std::sync::Arc;

#[cfg(all(test, unix))]
mod file;

const HEADER: usize = 12;
const MAX_FRAME: usize = 44;

struct Event {
    generation: u64,
    correlation: u64,
    monotonic_stamp: u64,
}

enum Record {
    Lifecycle(Event),
    Gap { event: Event, dropped: u64 },
}

struct Frame {
    bytes: [u8; MAX_FRAME],
    len: usize,
}

impl Frame {
    fn encode(record: Record) -> Self {
        let (kind, event, dropped) = match record {
            Record::Lifecycle(event) => (1_u16, event, None),
            Record::Gap { event, dropped } => (2, event, Some(dropped)),
        };
        let payload = if dropped.is_some() { 32_u32 } else { 24 };
        let mut bytes = [0; MAX_FRAME];
        bytes[..4].copy_from_slice(b"DFLG");
        bytes[4..6].copy_from_slice(&1_u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&kind.to_le_bytes());
        bytes[8..HEADER].copy_from_slice(&payload.to_le_bytes());
        bytes[12..20].copy_from_slice(&event.generation.to_le_bytes());
        bytes[20..28].copy_from_slice(&event.correlation.to_le_bytes());
        bytes[28..36].copy_from_slice(&event.monotonic_stamp.to_le_bytes());
        if let Some(dropped) = dropped {
            bytes[36..44].copy_from_slice(&dropped.to_le_bytes());
        }
        Self {
            bytes,
            len: HEADER + payload as usize,
        }
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

// Identity is private and retained while a ticket can be replayed.
struct Ticket(Arc<()>);

struct Admission {
    ticket: Ticket,
    base: Identity,
    segment: Segment,
    offset: u64,
    end: u64,
    frame: Frame,
}

#[derive(Debug, Eq, PartialEq)]
enum Refusal {
    Busy,
    Fenced,
    NoUsage,
    WrongActive,
    Torn,
    Capacity,
    Overflow,
    Stale,
    Ticket,
}

#[derive(Debug, Eq, PartialEq)]
enum Settled {
    Complete,
    Short,
    Unknown,
}

/// Only the simulated writer supplies a measured extent for the exact file.
struct Extent {
    base: Identity,
    segment: Segment,
    bytes: u64,
}

enum WriteOutcome {
    /// The entire frame was written; verify the resulting length separately.
    Complete(Extent),
    /// Known extent, but no complete-write acknowledgment.
    Incomplete(Extent),
    Unverified,
}

enum Phase {
    Ready,
    Reserved(Admission),
    Writing(Admission),
    Torn,
    Unknown,
}

/// State of the sole fixture writer for this inventory. No reset/recovery after
/// a torn or unknown outcome is implemented. A native, exclusive writer and
/// extent/identity verification would be required to use this protocol for I/O.
struct Writer {
    current: Catalog,
    active: Segment,
    cap: u64,
    phase: Phase,
}

impl Writer {
    fn new(current: &VerifiedCurrent<'_>, active: Segment, cap: u64) -> Self {
        Self {
            current: current.contents().clone(),
            active,
            cap,
            phase: Phase::Ready,
        }
    }

    fn charged_bytes(&self) -> Option<u64> {
        match self.phase {
            Phase::Writing(_) | Phase::Unknown => None,
            _ => self.current.charged_bytes(),
        }
    }

    fn reserve(&mut self, frame: Frame) -> Result<Ticket, Refusal> {
        match self.phase {
            Phase::Ready => {}
            Phase::Reserved(_) | Phase::Writing(_) => return Err(Refusal::Busy),
            Phase::Torn | Phase::Unknown => return Err(Refusal::Fenced),
        }
        let total = self.charged_bytes().ok_or(Refusal::NoUsage)?;
        let (offset, complete) = self
            .current
            .active_extent(self.active)
            .ok_or(Refusal::WrongActive)?;
        if complete != offset {
            return Err(Refusal::Torn);
        }
        let len = frame.bytes().len() as u64;
        if total.checked_add(len).ok_or(Refusal::Overflow)? > self.cap {
            return Err(Refusal::Capacity);
        }
        let end = offset.checked_add(len).ok_or(Refusal::Overflow)?;
        let ticket = Ticket(Arc::new(()));
        self.phase = Phase::Reserved(Admission {
            ticket: Ticket(Arc::clone(&ticket.0)),
            base: self.current.identity,
            segment: self.active,
            offset,
            end,
            frame,
        });
        Ok(ticket)
    }

    fn start(&mut self, ticket: &Ticket, fresh: &VerifiedCurrent<'_>) -> Result<&[u8], Refusal> {
        let Phase::Reserved(admission) = &self.phase else {
            return Err(Refusal::Ticket);
        };
        if !Arc::ptr_eq(&ticket.0, &admission.ticket.0) {
            return Err(Refusal::Ticket);
        }
        // The observation binds the generation, inventory, selected identity,
        // and active offset to the same basis used for the cap calculation.
        if fresh.contents() != &self.current {
            self.phase = Phase::Unknown;
            return Err(Refusal::Stale);
        }
        let Phase::Reserved(admission) = std::mem::replace(&mut self.phase, Phase::Ready) else {
            unreachable!("checked reserved admission")
        };
        self.phase = Phase::Writing(admission);
        match &self.phase {
            Phase::Writing(admission) => Ok(admission.frame.bytes()),
            _ => unreachable!("just installed write"),
        }
    }

    fn finish(&mut self, ticket: &Ticket, outcome: WriteOutcome) -> Result<Settled, Refusal> {
        let Phase::Writing(admission) = &self.phase else {
            return Err(Refusal::Ticket);
        };
        if !Arc::ptr_eq(&ticket.0, &admission.ticket.0) {
            return Err(Refusal::Ticket);
        }
        let (reported_complete, measured) = match outcome {
            WriteOutcome::Complete(extent) => (true, Some(extent)),
            WriteOutcome::Incomplete(extent) => (false, Some(extent)),
            WriteOutcome::Unverified => (false, None),
        };
        let Some(measured) = measured.filter(|m| {
            m.base == admission.base
                && m.segment == admission.segment
                && (admission.offset..=admission.end).contains(&m.bytes)
        }) else {
            self.phase = Phase::Unknown;
            return Ok(Settled::Unknown);
        };
        let complete = reported_complete && measured.bytes == admission.end;
        let entry = self
            .current
            .entries
            .iter_mut()
            .find(|entry| entry.segment == admission.segment)
            .expect("reservation was bound to the current active entry");
        entry.charge = Charge::Active {
            extent: measured.bytes,
            complete: if complete {
                measured.bytes
            } else {
                admission.offset
            },
        };
        self.phase = if complete { Phase::Ready } else { Phase::Torn };
        Ok(if complete {
            Settled::Complete
        } else {
            Settled::Short
        })
    }

    fn confirm_retirement(
        &mut self,
        retirement: &Retirement<'_>,
        selected: Option<&VerifiedCurrent<'_>>,
    ) -> Result<(), Refusal> {
        match self.phase {
            Phase::Ready | Phase::Reserved(_) => {}
            Phase::Writing(_) => return Err(Refusal::Busy),
            Phase::Torn | Phase::Unknown => return Err(Refusal::Fenced),
        }
        if !retirement.matches_base(&self.current)
            || retirement.confirmed_charge(selected).is_none()
        {
            return Err(Refusal::Stale);
        }
        self.current = selected.expect("confirmed observation").contents().clone();
        // Any reservation against the old generation is no longer usable.
        self.phase = Phase::Ready;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::log_store::catalog::{Entry, VerifiedAbsence};

    const BASE: Identity = Identity {
        store: 111,
        generation: 7,
    };
    const ACTIVE: Segment = Segment {
        root: 20,
        file: 22,
        ordinal: 3,
    };
    const PENDING: Segment = Segment {
        root: 10,
        file: 11,
        ordinal: 1,
    };

    fn inventory() -> Catalog {
        Catalog {
            identity: BASE,
            all_roots_verified: true,
            entries: vec![
                Entry {
                    segment: PENDING,
                    charge: Charge::DeletePending(72),
                },
                Entry {
                    segment: Segment {
                        root: 10,
                        file: 12,
                        ordinal: 2,
                    },
                    charge: Charge::Retained(300), // closed
                },
                Entry {
                    segment: ACTIVE,
                    charge: Charge::Active {
                        extent: 128,
                        complete: 128,
                    },
                },
                Entry {
                    segment: Segment {
                        root: 20,
                        file: 23,
                        ordinal: 4,
                    },
                    charge: Charge::Retained(24), // temporary
                },
            ],
        }
    }

    fn event() -> Event {
        Event {
            generation: 0x0807060504030201,
            correlation: 0x1817161514131211,
            monotonic_stamp: 0x2827262524232221,
        }
    }

    fn frame() -> Frame {
        Frame::encode(Record::Lifecycle(event()))
    }

    fn gap() -> Frame {
        Frame::encode(Record::Gap {
            event: event(),
            dropped: 0x3837363534333231,
        })
    }

    const FRAME: &[u8] = b"DFLG\x01\x00\x01\x00\x18\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x11\x12\x13\x14\x15\x16\x17\x18\x21\x22\x23\x24\x25\x26\x27\x28";
    const GAP: &[u8] = b"DFLG\x01\x00\x02\x00\x20\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x11\x12\x13\x14\x15\x16\x17\x18\x21\x22\x23\x24\x25\x26\x27\x28\x31\x32\x33\x34\x35\x36\x37\x38";

    #[test]
    fn versioned_frame_append_preserves_verified_byte_charge() {
        assert_eq!(FRAME.len(), 36);
        assert_eq!(GAP.len(), 44);
        assert_eq!(frame().bytes(), FRAME);
        assert_eq!(gap().bytes(), GAP);
        let base = inventory();
        let selected = VerifiedCurrent::fixture_observation(&base);
        exact_cap_and_one_use(&selected);
        retirement_only(&base, &selected);
        torn_or_unknown(&base, &selected);
        mismatched_and_overflow(&base, &selected);
    }

    fn exact_cap_and_one_use(selected: &VerifiedCurrent<'_>) {
        let mut writer = Writer::new(selected, ACTIVE, 560);
        assert_eq!(writer.charged_bytes(), Some(524));
        assert_eq!(writer.reserve(gap()).err(), Some(Refusal::Capacity));
        let ticket = writer.reserve(frame()).unwrap();
        assert_eq!(writer.charged_bytes(), Some(524));
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Busy));
        assert_eq!(
            writer.finish(&ticket, WriteOutcome::Unverified),
            Err(Refusal::Ticket)
        );
        let mut unrelated = selected.contents().clone();
        unrelated.identity.store = 222;
        let mut other = Writer::new(
            &VerifiedCurrent::fixture_observation(&unrelated),
            ACTIVE,
            560,
        );
        let foreign = other.reserve(frame()).unwrap();
        assert_eq!(writer.start(&foreign, selected), Err(Refusal::Ticket));
        assert_eq!(writer.start(&ticket, selected).unwrap(), FRAME);
        assert_eq!(writer.start(&ticket, selected), Err(Refusal::Ticket));
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Busy));
        assert_eq!(writer.charged_bytes(), None);
        assert_eq!(
            writer.finish(
                &ticket,
                WriteOutcome::Complete(Extent {
                    base: BASE,
                    segment: ACTIVE,
                    bytes: 164
                })
            ),
            Ok(Settled::Complete)
        );
        assert_eq!(writer.charged_bytes(), Some(560));
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Capacity));
        assert_eq!(
            writer.finish(&ticket, WriteOutcome::Unverified),
            Err(Refusal::Ticket)
        );
        assert_eq!(writer.start(&ticket, selected), Err(Refusal::Ticket));
    }

    fn retirement_only(base: &Catalog, selected: &VerifiedCurrent<'_>) {
        let mut writer = Writer::new(selected, ACTIVE, 560);
        let absence = VerifiedAbsence {
            base: BASE,
            segment: PENDING,
            charged_bytes: 72,
        };
        let retirement = Retirement::prepare(selected, absence).unwrap();
        assert_eq!(
            writer.confirm_retirement(&retirement, None),
            Err(Refusal::Stale)
        );
        let mut wrong = base.clone();
        wrong.identity.generation = 8;
        wrong.entries.remove(0);
        wrong.entries[0].segment.file = 99;
        assert_eq!(
            writer.confirm_retirement(
                &retirement,
                Some(&VerifiedCurrent::fixture_observation(&wrong))
            ),
            Err(Refusal::Stale)
        );
        assert_eq!(writer.charged_bytes(), Some(524));
        assert_eq!(writer.reserve(gap()).err(), Some(Refusal::Capacity));
        let old = writer.reserve(frame()).unwrap();
        let mut successor = base.clone();
        successor.identity.generation = 8;
        successor.entries.remove(0);
        assert_eq!(&successor, retirement.candidate());
        let confirmed = VerifiedCurrent::fixture_observation(&successor);
        writer
            .confirm_retirement(&retirement, Some(&confirmed))
            .unwrap();
        assert_eq!(writer.charged_bytes(), Some(452));
        assert_eq!(
            writer.confirm_retirement(&retirement, Some(&confirmed)),
            Err(Refusal::Stale)
        );
        assert_eq!(writer.charged_bytes(), Some(452));
        let next = writer.reserve(gap()).unwrap();
        assert_eq!(writer.start(&old, &confirmed), Err(Refusal::Ticket));
        assert_eq!(writer.start(&next, &confirmed).unwrap(), GAP);
        assert_eq!(
            writer.finish(
                &next,
                WriteOutcome::Complete(Extent {
                    base: successor.identity,
                    segment: ACTIVE,
                    bytes: 172
                })
            ),
            Ok(Settled::Complete)
        );
        assert_eq!(writer.charged_bytes(), Some(496));
    }

    fn torn_or_unknown(base: &Catalog, selected: &VerifiedCurrent<'_>) {
        let mut writer = Writer::new(selected, ACTIVE, 560);
        let short = writer.reserve(frame()).unwrap();
        writer.start(&short, selected).unwrap();
        assert_eq!(
            writer.finish(
                &short,
                WriteOutcome::Incomplete(Extent {
                    base: BASE,
                    segment: ACTIVE,
                    bytes: 140
                })
            ),
            Ok(Settled::Short)
        );
        assert_eq!(writer.current.active_extent(ACTIVE), Some((140, 128)));
        assert_eq!(writer.charged_bytes(), Some(536));
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Fenced));
        let mut torn = base.clone();
        torn.entries[2].charge = Charge::Active {
            extent: 140,
            complete: 128,
        };
        let mut writer = Writer::new(&VerifiedCurrent::fixture_observation(&torn), ACTIVE, 600);
        assert_eq!(writer.charged_bytes(), Some(536));
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Torn));
        let mut full_extent_without_ack = Writer::new(selected, ACTIVE, 600);
        let ticket = full_extent_without_ack.reserve(frame()).unwrap();
        full_extent_without_ack.start(&ticket, selected).unwrap();
        assert_eq!(
            full_extent_without_ack.finish(
                &ticket,
                WriteOutcome::Incomplete(Extent {
                    base: BASE,
                    segment: ACTIVE,
                    bytes: 164
                })
            ),
            Ok(Settled::Short)
        );
        assert_eq!(full_extent_without_ack.charged_bytes(), Some(560));
        assert_eq!(
            full_extent_without_ack.current.active_extent(ACTIVE),
            Some((164, 128))
        );
        assert_eq!(
            full_extent_without_ack.reserve(frame()).err(),
            Some(Refusal::Fenced)
        );
        for outcome in [
            WriteOutcome::Unverified,
            WriteOutcome::Complete(Extent {
                base: BASE,
                segment: PENDING,
                bytes: 164,
            }),
        ] {
            let mut writer = Writer::new(selected, ACTIVE, 560);
            let ticket = writer.reserve(frame()).unwrap();
            writer.start(&ticket, selected).unwrap();
            assert_eq!(writer.finish(&ticket, outcome), Ok(Settled::Unknown));
            assert_eq!(writer.charged_bytes(), None);
            assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Fenced));
            assert_eq!(writer.start(&ticket, selected), Err(Refusal::Ticket));
        }
    }

    fn mismatched_and_overflow(base: &Catalog, selected: &VerifiedCurrent<'_>) {
        let mut changed = base.clone();
        changed.entries[2].charge = Charge::Active {
            extent: 129,
            complete: 129,
        };
        let mut writer = Writer::new(selected, ACTIVE, 600);
        let ticket = writer.reserve(frame()).unwrap();
        assert_eq!(
            writer.start(&ticket, &VerifiedCurrent::fixture_observation(&changed)),
            Err(Refusal::Stale)
        );
        assert_eq!(writer.charged_bytes(), None);
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Fenced));
        changed.all_roots_verified = false;
        let mut writer = Writer::new(&VerifiedCurrent::fixture_observation(&changed), ACTIVE, 600);
        assert_eq!(writer.charged_bytes(), None);
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::NoUsage));
        let mut duplicate = base.clone();
        duplicate.entries.push(duplicate.entries[2].clone());
        let mut writer = Writer::new(
            &VerifiedCurrent::fixture_observation(&duplicate),
            ACTIVE,
            1000,
        );
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::NoUsage));
        let mut large = base.clone();
        large.entries[1].charge = Charge::Retained(u64::MAX - 224);
        let mut writer = Writer::new(
            &VerifiedCurrent::fixture_observation(&large),
            ACTIVE,
            u64::MAX,
        );
        assert_eq!(writer.charged_bytes(), Some(u64::MAX));
        assert_eq!(writer.reserve(frame()).err(), Some(Refusal::Overflow));
    }
}
