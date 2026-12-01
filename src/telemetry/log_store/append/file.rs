//! One descriptor-local append witness. No production file authority.

mod reopen;

use super::{
    Admission, Catalog, Charge, Event, Extent, Frame, Identity, Phase, Record, Refusal, Segment,
    Settled, Ticket, VerifiedCurrent, WriteOutcome, Writer,
};
use crate::telemetry::log_store::catalog::Entry;
use std::fs::{self, DirBuilder, File, Metadata, OpenOptions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const BASE: Identity = Identity {
    store: 1,
    generation: 7,
};

struct PrivateDir(PathBuf);

impl PrivateDir {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("daflash-append-{}-{id}", std::process::id()));
            match DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        // This directory was privately and exclusively created for the test.
        let _ = fs::remove_dir_all(&self.0);
    }
}

enum Submission {
    Frame,
    Prefix(usize),
    WithholdAck,
}

struct BoundFile {
    file: File,
    segment: Segment,
    calls: usize,
}

impl BoundFile {
    fn create(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(false)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        let metadata = file.metadata()?;
        let segment = Self::identity(&metadata)
            .filter(|_| metadata.len() == 0)
            .ok_or(io::Error::other("expected a new empty regular file"))?;
        Ok(Self {
            file,
            segment,
            calls: 0,
        })
    }

    fn identity(metadata: &Metadata) -> Option<Segment> {
        // For this fixture alone, encode the descriptor's device/inode in
        // the catalog identity. This is not native root or ownership proof.
        metadata.is_file().then(|| Segment {
            root: metadata.dev(),
            file: u128::from(metadata.ino()),
            ordinal: 1,
        })
    }

    fn submit(
        &mut self,
        writer: &mut Writer,
        ticket: &Ticket,
        fresh: &VerifiedCurrent<'_>,
        submission: Submission,
    ) -> Result<Settled, Refusal> {
        writer.start(ticket, fresh)?;
        let Phase::Writing(admission) = &writer.phase else {
            unreachable!("successful start installs the writing phase")
        };
        let outcome = self.write_once(admission, submission);
        writer.finish(ticket, outcome)
    }

    fn write_once(&mut self, admission: &Admission, submission: Submission) -> WriteOutcome {
        let frame = admission.frame.bytes();
        let (bytes, retain_ack) = match submission {
            Submission::Frame => (frame, true),
            Submission::Prefix(n) if (1..frame.len()).contains(&n) => (&frame[..n], false),
            Submission::Prefix(_) => return WriteOutcome::Unverified,
            Submission::WithholdAck => (frame, false),
        };
        let Ok(before) = self.file.metadata() else {
            return WriteOutcome::Unverified;
        };
        if Self::identity(&before) != Some(self.segment)
            || admission.segment != self.segment
            || before.len() != admission.offset
        {
            return WriteOutcome::Unverified;
        }
        // The private fixture has no competing writable handle to this inode.
        // This check and the positional write are not one atomic operation.
        self.calls += 1;
        let Ok(written) = self.file.write_at(bytes, admission.offset) else {
            return WriteOutcome::Unverified;
        };
        let Ok(after) = self.file.metadata() else {
            return WriteOutcome::Unverified;
        };
        if Self::identity(&after) != Some(self.segment)
            || written > bytes.len()
            || admission.offset.checked_add(written as u64) != Some(after.len())
        {
            return WriteOutcome::Unverified;
        }
        let extent = Extent {
            base: admission.base,
            segment: self.segment,
            bytes: after.len(),
        };
        if retain_ack && written == frame.len() {
            WriteOutcome::Complete(extent)
        } else {
            WriteOutcome::Incomplete(extent)
        }
    }
}

fn observed(segment: Segment, bytes: u64) -> Catalog {
    Catalog {
        identity: BASE,
        all_roots_verified: true,
        entries: vec![Entry {
            segment,
            charge: Charge::Active {
                extent: bytes,
                complete: bytes,
            },
        }],
    }
}

fn frame(gap: bool) -> Frame {
    let event = Event {
        generation: 1,
        correlation: 2,
        monotonic_stamp: 3,
    };
    Frame::encode(if gap {
        Record::Gap { event, dropped: 4 }
    } else {
        Record::Lifecycle(event)
    })
}

// Independent literal wire bytes, not a call to Frame::encode for the oracle.
const LIFECYCLE: &[u8] = b"DFLG\x01\x00\x01\x00\x18\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00";
const GAP: &[u8] = b"DFLG\x01\x00\x02\x00\x20\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00";

#[test]
fn descriptor_local_append_respects_ticket_and_fence() {
    assert_eq!((LIFECYCLE.len(), GAP.len()), (36, 44));
    exact_then_rename();
    incomplete(Submission::Prefix(12), 12);
    incomplete(Submission::WithholdAck, 36);
    reject_unbound_identity_or_offset();
}

fn exact_then_rename() {
    let dir = PrivateDir::new().unwrap();
    let original = dir.path("active");
    let renamed = dir.path("renamed-active");
    let mut file = BoundFile::create(&original).unwrap();
    let initial = observed(file.segment, 0);
    let fresh = VerifiedCurrent::fixture_observation(&initial);

    // The selected file really exists, but an over-cap writer never gets a
    // ticket or calls write_at on it.
    {
        let mut capped = Writer::new(&fresh, file.segment, 35);
        assert_eq!(capped.reserve(frame(false)).err(), Some(Refusal::Capacity));
        assert_eq!(file.calls, 0);
        assert_eq!(file.file.metadata().unwrap().len(), 0);
    }

    let mut writer = Writer::new(&fresh, file.segment, 80);
    let first = writer.reserve(frame(false)).unwrap();
    assert_eq!(
        file.submit(&mut writer, &first, &fresh, Submission::Frame),
        Ok(Settled::Complete)
    );
    assert_eq!(file.calls, 1);
    assert_eq!(writer.charged_bytes(), Some(36));
    assert_eq!(fs::read(&original).unwrap(), LIFECYCLE);

    let next = writer.reserve(frame(true)).unwrap();
    let fresh_catalog = observed(file.segment, 36);
    let fresh = VerifiedCurrent::fixture_observation(&fresh_catalog);
    assert!(!renamed.exists());
    fs::rename(&original, &renamed).unwrap();
    let sentinel = [b'X'; 36]; // Same extent, different identity.
    {
        use std::io::Write;
        let mut replacement = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&original)
            .unwrap();
        assert_ne!(
            BoundFile::identity(&replacement.metadata().unwrap()),
            Some(file.segment)
        );
        replacement.write_all(&sentinel).unwrap();
    }
    assert_eq!(
        file.submit(&mut writer, &next, &fresh, Submission::Frame),
        Ok(Settled::Complete)
    );
    assert_eq!(file.calls, 2);
    assert_eq!(writer.charged_bytes(), Some(80));
    assert_eq!(file.file.metadata().unwrap().len(), 80);
    assert_eq!(fs::read(&renamed).unwrap(), [LIFECYCLE, GAP].concat());
    assert_eq!(fs::read(&original).unwrap(), sentinel);
    assert_eq!(writer.reserve(frame(false)).err(), Some(Refusal::Capacity));
    assert_eq!(file.calls, 2);
}

fn incomplete(submission: Submission, extent: u64) {
    let dir = PrivateDir::new().unwrap();
    let path = dir.path("active");
    let mut file = BoundFile::create(&path).unwrap();
    let selected = observed(file.segment, 0);
    let fresh = VerifiedCurrent::fixture_observation(&selected);
    let mut writer = Writer::new(&fresh, file.segment, 100);
    let ticket = writer.reserve(frame(false)).unwrap();
    assert_eq!(
        file.submit(&mut writer, &ticket, &fresh, submission),
        Ok(Settled::Short)
    );
    assert_eq!(file.calls, 1);
    assert_eq!(file.file.metadata().unwrap().len(), extent);
    assert_eq!(fs::read(&path).unwrap(), LIFECYCLE[..extent as usize]);
    assert_eq!(writer.charged_bytes(), Some(extent));
    assert_eq!(
        writer.current.active_extent(file.segment),
        Some((extent, 0))
    );
    assert_eq!(writer.reserve(frame(false)).err(), Some(Refusal::Fenced));
    assert_eq!(
        file.submit(&mut writer, &ticket, &fresh, Submission::Frame),
        Err(Refusal::Ticket)
    );
    assert_eq!(file.calls, 1);
}

fn reject_unbound_identity_or_offset() {
    let dir = PrivateDir::new().unwrap();
    let path = dir.path("active");
    let mut file = BoundFile::create(&path).unwrap();
    let foreign = Segment {
        file: file.segment.file ^ 1,
        ..file.segment
    };
    for (segment, claimed_offset) in [(foreign, 0), (file.segment, 1)] {
        let selected = observed(segment, claimed_offset);
        let fresh = VerifiedCurrent::fixture_observation(&selected);
        let mut writer = Writer::new(&fresh, segment, 100);
        let ticket = writer.reserve(frame(false)).unwrap();
        assert_eq!(
            file.submit(&mut writer, &ticket, &fresh, Submission::Frame),
            Ok(Settled::Unknown)
        );
        assert_eq!(file.calls, 0);
        assert_eq!(file.file.metadata().unwrap().len(), 0);
        assert_eq!(writer.charged_bytes(), None);
        assert_eq!(writer.reserve(frame(false)).err(), Some(Refusal::Fenced));
    }
    assert_eq!(fs::read(&path).unwrap(), b"");
}
