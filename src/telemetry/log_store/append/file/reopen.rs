//! Read-only inspection of an old Active file with an in-process identity anchor.

use super::super::{Charge, Segment, Settled, VerifiedCurrent, Writer};
use super::{BASE, BoundFile, GAP, LIFECYCLE, PrivateDir, Submission, frame, observed};
use std::fs::{self, File, Metadata, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, symlink};

const MAX_READ: usize = 128;

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Io(io::ErrorKind),
    Root,
    Symlink,
    NotRegular,
    ExtraLink,
    WrongSegment,
    Changed,
    Budget,
    InvalidFrame,
}

impl From<io::Error> for Refusal {
    fn from(err: io::Error) -> Self {
        if err.raw_os_error() == Some(libc::ELOOP) {
            Self::Symlink
        } else {
            Self::Io(err.kind())
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Extent {
    bytes: u64,
    complete_prefix: u64,
}

struct Handoff {
    root: File,
    root_identity: (u64, u64),
    anchor: File,
    segment: Segment,
}

impl Handoff {
    // The caller owns a freshly created private namespace and consumes the
    // only writable descriptor. No other code can mutate the inode afterward.
    fn from_writer(dir: &PrivateDir, writer: BoundFile) -> Result<Self, Refusal> {
        let root = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&dir.0)?;
        let root_meta = root.metadata()?;
        let segment = writer.segment;
        if !root_meta.is_dir() || root_meta.dev() != segment.root {
            return Err(Refusal::Root);
        }
        let written_extent = check_file(&writer.file.metadata()?, segment)?;
        let anchor = open_active(&root)?;
        if check_file(&anchor.metadata()?, segment)? != written_extent {
            return Err(Refusal::Changed);
        }
        drop(writer);
        Ok(Self {
            root,
            root_identity: (root_meta.dev(), root_meta.ino()),
            anchor,
            segment,
        })
    }

    fn check_root(&self) -> Result<(), Refusal> {
        let metadata = self.root.metadata()?;
        if !metadata.is_dir() || (metadata.dev(), metadata.ino()) != self.root_identity {
            return Err(Refusal::Root);
        }
        Ok(())
    }

    fn open(&self) -> Result<Inspection<'_>, Refusal> {
        self.check_root()?;
        let file = open_active(&self.root)?;
        let extent = check_file(&file.metadata()?, self.segment)?;
        if check_file(&self.anchor.metadata()?, self.segment)? != extent {
            return Err(Refusal::Changed);
        }
        Ok(Inspection {
            handoff: self,
            file,
            extent,
        })
    }

    fn inspect(&self, budget: usize) -> Result<Extent, Refusal> {
        self.open()?.scan(budget)?.finish()
    }
}

// PLE Backing::reopen_at validates a PLE footer; the fixture needs only the
// same single-basename open discipline, not that format or a generic helper.
fn open_active(root: &File) -> io::Result<File> {
    // SAFETY: root is live, the name is a fixed NUL-terminated basename,
    // and the flags do not create an object or require a variadic mode.
    let fd = unsafe {
        libc::openat(
            root.as_raw_fd(),
            c"active".as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful openat returned a new descriptor owned by this call.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn check_file(metadata: &Metadata, expected: Segment) -> Result<u64, Refusal> {
    if !metadata.is_file() {
        return Err(Refusal::NotRegular);
    }
    if BoundFile::identity(metadata) != Some(expected) {
        return Err(Refusal::WrongSegment);
    }
    if metadata.nlink() != 1 {
        return Err(Refusal::ExtraLink);
    }
    Ok(metadata.len())
}

struct Inspection<'a> {
    handoff: &'a Handoff,
    file: File,
    extent: u64,
}

struct Scanned<'a> {
    opened: Inspection<'a>,
    complete_prefix: u64,
}

impl<'a> Inspection<'a> {
    fn scan(self, budget: usize) -> Result<Scanned<'a>, Refusal> {
        let mut data = [0; MAX_READ];
        let limit = budget.min(data.len());
        let mut end = 0;
        // Reaching the budget with no room for an EOF probe is not proof of a
        // tail, even when the last read reached the sampled st_size.
        while end < limit {
            let got = self.file.read_at(&mut data[end..limit], end as u64)?;
            if got == 0 {
                if end as u64 != self.extent {
                    return Err(Refusal::Changed);
                }
                return Ok(Scanned {
                    opened: self,
                    complete_prefix: complete_prefix(&data[..end])?,
                });
            }
            end += got;
        }
        Err(Refusal::Budget)
    }
}

impl Scanned<'_> {
    fn finish(self) -> Result<Extent, Refusal> {
        let opened = self.opened;
        opened.handoff.check_root()?;
        for file in [&opened.file, &opened.handoff.anchor] {
            if check_file(&file.metadata()?, opened.handoff.segment)? != opened.extent {
                return Err(Refusal::Changed);
            }
        }
        Ok(Extent {
            bytes: opened.extent,
            complete_prefix: self.complete_prefix,
        })
    }
}

fn complete_prefix(data: &[u8]) -> Result<u64, Refusal> {
    let mut at = 0;
    while at < data.len() {
        let tail = &data[at..];
        if tail.len() < 12 {
            let prefix = LIFECYCLE[..12].starts_with(tail) || GAP[..12].starts_with(tail);
            return if prefix {
                Ok(at as u64)
            } else {
                Err(Refusal::InvalidFrame)
            };
        }
        let expected = match &tail[4..8] {
            [1, 0, 1, 0] => 24,
            [1, 0, 2, 0] => 32,
            _ => return Err(Refusal::InvalidFrame),
        };
        if &tail[..4] != b"DFLG" || u32::from_le_bytes(tail[8..12].try_into().unwrap()) != expected
        {
            return Err(Refusal::InvalidFrame);
        }
        let len = 12 + expected as usize;
        if tail.len() < len {
            return Ok(at as u64);
        }
        at += len;
    }
    Ok(at as u64)
}

#[test]
fn old_active_reopen_measures_only_the_bound_inode() {
    assert_eq!(complete_prefix(&LIFECYCLE[..6]), Ok(0));
    assert_eq!(complete_prefix(b"DX"), Err(Refusal::InvalidFrame));
    let dir = PrivateDir::new().unwrap();
    let active = dir.path("active");
    let saved = dir.path("saved");
    let link = dir.path("second-link");
    let mut writer = BoundFile::create(&active).unwrap();

    // Materialize the existing witness's literal image via its writer. No
    // parser/inspection output can mint a selected catalog observation.
    let mut catalog = observed(writer.segment, 0);
    let mut accounting = Writer::new(
        &VerifiedCurrent::fixture_observation(&catalog),
        writer.segment,
        128,
    );
    for (gap, submission, result) in [
        (false, Submission::Frame, Settled::Complete),
        (true, Submission::Frame, Settled::Complete),
        (false, Submission::Prefix(12), Settled::Short),
    ] {
        let ticket = accounting.reserve(frame(gap)).unwrap();
        let current = VerifiedCurrent::fixture_observation(&catalog);
        assert_eq!(
            writer.submit(&mut accounting, &ticket, &current, submission),
            Ok(result)
        );
        catalog = accounting.current.clone();
    }
    let image = [LIFECYCLE, GAP, &LIFECYCLE[..12]].concat();
    assert_eq!(fs::read(&active).unwrap(), image);
    assert_eq!(accounting.charged_bytes(), Some(92));
    let handoff = Handoff::from_writer(&dir, writer).unwrap();

    assert_eq!(handoff.inspect(80), Err(Refusal::Budget));
    assert_eq!(handoff.inspect(92), Err(Refusal::Budget));
    assert_eq!(
        handoff.inspect(93),
        Ok(Extent {
            bytes: 92,
            complete_prefix: 80
        })
    );
    let inspection = handoff.inspect(MAX_READ).unwrap();
    assert_eq!(catalog.identity, BASE);
    assert_eq!(
        catalog.entries[0].charge,
        Charge::Active {
            extent: inspection.bytes,
            complete: inspection.complete_prefix
        }
    );
    assert_eq!(catalog.charged_bytes(), Some(92));

    fs::rename(&active, &saved).unwrap();
    assert_eq!(
        handoff.inspect(MAX_READ),
        Err(Refusal::Io(io::ErrorKind::NotFound))
    );
    {
        use std::io::Write;
        let mut substitute = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&active)
            .unwrap();
        substitute.write_all(&[b'X'; 92]).unwrap();
    }
    assert_eq!(handoff.inspect(MAX_READ), Err(Refusal::WrongSegment));
    assert_eq!(fs::read(&active).unwrap(), [b'X'; 92]);
    fs::remove_file(&active).unwrap();

    symlink("saved", &active).unwrap();
    assert_eq!(handoff.inspect(MAX_READ), Err(Refusal::Symlink));
    fs::remove_file(&active).unwrap();

    // SAFETY: root is a live private directory, the basename is a fixed C
    // string, and only this test owns its names. Nonblocking reopen must not
    // wait for a FIFO writer before rejecting it as not regular.
    assert_eq!(
        unsafe { libc::mkfifoat(handoff.root.as_raw_fd(), c"active".as_ptr(), 0o600) },
        0
    );
    assert_eq!(handoff.inspect(MAX_READ), Err(Refusal::NotRegular));
    fs::remove_file(&active).unwrap();
    fs::rename(&saved, &active).unwrap();

    fs::hard_link(&active, &link).unwrap();
    assert_eq!(handoff.inspect(MAX_READ), Err(Refusal::ExtraLink));
    fs::remove_file(&link).unwrap();

    let scanned = handoff.open().unwrap().scan(MAX_READ).unwrap();
    // Fault injected by the fixture, not a simultaneous writable owner.
    // Prove a link still present at the final check invalidates the sample.
    fs::hard_link(&active, &link).unwrap();
    assert_eq!(scanned.finish(), Err(Refusal::ExtraLink));
    fs::remove_file(&link).unwrap();

    assert_eq!(
        handoff.inspect(MAX_READ),
        Ok(Extent {
            bytes: 92,
            complete_prefix: 80
        })
    );
    assert_eq!(fs::read(&active).unwrap(), image);
}
