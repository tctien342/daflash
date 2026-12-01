use super::{positional::*, range::*};

use std::{
    cell::Cell,
    fs::{self, File},
    io,
    os::unix::fs::DirBuilderExt,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{demand_map::*, file::FileTransport};

#[repr(align(128))]
struct Aligned([u8; 128]);

struct Attempt(Path, u64, usize, Result<usize, io::ErrorKind>);

struct Script<'a> {
    cursor: Cell<usize>,
    attempts: &'a [Attempt],
}

impl<'a> Script<'a> {
    fn new(attempts: &'a [Attempt]) -> Self {
        Self {
            cursor: Cell::new(0),
            attempts,
        }
    }
}

impl ReadAt for Script<'_> {
    fn read_at(&self, path: Path, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        let i = self.cursor.get();
        self.cursor.set(i + 1);
        let &Attempt(want_path, want_offset, want_len, result) = &self.attempts[i];
        assert_eq!(
            (path, offset, dst.len()),
            (want_path, want_offset, want_len)
        );
        if path == Path::DirectFlagged {
            assert!((dst.as_ptr() as usize).is_multiple_of(128));
            assert!(offset.is_multiple_of(64) && dst.len().is_multiple_of(64));
        }
        let n = result.map_err(io::Error::from)?;
        for (i, byte) in dst.iter_mut().take(n).enumerate() {
            *byte = value(offset + i as u64);
        }
        Ok(n)
    }
}

fn value(offset: u64) -> u8 {
    (offset % 251) as u8
}

fn verify(offset: u64, expected_len: usize) -> impl FnOnce(&[u8]) -> bool {
    move |bytes| {
        bytes.len() == expected_len
            && bytes
                .iter()
                .copied()
                .enumerate()
                .all(|(i, b)| b == value(offset + i as u64))
    }
}

#[test]
fn direct_padding_is_charged_and_never_published() {
    let plan = ReadPlan::direct(
        Span::new(62, 4).unwrap(),
        256,
        128,
        DirectAlignment::new(128, 64),
    )
    .unwrap();
    let mut report = plan.report();
    let mut dst = [0; 4];
    let mut workspace = Aligned([0; 128]);
    let source = Script::new(&[Attempt(Path::DirectFlagged, 0, 128, Ok(128))]);
    assert!(matches!(
        plan.read_verified(
            &source,
            &mut dst,
            &mut workspace.0[..127],
            &mut report,
            |_| unreachable!()
        ),
        Err(ReadError::Buffers)
    ));
    assert_eq!(source.cursor.get(), 0);
    assert_eq!(report.direct, Counters::default());
    plan.read_verified(
        &source,
        &mut dst,
        &mut workspace.0,
        &mut report,
        verify(62, 4),
    )
    .unwrap();
    assert_eq!(dst, [62, 63, 64, 65]);
    assert_eq!(
        report.direct,
        Counters {
            calls: 1,
            issued: 128,
            returned: 128
        }
    );
    assert_eq!(report.delivered_via, Some(Path::DirectFlagged));
    assert_eq!(
        (report.requested, report.delivered, report.physical_bytes),
        (4, 4, None)
    );
}

#[test]
fn aligned_direct_uses_destination_and_rejects_misaligned_pointer() {
    let plan = ReadPlan::direct(
        Span::new(64, 64).unwrap(),
        128,
        128,
        DirectAlignment::new(128, 64),
    )
    .unwrap();
    let req = plan.requirements();
    assert_eq!((req.destination_alignment, req.workspace_len), (128, 0));
    let mut report = plan.report();
    let mut storage = Aligned([0; 128]);
    let source = Script::new(&[Attempt(Path::DirectFlagged, 64, 64, Ok(64))]);
    assert!(matches!(
        plan.read_verified(
            &source,
            &mut storage.0[1..65],
            &mut [],
            &mut report,
            |_| unreachable!()
        ),
        Err(ReadError::Buffers)
    ));
    assert_eq!(source.cursor.get(), 0);
    plan.read_verified(
        &source,
        &mut storage.0[..64],
        &mut [],
        &mut report,
        verify(64, 64),
    )
    .unwrap();
    assert_eq!(report.delivered, 64);
}

#[test]
fn short_direct_restarts_buffered_and_preserves_failed_integrity_traffic() {
    let plan = ReadPlan::direct(
        Span::new(62, 4).unwrap(),
        128,
        128,
        DirectAlignment::new(128, 64),
    )
    .unwrap();
    let attempts = [
        Attempt(Path::DirectFlagged, 0, 128, Err(io::ErrorKind::Interrupted)),
        Attempt(Path::DirectFlagged, 0, 128, Ok(64)),
        Attempt(Path::Buffered, 62, 4, Ok(1)),
        Attempt(Path::Buffered, 63, 3, Err(io::ErrorKind::Interrupted)),
        Attempt(Path::Buffered, 63, 3, Ok(3)),
    ];
    let mut scratch = Aligned([0; 128]);
    let mut dst = [0xff; 4];
    let mut report = plan.report();
    assert!(matches!(
        plan.read_verified(
            &Script::new(&attempts),
            &mut dst,
            &mut scratch.0,
            &mut report,
            |_| false
        ),
        Err(ReadError::Integrity)
    ));
    assert_eq!(dst, [0; 4]);
    assert_eq!(report.fallback, Some(Fallback::ShortDirect));
    assert_eq!(
        report.direct,
        Counters {
            calls: 2,
            issued: 256,
            returned: 64
        }
    );
    assert_eq!(
        report.buffered,
        Counters {
            calls: 3,
            issued: 10,
            returned: 4
        }
    );
    assert_eq!((report.delivered_via, report.delivered), (None, 0));
    plan.read_verified(
        &Script::new(&attempts),
        &mut dst,
        &mut scratch.0,
        &mut report,
        verify(62, 4),
    )
    .unwrap();
    assert_eq!(report.delivered_via, Some(Path::Buffered));
}

#[test]
fn unsupported_direct_falls_back_but_eio_does_not() {
    let plan = ReadPlan::direct(
        Span::new(1, 3).unwrap(),
        64,
        128,
        DirectAlignment::new(128, 64),
    )
    .unwrap();
    let mut scratch = Aligned([0; 128]);
    let mut dst = [0xff; 3];
    let mut report = plan.report();
    let source = Script::new(&[
        Attempt(Path::DirectFlagged, 0, 64, Err(io::ErrorKind::Unsupported)),
        Attempt(Path::Buffered, 1, 3, Ok(3)),
    ]);
    plan.read_verified(&source, &mut dst, &mut scratch.0, &mut report, verify(1, 3))
        .unwrap();
    assert_eq!(report.fallback, Some(Fallback::Unsupported));
    assert_eq!(
        report.direct,
        Counters {
            calls: 1,
            issued: 64,
            returned: 0
        }
    );
    assert_eq!(
        report.buffered,
        Counters {
            calls: 1,
            issued: 3,
            returned: 3
        }
    );

    struct Eio;
    impl ReadAt for Eio {
        fn read_at(&self, path: Path, _: u64, _: &mut [u8]) -> io::Result<usize> {
            assert_eq!(path, Path::DirectFlagged);
            Err(io::Error::from_raw_os_error(libc::EIO))
        }
    }
    assert!(
        matches!(plan.read_verified(&Eio,&mut dst,&mut scratch.0,&mut report, |_| unreachable!()),
        Err(ReadError::Io(error)) if error.raw_os_error() == Some(libc::EIO))
    );
    assert_eq!(report.fallback, None);
    assert_eq!(report.buffered.calls, 0);
    assert_eq!(dst, [0; 3]);
}

#[test]
fn eof_and_bounds_do_not_fabricate_bytes() {
    let span = Span::new(62, 4).unwrap();
    assert!(matches!(
        ReadPlan::buffered(span, 65, 128),
        Err(ReadError::Range)
    ));
    assert!(matches!(
        ReadPlan::buffered(span, 66, 3),
        Err(ReadError::Limit)
    ));
    let plan = ReadPlan::direct(span, 66, 128, DirectAlignment::new(128, 64)).unwrap();
    let mut dst = [0xff; 4];
    let mut report = plan.report();
    let io = Script::new(&[
        Attempt(Path::Buffered, 62, 4, Ok(3)),
        Attempt(Path::Buffered, 65, 1, Ok(0)),
    ]);
    assert!(matches!(
        plan.read_verified(&io, &mut dst, &mut [], &mut report, |_| unreachable!()),
        Err(ReadError::Eof)
    ));
    assert_eq!(report.fallback, Some(Fallback::EofEdge));
    assert_eq!(report.direct.calls, 0);
    assert_eq!(report.buffered.returned, 3);
    assert_eq!(dst, [0; 4]);
}

#[test]
fn interrupts_are_bounded_and_direct_zero_is_not_fallback() {
    let span = Span::new(64, 64).unwrap();
    let plan = ReadPlan::direct(span, 128, 128, DirectAlignment::new(128, 64)).unwrap();
    let mut dst = Aligned([0xff; 128]);
    let mut report = plan.report();
    assert!(matches!(
        plan.read_verified(
            &Script::new(&[Attempt(Path::DirectFlagged, 64, 64, Ok(0))]),
            &mut dst.0[..64],
            &mut [],
            &mut report,
            |_| unreachable!()
        ),
        Err(ReadError::Eof)
    ));
    assert_eq!(report.buffered.calls, 0);
    let plan = ReadPlan::buffered(span, 128, 64).unwrap();
    let repeated: [Attempt; 17] =
        std::array::from_fn(|_| Attempt(Path::Buffered, 64, 64, Err(io::ErrorKind::Interrupted)));
    assert!(
        matches!(plan.read_verified(&Script::new(&repeated), &mut dst.0[..64], &mut [], &mut report, |_| unreachable!()), Err(ReadError::Io(error)) if error.kind() == io::ErrorKind::Interrupted)
    );
    assert_eq!(report.buffered.calls, 17);
    assert_eq!(report.delivered, 0);
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "daflash-ple-io-{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create scratch: {e}"),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn retained_buffered_fd_rejects_changed_length_even_when_row_bytes_still_exist() {
    let scratch = Scratch::new();
    let path = scratch.0.join("generated.bytes");
    let bytes: Vec<_> = (0..128).map(value).collect();
    fs::write(&path, bytes).unwrap();
    let fd = File::open(&path).unwrap();
    let transport = FileTransport::new(&fd, 128).unwrap();
    let plan = ReadPlan::buffered(Span::new(10, 11).unwrap(), 128, 128).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(64)
        .unwrap();
    let mut dst = [0xff; 11];
    let mut report = plan.report();
    assert!(
        matches!(plan.read_verified(&transport,&mut dst,&mut [],&mut report, |_| unreachable!()),
        Err(ReadError::Io(error)) if error.kind() == io::ErrorKind::InvalidData)
    );
    assert_eq!(report.buffered.calls, 0);
    assert_eq!(report.delivered, 0);
    assert_eq!(dst, [0; 11]);
}

#[test]
fn demand_mmap_and_buffered_read_match_exact_span_on_retained_fixture_inode() {
    struct Fixture<'a>(&'a File, u64);
    // SAFETY: The test controls a private, generated scratch inode. Its only
    // writer has closed, no one mutates it after that, and the file stays open.
    // This is a fixture assumption, not an OS-backed immutability capability.
    unsafe impl ImmutableBacking for Fixture<'_> {
        fn file(&self) -> &File {
            self.0
        }
        fn len(&self) -> u64 {
            self.1
        }
    }
    // SAFETY: sysconf's page-size query takes no pointers.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    let len = (page * 3 + 34) as u64;
    let start = len - 34;
    let scratch = Scratch::new();
    let path = scratch.0.join("generated.bytes");
    let generated: Vec<_> = (0..len).map(value).collect();
    fs::write(&path, &generated).unwrap();
    let fd = File::open(&path).unwrap();
    fs::rename(&path, scratch.0.join("old-inode")).unwrap();
    fs::write(&path, [0xff; 34]).unwrap();
    let source = FileTransport::new(&fd, len).unwrap();
    #[cfg(not(target_os = "linux"))]
    let source = {
        let mut source = source;
        assert_eq!(source.enable_direct().unwrap(), None);
        source
    };
    let span = Span::new(start, 34).unwrap();
    let backing = Fixture(&fd, len);
    assert!(MappedSpan::open(&backing, span, page - 1).is_err());
    assert!(MappedSpan::open(&backing, Span::new(start, 35).unwrap(), page).is_err());
    let view = MappedSpan::open(&backing, span, page).unwrap();
    assert_eq!(
        view.report(),
        MmapReport {
            requested: 34,
            window_offset: start,
            window_bytes: page,
            explicit_read_bytes: 0,
            physical_bytes: None
        }
    );
    let plan = ReadPlan::buffered(span, len, 34).unwrap();
    let mut dst = [0xff; 34];
    plan.read_verified(
        &source,
        &mut dst,
        &mut [],
        &mut plan.report(),
        verify(start, 34),
    )
    .unwrap();
    assert_eq!(view.bytes(), dst);
    assert_eq!(view.bytes(), &generated[start as usize..]);
}

#[test]
fn checked_geometry_coalesces_only_adjacent_complete_rows() {
    let tensor = Span::new(131, 102).unwrap();
    let rows = PackedRows::new(tensor, 34, 3, 233).unwrap();
    assert_eq!(rows.coalesce((0, 1), (1, 2), 102).unwrap(), Some(tensor));
    assert_eq!(rows.coalesce((0, 1), (1, 2), 101).unwrap(), None);
    assert_eq!(rows.coalesce((0, 1), (2, 1), 102).unwrap(), None);
    assert!(rows.coalesce((1, 1), (2, 2), 200).is_err());
    assert!(PackedRows::new(tensor, 34, 3, 232).is_err());
    assert!(Span::new(u64::MAX, 1).is_err());
}

#[test]
fn direct_plan_includes_both_edges_and_never_crosses_eof() {
    let alignment = DirectAlignment::new(128, 64).unwrap();
    let span = Span::new(62, 4).unwrap();
    let plan = ReadPlan::direct(span, 129, 128, Some(alignment)).unwrap();
    assert_eq!(plan.requirements().workspace_len, 128);
    assert_eq!(plan.requirements().workspace_alignment, 128);
    assert_eq!(plan.planned_fallback(), None);
    let eof = ReadPlan::direct(span, 66, 128, Some(alignment)).unwrap();
    assert_eq!(eof.requirements().workspace_len, 0);
    assert_eq!(eof.planned_fallback(), Some(Fallback::EofEdge));
}
