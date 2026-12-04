//! LOD-02: production PLE row reader over one trusted split shard.
//!
//! One reader binds a retained read-only descriptor, the checked tensor index and the
//! lane chosen once at open. A batch validates exact row ids, stages their unique 4 KiB
//! pages once, reads them with the primary io_uring lane or the bounded positional
//! `O_DIRECT` pool, scatters each row in one or two pieces and reports what it issued and
//! returned. A page that would cross EOF, and every page when the filesystem has no
//! 4 KiB-granular direct contract, is read buffered on the same descriptor with
//! `POSIX_FADV_DONTNEED` advice. There is no cache, prefetch, mmap or payload hash here,
//! and it publishes no lease: the caller passes a descriptor whose bytes it trusted.
use std::{
    fs::{File, Metadata},
    io,
    os::unix::fs::{FileExt, MetadataExt},
    time::{Duration, Instant},
};

use crate::{
    loader::parse_header,
    manifest::{DType, ShardIndex, TensorInfo},
    model::NATIVE_PLE_NAME,
};

use super::{
    linux::DirectFile,
    range::{PackedRows, RangeError, Span},
};

/// One bounded header prefix read from the retained descriptor. The pinned split 2
/// carries only its split keys and the PLE descriptor, so this covers the whole header.
const HEADER_PREFIX: usize = 4 * 1024;
/// Staging page, and the largest direct unit this reader honors.
const UNIT: u64 = 4 * 1024;
/// Row width of the pinned split-2 IQ4_NL PLE table (72 B rows).
const PLE_WIDTH: u64 = 128;
/// Rows in one batch: at most two unique pages each, and 512 pages of staging.
const MAX_IDS: usize = 256;
const MAX_STAGING: usize = 512 * UNIT as usize;
pub(super) const MAX_INTERRUPTS: usize = 16;
#[cfg(target_os = "linux")]
const RING_ENTRIES: u32 = 32;

#[derive(Debug)]
pub(crate) enum Error {
    NotRegular,
    Length { expected: u64, found: u64 },
    Flags,
    Identity,
    Header(String),
    Split(String),
    Tensors(usize),
    Tensor(String),
    Geometry,
    Range(RangeError),
    Row(u32),
    Batch(usize),
    Buffer,
    Limit,
    DirectUnavailable,
    Short { offset: u64, want: usize, got: usize },
    Eof { offset: u64 },
    Io(io::Error),
}

/// Which lane a reader should use. `Auto` is the only choice that may downgrade, and only
/// on a capability error. A forced lane reports one instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    Auto,
    Ring,
    Pread,
    Buffered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    Ring,
    Pread,
    Buffered,
}

/// The observed reason a batch did not use an aligned direct request for all its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    /// The direct lane was unavailable for this batch.
    DirectUnsupported,
    /// The final page of the tensor would cross EOF and is read buffered.
    EofEdge,
}

/// What the lane selection decided, and why. Kept so a fallback is visible instead of
/// looking like an explicitly requested buffered reader.
#[derive(Clone, Copy, Debug)]
struct Startup {
    /// Printed once at open; `direct` for a lane that needs no fallback.
    note: &'static str,
    /// The reader is buffered without the caller asking for it.
    unsupported: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchReport {
    pub rows: usize,
    /// Useful bytes delivered into the caller's destination.
    pub bytes: usize,
    /// The lane that served the batch.
    pub backend: Backend,
    /// Unique staged pages, each read once.
    pub pages: usize,
    pub direct_issued: u64,
    pub direct_returned: u64,
    pub buffered_issued: u64,
    pub buffered_returned: u64,
    pub advised_bytes: u64,
    pub reason: Option<Reason>,
    pub elapsed: Duration,
}

/// What one direct-lane attempt did, including when it failed: `issued` is the traffic the
/// lane actually handed to the kernel and `returned` the bytes it received back.
pub(super) struct Attempt {
    pub(super) issued: u64,
    pub(super) returned: u64,
    pub(super) error: Option<Error>,
}

/// One staged 4 KiB page. `len` is the readable length: shorter only for a final page that
/// crosses EOF, which is then a buffered page.
#[derive(Clone, Copy, Debug)]
pub(super) struct Page {
    pub(super) offset: u64,
    pub(super) len: usize,
    pub(super) staged: usize,
}

#[derive(Clone, Copy, Debug)]
struct Placed {
    /// Absolute offset of this row in the shard.
    offset: u64,
    /// Byte offset of this row in the caller's destination.
    dst: usize,
}

/// Unique staged pages plus where each requested row lands.
struct Plan {
    pages: Vec<Page>,
    /// Pages `..direct` are wholly inside the file and can use an aligned request.
    direct: usize,
    placed: Vec<Placed>,
}

impl Plan {
    fn page(&self, page_offset: u64) -> Result<&Page, Error> {
        self.pages
            .binary_search_by_key(&page_offset, |page| page.offset)
            .map(|index| &self.pages[index])
            .map_err(|_| Error::Limit)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl Identity {
    fn of(meta: &Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime: (meta.mtime(), meta.mtime_nsec()),
            ctime: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}

/// One over-aligned allocation covering the whole staging ceiling.
struct Staging(Vec<u8>);

impl Staging {
    fn new() -> Self {
        Self(vec![0; MAX_STAGING + UNIT as usize])
    }

    fn region(&mut self) -> &mut [u8] {
        let base = self.0.as_ptr() as usize;
        let start = base.next_multiple_of(UNIT as usize) - base;
        &mut self.0[start..start + MAX_STAGING]
    }
}

/// The chosen lane, owning its resources.
enum Lane {
    Buffered,
    #[cfg(target_os = "linux")]
    Ring(Box<Ring>),
    #[cfg(target_os = "linux")]
    Pread(DirectFile),
}

/// One ring and the descriptor it reads through; boxed to keep `Lane` small.
#[cfg(target_os = "linux")]
struct Ring {
    direct: DirectFile,
    ring: io_uring::IoUring,
}

impl Lane {
    fn backend(&self) -> Backend {
        match self {
            Self::Buffered => Backend::Buffered,
            #[cfg(target_os = "linux")]
            Self::Ring(_) => Backend::Ring,
            #[cfg(target_os = "linux")]
            Self::Pread(_) => Backend::Pread,
        }
    }

    #[cfg(target_os = "linux")]
    fn read(&mut self, pages: &[Page], staging: &mut [u8]) -> Attempt {
        match self {
            Self::Buffered => Attempt {
                issued: 0,
                returned: 0,
                error: None,
            },
            Self::Ring(lane) => {
                super::direct::read_ring(&mut lane.ring, &lane.direct, pages, staging)
            }
            Self::Pread(direct) => super::direct::read_pread(direct, pages, staging),
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn read(&mut self, _: &[Page], _: &mut [u8]) -> Attempt {
        Attempt {
            issued: 0,
            returned: 0,
            error: None,
        }
    }
}

pub(crate) struct PleReader {
    buffered: File,
    file_len: u64,
    packed: PackedRows,
    index: ShardIndex,
    identity: Identity,
    pin: [u8; 32],
    lane: Lane,
    startup: Startup,
    /// `Choice::Auto` alone may downgrade after a runtime capability error.
    auto: bool,
    staging: Staging,
}

impl PleReader {
    /// Bind one trusted split-2 shard. `file` is a retained read-only descriptor whose
    /// bytes the caller already accepted, and `expected_sha256` is that caller's pin: it is
    /// logged, never rehashed here. This rechecks the descriptor's type, length and flags,
    /// reads one bounded header prefix on the same descriptor, repeats the descriptor
    /// identity, parses that prefix with the shared parser, requires the pinned split-2 PLE
    /// layout, and derives the row geometry from the index.
    pub(crate) fn open_trusted(
        file: File,
        expected_len: u64,
        expected_sha256: [u8; 32],
        choice: Choice,
    ) -> Result<Self, Error> {
        let before = retained(&file, expected_len)?;
        let prefix_len =
            usize::try_from(expected_len.min(HEADER_PREFIX as u64)).map_err(|_| Error::Limit)?;
        let mut prefix = vec![0u8; prefix_len];
        read_buffered(&file, 0, &mut prefix)?;
        advise(&file, 0, prefix_len);
        // Last check before the parsed header becomes a geometry: a changed or truncated
        // source may not hand out row offsets.
        if retained(&file, expected_len)? != before {
            return Err(Error::Identity);
        }
        let index = parse_header(&prefix, expected_len).map_err(Error::Header)?;
        let tensor = split2(&index)?;
        let row_bytes = tensor
            .dtype
            .row_bytes(tensor.shape[0])
            .ok_or(Error::Geometry)?;
        let offset = u64::try_from(tensor.range.start).map_err(|_| Error::Geometry)?;
        let span = Span::new(offset, tensor.range.len()).map_err(Error::Range)?;
        let packed = PackedRows::new(span, row_bytes, tensor.shape[1], expected_len)
            .map_err(Error::Range)?;
        let (lane, startup) = open_lane(&file, choice)?;
        // The descriptor must still be the one that was inspected after lane selection,
        // before any row offset is published to a caller.
        if retained(&file, expected_len)? != before {
            return Err(Error::Identity);
        }
        let reader = Self {
            buffered: file,
            file_len: expected_len,
            packed,
            index,
            identity: before,
            pin: expected_sha256,
            lane,
            startup,
            auto: choice == Choice::Auto,
            staging: Staging::new(),
        };
        reader.announce();
        Ok(reader)
    }

    /// The checked shard index this reader was opened from.
    pub(crate) fn index(&self) -> &ShardIndex {
        &self.index
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.packed.row_bytes()
    }

    pub(crate) fn row_count(&self) -> u64 {
        self.packed.row_count()
    }

    /// Read exact rows in request order. `dst.len()` must be `ids.len() * row_bytes`; one
    /// call is one batch, one staging plan and one submit/drain cycle. On error every
    /// destination byte is cleared and nothing is published.
    pub(crate) fn read_rows(&mut self, ids: &[u32], dst: &mut [u8]) -> Result<BatchReport, Error> {
        let started = Instant::now();
        let mut report = BatchReport {
            rows: ids.len(),
            bytes: dst.len(),
            backend: self.lane.backend(),
            pages: 0,
            direct_issued: 0,
            direct_returned: 0,
            buffered_issued: 0,
            buffered_returned: 0,
            advised_bytes: 0,
            reason: None,
            elapsed: Duration::ZERO,
        };
        let result = self
            .unchanged()
            .and_then(|()| self.read_batch(ids, dst, &mut report))
            .and_then(|()| self.unchanged());
        report.elapsed = started.elapsed();
        if result.is_err() {
            dst.fill(0);
        }
        result.map(|()| report)
    }

    fn read_batch(
        &mut self,
        ids: &[u32],
        dst: &mut [u8],
        report: &mut BatchReport,
    ) -> Result<(), Error> {
        let plan = self.plan(ids, dst.len())?;
        report.pages = plan.pages.len();
        let staging = self.staging.region();
        if plan.direct > 0 {
            let direct = &plan.pages[..plan.direct];
            let attempt = match &mut self.lane {
                Lane::Buffered => None,
                lane => Some(lane.read(direct, staging)),
            };
            match attempt {
                None => stage_buffered(&self.buffered, direct, staging, report)?,
                Some(attempt) => {
                    // Keep what the direct lane really did, even when it then failed: a
                    // fallback must not look like no direct traffic at all.
                    report.direct_issued = attempt.issued;
                    report.direct_returned = attempt.returned;
                    match attempt.error {
                        None => {}
                        // Only a capability error may downgrade, and only an automatic
                        // reader: a forced lane reports it instead of hiding it.
                        Some(Error::DirectUnavailable) if self.auto => {
                            self.lane = Lane::Buffered;
                            self.startup = Startup {
                                note: "auto-direct-unavailable-in-batch",
                                unsupported: true,
                            };
                            report.reason = Some(Reason::DirectUnsupported);
                            stage_buffered(&self.buffered, direct, staging, report)?;
                        }
                        Some(error) => return Err(error),
                    }
                }
            }
        }
        if self.startup.unsupported && self.lane.backend() == Backend::Buffered {
            report.reason.get_or_insert(Reason::DirectUnsupported);
        }
        if plan.direct < plan.pages.len() {
            report.reason.get_or_insert(Reason::EofEdge);
            stage_buffered(&self.buffered, &plan.pages[plan.direct..], staging, report)?;
        }
        report.backend = self.lane.backend();
        scatter(&plan, self.staging.region(), self.packed.row_bytes(), dst)
    }

    /// Exact rows to unique 4 KiB pages. Each validated row contributes at most two page
    /// offsets, and every page is staged once even when neighbouring rows share it.
    fn plan(&self, ids: &[u32], dst_len: usize) -> Result<Plan, Error> {
        let row_bytes = self.packed.row_bytes();
        if ids.is_empty() || ids.len() > MAX_IDS {
            return Err(Error::Batch(ids.len()));
        }
        if dst_len != ids.len().checked_mul(row_bytes).ok_or(Error::Limit)? {
            return Err(Error::Buffer);
        }
        let mut placed = Vec::with_capacity(ids.len());
        let mut offsets = Vec::with_capacity(ids.len() * 2);
        for (place, &id) in ids.iter().enumerate() {
            if u64::from(id) >= self.packed.row_count() {
                return Err(Error::Row(id));
            }
            let row = self.packed.rows(u64::from(id), 1).map_err(Error::Range)?;
            let end = row
                .offset()
                .checked_add(row_bytes as u64)
                .ok_or(Error::Range(RangeError::Overflow))?;
            offsets.push(row.offset() - row.offset() % UNIT);
            offsets.push((end - 1) - (end - 1) % UNIT);
            placed.push(Placed {
                offset: row.offset(),
                dst: place * row_bytes,
            });
        }
        offsets.sort_unstable();
        offsets.dedup();

        let mut pages = Vec::with_capacity(offsets.len());
        let mut staged = 0;
        for offset in offsets {
            let remaining = self.file_len.checked_sub(offset).ok_or(Error::Limit)?;
            let len = usize::try_from(remaining.min(UNIT)).map_err(|_| Error::Limit)?;
            pages.push(Page {
                offset,
                len,
                staged,
            });
            staged = staged.checked_add(len).filter(|&n| n <= MAX_STAGING).ok_or(Error::Limit)?;
        }
        let direct = pages
            .iter()
            .position(|page| page.len < UNIT as usize)
            .unwrap_or(pages.len());
        Ok(Plan {
            pages,
            direct,
            placed,
        })
    }

    /// Compare the live descriptor with the identity recorded at open, so a truncated or
    /// rewritten shard cannot serve a row offset from previous contents.
    fn unchanged(&self) -> Result<(), Error> {
        let live = Identity::of(&self.buffered.metadata().map_err(Error::Io)?);
        if live != self.identity {
            return Err(Error::Identity);
        }
        Ok(())
    }

    /// Announce the geometry and the pin this reader did not rehash, mirroring the trusted
    /// mapped-shard line. A refused open prints nothing.
    fn announce(&self) {
        let digest: String = self.pin.iter().map(|byte| format!("{byte:02x}")).collect();
        eprintln!(
            "daflash: ple_io split=1/2 tensor={NATIVE_PLE_NAME} hash_skipped=true \
             pin_sha256={digest} unverified=true dev={} inode={} size={} \
             mtime_ns={}.{:09} ctime_ns={}.{:09} offset={} rows={} row_bytes={} lane={:?} \
             startup={}",
            self.identity.dev,
            self.identity.ino,
            self.identity.size,
            self.identity.mtime.0,
            self.identity.mtime.1,
            self.identity.ctime.0,
            self.identity.ctime.1,
            self.packed.offset(),
            self.packed.row_count(),
            self.packed.row_bytes(),
            self.lane.backend(),
            self.startup.note,
        );
    }
}

/// Copy each requested row from its staged pages into the destination. A row that crosses a
/// page boundary is copied as two adjacent pieces.
fn scatter(plan: &Plan, staging: &[u8], row_bytes: usize, dst: &mut [u8]) -> Result<(), Error> {
    for placed in &plan.placed {
        let mut done = 0;
        while done < row_bytes {
            let at = placed.offset + done as u64;
            let page = plan.page(at - at % UNIT)?;
            let in_page = (at % UNIT) as usize;
            let take = (UNIT as usize - in_page).min(row_bytes - done);
            let target = placed.dst + done;
            dst[target..target + take]
                .copy_from_slice(&staging[page.staged + in_page..][..take]);
            done += take;
        }
    }
    Ok(())
}

/// Read whole pages buffered on the retained descriptor and advise them out of the page
/// cache, including a page whose read failed. Advised bytes count only accepted advice.
fn stage_buffered(
    file: &File,
    pages: &[Page],
    staging: &mut [u8],
    report: &mut BatchReport,
) -> Result<(), Error> {
    for page in pages {
        let dst = &mut staging[page.staged..page.staged + page.len];
        report.buffered_issued += page.len as u64;
        let outcome = read_buffered(file, page.offset, dst);
        report.advised_bytes += advise(file, page.offset, page.len);
        outcome?;
        report.buffered_returned += page.len as u64;
    }
    Ok(())
}

/// Require the pinned split-2 layout and return its sole PLE tensor.
fn split2(index: &ShardIndex) -> Result<&TensorInfo, Error> {
    let no = super::super::splits::split_uint(&index.metadata, "split.no", 1)
        .map_err(Error::Split)?;
    let count = super::super::splits::split_uint(&index.metadata, "split.count", 1)
        .map_err(Error::Split)?;
    if (no, count) != (1, 2) {
        return Err(Error::Split(format!(
            "split.no {no} of {count}; expected shard 1 of 2"
        )));
    }
    let [tensor] = index.tensors.as_slice() else {
        return Err(Error::Tensors(index.tensors.len()));
    };
    if tensor.name != NATIVE_PLE_NAME {
        return Err(Error::Tensor(tensor.name.clone()));
    }
    if tensor.dtype != DType::IQ4NL {
        return Err(Error::Tensor(format!("GGML type {}", tensor.dtype.ggml())));
    }
    if tensor.shape.len() != 2 || tensor.shape[0] != PLE_WIDTH {
        return Err(Error::Tensor(format!(
            "shape {:?}; expected a {PLE_WIDTH}-wide row table",
            tensor.shape
        )));
    }
    Ok(tensor)
}

fn retained(file: &File, expected_len: u64) -> Result<Identity, Error> {
    let meta = file.metadata().map_err(Error::Io)?;
    if !meta.is_file() {
        return Err(Error::NotRegular);
    }
    if meta.len() != expected_len {
        return Err(Error::Length {
            expected: expected_len,
            found: meta.len(),
        });
    }
    #[cfg(target_os = "linux")]
    super::linux::require_buffered(file).map_err(|error| match error.kind() {
        io::ErrorKind::InvalidInput => Error::Flags,
        _ => Error::Io(error),
    })?;
    Ok(Identity::of(&meta))
}

/// Choose the lane once. Only a 4 KiB-granular direct capability is used: a coarser unit
/// would need larger staging pages than this reader guarantees.
#[cfg(target_os = "linux")]
fn open_lane(file: &File, choice: Choice) -> Result<(Lane, Startup), Error> {
    if choice == Choice::Buffered {
        return Ok((
            Lane::Buffered,
            Startup {
                note: "buffered-requested",
                unsupported: false,
            },
        ));
    }
    let direct = DirectFile::open_same_inode(file).map_err(Error::Io)?;
    let Some(direct) = direct.filter(|held| {
        let unit = held.offset_alignment();
        held.memory_alignment() <= UNIT as usize && unit <= UNIT && UNIT.is_multiple_of(unit)
    }) else {
        // An automatic reader without a compatible direct descriptor is buffered for a
        // reason, and says so; a forced lane is refused instead.
        return match choice {
            Choice::Auto => Ok((
                Lane::Buffered,
                Startup {
                    note: "auto-no-compatible-direct",
                    unsupported: true,
                },
            )),
            _ => Err(Error::DirectUnavailable),
        };
    };
    if choice == Choice::Pread {
        return Ok((
            Lane::Pread(direct),
            Startup {
                note: "pread-requested",
                unsupported: false,
            },
        ));
    }
    match io_uring::IoUring::new(RING_ENTRIES) {
        Ok(ring) => Ok((
            Lane::Ring(Box::new(Ring { direct, ring })),
            Startup {
                note: "ring",
                unsupported: false,
            },
        )),
        Err(error) if choice == Choice::Ring => {
            eprintln!("daflash: ple_io ring setup failed: {error}");
            Err(Error::DirectUnavailable)
        }
        Err(error) => {
            // Visible downgrade, not a silent one: the startup line keeps the reason.
            eprintln!("daflash: ple_io ring setup failed, using the position pool: {error}");
            Ok((
                Lane::Pread(direct),
                Startup {
                    note: "auto-ring-setup-failed",
                    unsupported: false,
                },
            ))
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn open_lane(_: &File, choice: Choice) -> Result<(Lane, Startup), Error> {
    match choice {
        Choice::Auto => Ok((
            Lane::Buffered,
            Startup {
                note: "auto-no-direct",
                unsupported: true,
            },
        )),
        Choice::Buffered => Ok((
            Lane::Buffered,
            Startup {
                note: "buffered-requested",
                unsupported: false,
            },
        )),
        Choice::Ring | Choice::Pread => Err(Error::DirectUnavailable),
    }
}

fn read_buffered(file: &File, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
    let mut filled = 0;
    let mut interrupts = 0;
    while filled < dst.len() {
        match file.read_at(&mut dst[filled..], offset + filled as u64) {
            Ok(0) => return Err(Error::Eof { offset: offset + filled as u64 }),
            Ok(count) => filled += count,
            Err(error)
                if error.kind() == io::ErrorKind::Interrupted && interrupts < MAX_INTERRUPTS =>
            {
                interrupts += 1;
            }
            Err(error) => return Err(Error::Io(error)),
        }
    }
    Ok(())
}

/// Do not keep a read's bytes in the page cache. The advised range is the page envelope of
/// the read and both edges are page aligned. Advice is never a read result: a refusal
/// contributes nothing instead of being returned as an error.
#[cfg(target_os = "linux")]
fn advise(file: &File, offset: u64, len: usize) -> u64 {
    let end = offset.saturating_add(len as u64).div_ceil(UNIT) * UNIT;
    let (Ok(offset), Ok(len)) = (
        libc::off_t::try_from(offset),
        libc::off_t::try_from(end - offset),
    ) else {
        return 0;
    };
    // SAFETY: posix_fadvise reads no memory; it only advises the kernel about this live
    // descriptor, which owns its file for the whole call.
    let advised = unsafe {
        libc::posix_fadvise(
            std::os::fd::AsRawFd::as_raw_fd(file),
            offset,
            len,
            libc::POSIX_FADV_DONTNEED,
        )
    };
    if advised == 0 { len as u64 } else { 0 }
}

#[cfg(not(target_os = "linux"))]
fn advise(_: &File, _: u64, _: usize) -> u64 {
    0
}
