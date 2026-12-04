//! LOD-02/SCH-02: bounded positional candidates. The transport is not an integrity authority.
use std::io;

use super::range::Span;

/// Hard maximum for a single submission, not a pool or a budget. Callers may choose less.
pub(super) const MAX_IO_BYTES: usize = 1024 * 1024;
const MAX_INTERRUPTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DirectAlignment {
    memory: usize,
    offset_and_len: u64,
}

impl DirectAlignment {
    pub(super) fn new(memory: usize, offset_and_len: u64) -> Option<Self> {
        (memory.is_power_of_two()
            && offset_and_len != 0
            && memory <= MAX_IO_BYTES
            && offset_and_len <= MAX_IO_BYTES as u64)
            .then_some(Self {
                memory,
                offset_and_len,
            })
    }

    pub(super) fn memory(self) -> usize {
        self.memory
    }

    pub(super) fn offset_and_len(self) -> u64 {
        self.offset_and_len
    }

    #[cfg(target_os = "linux")]
    pub(super) fn accepts(self, offset: u64, dst: &[u8]) -> bool {
        !dst.is_empty()
            && offset.is_multiple_of(self.offset_and_len)
            && (dst.len() as u64).is_multiple_of(self.offset_and_len)
            && (dst.as_ptr() as usize).is_multiple_of(self.memory)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fallback {
    Unsupported,
    EofEdge,
    AlignedExtentLimit,
    ShortDirect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Path {
    Buffered,
    /// A syscall on a qualified O_DIRECT descriptor (or a scripted test lane).
    /// Not an observation of kernel cache bypass or storage/device traffic.
    DirectFlagged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Requirements {
    pub(super) destination_len: usize,
    pub(super) destination_alignment: usize,
    pub(super) workspace_len: usize,
    pub(super) workspace_alignment: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counters {
    pub(super) calls: u64,
    pub(super) issued: u64,
    pub(super) returned: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct IoReport {
    pub(super) requested: usize,
    pub(super) requested_path: Path,
    pub(super) buffered: Counters,
    pub(super) direct: Counters,
    pub(super) fallback: Option<Fallback>,
    pub(super) delivered_via: Option<Path>,
    pub(super) delivered: usize,
    pub(super) physical_bytes: Option<u64>,
}

#[derive(Debug)]
pub(super) enum ReadError {
    Range,
    Limit,
    Buffers,
    Eof,
    Io(io::Error),
    InvalidCount,
    Integrity,
}

enum Strategy {
    Buffered(Option<Fallback>),
    Direct {
        extent: Span,
        alignment: DirectAlignment,
    },
}

pub(super) struct ReadPlan {
    span: Span,
    file_len: u64,
    strategy: Strategy,
}

/// One instance is bound to one generation's backing. No read opens an import path.
pub(super) trait ReadAt {
    fn check_len(&self, _: u64) -> io::Result<()> {
        Ok(()) // Scripted adapters have no descriptor.
    }

    fn check_direct(&self, _: u64, _: &[u8]) -> io::Result<bool> {
        Ok(true) // A scripted lane can submit directly.
    }

    fn read_at(&self, path: Path, offset: u64, dst: &mut [u8]) -> io::Result<usize>;
}

impl ReadPlan {
    fn check(span: Span, file_len: u64, limit: usize) -> Result<usize, ReadError> {
        // POSIX pread and mmap use signed off_t. The supported targets are 64-bit.
        if span.end() > file_len || span.end() > i64::MAX as u64 {
            return Err(ReadError::Range);
        }
        let limit = limit.min(MAX_IO_BYTES);
        if span.len() > limit {
            return Err(ReadError::Limit);
        }
        Ok(limit)
    }

    pub(super) fn buffered(span: Span, file_len: u64, limit: usize) -> Result<Self, ReadError> {
        Self::check(span, file_len, limit)?;
        Ok(Self {
            span,
            file_len,
            strategy: Strategy::Buffered(None),
        })
    }

    pub(super) fn direct(
        span: Span,
        file_len: u64,
        limit: usize,
        alignment: Option<DirectAlignment>,
    ) -> Result<Self, ReadError> {
        let limit = Self::check(span, file_len, limit)?;
        let fallback = |why| {
            Ok(Self {
                span,
                file_len,
                strategy: Strategy::Buffered(Some(why)),
            })
        };
        let Some(alignment) = alignment else {
            return fallback(Fallback::Unsupported);
        };
        let unit = alignment.offset_and_len;
        let start = span.offset() - span.offset() % unit;
        let pad = (unit - span.end() % unit) % unit;
        let Some(end) = span.end().checked_add(pad) else {
            return fallback(Fallback::EofEdge);
        };
        if end > file_len || end > i64::MAX as u64 {
            return fallback(Fallback::EofEdge);
        }
        let len = end - start;
        if len > limit as u64 {
            return fallback(Fallback::AlignedExtentLimit);
        }
        let extent = Span::new(start, len as usize).map_err(|_| ReadError::Range)?;
        Ok(Self {
            span,
            file_len,
            strategy: Strategy::Direct { extent, alignment },
        })
    }

    pub(super) fn requirements(&self) -> Requirements {
        let (destination_alignment, workspace_len, workspace_alignment) = match self.strategy {
            Strategy::Buffered(_) => (1, 0, 1),
            Strategy::Direct { extent, alignment } if extent == self.span => {
                (alignment.memory, 0, 1)
            }
            Strategy::Direct { extent, alignment } => (1, extent.len(), alignment.memory),
        };
        Requirements {
            destination_len: self.span.len(),
            destination_alignment,
            workspace_len,
            workspace_alignment,
        }
    }

    pub(super) fn planned_fallback(&self) -> Option<Fallback> {
        match self.strategy {
            Strategy::Buffered(why) => why,
            Strategy::Direct { .. } => None,
        }
    }

    pub(super) fn report(&self) -> IoReport {
        IoReport {
            requested: self.span.len(),
            requested_path: if matches!(self.strategy, Strategy::Buffered(None)) {
                Path::Buffered
            } else {
                Path::DirectFlagged
            },
            buffered: Counters::default(),
            direct: Counters::default(),
            fallback: self.planned_fallback(),
            delivered_via: None,
            delivered: 0,
            physical_bytes: None,
        }
    }

    /// The verifier receives only complete exact bytes, never direct padding.
    /// On failure the caller must not publish the destination or the workspace.
    pub(super) fn read_verified(
        &self,
        source: &impl ReadAt,
        dst: &mut [u8],
        workspace: &mut [u8],
        report: &mut IoReport,
        verify: impl FnOnce(&[u8]) -> bool,
    ) -> Result<(), ReadError> {
        *report = self.report();
        let req = self.requirements();
        if dst.len() != req.destination_len
            || workspace.len() < req.workspace_len
            || !(dst.as_ptr() as usize).is_multiple_of(req.destination_alignment)
            || (req.workspace_len != 0
                && !(workspace.as_ptr() as usize).is_multiple_of(req.workspace_alignment))
        {
            return Err(ReadError::Buffers);
        }

        let result = source
            .check_len(self.file_len)
            .map_err(ReadError::Io)
            .and_then(|()| {
                self.read_payload(source, dst, &mut workspace[..req.workspace_len], report)
            })
            .and_then(|path| {
                source.check_len(self.file_len).map_err(ReadError::Io)?;
                if verify(dst) {
                    Ok(path)
                } else {
                    Err(ReadError::Integrity)
                }
            });
        match result {
            Ok(path) => {
                report.delivered_via = Some(path);
                report.delivered = dst.len();
                Ok(())
            }
            Err(error) => {
                dst.fill(0);
                Err(error)
            }
        }
    }

    fn read_payload(
        &self,
        source: &impl ReadAt,
        dst: &mut [u8],
        workspace: &mut [u8],
        report: &mut IoReport,
    ) -> Result<Path, ReadError> {
        if let Strategy::Direct { extent, .. } = self.strategy {
            let target = if workspace.is_empty() {
                &mut *dst
            } else {
                &mut *workspace
            };
            if !source
                .check_direct(extent.offset(), target)
                .map_err(ReadError::Io)?
            {
                report.fallback = Some(Fallback::Unsupported);
            } else {
                match issue(
                    source,
                    Path::DirectFlagged,
                    extent.offset(),
                    target,
                    &mut report.direct,
                    &mut 0,
                ) {
                    Ok(0) => return Err(ReadError::Eof),
                    Ok(n) if n == extent.len() => {
                        if !workspace.is_empty() {
                            let prefix = (self.span.offset() - extent.offset()) as usize;
                            dst.copy_from_slice(&workspace[prefix..prefix + self.span.len()]);
                        }
                        return Ok(Path::DirectFlagged);
                    }
                    Ok(_) => report.fallback = Some(Fallback::ShortDirect),
                    Err(ReadError::Io(error)) if direct_unavailable(&error) => {
                        report.fallback = Some(Fallback::Unsupported)
                    }
                    Err(error) => return Err(error),
                }
            }
        }

        // Restart the exact request after any eligible direct miss. No partial direct
        // byte may contribute to the buffered result, even for an aligned destination.
        let mut filled = 0;
        let mut interrupts = 0;
        while filled < dst.len() {
            let n = issue(
                source,
                Path::Buffered,
                self.span.offset() + filled as u64,
                &mut dst[filled..],
                &mut report.buffered,
                &mut interrupts,
            )?;
            if n == 0 {
                return Err(ReadError::Eof);
            }
            filled += n;
        }
        Ok(Path::Buffered)
    }
}

fn issue(
    source: &impl ReadAt,
    path: Path,
    offset: u64,
    dst: &mut [u8],
    counters: &mut Counters,
    interrupts: &mut usize,
) -> Result<usize, ReadError> {
    loop {
        // One whole direct attempt or <= MAX_IO_BYTES successful buffered calls;
        // interrupted calls add at most MAX_INTERRUPTS + 1, then the fill stops.
        // Every issued length <= MAX_IO_BYTES, so these u64 counters cannot wrap.
        counters.calls += 1;
        counters.issued += dst.len() as u64;
        match source.read_at(path, offset, dst) {
            Ok(n) if n <= dst.len() => {
                counters.returned += n as u64;
                return Ok(n);
            }
            Ok(_) => return Err(ReadError::InvalidCount),
            Err(error)
                if error.kind() == io::ErrorKind::Interrupted && *interrupts < MAX_INTERRUPTS =>
            {
                *interrupts += 1
            }
            Err(error) => return Err(ReadError::Io(error)),
        }
    }
}

fn direct_unavailable(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::Unsupported
        || matches!(
            error.raw_os_error(),
            Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS)
        )
}
