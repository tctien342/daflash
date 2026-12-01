//! LOD-02/04: demand mapping only on a proven immutable inode.
use std::{fs::File, io, marker::PhantomData, os::fd::AsRawFd, ptr::NonNull};

use super::{positional::MAX_IO_BYTES, range::Span};

/// This contract is implemented by the generation authority, not the transport.
///
/// # Safety
/// The file must be an authenticated regular inode with exactly `len()` bytes.
/// It must be protected against ANY overwrite or truncation for the entire
/// lifetime of this borrow; prior hashing, chmod, or a read-only FD alone do not
/// provide this property. Backing page-in can still fault (e.g. SIGBUS on Linux).
pub(super) unsafe trait ImmutableBacking {
    fn file(&self) -> &File;
    fn len(&self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MmapReport {
    pub(super) requested: usize,
    pub(super) window_offset: u64,
    pub(super) window_bytes: usize,
    pub(super) explicit_read_bytes: u64,
    pub(super) physical_bytes: Option<u64>,
}

pub(super) struct MappedSpan<'a> {
    base: NonNull<u8>,
    prefix: usize,
    len: usize,
    report: MmapReport,
    // Never let the view outlive the capability guaranteeing immutable bytes.
    _lease: PhantomData<&'a dyn ImmutableBacking>,
}

impl<'a> MappedSpan<'a> {
    /// Maps the page window only; no prefault, pin, copying or speculative touch.
    pub(super) fn open(
        backing: &'a impl ImmutableBacking,
        span: Span,
        max_window: usize,
    ) -> io::Result<Self> {
        if span.end() > backing.len() || span.end() > i64::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "mapped span outside backing",
            ));
        }
        // SAFETY: This is a constant sysconf query with no pointers.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page = usize::try_from(page)
            .ok()
            .filter(|n| n.is_power_of_two())
            .ok_or_else(|| io::Error::other("unknown page size"))?;
        let prefix = (span.offset() % page as u64) as usize;
        let window_offset = span.offset() - prefix as u64;
        let window = prefix
            .checked_add(span.len())
            .and_then(|n| n.checked_next_multiple_of(page))
            .filter(|&n| n <= max_window.min(MAX_IO_BYTES))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "mapped window exceeds limit")
            })?;

        // SAFETY: The backing type guarantees authentication and no mutation or
        // truncation during the borrow. Offset is page-aligned, window is bounded,
        // and bytes() only exposes the exact checked range, not the mapped padding.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                window,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                backing.file().as_raw_fd(),
                window_offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(base) = NonNull::new(ptr.cast()) else {
            // SAFETY: A successful, zero-address mapping must still be unmapped;
            // Rust slices require non-null even when mmap returns zero successfully.
            unsafe {
                libc::munmap(ptr, window);
            }
            return Err(io::Error::other("mmap returned a null address"));
        };
        let report = MmapReport {
            requested: span.len(),
            window_offset,
            window_bytes: window,
            explicit_read_bytes: 0,
            physical_bytes: None,
        };
        Ok(Self {
            base,
            prefix,
            len: span.len(),
            report,
            _lease: PhantomData,
        })
    }

    pub(super) fn bytes(&self) -> &[u8] {
        // SAFETY: The exact span is inside the borrowed immutable file and the
        // owned mapping. The slice is bound to self and can't outlive munmap.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr().add(self.prefix), self.len) }
    }

    pub(super) fn report(&self) -> MmapReport {
        self.report
    }
}

impl Drop for MappedSpan<'_> {
    fn drop(&mut self) {
        // SAFETY: This mapping is owned exclusively and no view outlives self.
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), self.report.window_bytes);
        }
    }
}
