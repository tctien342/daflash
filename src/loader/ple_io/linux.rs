//! Linux-only O_DIRECT qualification on one retained descriptor's inode.
use std::{
    fs::{File, OpenOptions},
    io,
    mem::MaybeUninit,
    os::{
        fd::{AsRawFd, RawFd},
        unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    },
};

use super::positional::DirectAlignment;

pub(crate) struct DirectFile {
    file: File,
    pub(super) alignment: DirectAlignment,
}

fn flags(file: &File) -> io::Result<libc::c_int> {
    // SAFETY: File owns a valid descriptor through this metadata-only call.
    let bits = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    if bits == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(bits)
    }
}

pub(super) fn require_buffered(file: &File) -> io::Result<()> {
    if flags(file)? & (libc::O_ACCMODE | libc::O_DIRECT | libc::O_PATH) != libc::O_RDONLY {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected read-only buffered descriptor",
        ));
    }
    Ok(())
}

impl DirectFile {
    pub(crate) fn open_same_inode(retained: &File) -> io::Result<Option<Self>> {
        let before = retained.metadata()?;
        let Some(alignment) = file_alignment(retained)? else {
            return Ok(None);
        };
        // Reopen the held descriptor, never the original import path. Neither
        // this reopen nor the identity comparison authenticates the bytes.
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT | libc::O_NONBLOCK)
            .open(format!("/proc/self/fd/{}", retained.as_raw_fd()))
        {
            Ok(file) => file,
            Err(e)
                if unsupported(&e)
                    || matches!(
                        e.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                    ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let after = file.metadata()?;
        if !after.is_file()
            || (before.dev(), before.ino(), before.len()) != (after.dev(), after.ino(), after.len())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "direct descriptor differs from retained inode",
            ));
        }
        if flags(&file)? & libc::O_DIRECT == 0 || file_alignment(&file)? != Some(alignment) {
            return Ok(None);
        }
        Ok(Some(Self { file, alignment }))
    }

    pub(crate) fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        // A stale plan or unaligned caller must not reach the kernel.
        if !self.alignment.accepts(offset, dst) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        self.file.read_at(dst, offset)
    }

    pub(crate) fn fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    /// Buffer alignment this inode's direct I/O contract requires.
    #[allow(dead_code)] // Read by the device scope's own direct lane.
    pub(crate) fn memory_alignment(&self) -> usize {
        self.alignment.memory()
    }

    /// File-offset and length alignment this inode's direct I/O contract requires.
    #[allow(dead_code)] // Read by the device scope's own direct lane.
    pub(crate) fn offset_alignment(&self) -> u64 {
        self.alignment.offset_and_len()
    }
}

fn file_alignment(file: &File) -> io::Result<Option<DirectAlignment>> {
    let mut out = MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: Empty C string with AT_EMPTY_PATH queries the live File descriptor.
    // Kernel writes at most the ABI-sized libc::statx storage.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_statx,
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            out.as_mut_ptr(),
        )
    };
    if rc == -1 {
        let e = io::Error::last_os_error();
        return if unsupported(&e) || e.kind() == io::ErrorKind::PermissionDenied {
            Ok(None)
        } else {
            Err(e)
        };
    }
    // SAFETY: The struct is zero-initialized, and the preceding syscall succeeded.
    let out = unsafe { out.assume_init() };
    // fs-verity explicitly falls back to buffered; don't label such a file direct.
    let verity = libc::STATX_ATTR_VERITY as u64;
    if out.stx_mask & libc::STATX_DIOALIGN == 0
        || out.stx_attributes & out.stx_attributes_mask & verity != 0
    {
        return Ok(None);
    }
    // The conservative general offset/length contract works for reads as well;
    // do not depend on the newer, possibly smaller read-only alignment field.
    Ok(DirectAlignment::new(
        out.stx_dio_mem_align as usize,
        u64::from(out.stx_dio_offset_align),
    ))
}

fn unsupported(e: &io::Error) -> bool {
    matches!(
        e.raw_os_error(),
        Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS)
    )
}
