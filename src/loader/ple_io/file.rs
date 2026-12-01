//! Retained descriptor transport. Generation authorization belongs to its caller.
use std::{fs::File, io, os::unix::fs::FileExt};

use super::positional::{DirectAlignment, Path, ReadAt};

pub(super) struct FileTransport<'a> {
    buffered: &'a File,
    expected_len: u64,
    #[cfg(target_os = "linux")]
    direct: Option<super::linux::DirectFile>,
}

impl<'a> FileTransport<'a> {
    pub(super) fn new(buffered: &'a File, expected_len: u64) -> io::Result<Self> {
        let meta = buffered.metadata()?;
        if !meta.is_file() || meta.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected backing type or length",
            ));
        }
        #[cfg(target_os = "linux")]
        super::linux::require_buffered(buffered)?;
        Ok(Self {
            buffered,
            expected_len,
            #[cfg(target_os = "linux")]
            direct: None,
        })
    }

    /// Candidate capability discovery only. No attempt to read a block device or
    /// guess requirements for a filesystem that doesn't report alignment.
    pub(super) fn enable_direct(&mut self) -> io::Result<Option<DirectAlignment>> {
        #[cfg(target_os = "linux")]
        {
            self.direct = super::linux::DirectFile::open_same_inode(self.buffered)?;
            Ok(self.direct.as_ref().map(|d| d.alignment))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(None)
        }
    }
}

impl ReadAt for FileTransport<'_> {
    fn check_len(&self, planned_len: u64) -> io::Result<()> {
        if planned_len != self.expected_len || self.buffered.metadata()?.len() != self.expected_len
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "backing length changed or plan mismatched",
            ));
        }
        Ok(())
    }

    fn check_direct(&self, _offset: u64, _dst: &[u8]) -> io::Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(direct) = &self.direct {
            if !direct.alignment.accepts(_offset, _dst) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "stale direct alignment plan",
                ));
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn read_at(&self, path: Path, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        match path {
            Path::Buffered => self.buffered.read_at(dst, offset),
            Path::DirectFlagged => {
                #[cfg(target_os = "linux")]
                if let Some(direct) = &self.direct {
                    return direct.read_at(offset, dst);
                }
                Err(io::ErrorKind::Unsupported.into())
            }
        }
    }
}
