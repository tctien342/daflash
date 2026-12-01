//! Offline LOD-02/04 candidate. Positional integrity is not inode immutability.

use std::{
    ffi::{CString, OsStr},
    fs::{File, OpenOptions},
    io,
    os::{
        fd::{AsRawFd, BorrowedFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::FileExt, fs::OpenOptionsExt},
    },
    path::Path,
    sync::Arc,
};

use sha2::{Digest, Sha256};

use crate::manifest::{DType, ShardIndex};

mod format;
mod import;
mod merkle;

use format::{FOOTER_BYTES, Footer};
pub(crate) use import::{ImportError, import};
use merkle::{BLOCK_BYTES, HASH_BYTES, Layout, branch, leaf};

const WORKSPACE_BYTES: usize = BLOCK_BYTES + HASH_BYTES;
type Hash = [u8; HASH_BYTES];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SplitPin {
    Standalone,
    Split {
        ordinal: u16,
        count: u16,
        total_tensors: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SourcePin {
    pub(crate) revision: Hash,
    pub(crate) shard_sha256: Hash,
    pub(crate) shard_len: u64,
    pub(crate) topology: SplitPin,
}

/// Obtain from the trusted importer, persist separately from the untrusted object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BackingPin {
    pub(crate) shard_len: u64,
    pub(crate) footer_sha256: Hash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BackingIdentity {
    pub(crate) revision: Hash,
    pub(crate) shard_sha256: Hash,
    pub(crate) footer_sha256: Hash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PleDescriptor {
    pub(crate) offset: u64,
    pub(crate) dtype: DType,
    pub(crate) width: u64,
    pub(crate) row_count: u64,
    pub(crate) row_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Error {
    Io(io::ErrorKind),
    NotRegular,
    Length,
    Digest,
    Header(String),
    Topology,
    Descriptor,
    Pin,
    ShortRead,
    Proof,
    Range,
    Generation,
    Buffer,
}

impl From<io::Error> for Error {
    fn from(value: io::Error) -> Self {
        Self::Io(value.kind())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReadTraffic {
    pub(crate) data_bytes: u64,
    pub(crate) proof_bytes: u64,
    pub(crate) data_issued_bytes: u64,
    pub(crate) proof_issued_bytes: u64,
    pub(crate) data_calls: u64,
    pub(crate) proof_calls: u64,
}

#[derive(Default)]
struct ReadCount {
    fetched: u64,
    issued: u64,
    calls: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReadFailure {
    pub(crate) error: Error,
    pub(crate) traffic: ReadTraffic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReadPlan {
    pub(crate) workspace_len: usize,
    pub(crate) workspace_align: usize,
}

struct Inner {
    file: File,
    layout: Layout,
    footer: Footer,
    identity: BackingIdentity,
}

#[derive(Clone)]
pub(crate) struct Backing(Arc<Inner>);

#[derive(Clone)]
pub(crate) struct BackedRange {
    backing: Backing,
    offset: u64,
    len: usize,
}

impl BackedRange {
    pub(crate) fn identity(&self) -> BackingIdentity {
        self.backing.identity()
    }
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Backing {
    pub(crate) fn reopen(path: &Path, pin: BackingPin) -> Result<(Self, u64), Error> {
        Self::reopen_with(pin, || open_regular(path))
    }

    /// Resolve one raw basename against the caller's trusted directory. Only
    /// the external pin authenticates the object; the FD anchors lookup.
    pub(crate) fn reopen_at(
        directory: BorrowedFd<'_>,
        basename: &OsStr,
        pin: BackingPin,
    ) -> Result<(Self, u64), Error> {
        let bytes = basename.as_bytes();
        let invalid = Error::Io(io::ErrorKind::InvalidInput);
        if bytes.is_empty() || bytes == b"." || bytes == b".." || bytes.contains(&b'/') {
            return Err(invalid);
        }
        let name = CString::new(bytes).map_err(|_| invalid)?;
        Self::reopen_with(pin, || {
            // SAFETY: the directory FD is borrowed for the call, `name` is a
            // live NUL-terminated basename, and no creation flag needs a mode.
            let fd = unsafe {
                libc::openat(
                    directory.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error().into());
            }
            // SAFETY: successful openat returned a new, uniquely owned FD.
            require_regular(unsafe { File::from_raw_fd(fd) })
        })
    }

    fn reopen_with(
        pin: BackingPin,
        open: impl FnOnce() -> Result<File, Error>,
    ) -> Result<(Self, u64), Error> {
        let layout = Layout::new(pin.shard_len)?;
        let file = open()?;
        if file.metadata()?.len() != layout.object_end() {
            return Err(Error::Length);
        }
        let mut bytes = [0; FOOTER_BYTES];
        let mut fetched = ReadCount::default();
        read_exact(&file, layout.footer_offset(), &mut bytes, &mut fetched)?;
        if Hash::from(Sha256::digest(bytes)) != pin.footer_sha256 {
            return Err(Error::Pin);
        }
        let footer = Footer::decode(&bytes, pin.shard_len)?;
        let identity = BackingIdentity {
            revision: footer.source.revision,
            shard_sha256: footer.source.shard_sha256,
            footer_sha256: pin.footer_sha256,
        };
        Ok((
            Self(Arc::new(Inner {
                file,
                layout,
                footer,
                identity,
            })),
            fetched.fetched,
        ))
    }

    pub(crate) fn identity(&self) -> BackingIdentity {
        self.0.identity
    }

    #[cfg(test)]
    pub(crate) fn descriptor_observation(&self) -> io::Result<(std::os::fd::RawFd, u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let file = &self.0.file;
        let meta = file.metadata()?;
        Ok((file.as_raw_fd(), meta.dev(), meta.ino()))
    }
    pub(crate) fn descriptor(&self) -> PleDescriptor {
        self.0.footer.ple
    }
    pub(crate) fn source_pin(&self) -> SourcePin {
        self.0.footer.source
    }
    pub(crate) fn index(&self) -> ShardIndex {
        self.0.footer.index()
    }

    pub(crate) fn rows(&self, first: u64, count: u64) -> Result<BackedRange, Error> {
        let ple = self.descriptor();
        if count == 0
            || first
                .checked_add(count)
                .is_none_or(|end| end > ple.row_count)
        {
            return Err(Error::Range);
        }
        // Authenticated descriptor validation already bounded the full table by shard_len.
        let offset = ple.offset + first * ple.row_bytes as u64;
        let len = (count * ple.row_bytes as u64) as usize;
        Ok(BackedRange {
            backing: self.clone(),
            offset,
            len,
        })
    }

    pub(crate) fn plan(&self, range: &BackedRange) -> Result<ReadPlan, Error> {
        if self.identity() != range.identity() {
            return Err(Error::Generation);
        }
        let ple = self.descriptor();
        let table_end = ple.offset + ple.row_count * ple.row_bytes as u64;
        if range.is_empty()
            || range.offset() < ple.offset
            || range
                .offset()
                .checked_add(range.len() as u64)
                .is_none_or(|end| end > table_end)
        {
            return Err(Error::Range);
        }
        Ok(ReadPlan {
            workspace_len: WORKSPACE_BYTES,
            workspace_align: 1,
        })
    }

    pub(crate) fn read_into(
        &self,
        range: &BackedRange,
        dst: &mut [u8],
        workspace: &mut [u8],
    ) -> Result<ReadTraffic, ReadFailure> {
        let (mut data, mut proof_io) = (ReadCount::default(), ReadCount::default());
        let result = (|| {
            let plan = self.plan(range)?;
            if dst.len() != range.len() || workspace.len() < plan.workspace_len {
                return Err(Error::Buffer);
            }
            let (block, proof) = workspace[..WORKSPACE_BYTES].split_at_mut(BLOCK_BYTES);
            let proof: &mut Hash = proof.try_into().unwrap();
            let limit = range.offset() + range.len() as u64;
            let mut at = range.offset();
            let mut copied = 0;
            while at < limit {
                let block_id = at / BLOCK_BYTES as u64;
                let block_offset = block_id * BLOCK_BYTES as u64;
                let len = self.0.layout.block_len(block_id);
                let block = &mut block[..len];
                read_exact(&self.0.file, block_offset, block, &mut data)?;
                self.verify_block(block_id, block, proof, &mut proof_io)?;
                let start = (at - block_offset) as usize;
                let count = (len - start).min(dst.len() - copied);
                dst[copied..copied + count].copy_from_slice(&block[start..start + count]);
                at += count as u64;
                copied += count;
            }
            Ok(())
        })();
        let traffic = ReadTraffic {
            data_bytes: data.fetched,
            proof_bytes: proof_io.fetched,
            data_issued_bytes: data.issued,
            proof_issued_bytes: proof_io.issued,
            data_calls: data.calls,
            proof_calls: proof_io.calls,
        };
        result.map(|()| traffic).map_err(|error| {
            dst.fill(0);
            ReadFailure { error, traffic }
        })
    }

    fn verify_block(
        &self,
        mut node: u64,
        data: &[u8],
        proof: &mut Hash,
        fetched: &mut ReadCount,
    ) -> Result<(), Error> {
        let mut hash = leaf(node, data);
        for level in self.0.layout.nonroot_levels() {
            let sibling = node ^ 1;
            if sibling < level.count {
                read_exact(&self.0.file, level.offset(sibling), proof, fetched)?;
                hash = if node.is_multiple_of(2) {
                    branch(&hash, proof)
                } else {
                    branch(proof, &hash)
                };
            } else {
                hash = branch(&hash, &hash);
            }
            node /= 2;
        }
        if hash != self.0.footer.root {
            return Err(Error::Proof);
        }
        Ok(())
    }
}

fn open_regular(path: &Path) -> Result<File, Error> {
    // Do not wait on a FIFO or accept a final symlink as a backing object.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    require_regular(file)
}

fn require_regular(file: File) -> Result<File, Error> {
    if !file.metadata()?.is_file() {
        return Err(Error::NotRegular);
    }
    Ok(file)
}

fn read_exact(
    file: &File,
    mut at: u64,
    mut dst: &mut [u8],
    count: &mut ReadCount,
) -> Result<(), Error> {
    while !dst.is_empty() {
        count.calls = count.calls.checked_add(1).ok_or(Error::Length)?;
        count.issued = count
            .issued
            .checked_add(dst.len() as u64)
            .ok_or(Error::Length)?;
        match file.read_at(dst, at) {
            Ok(0) => return Err(Error::ShortRead),
            Ok(n) => {
                count.fetched = count.fetched.checked_add(n as u64).ok_or(Error::Length)?;
                at += n as u64;
                dst = &mut dst[n..];
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
