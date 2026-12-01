use std::{
    fs::{File, OpenOptions},
    io::Read,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    ptr::{self, NonNull},
    slice,
    sync::Arc,
};

use sha2::{Digest, Sha256};

use super::parse_shard;
use crate::manifest::{ShardIndex, TensorInfo};

const COPY_CHUNK: usize = 1 << 20;

/// A shard indexed and hashed on the same read-only anonymous snapshot.
pub struct VerifiedShard(Arc<Backing>);

/// A checked tensor range and a lease on its shard. Clone or move this lease
/// into an asynchronous consumer and retain it through that consumer's completion.
#[derive(Clone)]
pub struct TensorView {
    backing: Arc<Backing>,
    index: usize,
}

struct Backing {
    mapping: Mapping,
    index: ShardIndex,
}

impl VerifiedShard {
    /// Import a shard from an ordinary file. The source itself is never mapped.
    /// `expected_len` is the exact byte budget for this snapshot and both inputs
    /// must come from a trusted manifest. Callers must budget the sum of all
    /// simultaneously live snapshots before opening a pack.
    pub fn open(path: &Path, expected_len: u64, expected_sha256: [u8; 32]) -> Result<Self, String> {
        Self::snapshot(path, expected_len, expected_sha256)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    fn snapshot(path: &Path, expected_len: u64, expected_sha256: [u8; 32]) -> Result<Self, String> {
        let len = usize::try_from(expected_len)
            .ok()
            .filter(|&n| (24..=isize::MAX as usize).contains(&n))
            .ok_or("expected GGUF shard length does not fit a nonempty slice with a header")?;
        // Do not block on a FIFO before we can verify that the opened object is a regular file.
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
            .map_err(|e| format!("open shard: {e}"))?;
        let stat = file.metadata().map_err(|e| format!("stat shard: {e}"))?;
        if !stat.is_file() {
            return Err("shard source is not a regular file".into());
        }
        if stat.len() != expected_len {
            return Err(format!(
                "shard length {} differs from expected {expected_len}",
                stat.len()
            ));
        }

        let mapping = Mapping::copy_from(&mut file, len)?;
        if file
            .metadata()
            .map_err(|e| format!("restat shard: {e}"))?
            .len()
            != expected_len
        {
            return Err("shard source length changed during import".into());
        }
        drop(file);

        let digest: [u8; 32] = Sha256::digest(mapping.bytes()).into();
        if digest != expected_sha256 {
            return Err("shard SHA-256 mismatch".into());
        }
        let index = parse_shard(mapping.bytes())?;
        Ok(Self(Arc::new(Backing { mapping, index })))
    }

    pub fn index(&self) -> &ShardIndex {
        &self.0.index
    }

    /// Borrow a checked tensor from this snapshot without cloning its owner.
    #[cfg(test)]
    pub(super) fn tensor_ref(&self, name: &str) -> Option<(&TensorInfo, &[u8])> {
        let backing = &self.0;
        let info = backing.index.tensors.iter().find(|t| t.name == name)?;
        // parse_shard checked this range against the same immutable mapping.
        let bytes = backing.mapping.bytes().get(info.range.clone())?;
        Some((info, bytes))
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView> {
        let index = self.0.index.tensors.iter().position(|t| t.name == name)?;
        Some(TensorView {
            backing: Arc::clone(&self.0),
            index,
        })
    }
}

impl TensorView {
    pub fn info(&self) -> &TensorInfo {
        &self.backing.index.tensors[self.index]
    }

    pub fn bytes(&self) -> &[u8] {
        &self.backing.mapping.bytes()[self.info().range.clone()]
    }
}

struct Mapping {
    base: NonNull<u8>,
    len: usize,
}

// SAFETY: The private constructor fills this private anonymous mapping with no
// aliases and makes it read-only before returning. Subsequent access is shared;
// Drop needs ownership, so it cannot unmap during any borrow.
unsafe impl Send for Mapping {}
// SAFETY: As above, no mutation or unmapping can race a shared borrow.
unsafe impl Sync for Mapping {}

impl Mapping {
    fn copy_from(file: &mut File, len: usize) -> Result<Self, String> {
        // SAFETY: The caller checked len against isize::MAX and the header minimum.
        // The OS selects the address; no other mapping is replaced and no file is mapped.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(format!(
                "allocate shard snapshot: {}",
                std::io::Error::last_os_error()
            ));
        }
        let Some(base) = NonNull::new(raw.cast::<u8>()) else {
            // SAFETY: mmap succeeded but returned a null address, which Rust cannot
            // turn into a slice. Release the returned mapping with its original length.
            unsafe { libc::munmap(raw, len) };
            return Err("cannot represent shard snapshot at a null address".into());
        };
        let mapping = Self { base, len };

        // SAFETY: This one mapping is initialized (anonymous mmap zero-fills),
        // writable, non-null, and exclusively owned; the borrow ends before mprotect.
        let bytes = unsafe { slice::from_raw_parts_mut(base.as_ptr(), len) };
        for chunk in bytes.chunks_mut(COPY_CHUNK) {
            file.read_exact(chunk)
                .map_err(|e| format!("copy shard snapshot: {e}"))?;
        }
        // SAFETY: Same mapping returned by mmap, with page-aligned start and original
        // length. All writes have finished and there are no live borrows into it.
        if unsafe { libc::mprotect(raw, len, libc::PROT_READ) } != 0 {
            return Err(format!(
                "protect shard snapshot: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(mapping)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: Only successfully protected mappings can reach this method;
        // initialization and the slice bounds were established by copy_from.
        // The borrow keeps the mapping alive and no writable aliases exist.
        unsafe { slice::from_raw_parts(self.base.as_ptr(), self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: This exclusive owner holds the original address and length, and
        // no slices into it can outlive this drop. This also cleans up failed imports.
        unsafe { libc::munmap(self.base.as_ptr().cast(), self.len) };
    }
}

#[cfg(test)]
impl VerifiedShard {
    pub(super) fn backing_liveness(&self) -> impl Fn() -> bool + use<> {
        let weak = Arc::downgrade(&self.0);
        move || weak.strong_count() > 0
    }
}
