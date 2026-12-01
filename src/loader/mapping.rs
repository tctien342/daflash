use std::{
    fs::{File, Metadata, OpenOptions},
    io::Read,
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    ptr::{self, NonNull},
    slice,
    sync::Arc,
};

use sha2::{Digest, Sha256};

use super::parse_shard;
use crate::manifest::{ShardIndex, TensorInfo};

const COPY_CHUNK: usize = 1 << 20;

/// A shard indexed and read from the same immutable bytes.
pub struct VerifiedShard(Arc<Backing>);

/// Whether a file-backed open authenticates the shard payload against the
/// trusted manifest. Only the hash pass differs, never the length, file type,
/// header, identity or schema checks, and never the caller's immutability
/// obligation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DigestCheck {
    /// Hash every byte of the descriptor and require the manifest digest.
    Verify,
    /// Skip the payload hash: the operator's unverified statement that the file is
    /// the pinned artifact. The open still requires the manifest length, a regular
    /// file, the recorded inode identity and a header the parser can index.
    Trusted,
}

impl DigestCheck {
    fn verifies(self) -> bool {
        matches!(self, Self::Verify)
    }
}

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
    source: Source,
}

/// How a verified shard's immutable bytes are held.
enum Source {
    /// A private copy taken at import; the original path and inode are irrelevant.
    Snapshot,
    /// The opened descriptor of the shard's own file and the path it came from,
    /// kept so the inode can be re-identified without reopening it.
    OpenedFile(HeldShard),
}

/// A shard descriptor opened once, before its holder picks between copying and
/// mapping, so a probed seal and the served bytes always come from one inode:
/// neither route reopens the path.
struct HeldShard {
    file: File,
    path: PathBuf,
    identity: Identity,
    len: usize,
}

impl HeldShard {
    /// Open an ordinary shard file and record its identity. The trusted length is
    /// checked against the opened object; no payload byte is read or mapped.
    fn open(path: &Path, expected_len: u64) -> Result<Self, String> {
        let len = logical_len(expected_len)?;
        // Do not block on a FIFO before we can verify that the opened object is a regular file.
        let file = OpenOptions::new()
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
        Ok(Self {
            file,
            path: path.to_owned(),
            identity: Identity::of(&stat),
            len,
        })
    }

    /// Report whether the kernel seals this exact descriptor as an fs-verity file.
    /// A lack of protection, an unreported attribute or a platform without
    /// `statx` is `false`; only a failed probe is an error.
    fn verity_sealed(&self) -> Result<bool, String> {
        sealed(&self.file).map_err(|e| format!("{}: {e}", self.path.display()))
    }

    /// Copy this descriptor into a private read-only snapshot, verify and index the
    /// copy. The source may change afterwards.
    fn snapshot(mut self, expected_sha256: [u8; 32]) -> Result<VerifiedShard, String> {
        let mapping = Mapping::copy_from(&mut self.file, self.len)?;
        if self
            .file
            .metadata()
            .map_err(|e| format!("restat shard: {e}"))?
            .len()
            != self.len as u64
        {
            return Err("shard source length changed during import".into());
        }
        drop(self.file);

        let digest: [u8; 32] = Sha256::digest(mapping.bytes()).into();
        if digest != expected_sha256 {
            return Err("shard SHA-256 mismatch".into());
        }
        let index = parse_shard(mapping.bytes())?;
        Ok(VerifiedShard(Arc::new(Backing {
            mapping,
            index,
            source: Source::Snapshot,
        })))
    }

    /// Check this descriptor against the manifest, then map the same bytes
    /// read-only and shared.
    ///
    /// # Safety
    /// The caller must keep the opened inode unmodified and untruncated until the
    /// last view of the returned shard is dropped. `open_file_backed` takes that
    /// promise from its operator; the automatic pack takes it from the kernel's
    /// fs-verity seal that `verity_sealed` reported for this descriptor. A
    /// `Trusted` open additionally asserts the manifest digest without this
    /// constructor checking it.
    unsafe fn map(
        self,
        expected_sha256: [u8; 32],
        digest: DigestCheck,
    ) -> Result<VerifiedShard, String> {
        self.unchanged("shard path does not name the opened inode")?;
        if digest.verifies() {
            // Hash with bounded buffered reads; this maps nothing and prefaults no
            // weight page into this process.
            if hash_descriptor(&self.file, self.len)? != expected_sha256 {
                return Err("shard SHA-256 mismatch".into());
            }
        }
        // Last check before the bytes become readable; publication repeats it.
        self.unchanged("shard source changed before mapping")?;
        // SAFETY: `self.file` is the ordinary inode whose bytes were just hashed,
        // and this constructor's caller keeps that inode unmodified and
        // untruncated for as long as any view exists. The mapping is read-only and
        // shared.
        let mapping = unsafe { Mapping::map_shared(&self.file, self.len)? };
        // The digest and this index cover the same bytes; parse_shard reads only the
        // bounded header of the mapping.
        let index = parse_shard(mapping.bytes())?;
        // Announce a shard that is now servable without its payload digest. A
        // shard refused above printed nothing, because it serves no byte.
        if !digest.verifies() {
            self.report_skipped_digest(&expected_sha256);
        }
        Ok(VerifiedShard(Arc::new(Backing {
            mapping,
            index,
            source: Source::OpenedFile(self),
        })))
    }

    fn unchanged(&self, phase: &str) -> Result<(), String> {
        unchanged(&self.file, &self.path, &self.identity, phase)
    }

    /// Announce a skipped payload hash with the digest it did not check and the
    /// identity recorded for this descriptor, so an unverified route is never
    /// silent. `unchanged` has just confirmed the identity is the live one.
    fn report_skipped_digest(&self, expected_sha256: &[u8; 32]) {
        let digest: String = expected_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let identity = &self.identity;
        eprintln!(
            "daflash: trusted_weights file={} hash_skipped=true manifest_sha256={digest} \
             unverified=true dev={} inode={} size={} mtime_ns={}.{:09} ctime_ns={}.{:09}",
            self.path.display(),
            identity.dev,
            identity.ino,
            identity.size,
            identity.mtime.0,
            identity.mtime.1,
            identity.ctime.0,
            identity.ctime.1
        );
    }
}

/// Identity of one opened ordinary inode.
///
/// A mismatch means the bytes may have changed since verification. This is
/// detection, not protection: while a read-only shared view exists, another
/// writer's overwrite is observable through the mapping and a truncation can
/// fault a reader (SIGBUS on Linux).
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

impl VerifiedShard {
    /// Import a shard from an ordinary file. The source itself is never mapped.
    /// `expected_len` is the exact byte budget for this snapshot and both inputs
    /// must come from a trusted manifest. Callers must budget the sum of all
    /// simultaneously live snapshots before opening a pack.
    pub fn open(path: &Path, expected_len: u64, expected_sha256: [u8; 32]) -> Result<Self, String> {
        HeldShard::open(path, expected_len)
            .and_then(|held| held.snapshot(expected_sha256))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Map a shard from its own file instead of importing a private snapshot,
    /// hashing the payload before the bytes become readable.
    ///
    /// # Safety
    /// The operator must keep every opened shard inode unmodified and untruncated
    /// from the open here until the last `VerifiedShard` or `TensorView` derived
    /// from it is dropped. The checks below refuse a source that changed before the
    /// last one; they cannot prevent an external write, which a mapping neither
    /// observes nor makes safe. There is no safe variant and no boolean that waives
    /// this.
    pub unsafe fn open_file_backed(
        path: &Path,
        expected_len: u64,
        expected_sha256: [u8; 32],
    ) -> Result<Self, String> {
        // SAFETY: Forwarded unchanged; this wrapper adds no protection.
        unsafe { Self::open_mapped(path, expected_len, expected_sha256, DigestCheck::Verify) }
    }

    /// Map a shard from its own file without hashing its payload: the operator's
    /// unverified statement that the file content is the manifest's pinned
    /// artifact. Every other check of `open_file_backed` still runs, and each
    /// served shard prints the digest it skipped with its descriptor identity.
    ///
    /// # Safety
    /// The immutability obligation of `open_file_backed` is unchanged; this adds
    /// the unverified content statement described above.
    pub unsafe fn open_trusted_file_backed(
        path: &Path,
        expected_len: u64,
        expected_sha256: [u8; 32],
    ) -> Result<Self, String> {
        // SAFETY: Forwarded unchanged; trusting the digest waives no identity check.
        unsafe { Self::open_mapped(path, expected_len, expected_sha256, DigestCheck::Trusted) }
    }

    /// The one implementation both mapped constructors share.
    unsafe fn open_mapped(
        path: &Path,
        expected_len: u64,
        expected_sha256: [u8; 32],
        digest: DigestCheck,
    ) -> Result<Self, String> {
        let held =
            HeldShard::open(path, expected_len).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: Every caller of this private helper requires the opened inode to
        // stay unmodified and untruncated for as long as a view exists.
        unsafe { held.map(expected_sha256, digest) }.map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Open one ordered pack of pinned shards, letting the kernel choose the route:
    /// map every shard only when each opened descriptor reports an fs-verity seal,
    /// and otherwise copy them all. No operator promise is needed here, because a
    /// sealed inode is read-only and the kernel verifies every mapped page.
    ///
    /// Each shard is opened once, before any payload is read, so a seal and the
    /// bytes it protects are the same inode. A failed probe and every later I/O,
    /// digest or parse failure is returned, never hidden by a fallback.
    pub(crate) fn open_pack_auto(pins: &[(&Path, u64, [u8; 32])]) -> Result<Vec<Self>, String> {
        let held = pins
            .iter()
            .map(|&(path, len, _)| {
                HeldShard::open(path, len).map_err(|e| format!("{}: {e}", path.display()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Probe every descriptor, not only until the first unsealed one: the pack
        // takes one policy, and a later probe can still report a real failure.
        let mut sealed = true;
        for shard in &held {
            sealed &= shard.verity_sealed()?;
        }
        let shards = pins
            .iter()
            .zip(held)
            .map(|(&(path, _, sha256), shard)| {
                let shard = if sealed {
                    // SAFETY: The kernel reported an fs-verity seal on this exact
                    // descriptor, so the filesystem refuses any write or truncation
                    // to that inode and verifies every page a reader faults in.
                    unsafe { shard.map(sha256, DigestCheck::Verify) }
                } else {
                    shard.snapshot(sha256)
                };
                shard.map_err(|e| format!("{}: {e}", path.display()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(shards)
    }

    /// Re-identify a file-backed shard without rehashing it: the retained
    /// descriptor and the recorded path must still name the verified inode. An
    /// imported snapshot is independent of its original inode and always passes.
    pub fn verify_unchanged(&self) -> Result<(), String> {
        match &self.0.source {
            Source::OpenedFile(held) => held.unchanged("shard source changed after verification"),
            Source::Snapshot => Ok(()),
        }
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

    /// The length of this shard's read-only shared file mapping, or `None` when the
    /// bytes are an imported snapshot. Only a mapped file has pages behind it that
    /// a warmup may read ahead; a snapshot is anonymous and reads no storage.
    pub(crate) fn file_mapping_len(&self) -> Option<usize> {
        match self.0.source {
            Source::OpenedFile(_) => Some(self.0.mapping.len),
            Source::Snapshot => None,
        }
    }

    /// Ask the kernel to read up to `len` bytes of this shard's file mapping ahead
    /// from `offset`. No tensor byte is read in this process and no lock is taken:
    /// the kernel only queues readahead for the file this mapping shares with every
    /// other reader. `Ok(None)` reports a platform with no page advice so a caller
    /// logs the skip instead of counting a hint that did nothing.
    ///
    /// The immutability obligation of the mapped constructors is unchanged: this
    /// reads pages of the same mapping, never another inode, and a truncated source
    /// faults a reader here exactly as it does on any other access.
    pub(crate) fn advise_pages(&self, offset: usize, len: usize) -> Result<Option<usize>, String> {
        if self.file_mapping_len().is_none() {
            return Ok(Some(0));
        }
        let end = offset
            .checked_add(len)
            .ok_or("shard advice range overflow")?;
        if end > self.0.mapping.len {
            return Err("shard advice range exceeds the mapping".into());
        }
        self.0.mapping.advise(offset, len)
    }
}

/// Bound a trusted manifest length for both import modes, so the same logical
/// artifact ceiling applies whether the shard is copied or mapped.
fn logical_len(expected_len: u64) -> Result<usize, String> {
    usize::try_from(expected_len)
        .ok()
        .filter(|&n| (24..=isize::MAX as usize).contains(&n))
        .ok_or_else(|| {
            "expected GGUF shard length does not fit a nonempty slice with a header".into()
        })
}

/// Report whether the kernel seals this opened descriptor as an fs-verity file.
/// Both the attribute bit and the mask bit that says the filesystem reports it
/// must be set: an absent mask is not evidence of protection. A sealed inode is
/// read-only and the kernel verifies every page a reader faults in, so no external
/// writer can change bytes a reader holds.
#[cfg(target_os = "linux")]
fn sealed(file: &File) -> Result<bool, String> {
    const VERITY: u64 = libc::STATX_ATTR_VERITY as u64;
    let mut out = std::mem::MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: An empty C string with AT_EMPTY_PATH probes the live descriptor
    // itself, and the kernel writes at most the ABI-sized `libc::statx` storage
    // that `out` holds.
    let rc = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_BASIC_STATS,
            out.as_mut_ptr(),
        )
    };
    if rc == -1 {
        let error = std::io::Error::last_os_error();
        // A kernel or C library without statx reports no protection at all.
        return match error.raw_os_error() {
            Some(libc::ENOSYS) => Ok(false),
            _ => Err(format!("probe shard protection: {error}")),
        };
    }
    // SAFETY: The call succeeded, so the kernel filled the zeroed buffer.
    let out = unsafe { out.assume_init() };
    Ok(out.stx_attributes & out.stx_attributes_mask & VERITY == VERITY)
}

/// Without `statx` there is no kernel seal to report, so the caller copies.
#[cfg(not(target_os = "linux"))]
fn sealed(_file: &File) -> Result<bool, String> {
    Ok(false)
}

/// Hash exactly `len` bytes of an opened descriptor with bounded buffered reads.
fn hash_descriptor(file: &File, len: usize) -> Result<[u8; 32], String> {
    let mut chunk = vec![0u8; COPY_CHUNK];
    let mut hasher = Sha256::new();
    let mut at = 0;
    while at < len {
        let end = (at + COPY_CHUNK).min(len);
        let bytes = &mut chunk[..end - at];
        file.read_exact_at(bytes, at as u64)
            .map_err(|e| format!("hash shard: {e}"))?;
        hasher.update(&*bytes);
        at = end;
    }
    Ok(hasher.finalize().into())
}

/// Require the retained descriptor and the path to both still carry the verified
/// identity, and name that path when they do not.
fn unchanged(file: &File, path: &Path, identity: &Identity, phase: &str) -> Result<(), String> {
    let stat = |meta: std::io::Result<Metadata>, from: &str| {
        meta.map(|m| Identity::of(&m))
            .map_err(|e| format!("{}: stat {from}: {e}", path.display()))
    };
    let descriptor = stat(file.metadata(), "descriptor")?;
    let named = stat(std::fs::metadata(path), "path")?;
    if descriptor != *identity || named != *identity {
        return Err(format!("{}: {phase}", path.display()));
    }
    Ok(())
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

// SAFETY: Both constructors publish read-only bytes only: an anonymous mapping
// filled and protected before return, or a read-only shared mapping of an inode
// whose immutability the unsafe constructor's caller guarantees. Access is
// shared and Drop needs ownership, so no mutation or unmapping can race a borrow.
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

    /// Map exactly `len` read-only bytes of an already verified ordinary file.
    ///
    /// # Safety
    /// `file` must be the retained descriptor of an inode whose bytes stay
    /// unmodified and untruncated for the whole life of the returned mapping,
    /// and `len` must be that inode's exact length. Only then can every checked
    /// tensor range denote the same immutable bytes the digest authenticated.
    unsafe fn map_shared(file: &File, len: usize) -> Result<Self, String> {
        // SAFETY: The caller guarantees the length is the file's exact size and that
        // the inode cannot change. The OS selects the address, the protection is
        // read-only, and MAP_SHARED publishes no write from this process.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(format!("map shard: {}", std::io::Error::last_os_error()));
        }
        let Some(base) = NonNull::new(raw.cast::<u8>()) else {
            // SAFETY: mmap succeeded at a null address, which Rust cannot slice.
            // Release the returned mapping with its original length.
            unsafe { libc::munmap(raw, len) };
            return Err("cannot represent shard mapping at a null address".into());
        };
        Ok(Self { base, len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: Both constructors publish read-only bytes of exactly this length:
        // copy_from fills and protects an anonymous mapping, map_shared maps an inode
        // its caller keeps immutable. The borrow keeps the mapping alive and no
        // writable alias exists.
        unsafe { slice::from_raw_parts(self.base.as_ptr(), self.len) }
    }

    /// Queue kernel readahead for `len` bytes at `offset`, which a caller checked
    /// lies inside this mapping.
    #[cfg(target_os = "linux")]
    fn advise(&self, offset: usize, len: usize) -> Result<Option<usize>, String> {
        // SAFETY: The checked range lies inside this mapping, which this owner holds
        // for the whole call. `madvise` reads no byte and changes neither the
        // contents nor the protection of this read-only mapping; it only asks the
        // kernel to read that range of the mapped file ahead of demand.
        let rc = unsafe {
            libc::madvise(
                self.base.as_ptr().add(offset).cast(),
                len,
                libc::MADV_WILLNEED,
            )
        };
        if rc != 0 {
            return Err(format!(
                "advise shard pages: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(Some(len))
    }

    /// Without `MADV_WILLNEED` there is nothing to advise, so a warmup logs the skip.
    #[cfg(not(target_os = "linux"))]
    fn advise(&self, _offset: usize, _len: usize) -> Result<Option<usize>, String> {
        Ok(None)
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
