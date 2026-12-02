//! Serialized, atomic persistence for the two operator-mutable startup values:
//! `daflash_meta.revision` and `wire.default_max_tokens`.
//!
//! The store keeps the exact bytes it last read or wrote, the identity of the
//! regular file those bytes came from and the mode and ownership seen on that
//! handle. A save is one transaction: verify the target still holds those bytes
//! with that identity and baseline, build the rewritten document, write a fresh
//! same-directory temporary file with `create_new`, `sync_all` it, verify the
//! file once more, rename it over the target, publish the new pair, and finally
//! sync the directory. The rename is the commit point: publishing happens
//! immediately after it, so a failed directory sync still leaves the new bytes
//! readable and only their durability uncertain. Nothing claims a rollback
//! after the rename.
//!
//! The operator owns the directory and the file, so there is no cross-process
//! compare-and-swap: two processes writing the same file each pass their own
//! check. Writers inside this process are serialized by the store, and an
//! external edit landing between the final check and the rename wins that
//! documented race.

use std::fmt;
use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::schema::MAX_DEFAULT_MAX_TOKENS;
use super::source::Baseline;
use super::{StartupOptions, source};

/// The temporary file starts owner-only; the target's baseline mode is applied
/// to the handle before the sync, and group and other never see a partial file.
const TEMP_MODE: u32 = 0o600;

/// The result of one accepted or unchanged apply. The revision always names
/// the value on disk after the call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApplyOutcome {
    Applied {
        revision: u64,
        default_max_tokens: usize,
        /// `false` when the rename succeeded but the directory sync did not:
        /// a restart still reads the new values, a crash may not.
        durable: bool,
    },
    Unchanged {
        revision: u64,
        default_max_tokens: usize,
    },
}

/// Why an apply did not change the file. The variants carry nothing, so a path,
/// a byte or an operating-system error cannot leak into a log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApplyError {
    /// The requested value is outside the accepted bounds or the revision
    /// cannot grow.
    Invalid,
    /// The base revision is stale, or the file was deleted, replaced, edited or
    /// had its mode or owner changed since this store read it. The caller
    /// refreshes and retries.
    Conflict,
    /// The replacement was not persisted. Before the rename the target file and
    /// the snapshot are unchanged; after it, only durability is uncertain.
    Write,
}

struct State {
    revision: u64,
    default_max_tokens: usize,
    /// The exact bytes last read from or written to the target file.
    committed: Vec<u8>,
    /// Device and inode of the regular file those bytes were seen at: the
    /// opened startup handle, or the synced temporary handle that replaced it.
    identity: (u64, u64),
    /// The mode and owner the replacement must keep.
    baseline: Baseline,
    /// A fixture-only failure injected at one commit step.
    #[cfg(test)]
    fault: Fault,
}

/// One commit step a fixture can fail. The release path always runs with
/// [`Fault::None`]; the variants only exist to prove the failure accounting.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum Fault {
    #[default]
    None,
    BeforeRename,
    DirectorySync,
    EditBeforeVerify,
}

struct Inner {
    /// Absolute, canonical location of the regular file.
    path: PathBuf,
    state: Mutex<State>,
    /// The published pair. One short lock, held only while two fields change
    /// and never across a disk operation, so a status read cannot wait for a
    /// write.
    published: Mutex<(u64, usize)>,
    /// One increasing counter per attempt, so a temporary file left by an
    /// earlier crash is skipped instead of truncated.
    attempts: AtomicU64,
}

/// One process-wide, shareable writer for the configured file. Clones share the
/// serialization mutex, the committed bytes and the published pair.
#[derive(Clone)]
pub(crate) struct ApplyStore(Arc<Inner>);

impl fmt::Debug for ApplyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApplyStore([redacted])")
    }
}

impl ApplyStore {
    /// The writer for a file-backed configuration. `None` when the options did
    /// not come from a file, because there is nothing to persist.
    pub(crate) fn from_startup(options: &StartupOptions) -> Option<Self> {
        let source = options.source()?;
        Some(Self(Arc::new(Inner {
            path: source.path().to_owned(),
            published: Mutex::new((options.revision(), options.default_max_tokens())),
            state: Mutex::new(State {
                revision: options.revision(),
                default_max_tokens: options.default_max_tokens(),
                committed: source.bytes().to_vec(),
                identity: source.identity(),
                baseline: source.baseline(),
                #[cfg(test)]
                fault: Fault::None,
            }),
            attempts: AtomicU64::new(0),
        })))
    }

    /// The coherent `(revision, default_max_tokens)` pair every reader may
    /// publish. The lock is held only while a publish changes two fields, so a
    /// read cannot wait for a disk write or observe a half-applied pair.
    pub(crate) fn snapshot(&self) -> (u64, usize) {
        *lock(&self.0.published)
    }

    /// The published completion budget, read without touching the disk.
    pub(crate) fn default_max_tokens(&self) -> usize {
        lock(&self.0.published).1
    }

    /// Persist one completion budget against `base`, the revision the caller
    /// read. A stale base conflicts instead of guessing. Values outside
    /// `1..=4096` and a revision that cannot grow are invalid, and an unchanged
    /// value writes nothing.
    pub(crate) fn apply(
        &self,
        base: u64,
        default_max_tokens: usize,
    ) -> Result<ApplyOutcome, ApplyError> {
        if !(1..=MAX_DEFAULT_MAX_TOKENS).contains(&default_max_tokens) {
            return Err(ApplyError::Invalid);
        }
        let mut state = lock(&self.0.state);
        if base != state.revision {
            return Err(ApplyError::Conflict);
        }
        // Even a submission that changes nothing must know the file is still
        // the one this store read, with the mode and owner it recorded.
        let baseline = verify(&self.0.path, &state)?;
        if default_max_tokens == state.default_max_tokens {
            return Ok(ApplyOutcome::Unchanged {
                revision: state.revision,
                default_max_tokens,
            });
        }
        let revision = base.checked_add(1).ok_or(ApplyError::Invalid)?;
        let bytes = source::updated(&state.committed, revision, default_max_tokens)
            .ok_or(ApplyError::Conflict)?;
        // The rewritten document must parse back as exactly the values this
        // store reports; a splice that does not round-trip is never written.
        let check = StartupOptions::from_bytes(&bytes).map_err(|_| ApplyError::Write)?;
        if check.revision() != revision || check.default_max_tokens() != default_max_tokens {
            return Err(ApplyError::Write);
        }
        let fault = fault_of(&state);
        let identity = match publish(
            &self.0.path,
            &state,
            &bytes,
            baseline,
            &self.0.attempts,
            fault,
        ) {
            Commit::Renamed { identity } => identity,
            Commit::Failed(error) => return Err(error),
        };
        // The rename already replaced the file: record the new bytes and their
        // identity, then publish the pair before the directory sync so a
        // committed change is never left unreported.
        state.revision = revision;
        state.default_max_tokens = default_max_tokens;
        state.committed = bytes;
        state.identity = identity;
        *lock(&self.0.published) = (revision, default_max_tokens);
        let durable = fault != Fault::DirectorySync && sync_directory(&self.0.path);
        Ok(ApplyOutcome::Applied {
            revision,
            default_max_tokens,
            durable,
        })
    }

    /// Fixture seam: make the next apply fail before its rename, with the target
    /// untouched. The Panel socket fixture arms it before boot to drive the
    /// persistence-failure path through the real listener.
    #[cfg(test)]
    pub(crate) fn fail_before_rename(&self) {
        lock(&self.0.state).fault = Fault::BeforeRename;
    }

    /// Fixture seam: fail one named commit step.
    #[cfg(test)]
    pub(super) fn fail(&self, fault: Fault) {
        lock(&self.0.state).fault = fault;
    }
}

fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic elsewhere must not freeze configuration reads or writes: the
    // state is replaced only after a commit, so a poisoned lock still holds a
    // consistent value, and the next apply re-verifies the file from it.
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
fn fault_of(state: &State) -> Fault {
    state.fault
}

#[cfg(not(test))]
fn fault_of(_: &State) -> Fault {
    Fault::None
}

/// The directory that holds an absolute target, or the current directory for a
/// bare file name, so its entry can be synced after the rename.
pub(super) fn directory_of(path: &Path) -> &Path {
    match path.parent() {
        Some(directory) if !directory.as_os_str().is_empty() => directory,
        _ => Path::new("."),
    }
}

/// Check that the target still holds exactly the committed bytes, with the same
/// identity, mode and owner. The baseline is returned for the replacement.
/// A missing, non-regular, replaced, edited, re-moded or re-owned file is a
/// conflict.
fn verify(path: &Path, state: &State) -> Result<Baseline, ApplyError> {
    // Reject replacements such as a directory, symlink or FIFO before open.
    // The opened handle is still checked below; the parent must be trusted.
    let entry = fs::symlink_metadata(path).map_err(|_| ApplyError::Conflict)?;
    if !entry.is_file() || (entry.dev(), entry.ino()) != state.identity {
        return Err(ApplyError::Conflict);
    }
    let file = File::open(path).map_err(|_| ApplyError::Conflict)?;
    let metadata = file.metadata().map_err(|_| ApplyError::Conflict)?;
    if !metadata.is_file() || (metadata.dev(), metadata.ino()) != state.identity {
        return Err(ApplyError::Conflict);
    }
    let baseline = Baseline::of(&metadata);
    if baseline != state.baseline {
        return Err(ApplyError::Conflict);
    }
    let mut bytes = Vec::with_capacity(state.committed.len() + 1);
    file.take(state.committed.len() as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| ApplyError::Conflict)?;
    if bytes != state.committed {
        return Err(ApplyError::Conflict);
    }
    Ok(baseline)
}

enum Commit {
    /// The temporary file was renamed over the target; `identity` is the synced
    /// temporary handle's own device and inode, now the target's.
    Renamed { identity: (u64, u64) },
    /// Nothing replaced the target and the temporary file is gone.
    Failed(ApplyError),
}

/// Write `bytes` to a fresh same-directory temporary file, sync it, verify the
/// target once more and rename it into place. Every failure before the rename
/// removes the temporary file and leaves the target untouched; an edited,
/// re-moded or re-owned target is reported as a conflict.
fn publish(
    path: &Path,
    state: &State,
    bytes: &[u8],
    baseline: Baseline,
    attempts: &AtomicU64,
    fault: Fault,
) -> Commit {
    let Some(name) = path.file_name() else {
        return Commit::Failed(ApplyError::Write);
    };
    let directory = directory_of(path);
    for _ in 0..8 {
        let temporary = directory.join(format!(
            ".{}.daflash.{}.tmp",
            name.to_string_lossy(),
            attempts.fetch_add(1, Ordering::Relaxed)
        ));
        let file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(TEMP_MODE)
            .open(&temporary)
        {
            Ok(file) => file,
            // An existing name is a leftover from an earlier crash: skip it
            // rather than truncate a file this store did not create.
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Commit::Failed(ApplyError::Write),
        };
        let identity = match write_temporary(file, bytes, baseline) {
            Ok(identity) => identity,
            Err(_) => {
                let _ = fs::remove_file(&temporary);
                return Commit::Failed(ApplyError::Write);
            }
        };
        if fault == Fault::BeforeRename {
            let _ = fs::remove_file(&temporary);
            return Commit::Failed(ApplyError::Write);
        }
        #[cfg(test)]
        if fault == Fault::EditBeforeVerify {
            // An external editor lands while the replacement is prepared.
            let _ = OpenOptions::new()
                .append(true)
                .open(path)
                .and_then(|mut target| target.write_all(b"# external edit\n"));
        }
        // The last look happens after the write and immediately before the
        // rename; an edit landing between this check and the rename still wins
        // the race, which is the documented boundary.
        if verify(path, state).is_err() {
            let _ = fs::remove_file(&temporary);
            return Commit::Failed(ApplyError::Conflict);
        }
        match fs::rename(&temporary, path) {
            Ok(()) => return Commit::Renamed { identity },
            Err(_) => {
                let _ = fs::remove_file(&temporary);
                return Commit::Failed(ApplyError::Write);
            }
        }
    }
    Commit::Failed(ApplyError::Write)
}

/// Write, give the temporary file the target's baseline mode and owner, sync
/// it, and report the identity of that same handle. The caller never stats the
/// path again: this handle becomes the target at the rename.
fn write_temporary(
    mut file: File,
    bytes: &[u8],
    baseline: Baseline,
) -> std::io::Result<(u64, u64)> {
    file.write_all(bytes)?;
    // Take the baseline owner first: changing it can clear set-id bits, so the
    // mode is applied afterwards.
    let _ = std::os::unix::fs::fchown(&file, Some(baseline.uid), Some(baseline.gid));
    file.set_permissions(Permissions::from_mode(baseline.mode))?;
    let metadata = file.metadata()?;
    if Baseline::of(&metadata) != baseline {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "the replacement cannot keep the target's mode and owner",
        ));
    }
    file.sync_all()?;
    Ok((metadata.dev(), metadata.ino()))
}

/// Sync the target's directory entry. A bare file name is synced through the
/// current directory. The result is the durability of the committed rename.
fn sync_directory(path: &Path) -> bool {
    File::open(directory_of(path))
        .map(|directory| directory.sync_all().is_ok())
        .unwrap_or(false)
}
