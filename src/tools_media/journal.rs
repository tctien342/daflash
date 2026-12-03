//! AUX-04 durable record: one append-only log per session scope.
//!
//! A session owns one file in the directory its caller supplies, and the file
//! name is derived from the session, so another session cannot address these
//! entries. Only the holder of the descriptor's exclusive lock writes. This
//! layer knows frames, not records: what a payload means belongs to the journal
//! that encodes it.
//!
//! A frame is bounded and self-describing: magic, payload length, a check over
//! that length, the payload and its digest. A reader therefore replays only
//! complete, intact entries and repairs one entry cut short at end of file. Any
//! other mismatch fails closed instead of guessing what an entry meant.

use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;

const MAGIC: [u8; 4] = *b"DFJ1";
const HEADER_BYTES: usize = 12;
const DIGEST_BYTES: usize = 32;
/// One payload is a small record; this bounds what one entry may add.
const MAX_PAYLOAD_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LogError {
    /// Another writer holds this session's log.
    Locked,
    /// The bytes are not a sequence of intact, bounded entries, or the caller
    /// handed this layer a payload that cannot be one.
    Corrupt,
    /// The file failed. This handle is fenced and must not be used again.
    Failed,
}

/// The append-only log of one session.
pub(super) struct Log {
    file: File,
    /// Set by any append failure: the retained bytes no longer describe the
    /// writer's state, so this handle may neither append nor be trusted for a
    /// replay until its session is opened again.
    fenced: bool,
    /// Test hook: let `n` appends through, then fault the next one at its write or
    /// at its sync. No faulty filesystem is needed.
    #[cfg(test)]
    fault: Option<(usize, Fault)>,
}

/// Test hook: where the next injected append failure lands.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum Fault {
    /// The frame never reaches the file.
    Write,
    /// The frame is written and its sync reports the failure.
    Sync,
}

impl Log {
    /// Open or create one session's log, take its writer lock, repair an entry
    /// cut short at end of file and sync the retained bytes.
    ///
    /// The returned payloads are the intact entries in file order.
    pub(super) fn open(directory: &Path, session: u64) -> Result<(Self, Vec<Vec<u8>>), LogError> {
        Self::attach(directory, session, false)
    }

    /// Create this session's log where no file of that name exists yet. A
    /// serving caller uses an engine-owned session ID, so the exclusive create
    /// is what makes the file unreachable from any client-supplied ID.
    pub(super) fn create(directory: &Path, session: u64) -> Result<(Self, Vec<Vec<u8>>), LogError> {
        Self::attach(directory, session, true)
    }

    fn attach(
        directory: &Path,
        session: u64,
        fresh: bool,
    ) -> Result<(Self, Vec<Vec<u8>>), LogError> {
        // The caller owns this directory and has already created it; ancestors are
        // not created here, because their names could not be synced.
        let directory_file = File::open(directory).map_err(|_| LogError::Failed)?;
        let path = directory.join(file_name(session));
        let mut options = OpenOptions::new();
        options.read(true).append(true);
        if fresh {
            options.create_new(true);
        } else {
            options.create(true);
        }
        #[cfg(unix)]
        {
            // Outcomes can carry scratchpad content: keep the file owner-only.
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = match options.open(&path) {
            Ok(file) => file,
            // An existing name is another owner's session: never opened for this
            // fresh scope, exactly as a held lock refuses a second writer.
            Err(error) if fresh && error.kind() == ErrorKind::AlreadyExists => {
                return Err(LogError::Locked);
            }
            Err(_) => return Err(LogError::Failed),
        };
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(LogError::Locked),
            Err(TryLockError::Error(_)) => return Err(LogError::Failed),
        }
        let (payloads, complete) = read(&mut file)?;
        if complete < file.metadata().map_err(|_| LogError::Failed)?.len() {
            // Only an entry cut short at end of file is dropped. The entries
            // above it were validated, so the file is repaired to their boundary.
            file.set_len(complete).map_err(|_| LogError::Failed)?;
        }
        // A previous writer may have left a complete frame in the page cache
        // without its own sync returning, so the retained bytes are made durable
        // before this caller replays them.
        file.sync_all().map_err(|_| LogError::Failed)?;
        // The name is made durable on every open: an earlier writer may have
        // created it and stopped before its own directory sync returned.
        directory_file.sync_all().map_err(|_| LogError::Failed)?;
        Ok((
            Self {
                file,
                fenced: false,
                #[cfg(test)]
                fault: None,
            },
            payloads,
        ))
    }

    /// Append one payload and sync it before returning.
    pub(super) fn append(&mut self, payload: &[u8]) -> Result<(), LogError> {
        if self.fenced {
            return Err(LogError::Failed);
        }
        if payload.len() > MAX_PAYLOAD_BYTES {
            // An entry this layer cannot write leaves the same doubt as a failed
            // write: the caller's state and the file no longer agree.
            self.fenced = true;
            return Err(LogError::Corrupt);
        }
        #[cfg(test)]
        let fault = self.next_fault();
        #[cfg(test)]
        if matches!(fault, Some(Fault::Write)) {
            self.fenced = true;
            return Err(LogError::Failed);
        }
        let frame = frame(payload);
        if self.file.write_all(&frame).is_err() {
            // A partial frame may now sit on disk; a later append would hide it.
            self.fenced = true;
            return Err(LogError::Failed);
        }
        // A frame that was written but whose sync failed may or may not survive,
        // so the caller must not treat it as durable either way.
        #[cfg(test)]
        let sync_failed = matches!(fault, Some(Fault::Sync));
        #[cfg(not(test))]
        let sync_failed = false;
        if sync_failed || self.file.sync_all().is_err() {
            self.fenced = true;
            return Err(LogError::Failed);
        }
        Ok(())
    }

    /// Whether an append failure has fenced this handle.
    pub(super) fn is_fenced(&self) -> bool {
        self.fenced
    }

    /// Test hook: let `appends` writes through, then fault the next append.
    #[cfg(test)]
    pub(super) fn fail_appends_after(&mut self, appends: usize, fault: Fault) {
        self.fault = Some((appends, fault));
    }

    /// Test hook: the fault this append carries, if its turn has come.
    #[cfg(test)]
    fn next_fault(&mut self) -> Option<Fault> {
        let (remaining, fault) = self.fault.as_mut()?;
        if *remaining > 0 {
            *remaining -= 1;
            return None;
        }
        let fault = *fault;
        self.fault = None;
        Some(fault)
    }
}

/// One file per session: another session files its entries apart.
pub(super) fn file_name(session: u64) -> String {
    format!("session-{session:016x}.journal")
}

/// Read the intact entries and the byte boundary after the last one.
fn read(file: &mut File) -> Result<(Vec<Vec<u8>>, u64), LogError> {
    let mut reader = std::io::BufReader::new(file);
    let mut payloads = Vec::new();
    let mut complete = 0u64;
    loop {
        let mut header = [0u8; HEADER_BYTES];
        match fill(&mut reader, &mut header)? {
            // The file ended exactly at an entry boundary.
            None => break,
            // Fewer bytes than a header: an entry cut short at end of file, unless
            // the bytes present could not have begun one.
            Some(filled) if filled < HEADER_BYTES => {
                if !starts_a_frame(&header[..filled]) {
                    return Err(LogError::Corrupt);
                }
                break;
            }
            Some(_) => {}
        }
        let length = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        // A damaged or impossible length cannot be a frame of this format.
        if header[..4] != MAGIC[..] || header[8..] != header_check(&header[4..8])[..] {
            return Err(LogError::Corrupt);
        }
        if length > MAX_PAYLOAD_BYTES {
            return Err(LogError::Corrupt);
        }
        let mut payload = vec![0u8; length];
        match fill(&mut reader, &mut payload)? {
            Some(filled) if filled == length => {}
            _ => break,
        }
        // The payload is complete here, so the digest it must carry is known.
        let expected = Sha256::digest(&payload);
        let mut digest = [0u8; DIGEST_BYTES];
        match fill(&mut reader, &mut digest)? {
            Some(filled) if filled == DIGEST_BYTES && digest[..] == expected[..] => {}
            // Bytes of a known digest that already disagree are damage, not a torn
            // write, so they are never dropped as an incomplete entry.
            Some(filled) if digest[..filled] != expected[..filled] => {
                return Err(LogError::Corrupt);
            }
            _ => break,
        }
        complete += (HEADER_BYTES + length + DIGEST_BYTES) as u64;
        payloads.push(payload);
    }
    Ok((payloads, complete))
}

/// Fill one buffer from the log. `None` means the file ended exactly here, and
/// `Some(n)` with `n < buffer.len()` that only `n` bytes of a would-be entry
/// remain.
fn fill(reader: &mut impl Read, buffer: &mut [u8]) -> Result<Option<usize>, LogError> {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..]) {
            Ok(0) => return Ok((filled > 0).then_some(filled)),
            Ok(count) => filled += count,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return Err(LogError::Failed),
        }
    }
    Ok(Some(filled))
}

/// Whether the bytes left at end of file could be the start of a frame: the magic
/// must match, and once the length is complete the check bytes present must too.
fn starts_a_frame(available: &[u8]) -> bool {
    let magic = available.len().min(MAGIC.len());
    if available[..magic] != MAGIC[..magic] {
        return false;
    }
    if available.len() == MAGIC.len() {
        return true;
    }
    // A partly written length must still admit a length this format accepts; the
    // bytes present are its low ones, and the missing high ones only add.
    let present = (available.len() - MAGIC.len()).min(4);
    let mut length = [0u8; 4];
    length[..present].copy_from_slice(&available[MAGIC.len()..MAGIC.len() + present]);
    if u32::from_le_bytes(length) as usize > MAX_PAYLOAD_BYTES {
        return false;
    }
    if available.len() <= MAGIC.len() + 4 {
        return true;
    }
    let check = header_check(&length);
    let present = (available.len() - MAGIC.len() - 4).min(check.len());
    available[MAGIC.len() + 4..MAGIC.len() + 4 + present] == check[..present]
}

/// A check over the length field, so a damaged length cannot mis-frame the
/// entries that follow it.
fn header_check(length: &[u8]) -> [u8; 4] {
    let mut hasher = Sha256::new();
    hasher.update(MAGIC);
    hasher.update(length);
    let digest = hasher.finalize();
    [digest[0], digest[1], digest[2], digest[3]]
}

/// One complete frame: magic, length, its check, the payload and its digest.
pub(super) fn frame(payload: &[u8]) -> Vec<u8> {
    let length = (payload.len() as u32).to_le_bytes();
    let mut frame = Vec::with_capacity(HEADER_BYTES + payload.len() + DIGEST_BYTES);
    frame.extend_from_slice(&MAGIC);
    frame.extend_from_slice(&length);
    frame.extend_from_slice(&header_check(&length));
    frame.extend_from_slice(payload);
    frame.extend_from_slice(&Sha256::digest(payload));
    frame
}

/// Test fixture: a directory only this test uses, removed when it drops.
#[cfg(test)]
pub(super) struct PrivateDir(pub(super) std::path::PathBuf);

#[cfg(test)]
impl PrivateDir {
    pub(super) fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("daflash-tools-media-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).expect("a private fixture directory");
        Self(path)
    }
}

#[cfg(test)]
impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn only_file(directory: &Path) -> PathBuf {
        let mut entries = std::fs::read_dir(directory).unwrap();
        let entry = entries.next().expect("one log file").unwrap();
        assert!(entries.next().is_none(), "one log file per session");
        entry.path()
    }

    #[test]
    fn intact_entries_survive_reopen_and_a_short_entry_is_dropped() {
        let directory = PrivateDir::new();
        let (mut log, payloads) = Log::open(&directory.0, 7).unwrap();
        assert!(payloads.is_empty());
        log.append(b"first").unwrap();
        log.append(b"second").unwrap();
        drop(log);

        // A writer that stopped mid-entry leaves a prefix at end of file.
        let path = only_file(&directory.0);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(&frame(b"third")[..7]).unwrap();
        drop(file);

        let (mut log, payloads) = Log::open(&directory.0, 7).unwrap();
        assert_eq!(payloads, vec![b"first".to_vec(), b"second".to_vec()]);
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            (frame(b"first").len() + frame(b"second").len()) as u64
        );

        // The repaired file takes a later entry and reopens with it.
        log.append(b"fourth").unwrap();
        drop(log);
        let (_, payloads) = Log::open(&directory.0, 7).unwrap();
        assert_eq!(
            payloads,
            vec![b"first".to_vec(), b"second".to_vec(), b"fourth".to_vec()]
        );
    }

    #[test]
    fn a_damaged_entry_fails_closed() {
        let directory = PrivateDir::new();
        let (mut log, _) = Log::open(&directory.0, 7).unwrap();
        log.append(b"payload").unwrap();
        drop(log);
        let path = only_file(&directory.0);
        let intact = std::fs::read(&path).unwrap();

        // The payload no longer matches its digest.
        let mut damaged = intact.clone();
        damaged[HEADER_BYTES] ^= 0xff;
        std::fs::write(&path, &damaged).unwrap();
        assert_eq!(Log::open(&directory.0, 7).err(), Some(LogError::Corrupt));

        // The length field no longer matches its own check.
        let mut damaged = intact.clone();
        damaged[4] ^= 0x01;
        std::fs::write(&path, &damaged).unwrap();
        assert_eq!(Log::open(&directory.0, 7).err(), Some(LogError::Corrupt));

        // The intact file still opens: only the damaged copies were rejected.
        std::fs::write(&path, &intact).unwrap();
        let (_, payloads) = Log::open(&directory.0, 7).unwrap();
        assert_eq!(payloads, vec![b"payload".to_vec()]);
    }

    #[test]
    fn a_tail_that_could_not_be_a_frame_is_not_repaired() {
        let directory = PrivateDir::new();
        drop(Log::open(&directory.0, 7).unwrap());
        let path = only_file(&directory.0);

        // Bytes this writer never wrote are damage, not a torn entry.
        std::fs::write(&path, b"XXXX\0\0").unwrap();
        let damaged = std::fs::read(&path).unwrap();
        assert_eq!(Log::open(&directory.0, 7).err(), Some(LogError::Corrupt));
        assert_eq!(std::fs::read(&path).unwrap(), damaged);

        // The start of one of its own frames is a torn entry and is dropped.
        std::fs::write(&path, &frame(b"payload")[..7]).unwrap();
        let (_, payloads) = Log::open(&directory.0, 7).unwrap();
        assert!(payloads.is_empty());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
    }

    #[test]
    fn a_payload_with_a_wrong_digest_prefix_is_not_repaired() {
        let directory = PrivateDir::new();
        drop(Log::open(&directory.0, 7).unwrap());
        let path = only_file(&directory.0);
        let whole = frame(b"payload");
        let body = whole.len() - DIGEST_BYTES;

        // Digest bytes that still agree are a torn entry and are dropped.
        let mut matching = whole.clone();
        matching.truncate(body + 5);
        std::fs::write(&path, &matching).unwrap();
        let (_, payloads) = Log::open(&directory.0, 7).unwrap();
        assert!(payloads.is_empty());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);

        // One present digest byte that disagrees is damage: the file is untouched.
        let mut mismatched = whole;
        mismatched.truncate(body + 5);
        mismatched[body] ^= 0xff;
        std::fs::write(&path, &mismatched).unwrap();
        assert_eq!(Log::open(&directory.0, 7).err(), Some(LogError::Corrupt));
        assert_eq!(std::fs::read(&path).unwrap(), mismatched);

        // A partly written length that no accepted length could complete.
        let mut impossible = frame(b"payload");
        impossible.truncate(MAGIC.len() + 3);
        impossible[MAGIC.len()] = 0x01;
        impossible[MAGIC.len() + 1] = 0x00;
        impossible[MAGIC.len() + 2] = 0x01;
        assert!(u32::from_le_bytes([0x01, 0x00, 0x01, 0x00]) as usize > MAX_PAYLOAD_BYTES);
        std::fs::write(&path, &impossible).unwrap();
        assert_eq!(Log::open(&directory.0, 7).err(), Some(LogError::Corrupt));
        assert_eq!(std::fs::read(&path).unwrap(), impossible);
    }

    #[test]
    fn a_fresh_session_is_created_exclusively() {
        let directory = PrivateDir::new();
        let (mut log, payloads) = Log::create(&directory.0, 9).unwrap();
        assert!(payloads.is_empty());
        log.append(b"first").unwrap();
        // The name now exists: a fresh create never opens it as a new scope.
        assert_eq!(Log::create(&directory.0, 9).err(), Some(LogError::Locked));
        // A trusted reopen may still recover the same session.
        drop(log);
        let (_, payloads) = Log::open(&directory.0, 9).unwrap();
        assert_eq!(payloads, vec![b"first".to_vec()]);
    }

    #[test]
    fn one_writer_holds_a_session_log() {
        let directory = PrivateDir::new();
        let (_log, _) = Log::open(&directory.0, 7).unwrap();
        assert_eq!(Log::open(&directory.0, 7).err(), Some(LogError::Locked));
        // Outcomes can carry scratchpad content: the log is owner-only.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = directory.0.join(file_name(7));
            let mode = std::fs::metadata(path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // Another session files its entries apart.
        assert!(Log::open(&directory.0, 8).is_ok());
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 2);
    }

    #[test]
    fn an_append_error_fences_the_handle() {
        let directory = PrivateDir::new();
        let (mut log, _) = Log::open(&directory.0, 7).unwrap();
        log.fail_appends_after(0, Fault::Write);
        assert_eq!(log.append(b"first"), Err(LogError::Failed));
        assert_eq!(log.append(b"second"), Err(LogError::Failed));
        // The failed entry left nothing behind for a reopen to replay.
        drop(log);
        let (mut log, payloads) = Log::open(&directory.0, 7).unwrap();
        assert!(payloads.is_empty());
        // An oversized payload is refused before it can become a frame, and every
        // append error fences the handle rather than leaving it writable.
        let oversized = vec![0u8; MAX_PAYLOAD_BYTES + 1];
        assert_eq!(log.append(&oversized), Err(LogError::Corrupt));
        assert!(log.is_fenced());
        assert_eq!(log.append(b"after"), Err(LogError::Failed));
        drop(log);
        let (_, payloads) = Log::open(&directory.0, 7).unwrap();
        assert!(payloads.is_empty());
    }
}
