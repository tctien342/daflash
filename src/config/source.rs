//! The file-backed side of a loaded startup document: its resolved location,
//! the exact validated bytes, the identity of the opened regular file and the
//! value rewrite the store persists.
//!
//! The operator selects a path once. A symlink is followed at load into an
//! absolute canonical location, so a save replaces the real file and leaves the
//! operator's link in place; a broken link or a directory is a read error. The
//! mode and ownership seen on the opened handle become the baseline a save
//! requires and reproduces.
//!
//! A save replaces only the plain scalar tokens of the two persisted values and
//! copies every other byte, so operator comments, ordering, quoting style and
//! unrelated settings such as the credential reference survive unchanged.
//! Nothing here writes; [`super::store`] owns the durable replacement.

use std::fmt;
use std::fs::{File, Metadata};
use std::io::Read;
use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use super::yaml::{self, Leaf};
use super::{ConfigError, MAX_CONFIG_BYTES};

/// Mode and ownership of the selected file when it was loaded. A save refuses
/// a file whose mode or owner changed since then, and gives the replacement the
/// same values.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Baseline {
    pub(super) mode: u32,
    pub(super) uid: u32,
    pub(super) gid: u32,
}

impl Baseline {
    pub(super) fn of(metadata: &Metadata) -> Self {
        Self {
            mode: metadata.mode() & 0o7777,
            uid: metadata.uid(),
            gid: metadata.gid(),
        }
    }
}

/// The location, bytes and handle metadata one startup load validated. All of
/// it is private: a caller needs it to persist a change, never to print it.
#[derive(PartialEq, Eq)]
pub(super) struct Source {
    path: PathBuf,
    bytes: Vec<u8>,
    /// Device and inode of the regular file that produced `bytes`.
    identity: (u64, u64),
    baseline: Baseline,
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Source([redacted])")
    }
}

impl Source {
    /// Open one operator-selected path, require one regular file and read at
    /// most the configured bound from that same handle. The returned location is
    /// absolute and canonical; the file is opened read-only and nothing is
    /// created or replaced. The length bound is rechecked by
    /// [`super::StartupOptions::from_bytes`].
    pub(super) fn read(path: &Path) -> Result<Self, ConfigError> {
        let path = std::fs::canonicalize(path)
            .map_err(|_| ConfigError::general("configuration file cannot be read"))?;
        let entry = std::fs::symlink_metadata(&path)
            .map_err(|_| ConfigError::general("configuration file cannot be read"))?;
        if !entry.is_file() {
            return Err(ConfigError::general(
                "configuration file is not a regular file",
            ));
        }
        let file = File::open(&path)
            .map_err(|_| ConfigError::general("configuration file cannot be read"))?;
        let metadata = file
            .metadata()
            .map_err(|_| ConfigError::general("configuration file cannot be read"))?;
        if !metadata.is_file() {
            return Err(ConfigError::general(
                "configuration file is not a regular file",
            ));
        }
        let mut bytes = Vec::new();
        file.take(MAX_CONFIG_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| ConfigError::general("configuration file cannot be read"))?;
        Ok(Self {
            path,
            bytes,
            identity: (metadata.dev(), metadata.ino()),
            baseline: Baseline::of(&metadata),
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The opened file's own device and inode, never a later stat of the path.
    pub(super) fn identity(&self) -> (u64, u64) {
        self.identity
    }

    pub(super) fn baseline(&self) -> Baseline {
        self.baseline
    }
}

/// Replace the persisted revision and completion budget in `bytes`, keeping
/// every other byte. `None` when the document cannot represent both values: a
/// section that exists without its field, or a span that is not the plain
/// decimal the parser read. A caller treats that as a conflict, never a repair.
pub(super) fn updated(bytes: &[u8], revision: u64, default_max_tokens: usize) -> Option<Vec<u8>> {
    let document = yaml::parse(bytes).ok()?;
    let revision = revision.to_string();
    let default_max_tokens = default_max_tokens.to_string();
    let mut replacements: Vec<(Range<usize>, &str)> = Vec::new();
    let mut appended = String::new();
    for (section, field, text) in [
        ("daflash_meta", "revision", revision.as_str()),
        ("wire", "default_max_tokens", default_max_tokens.as_str()),
    ] {
        match leaf(&document.leaves, section, field) {
            Some(span) => {
                if !is_plain_decimal(bytes.get(span.clone())?) {
                    return None;
                }
                replacements.push((span, text));
            }
            None if !section_present(&document.leaves, section) => {
                appended.push_str(section);
                appended.push_str(":\n  ");
                appended.push_str(field);
                appended.push_str(": ");
                appended.push_str(text);
                appended.push('\n');
            }
            None => return None,
        }
    }
    replacements.sort_by_key(|(span, _)| span.start);
    let mut out = Vec::with_capacity(bytes.len() + appended.len() + 8);
    let mut copied = 0;
    for (span, text) in replacements {
        if span.start < copied {
            return None;
        }
        out.extend_from_slice(&bytes[copied..span.start]);
        out.extend_from_slice(text.as_bytes());
        copied = span.end;
    }
    out.extend_from_slice(&bytes[copied..]);
    if !appended.is_empty() {
        if !out.is_empty() && !out.ends_with(b"\n") {
            out.push(b'\n');
        }
        out.extend_from_slice(appended.as_bytes());
    }
    Some(out)
}

fn leaf(leaves: &[Leaf], section: &str, field: &str) -> Option<Range<usize>> {
    leaves
        .iter()
        .find(|leaf| leaf.path.len() == 2 && leaf.path[0] == section && leaf.path[1] == field)
        .map(|leaf| leaf.span.clone())
}

fn section_present(leaves: &[Leaf], section: &str) -> bool {
    leaves
        .iter()
        .any(|leaf| leaf.path.first().is_some_and(|name| name == section))
}

fn is_plain_decimal(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(u8::is_ascii_digit)
}
