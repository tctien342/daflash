//! M-slice T0: the captured slice archive, one immutable directory per run.
//!
//! The archive is the on-disk contract between a capturing graph and the tools
//! that replay it, so the layout is plain text plus raw values and the byte
//! order never depends on the host:
//!
//! * `data.f32le` is the concatenation of every entry's parts. Each value is a
//!   four-byte little-endian IEEE-754 binary32; there is no header, padding or
//!   per-entry separator.
//! * `manifest.txt` carries the identity and the index, and is published last.
//!   A directory without it is an incomplete capture, which `Archive::open`
//!   rejects: no reader ever sees a half-written archive.
//!
//! `manifest.txt` is ASCII text, every line terminated by `\n`, with exactly
//! one space between fields, and exactly this order:
//!
//! ```text
//! daflash-mslice-archive 1
//! data f32le
//! pack-sha256 <64 lowercase hex digits>
//! commit <40 or 64 lowercase hex digits>
//! threads <count>
//! tokens <count> <id>...
//! pack-dir <lowercase hex of the UTF-8 path bytes>
//! data-bytes <length of data.f32le in bytes>
//! entries <count>
//! entry <site> <position> <byte offset> <length,length,...>
//! ```
//!
//! One `entry` line follows the `entries` count for each captured site and
//! position. A length is one part's `f32` count, so that part occupies four
//! times as many bytes, and the entry's parts are contiguous from its offset.
//! A `site` is ASCII lowercase letters, digits and `-`. Counts, positions,
//! offsets and lengths are canonical decimal: no sign, no leading zeros.
//! Entries are sorted by site and then position, so two captures of the same
//! run produce byte-identical manifests.
//!
//! Reading is a trust boundary. `open` rejects a manifest whose digests are not
//! exact lowercase hex of the stated width, whose lines are unknown,
//! duplicated, out of order or non-canonical, whose sites break the name
//! grammar, whose counts disagree with their fields, whose extents leave a gap
//! or overlap, or whose total disagrees with the data file length. `read`
//! rejects an unrecorded site or position, an extent that differs from the
//! recorded one, a short read beyond the data file, and any non-finite value.
//! `write` applies the same grammar per entry and rejects a second write of the
//! same site and position, so each is captured exactly once. The writer stages
//! one chunk at a time and the reader allocates one entry at a time; neither
//! ever holds the whole model.
//!
//! The format is versioned by the header line alone: a reader accepts the exact
//! number it knows and nothing else, so a change of meaning is a new number.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// The header line. The number is the only archive format version accepted.
const MAGIC: &str = "daflash-mslice-archive 1";
/// The data file inside an archive directory.
const DATA_FILE: &str = "data.f32le";
/// The identity and index file, published after the data is durable.
const MANIFEST_FILE: &str = "manifest.txt";
/// Widest accepted site name, so one manifest line stays bounded.
const SITE_LIMIT: usize = 64;
/// Values converted per streaming write; the staging buffer holds one chunk.
const CHUNK: usize = 4096;
/// Largest `manifest.txt` this reader accepts.
const MANIFEST_LIMIT: u64 = 64 << 20;
/// Widest decimal field: `u64::MAX` has twenty digits.
const DIGITS: usize = 20;

/// The exact inputs a capture depends on.
///
/// The archive records them so a replay can refuse a pack, source revision,
/// thread count or token sequence that differs from the captured one. The
/// digest fields are the pack's SHA-256 and the source revision, both spelled
/// as lowercase hex, and `pack_dir` is the directory the pack was opened from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Identity {
    /// SHA-256 of the pinned pack, 64 lowercase hex digits.
    pub pack_sha256: String,
    /// Source revision: 40 lowercase hex digits (SHA-1) or 64 (SHA-256).
    pub commit: String,
    /// Threads the capture ran on.
    pub threads: usize,
    /// Token IDs fed to the capture, in order.
    pub tokens: Vec<u32>,
    /// Directory the pack was opened from.
    pub pack_dir: PathBuf,
}

/// One captured site and position, with the byte range it owns in the data file.
#[derive(Debug)]
struct Entry {
    site: String,
    pos: usize,
    offset: u64,
    lengths: Vec<usize>,
}

/// One verified entry of an opened archive.
#[derive(Debug)]
struct Indexed {
    offset: u64,
    lengths: Vec<usize>,
}

/// A capture in progress: the data file is open and the manifest is not yet
/// published. `finish` is the only path that publishes one.
#[derive(Debug)]
pub(super) struct ArchiveWriter {
    root: PathBuf,
    data: BufWriter<File>,
    identity: Identity,
    pack_dir_hex: String,
    entries: Vec<Entry>,
    seen: BTreeSet<(String, usize)>,
    bytes: u64,
    scratch: Vec<u8>,
    broken: bool,
}

impl ArchiveWriter {
    /// Create the archive directory and its data file, refusing to reuse one.
    pub(super) fn create(path: &Path, identity: Identity) -> Result<Self, String> {
        validate_identity(&identity)?;
        let pack_dir_hex = encode_path(&identity.pack_dir)?;
        fs::create_dir(path)
            .map_err(|error| format!("create archive directory {}: {error}", path.display()))?;
        let data_path = path.join(DATA_FILE);
        let file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&data_path)
        {
            Ok(file) => file,
            Err(error) => {
                let _ = fs::remove_dir(path);
                return Err(format!("create {}: {error}", data_path.display()));
            }
        };
        Ok(Self {
            root: path.to_path_buf(),
            data: BufWriter::with_capacity(CHUNK * 4, file),
            identity,
            pack_dir_hex,
            entries: Vec::new(),
            seen: BTreeSet::new(),
            bytes: 0,
            scratch: Vec::with_capacity(CHUNK * 4),
            broken: false,
        })
    }

    /// Append one site and position. The parts are written in the given order
    /// and must be finite; a second write of the same pair is an error.
    pub(super) fn write(&mut self, site: &str, pos: usize, parts: &[&[f32]]) -> Result<(), String> {
        if self.broken {
            return Err(format!(
                "archive {} failed during an earlier write",
                self.root.display()
            ));
        }
        if !valid_site(site) {
            return Err(format!(
                "site {site:?} is not 1..={SITE_LIMIT} ASCII lowercase letters, digits or '-'"
            ));
        }
        if parts.is_empty() {
            return Err(format!("{site}@{pos} has no parts"));
        }
        for (part, values) in parts.iter().enumerate() {
            if let Some(at) = values.iter().position(|value| !value.is_finite()) {
                return Err(format!("{site}@{pos} part {part} value {at} is not finite"));
            }
        }
        let lengths: Vec<usize> = parts.iter().map(|values| values.len()).collect();
        let total = extent(&lengths).map_err(|error| format!("{site}@{pos}: {error}"))?;
        if !self.seen.insert((site.to_owned(), pos)) {
            return Err(format!("{site}@{pos} was already written"));
        }
        let offset = self.bytes;
        for values in parts {
            for chunk in values.chunks(CHUNK) {
                self.scratch.clear();
                for value in chunk {
                    self.scratch.extend_from_slice(&value.to_le_bytes());
                }
                if let Err(error) = self.data.write_all(&self.scratch) {
                    self.broken = true;
                    return Err(format!(
                        "write {site}@{pos} to {}: {error}",
                        self.root.display()
                    ));
                }
            }
        }
        self.bytes += total;
        self.entries.push(Entry {
            site: site.to_owned(),
            pos,
            offset,
            lengths,
        });
        Ok(())
    }

    /// Flush and sync the data, then publish the manifest. Until this returns
    /// success the directory holds no manifest and `Archive::open` rejects it.
    pub(super) fn finish(mut self) -> Result<(), String> {
        if self.broken {
            return Err(format!(
                "archive {} failed during a write and cannot be published",
                self.root.display()
            ));
        }
        let data_path = self.root.join(DATA_FILE);
        self.data
            .flush()
            .map_err(|error| format!("flush {}: {error}", data_path.display()))?;
        self.data
            .get_ref()
            .sync_all()
            .map_err(|error| format!("sync {}: {error}", data_path.display()))?;
        let manifest = self.manifest();
        let path = self.root.join(MANIFEST_FILE);
        let staged = self.root.join("manifest.pending");
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)
            .map_err(|error| format!("create {}: {error}", staged.display()))?;
        file.write_all(manifest.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|error| format!("write {}: {error}", staged.display()))?;
        // Publish a complete manifest without replacing an existing name.
        fs::hard_link(&staged, &path)
            .map_err(|error| format!("publish {}: {error}", path.display()))?;
        fs::remove_file(&staged)
            .map_err(|error| format!("remove {}: {error}", staged.display()))?;
        File::open(&self.root)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| format!("sync {}: {error}", self.root.display()))
    }

    /// Render the manifest this capture would publish.
    fn manifest(&self) -> String {
        let mut text = String::new();
        text.push_str(MAGIC);
        text.push('\n');
        text.push_str("data f32le\n");
        field(&mut text, "pack-sha256", &self.identity.pack_sha256);
        field(&mut text, "commit", &self.identity.commit);
        field(&mut text, "threads", &self.identity.threads.to_string());
        text.push_str("tokens ");
        text.push_str(&self.identity.tokens.len().to_string());
        for token in &self.identity.tokens {
            text.push(' ');
            text.push_str(&token.to_string());
        }
        text.push('\n');
        field(&mut text, "pack-dir", &self.pack_dir_hex);
        field(&mut text, "data-bytes", &self.bytes.to_string());
        field(&mut text, "entries", &self.entries.len().to_string());
        let mut order: Vec<&Entry> = self.entries.iter().collect();
        order.sort_by(|left, right| {
            (left.site.as_str(), left.pos).cmp(&(right.site.as_str(), right.pos))
        });
        for entry in order {
            text.push_str("entry ");
            text.push_str(&entry.site);
            text.push(' ');
            text.push_str(&entry.pos.to_string());
            text.push(' ');
            text.push_str(&entry.offset.to_string());
            text.push(' ');
            for (index, length) in entry.lengths.iter().enumerate() {
                if index > 0 {
                    text.push(',');
                }
                text.push_str(&length.to_string());
            }
            text.push('\n');
        }
        text
    }
}

/// An opened, verified archive: the identity it recorded and one entry at a
/// time from its data file.
#[derive(Debug)]
pub(super) struct Archive {
    /// What the capture declared; compare it before replaying.
    pub identity: Identity,
    root: PathBuf,
    data: File,
    index: BTreeMap<String, BTreeMap<usize, Indexed>>,
}

impl Archive {
    /// Open an archive and verify its manifest against its data file.
    pub(super) fn open(path: &Path) -> Result<Self, String> {
        let manifest_path = path.join(MANIFEST_FILE);
        let text = read_manifest(&manifest_path)?;
        let (identity, data_bytes, entries) = parse(&manifest_path, &text)?;
        check_extents(&manifest_path, &entries, data_bytes)?;
        let data_path = path.join(DATA_FILE);
        let data = File::open(&data_path)
            .map_err(|error| format!("open {}: {error}", data_path.display()))?;
        let length = data
            .metadata()
            .map_err(|error| format!("inspect {}: {error}", data_path.display()))?
            .len();
        if length != data_bytes {
            return Err(format!(
                "{} holds {length} bytes but its manifest records {data_bytes}",
                data_path.display()
            ));
        }
        let mut index: BTreeMap<String, BTreeMap<usize, Indexed>> = BTreeMap::new();
        for entry in entries {
            let indexed = Indexed {
                offset: entry.offset,
                lengths: entry.lengths,
            };
            if index
                .entry(entry.site)
                .or_default()
                .insert(entry.pos, indexed)
                .is_some()
            {
                return Err(format!(
                    "{} records {pos} twice for one site",
                    manifest_path.display(),
                    pos = entry.pos
                ));
            }
        }
        Ok(Self {
            identity,
            root: path.to_path_buf(),
            data,
            index,
        })
    }

    /// Read one site and position, requiring the recorded part lengths so a
    /// replayed graph cannot read a differently shaped slice.
    pub(super) fn read(
        &self,
        site: &str,
        pos: usize,
        lengths: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        if !valid_site(site) {
            return Err(format!(
                "site {site:?} is not 1..={SITE_LIMIT} ASCII lowercase letters, digits or '-'"
            ));
        }
        let Some(indexed) = self
            .index
            .get(site)
            .and_then(|positions| positions.get(&pos))
        else {
            return Err(format!("{} has no entry {site}@{pos}", self.root.display()));
        };
        if lengths != indexed.lengths.as_slice() {
            return Err(format!(
                "{site}@{pos} records parts {:?}, not {lengths:?}",
                indexed.lengths
            ));
        }
        let total = extent(lengths).map_err(|error| format!("{site}@{pos}: {error}"))?;
        let total = usize::try_from(total)
            .map_err(|_| format!("{site}@{pos} extent {total} is beyond this target"))?;
        let mut raw = vec![0u8; total];
        self.data
            .read_exact_at(&mut raw, indexed.offset)
            .map_err(|error| format!("read {site}@{pos} from {}: {error}", self.root.display()))?;
        let mut words = raw.chunks_exact(4);
        let mut parts = Vec::with_capacity(lengths.len());
        for (part, &length) in lengths.iter().enumerate() {
            let mut values = Vec::with_capacity(length);
            for at in 0..length {
                let Some(word) = words.next() else {
                    return Err(format!("{site}@{pos} part {part} exceeds its extent"));
                };
                let value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                if !value.is_finite() {
                    return Err(format!("{site}@{pos} part {part} value {at} is not finite"));
                }
                values.push(value);
            }
            parts.push(values);
        }
        Ok(parts)
    }
}

/// Reject an identity that cannot be recorded exactly.
fn validate_identity(identity: &Identity) -> Result<(), String> {
    if identity.pack_sha256.len() != 64 || !is_lower_hex(&identity.pack_sha256) {
        return Err(format!(
            "pack sha256 must be 64 lowercase hex digits, not {:?}",
            identity.pack_sha256
        ));
    }
    if !matches!(identity.commit.len(), 40 | 64) || !is_lower_hex(&identity.commit) {
        return Err(format!(
            "commit must be 40 or 64 lowercase hex digits, not {:?}",
            identity.commit
        ));
    }
    if identity.threads == 0 {
        return Err("threads must be at least one".to_owned());
    }
    encode_path(&identity.pack_dir).map(|_| ())
}

/// A site name is non-empty ASCII lowercase letters, digits and hyphens.
fn valid_site(site: &str) -> bool {
    !site.is_empty()
        && site.len() <= SITE_LIMIT
        && site
            .bytes()
            .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'-'))
}

/// Bytes the given part lengths occupy, rejecting a length that overflows.
fn extent(lengths: &[usize]) -> Result<u64, String> {
    let mut total = 0u64;
    for &length in lengths {
        let bytes = u64::try_from(length)
            .ok()
            .and_then(|length| length.checked_mul(4))
            .ok_or_else(|| "part lengths overflow".to_owned())?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| "part lengths overflow".to_owned())?;
    }
    Ok(total)
}

/// One manifest line: `key` then exactly one space then `value`.
fn field(text: &mut String, key: &str, value: &str) {
    text.push_str(key);
    text.push(' ');
    text.push_str(value);
    text.push('\n');
}

fn is_lower_hex(text: &str) -> bool {
    text.bytes()
        .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Canonical decimal: digits only, no leading zero on a wider number.
fn decimal(token: &str) -> Option<u64> {
    if token.is_empty()
        || token.len() > DIGITS
        || (token.len() > 1 && token.starts_with('0'))
        || !token.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    token.parse().ok()
}

fn lower_hex(bytes: &[u8]) -> String {
    const HEX: [u8; 16] = *b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        text.push(char::from(HEX[usize::from(byte >> 4)]));
        text.push(char::from(HEX[usize::from(byte & 15)]));
    }
    text
}

fn nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

/// The pack directory as lowercase hex of its UTF-8 bytes.
fn encode_path(path: &Path) -> Result<String, String> {
    let text = path
        .to_str()
        .ok_or_else(|| format!("pack directory {} is not valid UTF-8", path.display()))?;
    if text.is_empty() {
        return Err("pack directory is empty".to_owned());
    }
    Ok(lower_hex(text.as_bytes()))
}

fn decode_path(hex: &str) -> Result<PathBuf, String> {
    if !hex.len().is_multiple_of(2) || !is_lower_hex(hex) {
        return Err(format!("pack-dir {hex:?} is not lowercase hex"));
    }
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().chunks_exact(2) {
        bytes.push((nibble(pair[0]).unwrap_or(0) << 4) | nibble(pair[1]).unwrap_or(0));
    }
    let text = String::from_utf8(bytes).map_err(|_| format!("pack-dir {hex:?} is not UTF-8"))?;
    if text.is_empty() {
        return Err("pack directory is empty".to_owned());
    }
    Ok(PathBuf::from(text))
}

/// Read the manifest, refusing one larger than this reader will hold.
fn read_manifest(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let length = file
        .metadata()
        .map_err(|error| format!("inspect {}: {error}", path.display()))?
        .len();
    if length > MANIFEST_LIMIT {
        return Err(format!(
            "{} is {length} bytes, over the {MANIFEST_LIMIT}-byte limit",
            path.display()
        ));
    }
    let mut bytes = vec![0u8; usize::try_from(length).unwrap_or(0)];
    file.read_exact(&mut bytes)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    String::from_utf8(bytes).map_err(|_| format!("{} is not UTF-8", path.display()))
}

/// Take the next line, requiring it to be `key` followed by one space.
fn take<'a>(
    path: &Path,
    lines: &mut std::str::Split<'a, char>,
    key: &str,
) -> Result<&'a str, String> {
    let line = lines
        .next()
        .ok_or_else(|| format!("{} ends before {key:?}", path.display()))?;
    line.strip_prefix(key)
        .and_then(|values| values.strip_prefix(' '))
        .ok_or_else(|| format!("{} expects the {key:?} line, not {line:?}", path.display()))
}

/// Parse and validate one manifest document.
fn parse(path: &Path, text: &str) -> Result<(Identity, u64, Vec<Entry>), String> {
    let fail = |detail: String| format!("{}: {detail}", path.display());
    if !text.is_ascii() {
        return Err(fail("manifest is not ASCII".to_owned()));
    }
    if text.contains('\r') {
        return Err(fail("manifest has a carriage return".to_owned()));
    }
    if !text.ends_with('\n') {
        return Err(fail("manifest does not end with a newline".to_owned()));
    }
    let mut lines = text.split('\n');
    let header = lines.next().unwrap_or_default();
    if header != MAGIC {
        return Err(fail(format!("header must be {MAGIC:?}, not {header:?}")));
    }
    let data = take(path, &mut lines, "data")?;
    if data != "f32le" {
        return Err(fail(format!("data layout must be f32le, not {data:?}")));
    }
    let pack_sha256 = take(path, &mut lines, "pack-sha256")?.to_owned();
    let commit = take(path, &mut lines, "commit")?.to_owned();
    let threads = take(path, &mut lines, "threads")?;
    let threads =
        decimal(threads).ok_or_else(|| fail(format!("threads {threads:?} is not a count")))?;
    let declared = take(path, &mut lines, "tokens")?;
    let mut fields = declared.split(' ');
    let count = fields
        .next()
        .and_then(decimal)
        .ok_or_else(|| fail(format!("tokens {declared:?} has no count")))?;
    let mut tokens = Vec::new();
    for token in fields {
        let id = decimal(token)
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| fail(format!("token {token:?} is not a token ID")))?;
        tokens.push(id);
    }
    if u64::try_from(tokens.len()).ok() != Some(count) {
        return Err(fail(format!(
            "tokens {declared:?} declares {count} IDs but lists {}",
            tokens.len()
        )));
    }
    let pack_dir = decode_path(take(path, &mut lines, "pack-dir")?)?;
    let data_bytes = take(path, &mut lines, "data-bytes")?;
    let data_bytes = decimal(data_bytes)
        .ok_or_else(|| fail(format!("data-bytes {data_bytes:?} is not a size")))?;
    let declared = take(path, &mut lines, "entries")?;
    let count =
        decimal(declared).ok_or_else(|| fail(format!("entries {declared:?} has no count")))?;
    let identity = Identity {
        pack_sha256,
        commit,
        threads: usize::try_from(threads)
            .map_err(|_| fail(format!("threads {threads} is beyond this target")))?,
        tokens,
        pack_dir,
    };
    validate_identity(&identity).map_err(fail)?;
    let mut entries = Vec::new();
    for _ in 0..count {
        let line = take(path, &mut lines, "entry")?;
        entries.push(parse_entry(path, line)?);
    }
    match (lines.next(), lines.next()) {
        (Some(""), None) => {}
        _ => {
            return Err(fail(
                "manifest has lines after the declared entries".to_owned(),
            ));
        }
    }
    Ok((identity, data_bytes, entries))
}

fn parse_entry(path: &Path, line: &str) -> Result<Entry, String> {
    let fail = |detail: String| format!("{}: entry {line:?} {detail}", path.display());
    let fields: Vec<&str> = line.split(' ').collect();
    if fields.len() != 4 || fields.iter().any(|field| field.is_empty()) {
        return Err(fail(
            "needs a site, position, offset and lengths".to_owned(),
        ));
    }
    if !valid_site(fields[0]) {
        return Err(fail(format!(
            "site is not 1..={SITE_LIMIT} ASCII lowercase letters, digits or '-'"
        )));
    }
    let pos = decimal(fields[1])
        .and_then(|pos| usize::try_from(pos).ok())
        .ok_or_else(|| fail("position is not a canonical decimal number".to_owned()))?;
    let offset = decimal(fields[2])
        .ok_or_else(|| fail("offset is not a canonical decimal number".to_owned()))?;
    let mut lengths = Vec::new();
    for length in fields[3].split(',') {
        let length = decimal(length)
            .and_then(|length| usize::try_from(length).ok())
            .ok_or_else(|| fail("lengths are not canonical decimal numbers".to_owned()))?;
        lengths.push(length);
    }
    Ok(Entry {
        site: fields[0].to_owned(),
        pos,
        offset,
        lengths,
    })
}

/// Every entry must own a distinct slice of the data file, with no gap, no
/// overlap and nothing past its recorded length.
fn check_extents(path: &Path, entries: &[Entry], data_bytes: u64) -> Result<(), String> {
    let fail = |detail: String| format!("{}: {detail}", path.display());
    let mut spans = Vec::with_capacity(entries.len());
    for entry in entries {
        let bytes = extent(&entry.lengths)
            .map_err(|error| fail(format!("{}@{}: {error}", entry.site, entry.pos)))?;
        let end = entry
            .offset
            .checked_add(bytes)
            .ok_or_else(|| fail(format!("{}@{}: offset overflows", entry.site, entry.pos)))?;
        spans.push((entry.offset, end));
    }
    spans.sort_unstable();
    let mut cursor = 0u64;
    for (start, end) in spans {
        if start != cursor {
            return Err(fail(format!("an entry starts at {start}, not {cursor}")));
        }
        cursor = end;
    }
    if cursor != data_bytes {
        return Err(fail(format!(
            "entries cover {cursor} bytes but data-bytes records {data_bytes}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
