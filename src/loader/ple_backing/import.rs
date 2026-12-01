//! Trusted one-time streaming import; no pointer to original source survives it.

use std::{
    fs::{self, File, OpenOptions},
    io,
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use sha2::{Digest, Sha256};

use super::merkle::{Builder, leaf};
use super::{
    BLOCK_BYTES, BackingPin, Error, Footer, Hash, Layout, ReadCount, SourcePin, open_regular,
    read_exact,
};

const HEADER_CAP: usize = 64 * 1024 * 1024;
static NEXT: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImportError {
    BeforePublish(Error),
    /// Final name was already linked, but stage cleanup or directory sync failed.
    PublishedNotDurable {
        pin: BackingPin,
        error: Error,
    },
}

impl From<Error> for ImportError {
    fn from(value: Error) -> Self {
        Self::BeforePublish(value)
    }
}

/// The caller supplies a stable directory controlled by its single importer.
/// Use a new destination per revision; published objects are never overwritten.
/// After success the caller must persist the returned pin outside the store.
pub(crate) fn import(
    source: &Path,
    destination: &Path,
    expected: SourcePin,
    header_limit: usize,
) -> Result<BackingPin, ImportError> {
    let dir = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let dir_fd = File::open(dir).map_err(Error::from)?;
    let input = open_regular(source)?;
    let layout = Layout::new(expected.shard_len)?;
    if input.metadata().map_err(Error::from)?.len() != expected.shard_len {
        return Err(Error::Length.into());
    }
    if !(24..=HEADER_CAP).contains(&header_limit) {
        return Err(Error::Header("invalid header limit".into()).into());
    }
    let (mut temp, file) = Temp::create(dir)?;
    let pin = write_object(&input, &file, &layout, expected, header_limit)?;
    file.sync_all().map_err(Error::from)?;
    fs::hard_link(&temp.path, destination).map_err(Error::from)?;
    // Name visibility starts at hard_link. A subsequent error must not claim rollback.
    temp.unlink()
        .and(dir_fd.sync_all())
        .map_err(|error| ImportError::PublishedNotDurable {
            pin,
            error: error.into(),
        })?;
    Ok(pin)
}

fn write_object(
    input: &File,
    out: &File,
    layout: &Layout,
    expected: SourcePin,
    header_limit: usize,
) -> Result<BackingPin, Error> {
    let mut block = [0; BLOCK_BYTES];
    let mut frontier = Builder::new();
    let mut digest = Sha256::new();
    let header_len = header_limit.min(expected.shard_len as usize);
    let mut header = Vec::with_capacity(header_len);
    let mut root = None;
    let mut fetched = ReadCount::default();
    let mut at = 0;
    while at < expected.shard_len {
        let id = at / BLOCK_BYTES as u64;
        let bytes = &mut block[..layout.block_len(id)];
        read_exact(input, at, bytes, &mut fetched)?;
        let head = bytes.len().min(header_len - header.len());
        header.extend_from_slice(&bytes[..head]);
        digest.update(&*bytes);
        out.write_all_at(bytes, at)?;
        if let Some(hash) = frontier.push(layout, out, id, leaf(id, bytes))? {
            root = Some(hash);
        }
        at += bytes.len() as u64;
    }
    if input.metadata()?.len() != expected.shard_len {
        return Err(Error::Length);
    }
    if Hash::from(digest.finalize()) != expected.shard_sha256 {
        return Err(Error::Digest);
    }
    let index = crate::loader::parse_header(&header, expected.shard_len).map_err(Error::Header)?;
    let footer = Footer::from_header(expected, &index, root.ok_or(Error::Proof)?)?.encode();
    out.write_all_at(&footer, layout.footer_offset())?;
    Ok(BackingPin {
        shard_len: expected.shard_len,
        footer_sha256: Sha256::digest(footer).into(),
    })
}

struct Temp {
    path: PathBuf,
    linked: bool,
}

impl Temp {
    fn create(dir: &Path) -> Result<(Self, File), Error> {
        for _ in 0..100 {
            let path = dir.join(format!(
                ".daflash-ple-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => return Ok((Self { path, linked: true }, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err(Error::Io(io::ErrorKind::AlreadyExists))
    }

    fn unlink(&mut self) -> io::Result<()> {
        fs::remove_file(&self.path)?;
        self.linked = false;
        Ok(())
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        if self.linked {
            let _ = self.unlink();
        }
    }
}
