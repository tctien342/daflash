//! LOD-02/04: anchored PLE startup refuses untrusted identity before snapshots.

use std::{
    cell::Cell,
    fs::{self, File},
    io,
    os::{
        fd::AsFd,
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, symlink},
        },
    },
    path::{Path, PathBuf},
};

use super::*;
use crate::loader::ple_backing::{self, Error, SourcePin};

const ROWS: usize = 520;
const ROW_BYTES: usize = 18;
const PROBE_ROW: usize = 519;
type Pin = (u64, [u8; 32]);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("daflash-ple-startup-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pin(bytes: &[u8]) -> Pin {
    (bytes.len() as u64, Sha256::digest(bytes).into())
}

fn split(ordinal: u16, name: &str, shape: &[u64], dtype: DType, payload: &[u8]) -> Vec<u8> {
    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend((value.len() as u64).to_le_bytes());
        out.extend(value.as_bytes());
    }
    let mut out = b"GGUF\x03\0\0\0".to_vec();
    out.extend(1u64.to_le_bytes());
    out.extend(3u64.to_le_bytes());
    for (key, n) in [("split.no", ordinal), ("split.count", 2)] {
        string(&mut out, key);
        out.extend(2u32.to_le_bytes());
        out.extend(n.to_le_bytes());
    }
    string(&mut out, "split.tensors.count");
    out.extend(5u32.to_le_bytes());
    out.extend(2i32.to_le_bytes());
    string(&mut out, name);
    out.extend((shape.len() as u32).to_le_bytes());
    for dim in shape {
        out.extend(dim.to_le_bytes());
    }
    out.extend(dtype.ggml().to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend(payload);
    out
}

fn import(source: &Path, dest: &Path, companion: Pin, ple: Pin) -> BackingPin {
    ple_backing::import(
        source,
        dest,
        SourcePin {
            revision: ordered_revision([companion, ple].into_iter()),
            shard_len: ple.0,
            shard_sha256: ple.1,
            topology: SplitPin::Split {
                ordinal: 1,
                count: 2,
                total_tensors: 2,
            },
        },
        4096,
    )
    .unwrap()
}

fn row(seed: u8, pos: usize) -> [u8; ROW_BYTES] {
    let mut bytes = std::array::from_fn(|i| seed.wrapping_add((17 * pos + 5 * i) as u8));
    bytes[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    bytes
}

fn ple_bytes(seed: u8) -> Vec<u8> {
    let payload: Vec<_> = (0..ROWS).flat_map(|i| row(seed, i)).collect();
    split(
        1,
        NATIVE_PLE_NAME,
        &[32, ROWS as u64],
        DType::IQ4NL,
        &payload,
    )
}

fn inode(path: &Path) -> (u64, u64) {
    let meta = fs::metadata(path).unwrap();
    (meta.dev(), meta.ino())
}

#[test]
fn buffered_startup_rejects_before_companion_open() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let visible = root.join("visible");
    fs::create_dir(&visible).unwrap();
    let directory = File::open(&visible).unwrap();
    let name = OsStr::from_bytes(b"ple-\xff");
    let foreign_name = OsStr::new("foreign");
    let original = ple_bytes(0x23);
    let replacement = ple_bytes(0x95);
    assert_eq!(original.len(), replacement.len());
    let ple_pin = pin(&original);
    let companion = pin(&split(0, "weight", &[1], DType::F32, &1f32.to_le_bytes()));
    let other_companion = pin(&split(0, "weight", &[1], DType::F32, &2f32.to_le_bytes()));
    assert_eq!(companion.0, other_companion.0);
    assert_ne!(companion.1, other_companion.1);
    let raw = root.join("original.gguf");
    let other_raw = root.join("other.gguf");
    fs::write(&raw, &original).unwrap();
    fs::write(&other_raw, &replacement).unwrap();
    let good_pin = import(&raw, &visible.join(name), companion, ple_pin);
    // Same original PLE bytes/descriptor but a correctly authenticated different generation.
    let foreign_pin = import(&raw, &visible.join(foreign_name), other_companion, ple_pin);
    let replacement_pin = import(
        &other_raw,
        &root.join("replacement"),
        companion,
        pin(&replacement),
    );
    fs::remove_file(raw).unwrap();
    fs::remove_file(other_raw).unwrap();

    // The path used to acquire the trusted dirfd now names a different directory.
    let retained_dir = root.join("retained-directory");
    fs::rename(&visible, &retained_dir).unwrap();
    fs::create_dir(&visible).unwrap();
    fs::copy(root.join("replacement"), visible.join(name)).unwrap();
    assert_ne!(inode(&visible), inode(&retained_dir));
    let original_inode = inode(&retained_dir.join(name));
    assert_ne!(original_inode, inode(&visible.join(name)));

    let missing = root.join("missing-companion.gguf");
    let calls = Cell::new(0);
    let attempt = |basename, external_pin| {
        let pins = [
            ShardPin {
                length: companion.0,
                sha256: companion.1,
                source: ShardSource::Snapshot(&missing),
            },
            ShardPin {
                length: ple_pin.0,
                sha256: ple_pin.1,
                source: ShardSource::PleAt {
                    directory: directory.as_fd(),
                    basename,
                    pin: external_pin,
                },
            },
        ];
        DiskPlePack::open_with_companions(
            &pins,
            companion.0,
            |_| panic!("no pack or downstream publication on a failed open"),
            |path, length, digest| {
                assert_eq!(
                    (path, length, digest),
                    (missing.as_path(), companion.0, companion.1)
                );
                calls.set(calls.get() + 1);
                VerifiedShard::open(path, length, digest)
            },
        )
        .err()
        .expect("all arms refuse before returning a pack")
    };
    let mut wrong_pin = good_pin;
    wrong_pin.footer_sha256[0] ^= 1;
    assert_eq!(
        attempt(name, wrong_pin),
        "reopen authenticated PLE-only split: Pin"
    );
    assert_eq!(calls.get(), 0);
    assert_eq!(
        attempt(foreign_name, foreign_pin),
        "PLE backing does not belong to this ordered generation"
    );
    assert_eq!(calls.get(), 0);
    assert!(!missing.exists());
    assert_eq!(
        attempt(name, good_pin),
        format!(
            "{}: open shard: {}",
            missing.display(),
            io::Error::from_raw_os_error(libc::ENOENT)
        )
    );
    assert_eq!(calls.get(), 1);

    for invalid in [
        b"" as &[u8],
        b".",
        b"..",
        b"/absolute",
        b"a/b",
        b"child/",
        b"a\0b",
    ] {
        assert_eq!(
            Backing::reopen_at(directory.as_fd(), OsStr::from_bytes(invalid), good_pin).err(),
            Some(Error::Io(io::ErrorKind::InvalidInput))
        );
    }
    fs::create_dir(retained_dir.join("subdir")).unwrap();
    assert_eq!(
        Backing::reopen_at(directory.as_fd(), OsStr::new("subdir"), good_pin).err(),
        Some(Error::NotRegular)
    );
    let link = retained_dir.join("link");
    symlink(Path::new(name), &link).unwrap();
    assert!(
        fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(inode(&link), original_inode);
    assert_eq!(
        Backing::reopen_at(directory.as_fd(), OsStr::new("link"), good_pin).err(),
        Some(Error::Io(io::Error::from_raw_os_error(libc::ELOOP).kind()))
    );

    let (backing, fetched) = Backing::reopen_at(directory.as_fd(), name, good_pin).unwrap();
    assert_eq!(fetched, 152);
    let observed = backing.descriptor_observation().unwrap();
    assert_eq!((observed.1, observed.2), original_inode);
    fs::rename(retained_dir.join(name), retained_dir.join("old-object")).unwrap();
    fs::rename(root.join("replacement"), retained_dir.join(name)).unwrap();
    assert_eq!(inode(&retained_dir.join("old-object")), original_inode);
    let replacement_inode = inode(&retained_dir.join(name));
    assert_ne!(replacement_inode, original_inode);
    let (other, _) = Backing::reopen_at(directory.as_fd(), name, replacement_pin).unwrap();
    let observed_other = other.descriptor_observation().unwrap();
    assert_eq!((observed_other.1, observed_other.2), replacement_inode);
    assert_ne!(observed_other.0, observed.0);
    drop(directory);

    // First read on either descriptor, with no RangeCache or filled row buffer.
    let read = |backing, expected| {
        let source = VerifiedPleSource::new(backing);
        let range = source.backing().rows(PROBE_ROW as u64, 1).unwrap();
        let plan = source.backing().plan(&range).unwrap();
        let mut workspace = vec![0; plan.workspace_len];
        let mut dst = [0; ROW_BYTES];
        let (outcome, traffic) = source.read_reported(&range, &mut dst, &mut workspace);
        assert_eq!(outcome.result, Ok(()));
        assert_eq!(dst, expected);
        assert!(traffic.data_calls > 0 && traffic.proof_calls > 0);
        assert!(traffic.data_bytes >= ROW_BYTES as u64 && traffic.proof_bytes > 0);
        (source, traffic)
    };
    assert_ne!(row(0x23, PROBE_ROW), row(0x95, PROBE_ROW));
    let (source, traffic) = read(backing, row(0x23, PROBE_ROW));
    let (other_source, _) = read(other, row(0x95, PROBE_ROW));
    assert_eq!(source.backing().descriptor_observation().unwrap(), observed);
    assert_eq!(
        other_source.backing().descriptor_observation().unwrap(),
        observed_other
    );
    println!(
        "companion calls wrong_pin=0 foreign_generation=0 matched_missing=1; original fd/dev/ino={observed:?} replacement={observed_other:?}; first post-replacement data={} proof={} bytes",
        traffic.data_bytes, traffic.proof_bytes
    );
}
