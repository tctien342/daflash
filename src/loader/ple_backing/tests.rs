use std::{
    fs::{self, OpenOptions},
    os::unix::fs::{FileExt, symlink},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::*;

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "daflash-ple-backing-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

const HEADER: usize = 96;
const ROW_BYTES: usize = 90;
const ROWS: usize = 137;
const WIDTH: u64 = 160;

// IQ4_NL: five 18-byte blocks per row, each with a finite f16 scale.
fn gguf(rows: usize, seed: u8) -> Vec<u8> {
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let name = crate::model::NATIVE_PLE_NAME.as_bytes();
    bytes.extend((name.len() as u64).to_le_bytes());
    bytes.extend(name);
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(WIDTH.to_le_bytes());
    bytes.extend((rows as u64).to_le_bytes());
    bytes.extend(DType::IQ4NL.ggml().to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    assert_eq!(bytes.len().next_multiple_of(32), HEADER);
    bytes.resize(HEADER, 0);
    for i in 0..rows * 5 {
        bytes.extend([0x00, 0x3c]);
        bytes.extend((0..16).map(|j| (i * 31 + j * 17) as u8 ^ seed));
    }
    bytes
}

fn source_pin(bytes: &[u8], revision: u8) -> SourcePin {
    SourcePin {
        revision: [revision; 32],
        shard_sha256: Sha256::digest(bytes).into(),
        shard_len: bytes.len() as u64,
        topology: SplitPin::Standalone,
    }
}

fn put(path: &Path, offset: u64, byte: u8) {
    OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .write_all_at(&[byte], offset)
        .unwrap();
}

fn generated(
    dir: &Scratch,
    tag: &str,
    rows: usize,
    seed: u8,
) -> (Vec<u8>, PathBuf, PathBuf, BackingPin) {
    let bytes = gguf(rows, seed);
    let source = dir.path(&format!("source-{tag}.gguf"));
    let object = dir.path(&format!("object-{tag}.packed"));
    fs::write(&source, &bytes).unwrap();
    let pin = import(&source, &object, source_pin(&bytes, seed), HEADER).unwrap();
    (bytes, source, object, pin)
}

#[test]
fn sparse_restart_and_old_lease_survive_source_replacement() {
    let dir = Scratch::new();
    let (bytes, source, object, pin) = generated(&dir, "a", ROWS, 7);
    let (old, open_bytes) = Backing::reopen(&object, pin).unwrap();
    assert_eq!(open_bytes, FOOTER_BYTES as u64);
    let old_range = old.rows(44, 3).unwrap(); // spans the first boundary
    assert!(bytes.len() - HEADER > old.plan(&old_range).unwrap().workspace_len + old_range.len());
    fs::write(&source, b"short original").unwrap();
    let replace = dir.path("replacement.gguf");
    fs::write(&replace, gguf(ROWS, 8)).unwrap();
    fs::rename(&replace, &source).unwrap();
    fs::write(&source, b"short").unwrap();
    fs::remove_file(&source).unwrap();
    let (new, reopened_bytes) = Backing::reopen(&object, pin).unwrap();
    assert_eq!(reopened_bytes, open_bytes);
    assert_eq!(new.identity(), old.identity());
    assert_eq!(new.descriptor().row_bytes, ROW_BYTES);
    assert_eq!(new.descriptor().dtype, DType::IQ4NL);
    assert_eq!(new.descriptor().offset, HEADER as u64);
    assert_eq!(new.descriptor().width, WIDTH);
    assert_eq!(new.descriptor().row_count, ROWS as u64);
    let eof = new.rows(ROWS as u64 - 1, 1).unwrap();
    drop(old);
    let mut scratch = [0; WORKSPACE_BYTES];
    let lease = old_range.backing.clone();
    for (backing, range) in [(&lease, old_range), (&new, eof)] {
        assert_eq!(range.identity(), backing.identity());
        assert!(!range.is_empty());
        let plan = backing.plan(&range).unwrap();
        assert_eq!(
            (plan.workspace_len, plan.workspace_align),
            (WORKSPACE_BYTES, 1)
        );
        let mut dst = vec![0; range.len()];
        let traffic = backing.read_into(&range, &mut dst, &mut scratch).unwrap();
        let start = range.offset() as usize;
        assert_eq!(dst, bytes[start..start + range.len()]);
        if start + range.len() == bytes.len() {
            assert_eq!(traffic.data_bytes, (bytes.len() % BLOCK_BYTES) as u64);
            assert_eq!(traffic.proof_bytes, 2 * 32);
        } else {
            assert_eq!(traffic.data_bytes, 2 * BLOCK_BYTES as u64);
            assert_eq!(traffic.proof_bytes, 4 * 32);
        }
    }
    assert!(matches!(new.rows(0, 0), Err(Error::Range)));
    assert!(matches!(new.rows(u64::MAX, 2), Err(Error::Range)));
    assert!(matches!(new.rows(ROWS as u64, 1), Err(Error::Range)));
}

#[test]
fn data_and_proof_tamper_reject_before_publishing_any_destination_bytes() {
    let dir = Scratch::new();
    for (i, label) in ["data", "proof"].into_iter().enumerate() {
        let (bytes, _, object, pin) = generated(&dir, label, ROWS, 7);
        let (old, _) = Backing::reopen(&object, pin).unwrap();
        let range = old.rows(44, 3).unwrap();
        // Change the second requested block or its proof. For the proof case,
        // leaf 0 is the sibling only for block 1, not for block 0.
        if i == 0 {
            put(&object, BLOCK_BYTES as u64, bytes[BLOCK_BYTES] ^ 1);
        } else {
            let mut original = [0];
            fs::File::open(&object)
                .unwrap()
                .read_exact_at(&mut original, bytes.len() as u64)
                .unwrap();
            put(&object, bytes.len() as u64, original[0] ^ 1);
        }
        // Reopen authenticates fixed identity, not every payload block.
        let (fresh, _) = Backing::reopen(&object, pin).unwrap();
        for backing in [old, fresh] {
            let mut dst = vec![0xff; range.len()];
            let mut scratch = [0; WORKSPACE_BYTES];
            let failure = backing
                .read_into(&range, &mut dst, &mut scratch)
                .unwrap_err();
            assert_eq!(failure.error, Error::Proof);
            assert_eq!(failure.traffic.data_bytes, 2 * BLOCK_BYTES as u64);
            assert_eq!(failure.traffic.proof_bytes, 4 * 32);
            assert!(dst.iter().all(|&x| x == 0));
        }
    }
}

#[test]
fn wrong_pin_generation_and_invalid_buffers_fail_before_data_io() {
    let dir = Scratch::new();
    let (_, _, a, pin_a) = generated(&dir, "a", ROWS, 7);
    let (_, _, b, pin_b) = generated(&dir, "b", ROWS, 8);
    assert!(matches!(Backing::reopen(&a, pin_b), Err(Error::Pin)));
    let (a, _) = Backing::reopen(&a, pin_a).unwrap();
    let (b, _) = Backing::reopen(&b, pin_b).unwrap();
    let foreign = a.rows(0, 1).unwrap();
    assert!(matches!(b.plan(&foreign), Err(Error::Generation)));
    let mut dst = [0xff; ROW_BYTES];
    let mut scratch = [0; WORKSPACE_BYTES];
    let failure = b.read_into(&foreign, &mut dst, &mut scratch).unwrap_err();
    assert_eq!(failure.error, Error::Generation);
    assert_eq!(failure.traffic, ReadTraffic::default());
    assert_eq!(dst, [0; ROW_BYTES]);
    let failure = a
        .read_into(&foreign, &mut dst, &mut scratch[..WORKSPACE_BYTES - 1])
        .unwrap_err();
    assert_eq!(failure.error, Error::Buffer);
    assert_eq!(failure.traffic, ReadTraffic::default());
    assert!(matches!(
        a.read_into(&foreign, &mut dst[..ROW_BYTES - 1], &mut scratch),
        Err(ReadFailure {
            error: Error::Buffer,
            ..
        })
    ));
}

#[test]
fn replacement_truncation_and_symlink_reopen() {
    let dir = Scratch::new();
    let (bytes, _, object, pin) = generated(&dir, "a", ROWS, 7);
    let (_, _, replacement, _) = generated(&dir, "b", ROWS, 8);
    let (old, _) = Backing::reopen(&object, pin).unwrap();
    let range = old.rows(0, 1).unwrap();
    let moved = dir.path("previous-object");
    fs::rename(&object, &moved).unwrap();
    fs::rename(&replacement, &object).unwrap();
    assert!(matches!(Backing::reopen(&object, pin), Err(Error::Pin)));
    let mut dst = [0xff; ROW_BYTES];
    let mut scratch = [0; WORKSPACE_BYTES];
    old.read_into(&range, &mut dst, &mut scratch).unwrap();
    assert_eq!(dst, bytes[HEADER..HEADER + ROW_BYTES]);
    let link = dir.path("symlink");
    symlink(&moved, &link).unwrap();
    assert!(matches!(Backing::reopen(&link, pin), Err(Error::Io(_))));
    OpenOptions::new()
        .write(true)
        .open(&moved)
        .unwrap()
        .set_len(HEADER as u64)
        .unwrap();
    assert!(matches!(Backing::reopen(&moved, pin), Err(Error::Length)));
    let failure = old.read_into(&range, &mut dst, &mut scratch).unwrap_err();
    assert_eq!(failure.error, Error::ShortRead);
    assert_eq!(failure.traffic.data_bytes, HEADER as u64);
    assert_eq!(failure.traffic.proof_bytes, 0);
    assert_eq!(failure.traffic.data_calls, 2);
    assert_eq!(
        failure.traffic.data_issued_bytes,
        (BLOCK_BYTES * 2 - HEADER) as u64
    );
    assert_eq!(dst, [0; ROW_BYTES]);
}

#[test]
fn no_publish_on_bad_source_and_no_replace_on_publish() {
    let dir = Scratch::new();
    let bytes = gguf(ROWS, 7);
    let expected = source_pin(&bytes, 7);
    let source = dir.path("source.gguf");
    let out = dir.path("out.packed");
    for (data, error) in [
        (&bytes[..bytes.len() - 1], Error::Length),
        (&gguf(ROWS, 9)[..], Error::Digest),
    ] {
        fs::write(&source, data).unwrap();
        assert!(
            matches!(import(&source, &out, expected, HEADER), Err(ImportError::BeforePublish(e)) if e == error)
        );
        assert!(!out.exists());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }
    // The aligned PLE tensor would extend exactly one byte into appended proof.
    let bad = &bytes[..bytes.len() - 1];
    fs::write(&source, bad).unwrap();
    assert!(matches!(
        import(&source, &out, source_pin(bad, 7), HEADER),
        Err(ImportError::BeforePublish(Error::Header(_)))
    ));
    assert!(!out.exists());
    fs::write(&source, &bytes).unwrap();
    assert!(matches!(
        import(&source, &out, expected, 32),
        Err(ImportError::BeforePublish(Error::Header(_)))
    ));
    assert!(!out.exists());
    fs::write(&out, b"sentinel").unwrap();
    assert!(matches!(
        import(&source, &out, expected, HEADER),
        Err(ImportError::BeforePublish(Error::Io(
            io::ErrorKind::AlreadyExists
        )))
    ));
    assert_eq!(fs::read(&out).unwrap(), b"sentinel");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
}

fn split_gguf(ordinal: u32, count: u32, total: u32, mixed: bool) -> (Vec<u8>, usize) {
    let plain = gguf(ROWS, 9);
    let name = crate::model::NATIVE_PLE_NAME;
    let mut bytes = plain[..24].to_vec();
    bytes[8..16].copy_from_slice(&(if mixed { 2u64 } else { 1 }).to_le_bytes());
    bytes[16..24].copy_from_slice(&3u64.to_le_bytes());
    for (key, value) in [
        ("split.no", ordinal),
        ("split.count", count),
        ("split.tensors.count", total),
    ] {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
        bytes.extend(4u32.to_le_bytes()); // GGUF uint32
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend_from_slice(&plain[24..24 + 8 + name.len() + 4 + 16 + 4 + 8]);
    let payload = ROWS * ROW_BYTES;
    if mixed {
        bytes.extend(1u64.to_le_bytes());
        bytes.push(b'x');
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(DType::F32.ggml().to_le_bytes());
        bytes.extend((payload.next_multiple_of(32) as u64).to_le_bytes());
    }
    let header_len = bytes.len().next_multiple_of(32);
    bytes.resize(header_len, 0);
    bytes.extend_from_slice(&plain[HEADER..]);
    if mixed {
        bytes.resize(header_len + payload.next_multiple_of(32) + 4, 0);
    }
    (bytes, header_len)
}

#[test]
fn split_metadata_is_authenticated_and_mixed_shards_are_not_admitted() {
    let dir = Scratch::new();
    let out = dir.path("split.packed");
    let input = dir.path("split.gguf");
    let topology = SplitPin::Split {
        ordinal: 1,
        count: 2,
        total_tensors: 2,
    };
    let (bytes, header_len) = split_gguf(1, 2, 2, false);
    let pinned = SourcePin {
        topology,
        ..source_pin(&bytes, 7)
    };
    for (no, count, total, mixed, err) in [
        (0, 2, 2, false, Error::Topology),
        (1, 3, 2, false, Error::Topology),
        (1, 2, 3, false, Error::Topology),
        (65_537, 2, 2, false, Error::Topology),
        (1, 2, u32::MAX, false, Error::Topology),
        (1, 2, 2, true, Error::Descriptor),
    ] {
        let (candidate, head) = split_gguf(no, count, total, mixed);
        fs::write(&input, &candidate).unwrap();
        // Each file has its own correct digest. Rejection is topology or content schema.
        let pin = SourcePin {
            topology,
            ..source_pin(&candidate, 7)
        };
        assert_eq!(
            import(&input, &out, pin, head),
            Err(ImportError::BeforePublish(err))
        );
        assert!(!out.exists());
    }
    fs::write(&input, &bytes).unwrap();
    let pin = import(&input, &out, pinned, header_len).unwrap();
    let (backing, _) = Backing::reopen(&out, pin).unwrap();
    assert_eq!(backing.source_pin(), pinned);
    assert_eq!(
        backing.index(),
        crate::loader::parse_header(&bytes[..header_len], pinned.shard_len).unwrap()
    );
    let bad = SourcePin {
        topology: SplitPin::Split {
            ordinal: 2,
            count: 2,
            total_tensors: 2,
        },
        ..pinned
    };
    let (bytes, header_len) = split_gguf(2, 2, 2, false);
    let bad = SourcePin {
        topology: bad.topology,
        ..source_pin(&bytes, 7)
    };
    fs::write(&input, &bytes).unwrap();
    assert_eq!(
        import(&input, &dir.path("bad.packed"), bad, header_len),
        Err(ImportError::BeforePublish(Error::Topology))
    );
}

#[test]
fn separate_process_reopens_with_only_external_pin_and_packed_backing() {
    const TEST: &str = "loader::ple_backing::tests::separate_process_reopens_with_only_external_pin_and_packed_backing";
    if let Some(path) = std::env::var_os("DAFLASH_PLE_GEN_TEST_OBJECT") {
        let hex = std::env::var("DAFLASH_PLE_GEN_TEST_PIN").unwrap();
        let mut footer_sha256 = [0; 32];
        for (i, b) in footer_sha256.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
        }
        let shard_len = (HEADER + ROWS * ROW_BYTES) as u64;
        let (backing, traffic) = Backing::reopen(
            Path::new(&path),
            BackingPin {
                shard_len,
                footer_sha256,
            },
        )
        .unwrap();
        assert_eq!(traffic, 152);
        let range = backing.rows(44, 3).unwrap();
        let mut dst = [0; ROW_BYTES * 3];
        backing
            .read_into(&range, &mut dst, &mut [0; WORKSPACE_BYTES])
            .unwrap();
        let expected = gguf(ROWS, 7);
        let at = range.offset() as usize;
        assert_eq!(dst, expected[at..at + dst.len()]);
        return;
    }
    let dir = Scratch::new();
    let (_, source, object, pin) = generated(&dir, "restart", ROWS, 7);
    fs::remove_file(source).unwrap();
    let hex = pin
        .footer_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join("");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TEST])
        .env("DAFLASH_PLE_GEN_TEST_OBJECT", object)
        .env("DAFLASH_PLE_GEN_TEST_PIN", hex)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{:?}",
        output.stderr
    );
}

#[test]
fn odd_tree_and_single_leaf_cover_final_partial_block() {
    let dir = Scratch::new();
    for rows in [1, 92] {
        let (bytes, _, object, pin) = generated(&dir, &rows.to_string(), rows, 7);
        let (backing, _) = Backing::reopen(&object, pin).unwrap();
        let last = backing.rows(rows as u64 - 1, 1).unwrap();
        let mut dst = [0; ROW_BYTES];
        let traffic = backing
            .read_into(&last, &mut dst, &mut [0; WORKSPACE_BYTES])
            .unwrap();
        assert_eq!(&dst, &bytes[bytes.len() - ROW_BYTES..]);
        assert_eq!(traffic.proof_bytes, if rows == 1 { 0 } else { 32 });
    }
}
