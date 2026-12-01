use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use sha2::{Digest, Sha256};

use super::{VerifiedShard, parse_header, parse_shard, validate_splits};
use crate::manifest::{DType, Value};

struct Fixture(Vec<u8>);

impl Fixture {
    fn new(n_tensors: u64, n_kvs: u64) -> Self {
        let mut f = Self(b"GGUF".to_vec());
        f.u32(3);
        f.u64(n_tensors);
        f.u64(n_kvs);
        f
    }

    fn u32(&mut self, n: u32) {
        self.0.extend(n.to_le_bytes());
    }

    fn u64(&mut self, n: u64) {
        self.0.extend(n.to_le_bytes());
    }

    fn text(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend(s.as_bytes());
    }

    fn key(&mut self, name: &str, ty: u32) {
        self.text(name);
        self.u32(ty);
    }

    fn splits(&mut self, no: u16, count: u16, total: i32) {
        self.key("split.no", 2);
        self.0.extend(no.to_le_bytes());
        self.key("split.count", 2);
        self.0.extend(count.to_le_bytes());
        self.key("split.tensors.count", 5);
        self.0.extend(total.to_le_bytes());
    }

    fn tensor(&mut self, name: &str, shape: &[u64], code: u32, offset: u64) {
        self.text(name);
        self.u32(shape.len() as u32);
        for &dim in shape {
            self.u64(dim);
        }
        self.u32(code);
        self.u64(offset);
    }

    fn data(&mut self, align: usize, n: usize) -> usize {
        let base = self.0.len().next_multiple_of(align);
        self.0.resize(base + n, 0);
        base
    }
}

#[test]
fn final_tensor_at_eof_then_one_past_eof() {
    let mut f = Fixture::new(1, 1);
    f.key("general.alignment", 4);
    f.u32(64);
    f.tensor("embeddings", &[32, 2], 8, 64);
    let data = f.data(64, 64 + 68);
    let t = &parse_shard(&f.0).unwrap().tensors[0];
    assert_eq!(t.dtype, DType::Q8_0);
    assert_eq!(t.shape, [32, 2]);
    assert_eq!(t.range, data + 64..f.0.len());
    f.0.pop();
    assert!(parse_shard(&f.0).unwrap_err().contains("past EOF"));
}

#[test]
fn cropped_header_indexes_a_large_shard_without_tensor_bytes() {
    let mut f = Fixture::new(1, 1);
    f.key("general.alignment", 4);
    f.u32(64);
    let tensor_offset = 64 << 30;
    f.tensor("weights", &[256, 2], 23, tensor_offset);
    let data = f.0.len().next_multiple_of(64);
    let end = data as u64 + tensor_offset + 272;

    assert!(f.0.len() < data); // No alignment padding or tensor data in the prefix.
    let index = parse_header(&f.0, end).unwrap();
    assert_eq!(
        index.tensors[0].range,
        data + tensor_offset as usize..end as usize
    );
    assert_eq!(index.tensors[0].dtype, DType::IQ4XS);
    assert!(parse_shard(&f.0).is_err());
    assert!(
        parse_header(&f.0, end - 1)
            .unwrap_err()
            .contains("past EOF")
    );
    assert!(
        parse_header(&f.0, data as u64 - 1)
            .unwrap_err()
            .contains("data section")
    );
}

#[test]
fn partial_or_oversized_header_prefix_is_rejected() {
    let mut f = Fixture::new(1, 1);
    f.key("general.name", 8);
    f.text("complete metadata in cropped prefix");
    f.tensor("weight", &[1], 0, 0);
    let header_end = f.0.len();
    f.data(32, 4);
    let size = f.0.len() as u64;
    // This header needs data to start at 160 with the default 32-byte
    // alignment. A parser that silently defaults to 64 would reject it.
    let index = parse_header(&f.0[..header_end], size).unwrap();
    assert_eq!(index.tensors[0].range, 160..164);
    for end in 0..header_end {
        assert!(
            parse_header(&f.0[..end], size).is_err(),
            "accepted prefix of {end} bytes"
        );
    }
    let cropped = &f.0[..header_end];
    assert_eq!(parse_header(cropped, size), parse_shard(&f.0));
    assert!(
        parse_header(cropped, cropped.len() as u64 - 1)
            .unwrap_err()
            .contains("prefix exceeds")
    );
}

#[test]
fn header_ranges_reject_relative_and_absolute_overflow() {
    // In both cases the tensor's relative offset is aligned, and a logical
    // length of u64::MAX must not mask overflow.
    for (shape, dtype, error) in [
        (256, DType::IQ4XS, "range overflows"),
        (1, DType::F32, "range overflows or extends past EOF"),
    ] {
        let mut f = Fixture::new(1, 0);
        f.tensor("weight", &[shape], dtype.ggml(), u64::MAX - 31);
        let err = parse_header(&f.0, u64::MAX).unwrap_err();
        assert!(err.ends_with(error), "{err}");
    }
}

#[test]
fn malformed_tensor_descriptors_are_rejected() {
    // The width constraint applies to each individual row, not just to the total.
    for (shape, code, offset, problem) in [
        (&[1][..], u32::MAX, 0, "unsupported GGML type"),
        (&[16, 2], 8, 0, "invalid row width"),
        (&[0, 1], 0, 0, "shape"),
        (&[4, u64::MAX], 0, 0, "shape"),
        (&[2, 1 << 62], 1, 0, "shape"),
        (&[1, 1 << 62], 0, 0, "byte length overflows"),
        (&[1], 0, 1, "not aligned"),
        (&[256], 23, u64::MAX - 31, "overflows"),
        (&[1, 1, 1, 1, 1], 0, 0, "rank"),
    ] {
        let mut f = Fixture::new(1, 0);
        f.tensor("bad", shape, code, offset);
        f.data(32, 4);
        let err = parse_shard(&f.0).unwrap_err();
        assert!(err.contains(problem), "{err:?} should contain {problem:?}");
    }
}

#[test]
fn malformed_headers_are_rejected() {
    for (tensors, kvs) in [(u64::MAX, 0), (0, u64::MAX), (1, 1)] {
        assert!(
            parse_shard(&Fixture::new(tensors, kvs).0)
                .unwrap_err()
                .contains("count")
        );
    }
    let mut f = Fixture::new(0, 0);
    f.0[4..8].copy_from_slice(&3u32.to_be_bytes());
    assert!(parse_shard(&f.0).unwrap_err().contains("version"));
    f.0[0] = 0;
    assert!(parse_shard(&f.0).unwrap_err().contains("magic"));

    for (ty, alignment) in [(4, 0u32), (4, 24), (4, 4), (5, 32)] {
        let mut f = Fixture::new(0, 1);
        f.key("general.alignment", ty);
        f.u32(alignment);
        assert!(parse_shard(&f.0).unwrap_err().contains("alignment"));
    }
    let mut f = Fixture::new(0, 2);
    for _ in 0..2 {
        f.key("general.name", 8);
        f.text("valid");
    }
    assert!(
        parse_shard(&f.0)
            .unwrap_err()
            .contains("duplicate GGUF metadata key")
    );
}

#[test]
fn metadata_values_are_typed_and_bounded() {
    let mut f = Fixture::new(0, 4);
    f.key("tokenizer.ggml.tokens", 9);
    f.u32(8);
    f.u64(2);
    f.text("\u{2581}foo");
    f.text("");
    f.key("tokenizer.ggml.scores", 9);
    f.u32(6);
    f.u64(2);
    f.u32(0.25_f32.to_bits());
    f.u32((-0.25_f32).to_bits());
    f.key("general.test_array", 9);
    f.u32(9);
    f.u64(1);
    f.u32(11);
    f.u64(1);
    f.0.extend((-3_i64).to_le_bytes());
    f.key("general.test_flag", 7);
    f.0.push(1);
    let meta = parse_shard(&f.0).unwrap().metadata;
    assert_eq!(
        meta["tokenizer.ggml.tokens"],
        Value::Array(vec![
            Value::Text("\u{2581}foo".into()),
            Value::Text("".into())
        ])
    );
    assert_eq!(
        meta["tokenizer.ggml.scores"],
        Value::Array(vec![Value::Float(0.25), Value::Float(-0.25)])
    );
    assert_eq!(
        meta["general.test_array"],
        Value::Array(vec![Value::Array(vec![Value::Int(-3)])])
    );
    assert_eq!(meta["general.test_flag"], Value::Bool(true));
    *f.0.last_mut().unwrap() = 2;
    assert!(parse_shard(&f.0).unwrap_err().contains("invalid GGUF bool"));
    for (elem_ty, count, problem) in [(0, u64::MAX, "array count"), (13, 0, "element type")] {
        let mut f = Fixture::new(0, 1);
        f.key("general.test_array", 9);
        f.u32(elem_ty);
        f.u64(count);
        let err = parse_shard(&f.0).unwrap_err();
        assert!(err.contains(problem), "{err}");
    }
    let mut f = Fixture::new(0, 1);
    f.key("general.test_array", 9);
    for _ in 0..9 {
        f.u32(9);
        f.u64(1);
    }
    f.u32(0);
    f.u64(0);
    assert!(parse_shard(&f.0).unwrap_err().contains("array nesting"));

    let mut f = Fixture::new(0, 1);
    f.key("general.name", 8);
    f.u64(1);
    f.0.push(0xff);
    assert!(parse_shard(&f.0).unwrap_err().contains("UTF-8"));
}

#[test]
fn overlap_and_duplicate_tensor_names_are_rejected() {
    let mut f = Fixture::new(2, 0);
    f.tensor("later", &[1], 0, 32);
    f.tensor("earlier", &[32], 8, 0);
    f.data(32, 36);
    assert!(parse_shard(&f.0).unwrap_err().contains("overlapping"));

    let mut f = Fixture::new(2, 0);
    f.tensor("same", &[1], 0, 32);
    f.tensor("same", &[1], 0, 0);
    f.data(32, 36);
    assert!(
        parse_shard(&f.0)
            .unwrap_err()
            .contains("duplicate GGUF tensor name")
    );
}

#[test]
fn mixed_four_split_pack_accepts_unaligned_metadata_only_first_shard() {
    let mut m = Fixture::new(0, 3);
    m.splits(0, 4, 3);
    assert!(!m.0.len().is_multiple_of(32));
    let mut indexes = vec![parse_shard(&m.0).unwrap()];
    for (no, name, dtype, width, len) in [
        (1, "iq", DType::IQ4XS, 256, 136),
        (2, "hi", DType::Q6K, 256, 210),
        (3, "fp", DType::F32, 3, 12),
    ] {
        let mut f = Fixture::new(1, 3);
        f.splits(no, 4, 3);
        f.tensor(name, &[width], dtype.ggml(), 0);
        let start = f.data(32, len);
        let index = parse_shard(&f.0).unwrap();
        assert_eq!(index.tensors[0].range, start..f.0.len());
        assert_eq!(index.tensors[0].dtype, dtype);
        indexes.push(index);
    }
    let [a, b, c, d] = indexes.as_mut_slice() else {
        unreachable!()
    };
    validate_splits(&[a, b, c, d]).unwrap();
    assert!(
        validate_splits(&[a, c, b, d])
            .unwrap_err()
            .contains("split.no")
    );
    assert!(
        validate_splits(&[a, b, b, d])
            .unwrap_err()
            .contains("split.no")
    );
    assert!(
        validate_splits(&[a, b, c])
            .unwrap_err()
            .contains("4 splits")
    );
    d.tensors[0].name = b.tensors[0].name.clone();
    assert!(
        validate_splits(&[a, b, c, d])
            .unwrap_err()
            .contains("duplicate GGUF tensor name")
    );
    d.tensors.pop();
    assert!(
        validate_splits(&[a, b, c, d])
            .unwrap_err()
            .contains("3 tensors")
    );
    d.metadata
        .insert("split.tensors.count".into(), Value::Int(2));
    assert!(
        validate_splits(&[a, b, c, d])
            .unwrap_err()
            .contains("inconsistent")
    );
    d.metadata
        .insert("split.tensors.count".into(), Value::Int(-1));
    assert!(
        validate_splits(&[a, b, c, d])
            .unwrap_err()
            .contains("invalid split.tensors.count")
    );
    d.metadata.remove("split.count");
    assert!(
        validate_splits(&[a, b, c, d])
            .unwrap_err()
            .contains("invalid split.count")
    );
}

#[test]
fn single_shard_without_split_tags_is_accepted() {
    let mut f = Fixture::new(0, 1);
    f.key("general.name", 8);
    f.text("metadata only");
    let mut index = parse_shard(&f.0).unwrap();
    validate_splits(&[&index]).unwrap();
    assert!(validate_splits(&[]).is_err());
    index.metadata.insert("split.no".into(), Value::Uint(0));
    assert!(validate_splits(&[&index]).is_err());
}

struct TempFile(PathBuf);

impl TempFile {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("daflash-loader-{}-{n}.gguf", std::process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut writer) => {
                    let file = Self(path);
                    writer.write_all(bytes).unwrap();
                    return file;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create GGUF fixture: {e}"),
            }
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn file_backed_shard_serves_verified_bytes_and_refuses_a_swapped_path() {
    let mut f = Fixture::new(1, 0);
    f.tensor("first_row", &[1], 0, 0);
    let base = f.data(32, 4);
    f.0[base..].copy_from_slice(&0.75_f32.to_le_bytes());
    let original = TempFile::new(&f.0);
    let link = original.0.with_extension("link.gguf");
    std::os::unix::fs::symlink(&original.0, &link).unwrap();
    let len = f.0.len() as u64;
    let digest = Sha256::digest(&f.0).into();

    // SAFETY: This fixture never writes to the opened inode. The swap below only
    // repoints the name at another file, so the mapped bytes cannot change.
    let shard = unsafe { VerifiedShard::open_file_backed(&link, len, digest) }.unwrap();
    assert_eq!(*shard.index(), parse_shard(&f.0).unwrap());
    assert_eq!(shard.tensor("first_row").unwrap().bytes(), &f.0[base..]);
    shard.verify_unchanged().unwrap();
    // The same manifest ceiling and length check apply in mapped mode.
    // SAFETY: A refused open publishes no view and modifies nothing.
    assert!(
        unsafe { VerifiedShard::open_file_backed(&link, len - 1, digest) }
            .err()
            .unwrap()
            .contains("length")
    );
    // A directory is not an ordinary inode.
    let dir = original.0.with_extension("dir");
    fs::create_dir(&dir).unwrap();
    // SAFETY: As above; this refusal returns before mapping anything.
    let refused = unsafe { VerifiedShard::open_file_backed(&dir, len, digest) }
        .err()
        .unwrap();
    fs::remove_dir(&dir).unwrap();
    assert!(refused.contains("not a regular file"), "{refused}");

    // Repoint the name at a different inode with identical bytes, so only the
    // identity check can refuse it. The verified inode keeps its own contents and
    // length, and no byte behind the live mapping is ever written.
    let other = TempFile::new(&f.0);
    fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(&other.0, &link).unwrap();
    let error = shard.verify_unchanged().err().unwrap();
    assert!(error.contains("changed"), "{error}");
    assert!(error.contains(&link.display().to_string()), "{error}");
    fs::remove_file(&link).unwrap();
}

#[test]
fn trusted_open_skips_only_the_payload_digest() {
    let mut f = Fixture::new(1, 0);
    f.tensor("first_row", &[1], 0, 0);
    let base = f.data(32, 4);
    f.0[base..].copy_from_slice(&0.5_f32.to_le_bytes());
    let source = TempFile::new(&f.0);
    let len = f.0.len() as u64;
    // A structurally valid shard whose manifest digest names different bytes.
    let wrong = [0xa5; 32];

    // SAFETY: No fixture in this test writes to an opened inode; the replacement
    // below only publishes a new file under the old name.
    let refused = unsafe { VerifiedShard::open_file_backed(&source.0, len, wrong) }
        .err()
        .unwrap();
    assert!(refused.contains("SHA-256"), "{refused}");

    // Trusted mode skips only that hash. The manifest length, the regular-file
    // check, the indexed header and tensor ranges, and the recorded identity are
    // unchanged, and the served bytes are the file's own.
    let shard = unsafe { VerifiedShard::open_trusted_file_backed(&source.0, len, wrong) }.unwrap();
    assert_eq!(*shard.index(), parse_shard(&f.0).unwrap());
    assert_eq!(shard.tensor("first_row").unwrap().bytes(), &f.0[base..]);
    shard.verify_unchanged().unwrap();

    // The cheap checks stay mandatory in trusted mode: manifest length, file type
    // and a header the parser can index.
    let shortened = unsafe { VerifiedShard::open_trusted_file_backed(&source.0, len - 1, wrong) }
        .err()
        .unwrap();
    assert!(shortened.contains("length"), "{shortened}");
    let dir = source.0.with_extension("dir");
    fs::create_dir(&dir).unwrap();
    let not_file = unsafe { VerifiedShard::open_trusted_file_backed(&dir, len, wrong) }
        .err()
        .unwrap();
    fs::remove_dir(&dir).unwrap();
    assert!(not_file.contains("not a regular file"), "{not_file}");
    let mut malformed = f.0.clone();
    malformed[..4].copy_from_slice(b"XXXX");
    let bad = TempFile::new(&malformed);
    let error = unsafe { VerifiedShard::open_trusted_file_backed(&bad.0, len, wrong) }
        .err()
        .unwrap();
    assert!(error.contains("invalid GGUF magic"), "{error}");

    // The immutability obligation is unchanged: a path that now names another
    // inode is refused even though no digest was checked.
    fs::remove_file(&source.0).unwrap();
    fs::write(&source.0, &f.0).unwrap();
    let error = shard.verify_unchanged().err().unwrap();
    assert!(error.contains("changed"), "{error}");
}

#[test]
fn plain_files_report_no_verity_seal_so_auto_imports_verified_snapshots() {
    let mut f = Fixture::new(1, 0);
    f.tensor("first_row", &[1], 0, 0);
    let base = f.data(32, 4);
    f.0[base..].copy_from_slice(&0.75_f32.to_le_bytes());
    let first = TempFile::new(&f.0);
    let second = TempFile::new(&f.0);
    let link = first.0.with_extension("link.gguf");
    std::os::unix::fs::symlink(&first.0, &link).unwrap();
    let len = f.0.len() as u64;
    let digest = Sha256::digest(&f.0).into();

    // Neither of these ordinary files carries an fs-verity seal, and the
    // filesystem reports no mask bit that would claim one, so the automatic route
    // must copy both shards instead of mapping them.
    let shards =
        VerifiedShard::open_pack_auto(&[(&link, len, digest), (&second.0, len, digest)]).unwrap();
    assert_eq!(shards.len(), 2);
    for shard in &shards {
        assert_eq!(shard.tensor("first_row").unwrap().bytes(), &f.0[base..]);
    }

    // Repoint the name at an identical inode without writing any byte behind a
    // live mapping. A copied shard is independent of the source, so only a shard
    // the route wrongly mapped could refuse this re-identification.
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(&second.0, &link).unwrap();
    for shard in &shards {
        shard.verify_unchanged().unwrap();
    }

    // The route is chosen once: a mismatched digest fails the import instead of
    // falling back to the other one.
    let error = VerifiedShard::open_pack_auto(&[(&link, len, [0; 32])])
        .err()
        .unwrap();
    assert!(error.contains("SHA-256"), "{error}");
    assert!(error.contains(&link.display().to_string()), "{error}");
    std::fs::remove_file(&link).unwrap();
}

#[test]
fn only_a_mapped_file_shard_offers_page_advice() {
    let mut f = Fixture::new(1, 0);
    f.tensor("first_row", &[1], 0, 0);
    let base = f.data(32, 4);
    f.0[base..].copy_from_slice(&0.25_f32.to_le_bytes());
    let source = TempFile::new(&f.0);
    let len = f.0.len() as u64;
    let digest = Sha256::digest(&f.0).into();

    // SAFETY: This fixture never writes to the opened inode.
    let mapped = unsafe { VerifiedShard::open_file_backed(&source.0, len, digest) }.unwrap();
    assert_eq!(mapped.file_mapping_len(), Some(f.0.len()));
    // The whole mapping is one advisory range and the served bytes are unchanged.
    // A platform without page advice reports the skip instead of a false count.
    let advised = mapped.advise_pages(0, f.0.len()).unwrap();
    assert!(
        advised.is_none() || advised == Some(f.0.len()),
        "{advised:?}"
    );
    assert_eq!(mapped.tensor("first_row").unwrap().bytes(), &f.0[base..]);
    // A range outside the mapping is refused before it reaches the kernel.
    assert!(mapped.advise_pages(f.0.len(), 1).is_err());

    // An imported snapshot has no file behind it, so it is never advised: a warmup
    // must skip it rather than count a hint that read nothing.
    let copied = VerifiedShard::open(&source.0, len, digest).unwrap();
    assert_eq!(copied.file_mapping_len(), None);
    assert_eq!(copied.advise_pages(0, 1), Ok(Some(0)));
}

#[test]
fn immutable_snapshot_outlives_shard_and_mutated_source_until_final_consumer() {
    let mut f = Fixture::new(1, 0);
    f.tensor("first_row", &[1], 0, 0);
    let base = f.data(32, 4);
    f.0[base..].copy_from_slice(&0.75_f32.to_le_bytes());
    let source = TempFile::new(&f.0);
    let len = f.0.len() as u64;
    let digest = Sha256::digest(&f.0).into();
    let shard = VerifiedShard::open(&source.0, len, digest).unwrap();
    let is_live = shard.backing_liveness();
    let cancelled = shard.tensor("first_row").unwrap();
    let pending = cancelled.clone();
    assert!(shard.tensor("missing").is_none());
    assert_eq!(pending.info().range, base..f.0.len());
    // Truncating the same inode would invalidate a file-backed map.
    fs::write(&source.0, []).unwrap();
    drop(shard);
    drop(cancelled);
    assert!(is_live());
    std::thread::spawn(move || assert_eq!(pending.bytes(), &0.75_f32.to_le_bytes()))
        .join()
        .unwrap();
    assert!(!is_live());
}

#[test]
fn bad_length_or_digest_and_corrupt_verified_bytes_publish_no_index() {
    let f = Fixture::new(0, 0);
    let len = f.0.len() as u64;
    let source = TempFile::new(&f.0);
    let digest = Sha256::digest(&f.0).into();
    for expected_len in [len + 1, u64::MAX, 0] {
        assert!(
            VerifiedShard::open(&source.0, expected_len, digest)
                .err()
                .unwrap()
                .contains("length")
        );
    }
    assert!(
        VerifiedShard::open(&source.0, len, [0; 32])
            .err()
            .unwrap()
            .contains("SHA-256 mismatch")
    );
    let mut invalid = f.0;
    invalid[4] = 2;
    fs::write(&source.0, &invalid).unwrap();
    // Digest mismatch wins even when parsing would also fail.
    assert!(
        VerifiedShard::open(&source.0, len, digest)
            .err()
            .unwrap()
            .contains("SHA-256 mismatch")
    );
    let invalid_digest = Sha256::digest(&invalid).into();
    assert!(
        VerifiedShard::open(&source.0, len, invalid_digest)
            .err()
            .unwrap()
            .contains("version")
    );
}
