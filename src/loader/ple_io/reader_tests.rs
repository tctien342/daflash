//! LOD-02 reader fixtures: exact rows over a generated split-2 shard, plus one ignored
//! real-shard qualification entry.
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
};

use super::reader::{Backend, BatchReport, Choice, Error, PleReader, Reason};

/// 72-byte IQ4_NL rows: four 18-byte blocks of 32 values.
const ROW_BYTES: usize = 72;
const ROWS: u64 = 192;

fn value(offset: u64) -> u8 {
    (offset.wrapping_mul(31) ^ (offset >> 8)) as u8
}

/// Scratch on the crate's target volume: direct I/O needs a filesystem that honors it, and
/// `/tmp` here is tmpfs.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("ple-io-tests");
        let _ = fs::create_dir_all(&root);
        loop {
            let path = root.join(format!(
                "shard-{}-{}",
                std::process::id(),
                ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create scratch: {error}"),
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn gguf_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn gguf_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn gguf_text(out: &mut Vec<u8>, text: &str) {
    gguf_u64(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}

/// One split-2 shard: three split keys and the sole PLE tensor, nothing else.
fn shard(split: (u16, u16), rows: u64, dtype: u32) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    gguf_u32(&mut out, 3);
    gguf_u64(&mut out, 1);
    gguf_u64(&mut out, 3);
    for (key, value) in [
        ("split.no", u64::from(split.0)),
        ("split.count", u64::from(split.1)),
        ("split.tensors.count", 1),
    ] {
        gguf_text(&mut out, key);
        gguf_u32(&mut out, 10);
        gguf_u64(&mut out, value);
    }
    gguf_text(&mut out, crate::model::NATIVE_PLE_NAME);
    gguf_u32(&mut out, 2);
    gguf_u64(&mut out, 128);
    gguf_u64(&mut out, rows);
    gguf_u32(&mut out, dtype);
    gguf_u64(&mut out, 0);
    out.resize(out.len().next_multiple_of(32), 0);
    // Q8_0 has 34-byte blocks of 32 values; the pinned IQ4_NL table has 18.
    let row_bytes = if dtype == 8 { 136 } else { ROW_BYTES };
    let payload = (rows as usize) * row_bytes;
    let start = out.len() as u64;
    out.resize(out.len() + payload, 0);
    for (index, byte) in out[start as usize..].iter_mut().enumerate() {
        *byte = value(start + index as u64);
    }
    out
}

fn write_shard(dir: &Path, bytes: &[u8]) -> (PathBuf, u64) {
    let path = dir.join("split-2.gguf");
    let mut file = File::create(&path).unwrap();
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
    (path, bytes.len() as u64)
}

fn open(path: &Path, len: u64, choice: Choice) -> PleReader {
    PleReader::open_trusted(File::open(path).unwrap(), len, [7u8; 32], choice).unwrap()
}

/// The tensor payload ends at EOF, so its base is the file length minus the table.
fn payload_base(generated: &[u8]) -> u64 {
    (generated.len() - (ROWS as usize) * ROW_BYTES) as u64
}

/// Read `ids` and check every delivered byte against the generated payload.
fn check_rows(reader: &mut PleReader, path: &Path, ids: &[u32]) -> BatchReport {
    let generated = fs::read(path).unwrap();
    let row_bytes = reader.row_bytes();
    let mut dst = vec![0u8; ids.len() * row_bytes];
    let report = reader.read_rows(ids, &mut dst).unwrap();
    assert_eq!((report.rows, report.bytes), (ids.len(), dst.len()));
    for (place, &id) in ids.iter().enumerate() {
        let offset = payload_base(&generated) + u64::from(id) * ROW_BYTES as u64;
        for byte in 0..row_bytes {
            assert_eq!(
                dst[place * row_bytes + byte],
                value(offset + byte as u64),
                "row {id} byte {byte}"
            );
        }
    }
    report
}

fn fixture() -> (Scratch, PathBuf, u64) {
    let scratch = Scratch::new();
    let (path, len) = write_shard(&scratch.0, &shard((1, 2), ROWS, 20));
    (scratch, path, len)
}

#[test]
fn exact_rows_across_page_boundaries_and_eof_on_every_arm() {
    let (_scratch, path, len) = fixture();
    // Rows 54 and 55 straddle the first page boundary; 191 sits in the final short page.
    let ids = [0, 1, 54, 55, 113, 190, 191];
    for choice in [Choice::Pread, Choice::Ring, Choice::Auto, Choice::Buffered] {
        let Ok(mut reader) = PleReader::open_trusted(
            File::open(&path).unwrap(),
            len,
            [7u8; 32],
            choice,
        ) else {
            // A filesystem without direct support may only refuse a forced lane.
            assert_eq!(choice, Choice::Ring, "only a forced lane may refuse");
            continue;
        };
        let report = check_rows(&mut reader, &path, &ids);
        assert_eq!(report.pages, 4, "{report:?}");
        if choice == Choice::Buffered {
            assert_eq!(report.backend, Backend::Buffered);
            assert!(report.direct_issued == 0);
        } else if report.backend != Backend::Buffered {
            assert!(report.direct_issued > 0 && report.direct_returned > 0, "{report:?}");
        }
        // The final page crosses EOF, so it is always the buffered edge.
        assert_eq!(report.reason, Some(Reason::EofEdge), "{report:?}");
        let expected = if choice == Choice::Buffered {
            3 * 4096 + 1728
        } else {
            1728
        };
        assert_eq!(report.buffered_returned, expected, "{report:?}");
    }
}

#[test]
fn unique_pages_share_neighbouring_rows_and_split_a_crossing_row() {
    let (_scratch, path, len) = fixture();
    let mut reader = open(&path, len, Choice::Buffered);
    // 54 rows are 3,888 bytes from byte 192 and stay inside the first page.
    let report = check_rows(&mut reader, &path, &(0..54).collect::<Vec<_>>());
    assert_eq!((report.pages, report.buffered_issued), (1, 4096), "{report:?}");
    // Two rows share the second page; the first of them also needs the first page.
    let report = check_rows(&mut reader, &path, &[54, 55]);
    assert_eq!((report.pages, report.buffered_issued), (2, 8192), "{report:?}");
    // Neighbours in one page never restage it.
    let report = check_rows(&mut reader, &path, &[55, 56, 57]);
    assert_eq!((report.pages, report.buffered_issued), (1, 4096), "{report:?}");
    // The last row alone lands in a page that ends at EOF.
    let report = check_rows(&mut reader, &path, &[191]);
    assert_eq!((report.pages, report.buffered_issued), (1, 1728), "{report:?}");
    assert!(report.advised_bytes >= report.buffered_returned);
}

#[test]
fn rejects_batches_outside_the_contract() {
    let (_scratch, path, len) = fixture();
    let mut reader = open(&path, len, Choice::Buffered);
    let mut dst = [0u8; ROW_BYTES];
    assert!(matches!(reader.read_rows(&[], &mut dst), Err(Error::Batch(0))));
    assert!(matches!(
        reader.read_rows(&[0], &mut [0u8; 3]),
        Err(Error::Buffer)
    ));
    assert!(matches!(
        reader.read_rows(&[ROWS as u32], &mut dst),
        Err(Error::Row(id)) if u64::from(id) == ROWS
    ));
    let too_many: Vec<u32> = (0..257).map(|id| id % ROWS as u32).collect();
    let mut wide = vec![0u8; too_many.len() * ROW_BYTES];
    assert!(matches!(
        reader.read_rows(&too_many, &mut wide),
        Err(Error::Batch(257))
    ));
    // The whole table still fits one allowed batch.
    let report = check_rows(&mut reader, &path, &(0..192).collect::<Vec<_>>());
    assert!(report.pages <= 5, "{report:?}");
}

#[test]
fn trusted_open_rejects_foreign_layouts() {
    let scratch = Scratch::new();
    for (split, dtype, expected) in [
        ((1, 3), 20u32, "of 3"),
        ((0, 2), 20, "split.no 0"),
        ((1, 2), 8, "GGML"),
    ] {
        let (path, len) = write_shard(&scratch.0, &shard(split, ROWS, dtype));
        let error = PleReader::open_trusted(File::open(&path).unwrap(), len, [0; 32], Choice::Auto);
        match error {
            Err(error) => {
                let text = format!("{error:?}");
                assert!(text.contains(expected), "{expected} missing from {text}");
            }
            Ok(_) => panic!("accepted split {split:?} type {dtype}"),
        }
        fs::remove_file(path).unwrap();
    }
    let (path, len) = write_shard(&scratch.0, &shard((1, 2), ROWS, 20));
    assert!(matches!(
        PleReader::open_trusted(File::open(&path).unwrap(), len + 1, [0; 32], Choice::Auto),
        Err(Error::Length { .. })
    ));
}

#[test]
fn changed_descriptor_stops_serving_rows() {
    let (_scratch, path, len) = fixture();
    let mut reader = open(&path, len, Choice::Buffered);
    let mut dst = vec![0u8; 2 * ROW_BYTES];
    reader.read_rows(&[0, 1], &mut dst).unwrap();
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(len - ROW_BYTES as u64)
        .unwrap();
    assert!(matches!(
        reader.read_rows(&[0, 1], &mut dst),
        Err(Error::Identity)
    ));
    assert_eq!(dst, [0u8; 2 * ROW_BYTES]);
}

/// Real-shard qualification entry, never run by the implementation slice.
///
/// `DAFLASH_PLE_QA_GGUF` names the pinned split-2 shard, `DAFLASH_PLE_QA_LEN` its manifest
/// length and `DAFLASH_PLE_QA_SHA256` its 64-hex-digit pin; this entry logs that pin without
/// rehashing. Every sample is read with matched row ids on the ring and the forced position
/// pool, ABBA interleaved so both lanes see the same background load. Contiguous prefill is
/// a best-case group; the scattered group mixes 4-row runs across the table.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "reads a real pinned split-2 shard; run under the shared lease"]
fn blocked_decode_and_prefill_arms_agree() {
    use sha2::{Digest, Sha256};

    let path = std::env::var("DAFLASH_PLE_QA_GGUF").expect("DAFLASH_PLE_QA_GGUF");
    let len: u64 = std::env::var("DAFLASH_PLE_QA_LEN")
        .expect("DAFLASH_PLE_QA_LEN")
        .parse()
        .expect("decimal manifest length");
    let pin: [u8; 32] = {
        let text = std::env::var("DAFLASH_PLE_QA_SHA256").expect("DAFLASH_PLE_QA_SHA256");
        assert_eq!(text.len(), 64, "64 hex digits");
        let mut pin = [0u8; 32];
        for (index, byte) in pin.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).expect("hex pin");
        }
        pin
    };
    let mut readers = [
        PleReader::open_trusted(File::open(&path).unwrap(), len, pin, Choice::Ring)
            .expect("ring lane"),
        PleReader::open_trusted(File::open(&path).unwrap(), len, pin, Choice::Pread)
            .expect("pread lane"),
    ];
    assert_eq!(readers[0].row_bytes(), ROW_BYTES, "expected the 72-byte rows");
    assert_eq!(readers[1].row_count(), readers[0].row_count());
    let rows = readers[0].row_count();
    eprintln!("ple_qa shard={path} len={len} rows={rows} row_bytes={ROW_BYTES}");

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut digest = Sha256::new();
    let run = |readers: &mut [PleReader; 2],
                   digest: &mut Sha256,
                   label: &str,
                   ids: &[u32],
                   order: [usize; 4]| {
        let mut matched = Vec::new();
        for arm in order {
            let mut dst = vec![0u8; ids.len() * ROW_BYTES];
            let report = readers[arm].read_rows(ids, &mut dst).expect("qa read");
            assert_eq!(report.bytes, dst.len());
            if matched.is_empty() {
                matched = dst.clone();
            } else {
                assert_eq!(matched, dst, "{label} lanes disagree");
            }
            let sample: String = Sha256::digest(&dst)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            digest.update([arm as u8]);
            digest.update(dst.len().to_le_bytes());
            digest.update(&dst);
            eprintln!(
                "ple_qa {label} arm={:?} rows={} pages={} direct={}/{} buffered={}/{} \
                 advised={} reason={:?} elapsed_us={} sha256={sample}",
                report.backend,
                report.rows,
                report.pages,
                report.direct_issued,
                report.direct_returned,
                report.buffered_issued,
                report.buffered_returned,
                report.advised_bytes,
                report.reason,
                report.elapsed.as_micros()
            );
        }
    };

    // 64 exact validation rows for an independent reference: the first row, a row that
    // straddles a page boundary, distinct rows from a private stream so the measured sample
    // stream below is untouched, and the final real row last.
    let tensor = readers[0].index().tensors[0].range.start as u64;
    let row_bytes = readers[0].row_bytes() as u64;
    let crossing = (0..64u64)
        .find(|row| (tensor + row * row_bytes) % 4096 + row_bytes > 4096)
        .expect("a row straddles a page boundary") as u32;
    let mut validation = vec![0u32, crossing];
    let mut private = 0x243f_6a88_85a3_08d3u64;
    let mut draws = 0;
    while validation.len() < 63 {
        draws += 1;
        assert!(draws < 4096, "row table too small for 64 distinct validation rows");
        private ^= private << 13;
        private ^= private >> 7;
        private ^= private << 17;
        let id = (private % rows) as u32;
        if !validation.contains(&id) {
            validation.push(id);
        }
    }
    validation.push((rows - 1) as u32);
    assert_eq!(validation.len(), 64);
    assert_eq!(validation.first(), Some(&0));
    assert_eq!(validation.last(), Some(&((rows - 1) as u32)));
    let mut unique = validation.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), 64, "validation rows must be distinct");
    eprintln!("ple_qa validation_rows={validation:?}");
    run(&mut readers, &mut digest, "validate64", &validation, [0, 1, 1, 0]);

    // Decode-like: 16 scattered rows, 120 samples.
    for sample in 0..120 {
        let mut ids = Vec::with_capacity(16);
        for _ in 0..16 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ids.push((state % rows) as u32);
        }
        let order = if sample % 2 == 0 { [0, 1, 1, 0] } else { [1, 0, 0, 1] };
        run(&mut readers, &mut digest, "decode16", &ids, order);
    }
    // Prefill-like best case: 256 contiguous rows, 40 samples.
    for sample in 0..40 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let first = (state % (rows - 256)) as u32;
        let ids: Vec<u32> = (0..256).map(|offset| first + offset).collect();
        let order = if sample % 2 == 0 { [0, 1, 1, 0] } else { [1, 0, 0, 1] };
        run(&mut readers, &mut digest, "prefill256", &ids, order);
    }
    // Scattered prefill-like: 64 runs of 4 adjacent rows, 8 samples.
    for sample in 0..8 {
        let mut ids = Vec::with_capacity(256);
        for _ in 0..64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let first = (state % (rows - 4)) as u32;
            ids.extend(first..first + 4);
        }
        let order = if sample % 2 == 0 { [0, 1, 1, 0] } else { [1, 0, 0, 1] };
        run(&mut readers, &mut digest, "scatter4x64", &ids, order);
    }
    let digest: String = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    eprintln!("ple_qa combined_digest={digest}");
}
