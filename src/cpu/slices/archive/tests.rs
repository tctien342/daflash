//! T0 fixtures: an archive roundtrip, the published bytes, and the rejection
//! of an incomplete, truncated or edited archive.
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Archive, ArchiveWriter, Identity};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// One manifest edit: the case name, the edit, and the error text it must show.
type Case = (&'static str, fn(&str) -> String, &'static str);

/// A private directory whose archive and intermediate files a failing test
/// leaves behind for inspection.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "daflash-mslice-archive-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("the scratch directory is created");
        Self { path }
    }

    fn archive(&self) -> PathBuf {
        self.path.join("archive")
    }

    fn capture(&self) -> PathBuf {
        let path = self.archive();
        writer(&path);
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn identity() -> Identity {
    Identity {
        pack_sha256: "0123456789abcdef".repeat(4),
        commit: "0123456789abcdef0123456789abcdef01234567".to_owned(),
        threads: 6,
        tokens: vec![1, 2, 3],
        pack_dir: PathBuf::from("/data/models/pack"),
    }
}

/// Three sites and positions, already in manifest order so the golden offsets
/// stay readable, including one empty part.
fn writer(path: &Path) {
    let mut writer = ArchiveWriter::create(path, identity()).expect("the archive is created");
    writer
        .write("layer-0-attn", 8, &[&[0.5, 0.25, -1.5, 2.0], &[1.0, -0.0]])
        .unwrap();
    writer
        .write("layer-0-moe", 8, &[&[3.5, 4.0, -2.25]])
        .unwrap();
    writer
        .write("layer-1-attn", 8, &[&[0.125, 0.75], &[], &[6.0]])
        .unwrap();
    writer.finish().expect("the archive is published");
}

/// Read a whole file a test wrote.
fn read(path: &Path) -> String {
    String::from_utf8(fs::read(path).unwrap()).unwrap()
}

/// Replace the manifest with an edit of `original`, so `open` must reject it.
/// Every case starts from the published manifest, never from an earlier edit.
fn tamper(path: &Path, original: &str, edit: impl Fn(&str) -> String) {
    let manifest = path.join("manifest.txt");
    fs::remove_file(&manifest).unwrap();
    fs::write(&manifest, edit(original)).unwrap();
}

#[test]
fn roundtrip_restores_every_site_and_position() {
    let scratch = Scratch::new();
    let path = scratch.capture();
    let archive = Archive::open(&path).expect("the finished archive opens");
    assert_eq!(archive.identity, identity());
    assert_eq!(
        archive.read("layer-0-attn", 8, &[4, 2]).unwrap(),
        vec![vec![0.5, 0.25, -1.5, 2.0], vec![1.0, -0.0]]
    );
    assert_eq!(
        archive.read("layer-0-moe", 8, &[3]).unwrap(),
        vec![vec![3.5, 4.0, -2.25]]
    );
    assert_eq!(
        archive.read("layer-1-attn", 8, &[2, 0, 1]).unwrap(),
        vec![vec![0.125, 0.75], Vec::new(), vec![6.0]]
    );
}

#[test]
fn published_bytes_are_the_documented_format() {
    let scratch = Scratch::new();
    let path = scratch.capture();
    assert_eq!(
        read(&path.join("manifest.txt")),
        concat!(
            "daflash-mslice-archive 1\n",
            "data f32le\n",
            "pack-sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n",
            "commit 0123456789abcdef0123456789abcdef01234567\n",
            "threads 6\n",
            "tokens 3 1 2 3\n",
            "pack-dir 2f646174612f6d6f64656c732f7061636b\n",
            "data-bytes 48\n",
            "entries 3\n",
            "entry layer-0-attn 8 0 4,2\n",
            "entry layer-0-moe 8 24 3\n",
            "entry layer-1-attn 8 36 2,0,1\n",
        )
    );
    let data = fs::read(path.join("data.f32le")).unwrap();
    let values: Vec<f32> = data
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    assert_eq!(
        values,
        vec![
            0.5, 0.25, -1.5, 2.0, 1.0, -0.0, 3.5, 4.0, -2.25, 0.125, 0.75, 6.0
        ]
    );
}

#[test]
fn create_refuses_an_existing_directory() {
    let scratch = Scratch::new();
    let path = scratch.archive();
    drop(ArchiveWriter::create(&path, identity()).unwrap());
    let error = ArchiveWriter::create(&path, identity()).unwrap_err();
    assert!(error.contains("create archive directory"), "{error}");
}

#[test]
fn write_rejects_a_repeated_site_and_position() {
    let scratch = Scratch::new();
    let mut writer = ArchiveWriter::create(&scratch.archive(), identity()).unwrap();
    writer.write("layer-0-attn", 8, &[&[1.0]]).unwrap();
    let error = writer.write("layer-0-attn", 8, &[&[2.0]]).unwrap_err();
    assert!(error.contains("already written"), "{error}");
    writer.write("layer-0-attn", 9, &[&[2.0]]).unwrap();
}

#[test]
fn write_rejects_names_outside_the_grammar() {
    let scratch = Scratch::new();
    let mut writer = ArchiveWriter::create(&scratch.archive(), identity()).unwrap();
    let long = "a".repeat(65);
    for site in [
        "",
        "Layer-0",
        "layer 0",
        "layer.0",
        "layer_0",
        long.as_str(),
    ] {
        let error = writer.write(site, 0, &[&[1.0]]).unwrap_err();
        assert!(error.contains("ASCII lowercase"), "{site:?}: {error}");
    }
}

#[test]
fn write_rejects_a_non_finite_value_or_no_parts() {
    let scratch = Scratch::new();
    let mut writer = ArchiveWriter::create(&scratch.archive(), identity()).unwrap();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = writer
            .write("layer-0-attn", 8, &[&[1.0], &[value]])
            .unwrap_err();
        assert!(error.contains("part 1 value 0 is not finite"), "{error}");
    }
    let error = writer.write("layer-0-attn", 8, &[]).unwrap_err();
    assert!(error.contains("has no parts"), "{error}");
    // A rejected entry leaves no trace: the same pair is still writable.
    writer.write("layer-0-attn", 8, &[&[1.0]]).unwrap();
    writer.finish().unwrap();
    assert_eq!(
        Archive::open(&scratch.archive())
            .unwrap()
            .read("layer-0-attn", 8, &[1]),
        Ok(vec![vec![1.0]])
    );
}

#[test]
fn open_rejects_an_unfinished_archive() {
    let scratch = Scratch::new();
    let path = scratch.archive();
    let mut writer = ArchiveWriter::create(&path, identity()).unwrap();
    writer.write("layer-0-attn", 8, &[&[1.0]]).unwrap();
    drop(writer);
    assert!(path.join("data.f32le").exists());
    assert!(!path.join("manifest.txt").exists());
    let error = Archive::open(&path).unwrap_err();
    assert!(error.contains("manifest.txt"), "{error}");
}

#[test]
fn open_rejects_truncated_data() {
    let scratch = Scratch::new();
    let path = scratch.capture();
    let data = path.join("data.f32le");
    OpenOptions::new()
        .write(true)
        .open(&data)
        .unwrap()
        .set_len(44)
        .unwrap();
    let error = Archive::open(&path).unwrap_err();
    assert!(error.contains("holds 44 bytes"), "{error}");
}

#[test]
fn open_rejects_an_edited_manifest() {
    let scratch = Scratch::new();
    let path = scratch.capture();
    let published = read(&path.join("manifest.txt"));
    let cases: [Case; 10] = [
        (
            "version",
            |text| text.replace("daflash-mslice-archive 1", "daflash-mslice-archive 2"),
            "header must be",
        ),
        (
            "digest case",
            |text| text.replace("0123456789abcdef", "0123456789ABCDEF"),
            "64 lowercase hex digits",
        ),
        (
            "digest width",
            |text| text.replace(&"0123456789abcdef".repeat(4), &"0123".repeat(4)),
            "64 lowercase hex digits",
        ),
        (
            "threads",
            |text| text.replace("threads 6\n", "threads 0\n"),
            "threads must be at least one",
        ),
        (
            "threads padding",
            |text| text.replace("threads 6\n", "threads 06\n"),
            "is not a count",
        ),
        (
            "tokens count",
            |text| text.replace("tokens 3 1 2 3\n", "tokens 4 1 2 3\n"),
            "declares 4 IDs but lists 3",
        ),
        (
            "site grammar",
            |text| text.replace("entry layer-0-attn", "entry Layer-0-attn"),
            "ASCII lowercase",
        ),
        (
            "offset gap",
            |text| text.replace("entry layer-0-attn 8 0 ", "entry layer-0-attn 8 4 "),
            "an entry starts at 4, not 0",
        ),
        (
            "coverage",
            |text| text.replace("data-bytes 48\n", "data-bytes 0\n"),
            "entries cover 48 bytes",
        ),
        (
            "trailing line",
            |text| format!("{text}junk\n"),
            "lines after the declared entries",
        ),
    ];
    for (case, edit, expected) in cases {
        tamper(&path, &published, edit);
        let error = Archive::open(&path).unwrap_err();
        assert!(error.contains(expected), "{case}: {error}");
    }
    tamper(&path, &published, |text| text.replace('\n', "\r\n"));
    let error = Archive::open(&path).unwrap_err();
    assert!(error.contains("carriage return"), "{error}");
    tamper(&path, &published, |text| format!("{text}électron\n"));
    let error = Archive::open(&path).unwrap_err();
    assert!(error.contains("not ASCII"), "{error}");
    tamper(&path, &published, |text| {
        let cut = text.rfind("\nentry ").unwrap();
        format!("{}\n", &text[..cut])
    });
    let error = Archive::open(&path).unwrap_err();
    assert!(error.contains("expects the \"entry\" line"), "{error}");
    tamper(&path, &published, |text| {
        text.replace("entries 3\n", "entries 4\n")
    });
    let error = Archive::open(&path).unwrap_err();
    assert!(error.contains("expects the \"entry\" line"), "{error}");
    // The edited manifest keeps the directory unreadable; the capture is gone.
    assert!(Archive::open(&path).is_err());
}

#[test]
fn read_rejects_an_unrecorded_pair_or_other_extent() {
    let scratch = Scratch::new();
    let archive = Archive::open(&scratch.capture()).unwrap();
    let error = archive.read("layer-0-moe", 9, &[3]).unwrap_err();
    assert!(error.contains("has no entry layer-0-moe@9"), "{error}");
    let error = archive.read("layer-0-moe", 8, &[2]).unwrap_err();
    assert!(error.contains("records parts [3]"), "{error}");
    let error = archive.read("Layer-0-moe", 8, &[3]).unwrap_err();
    assert!(error.contains("ASCII lowercase"), "{error}");
    assert_eq!(archive.read("layer-0-moe", 8, &[3]).unwrap().len(), 1);
}

#[test]
fn read_rejects_a_non_finite_value() {
    let scratch = Scratch::new();
    let path = scratch.archive();
    let mut writer = ArchiveWriter::create(&path, identity()).unwrap();
    writer.write("layer-0-attn", 8, &[&[1.0, 2.0]]).unwrap();
    writer.finish().unwrap();
    let data = path.join("data.f32le");
    {
        let file = OpenOptions::new().write(true).open(&data).unwrap();
        std::os::unix::fs::FileExt::write_all_at(&file, &f32::NAN.to_le_bytes(), 4).unwrap();
    }
    let archive = Archive::open(&path).unwrap();
    let error = archive.read("layer-0-attn", 8, &[2]).unwrap_err();
    assert!(error.contains("part 0 value 1 is not finite"), "{error}");
}
