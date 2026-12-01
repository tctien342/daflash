//! Cross-module coverage without the 94 GB model. The pinned-pack schema must not
//! accept these structurally valid miniature weights as a runnable QFN model.
use daflash::{
    loader::{VerifiedShard, validate_splits},
    model,
    pack::decode_row,
};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

fn shard(index: u16, tensor: Option<(&str, u32, u64, &[u8])>) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(u64::from(tensor.is_some()).to_le_bytes());
    b.extend(3u64.to_le_bytes());
    for (key, value) in [("split.no", index), ("split.count", 4)] {
        string(&mut b, key);
        b.extend(2u32.to_le_bytes()); // GGUF_TYPE_UINT16
        b.extend(value.to_le_bytes());
    }
    string(&mut b, "split.tensors.count");
    b.extend(5u32.to_le_bytes()); // GGUF_TYPE_INT32 on the upstream shards
    b.extend(3i32.to_le_bytes());
    if let Some((name, dtype, width, bytes)) = tensor {
        string(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend(width.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(dtype.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend(bytes);
    }
    b
}

struct FixtureFile(PathBuf);
impl Drop for FixtureFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn snapshot(bytes: Vec<u8>) -> VerifiedShard {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = env::temp_dir().join(format!(
        "daflash-pack-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = File::create_new(&path).unwrap();
    let cleanup = FixtureFile(path);
    file.write_all(&bytes).unwrap();
    drop(file);
    VerifiedShard::open(
        &cleanup.0,
        bytes.len() as u64,
        Sha256::digest(&bytes).into(),
    )
    .unwrap()
}

#[test]
fn mixed_split_snapshot_to_scalar_ple_row_at_eof() {
    // Each IQ4_NL block has an FP16 scale of one and low/high nibbles 0/15.
    let block = [[0x00, 0x3c].as_slice(), &[0xf0; 16]].concat();
    let ple = block.repeat(5);
    let pack = [
        snapshot(shard(0, None)),
        snapshot(shard(1, Some(("norm", 0, 1, &1f32.to_le_bytes())))),
        snapshot(shard(2, Some(("dense", 8, 32, &[0; 34])))),
        snapshot(shard(
            3,
            Some(("per_layer_token_embd.weight", 20, 160, &ple)),
        )),
    ];
    let indexes: Vec<_> = pack.iter().map(VerifiedShard::index).collect();
    validate_splits(&indexes).unwrap();
    assert!(
        model::validate(&indexes).is_err(),
        "structural success is not model validation"
    );
    let view = pack[3].tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(view.bytes(), ple);
    drop(pack); // the view, not the pathname or shard array, now owns the snapshot
    let row = decode_row(&view, 0).unwrap();
    for b in row.chunks_exact(32) {
        assert_eq!(&b[..16], &[-127.; 16]);
        assert_eq!(&b[16..], &[113.; 16]);
    }
    assert!(decode_row(&view, 1).is_err());
    assert!(decode_row(&view, usize::MAX).is_err());
}

#[test]
fn cli_checks_budget_before_opening_files_or_claiming_readiness() {
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_daflash"))
        .args([
            "inspect",
            "not-a-model-directory",
            "--weight-budget-gib",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8(result.stderr).unwrap().contains("budget"));
}
