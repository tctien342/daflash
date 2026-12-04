//! MOD-05/LOD-02 M3 independent QA of the trusted first-split upload.
//!
//! Calls the explicit unsafe entry of the pinned split onto two explicit cards
//! in the given order, then checks the published placement, the bytes behind it
//! and the streaming rate against data the uploader never supplies:
//!
//! - `split1-index.tsv` is the split's tensor order, dtype and exact byte count,
//!   printed by `split1_oracle.py` from llama.cpp's gguf-py block table and the
//!   header alone; each length is re-derived here from the stored shape.
//! - `split1-samples.tsv` holds complete-tensor SHA-256 digests of the smallest
//!   tensor of each dtype in that dtype's lowest and highest layer, read with
//!   `O_DIRECT` by the same tool. That choice qualifies every (card, dtype) an
//!   ordered layer cut can produce: a dtype on the low card keeps its
//!   lowest-layer tensor there, and likewise for the high card.
//! - Coverage, dtype, byte count and the split's own order for all 911 tensors,
//!   the contiguous ordered layer cut, and the fixed ends: embedding first, head
//!   last, both singleton dtypes once.
//! - One complete tensor read back per (card, dtype) in bounded chunks, hashed
//!   and compared with the pinned digest: 14 exact pairs.
//! - The trusted arm is chosen by the caller, so the rate is the whole call's
//!   wall (setup, both final fences, publication) over the exact placed payload;
//!   the readbacks and the reserve below sit outside it. Reaching 3.0 decimal
//!   GB/s is the last check, so a slow candidate still reports its readback and
//!   memory evidence.
//! - The card with more free bytes after the load (gpu0 on a tie) must actually
//!   hold one 899,283,200 B allocation, a mmproj-size VRAM reserve, while both
//!   cards' free bytes are reported. No module and no encoder is loaded.
//! - `file` in the container's aggregate `/sys/fs/cgroup/memory.stat` is sampled for
//!   the load alone and printed for diagnosis. The M3 cache evidence is the
//!   pinned inode's `fincore`, so the pack's path and inode are printed for the
//!   batch that samples it before and after this run.
//!
//! Run only under `gpu-batch`, which holds the card lease and sets
//! `DAFLASH_GPU_LEASE=gpu-batch:q4-device`, with `DAFLASH_QWEN4_PACK`,
//! `DAFLASH_QWEN4_QA_ORACLE` (the two tables) and `DAFLASH_QWEN4_TEST_UUIDS`:
//!
//! ```sh
//! cargo test --offline --locked --release --lib \
//!   qwen4_upload_full_split_on_two_cards -- --ignored --exact --nocapture
//! ```
//!
//! No module is loaded, no kernel runs and split 2 is never opened.
use super::qwen4_upload::{Placed, Qwen4Upload};
use crate::manifest::DType;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

/// The pinned first split of `Qwen4-35B-A3B-UD-Q4_K_XL` (`docs/qwen4.md`). The
/// digest is the operator's pre-verification: the trusted entry trusts it, so
/// this witness states it and never re-derives it from the stream.
const SPLIT1_BYTES: u64 = 24_719_106_144;
const SPLIT1_SHA256: &str = "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8";
const INDEX_SHA256: &str = "6641dce7684be43f91fac6815ed887248f310143988c055d48e155b7c3be2add";
const SAMPLES_SHA256: &str = "32bd3d184933c60f613ca4d042c0d05c7d96737bde653b4dcca4cf7dac4b1be3";
const TENSORS: usize = 911;
/// The placed payload of those 911 tensors, the numerator of the rate.
const PAYLOAD_BYTES: u64 = 24_708_099_584;
const MTP_LAYER: u32 = 40;
const EMBEDDING: &str = "token_embd.weight";
const HEAD: &str = "output.weight";
/// The dtypes only one tensor of this split stores.
const SINGLETONS: [&str; 2] = ["token_embd.weight", "blk.1.ple_conv1d.weight"];
/// The container's aggregate cgroup whose `file` is sampled for diagnosis only.
const CGROUP_STAT: &str = "/sys/fs/cgroup/memory.stat";
const SAMPLE_INTERVAL: Duration = Duration::from_millis(100);
/// One bounded readback window.
const CHUNK: usize = 8 << 20;
/// The smallest rate a candidate may stream the payload at, decimal GB/s.
const MIN_PAYLOAD_GB_S: f64 = 3.0;
/// The resident weight footprint of the vision projector this pack carries, the
/// allocation the card with more free memory must still accept.
const MMPROJ_BYTES: usize = 899_283_200;

#[test]
#[ignore = "requires both SM120 cards under gpu-batch and the pinned split 1"]
fn qwen4_upload_full_split_on_two_cards() {
    let lease = env::var("DAFLASH_GPU_LEASE").unwrap_or_else(|_| refuse("run this under gpu-batch"));
    assert_eq!(
        lease, "gpu-batch:q4-device",
        "the card lease is {lease}, not this scope's window"
    );
    let cards = cards();
    let (pack, inode) = pack();
    let oracle = Oracle::load();
    // The page-cache window is the load alone: it opens before the call and
    // closes when the call returns, before any sample is read back.
    let base = memory_stat().unwrap_or_else(|error| refuse(&error)).file;
    // Safety: this witness only runs under the batch that holds the card lease.
    // The operator has verified the pinned digest of this exact, immutable
    // inode, which is what the trusted entry takes in place of the stream digest.
    let (loaded, window) = timed_load(base, || unsafe {
        Qwen4Upload::load_trusted(&pack, [cards[0], cards[1]])
    });
    let end = memory_stat().unwrap_or_else(|error| refuse(&error)).file;
    let upload = loaded.unwrap_or_else(|error| refuse(&error));
    let payload: u64 = upload.tensors().iter().map(|tensor| tensor.payload).sum();
    let wall = window.wall.as_secs_f64();
    let rate = payload as f64 / 1e9 / wall;
    // The load's own numbers and the raw cache samples are reported before any
    // assertion, so an over-threshold run still shows what it measured.
    let timings = upload.timings();
    println!(
        "qwen4_upload_load lease={lease} pack={} inode={inode} pinned_sha256={SPLIT1_SHA256} \
         tensors={TENSORS} payload_bytes={payload} wall_s={wall:.3} payload_gb_s={rate:.2} \
         reported_s={:.3} read_s={:.3} fence_s={:.3}",
        pack.display(),
        upload.load_duration().as_secs_f64(),
        timings.read.as_secs_f64(),
        timings.fence.as_secs_f64(),
    );
    println!(
        "qwen4_upload_page_cache base_file={base} peak_file={} end_file={end} peak_delta={} \
         end_delta={} observed_s={:.3} sample_errors={}",
        window.peak,
        window.peak.saturating_sub(base),
        end.saturating_sub(base),
        window.wall.as_secs_f64(),
        window.errors,
    );
    for (index, uuid) in cards.iter().enumerate() {
        let mine: Vec<&Placed> = upload
            .tensors()
            .iter()
            .filter(|tensor| tensor.card == index)
            .collect();
        let dtypes: BTreeSet<DType> = mine.iter().map(|tensor| tensor.dtype).collect();
        println!(
            "qwen4_upload_card index={index} uuid={} tensors={} bytes={} dtypes={:?}",
            hex(uuid),
            mine.len(),
            mine.iter().map(|tensor| tensor.payload).sum::<u64>(),
            dtypes,
        );
    }

    verify(&oracle, upload.tensors());
    let mut checked = 0;
    for dtype in oracle.dtypes() {
        for card in 0..cards.len() {
            let Some(tensor) = sample(&oracle, upload.tensors(), card, dtype) else {
                assert!(
                    !upload
                        .tensors()
                        .iter()
                        .any(|tensor| tensor.card == card && tensor.dtype == dtype),
                    "no pinned sample of {dtype:?} on card {card}: that pair is unqualified"
                );
                continue;
            };
            let digest = hash_card(&upload, tensor).unwrap_or_else(|error| refuse(&error));
            let pinned = &oracle.samples[&tensor.name].1;
            println!(
                "qwen4_upload_sample card={card} dtype={dtype:?} tensor={} bytes={} \
                 sha256={pinned} status={}",
                tensor.name,
                tensor.payload,
                if digest == *pinned { "match" } else { "MISMATCH" },
            );
            assert_eq!(
                digest, *pinned,
                "card {card} holds another byte sequence for {}",
                tensor.name
            );
            checked += 1;
        }
    }
    // Every assertion below runs after the readbacks and the reserve report, so
    // a slow or tight candidate still carries its complete evidence above.
    reserve(&upload, &cards);
    assert_eq!(payload, PAYLOAD_BYTES, "the load placed another payload");
    assert!(
        rate >= MIN_PAYLOAD_GB_S,
        "the trusted load streamed {rate:.2} GB/s over {wall:.3} s, under {MIN_PAYLOAD_GB_S} GB/s"
    );
    assert_eq!(checked, 14, "the pinned split qualifies 14 card-dtype pairs, checked {checked}");
    println!("qwen4_upload_result status=OK tensors={TENSORS} samples={checked} payload_gb_s={rate:.2}");
}

/// Dies with a QA reason instead of a panic the harness would bury.
fn refuse(reason: &str) -> ! {
    eprintln!("qwen4 upload witness refused: {reason}");
    std::process::exit(1)
}

fn hex(uuid: &[u8]) -> String {
    uuid.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn pack() -> (PathBuf, u64) {
    let path = PathBuf::from(
        env::var_os("DAFLASH_QWEN4_PACK")
            .unwrap_or_else(|| refuse("DAFLASH_QWEN4_PACK must name the pinned split 1")),
    );
    let meta =
        fs::metadata(&path).unwrap_or_else(|error| refuse(&format!("{}: {error}", path.display())));
    assert!(meta.is_file(), "{} is not a regular file", path.display());
    assert_eq!(meta.len(), SPLIT1_BYTES, "{} is not the pinned split 1", path.display());
    (path, meta.ino())
}

/// The two cards this scope owns, in the order the load must bind them.
fn cards() -> Vec<[u8; 16]> {
    let text = env::var("DAFLASH_QWEN4_TEST_UUIDS")
        .unwrap_or_else(|_| refuse("DAFLASH_QWEN4_TEST_UUIDS must list two card UUIDs in order"));
    let cards: Vec<[u8; 16]> = text.split(',').map(uuid).collect();
    assert_eq!(cards.len(), 2, "this witness is written for the two-card plan");
    assert_ne!(cards[0], cards[1], "the two card UUIDs are the same");
    cards
}

fn uuid(text: &str) -> [u8; 16] {
    let digits = text.trim().trim_start_matches("GPU-").replace('-', "");
    let raw: Vec<u8> = digits
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect();
    raw.try_into()
        .unwrap_or_else(|_| refuse(&format!("{text} is not a 16-byte UUID")))
}

/// One tensor of the pinned split as the oracle states it.
struct Row {
    dtype: DType,
    bytes: u64,
}

struct Oracle {
    /// The split's tensor names in file order.
    order: Vec<String>,
    rows: BTreeMap<String, Row>,
    /// Complete-tensor digests of the pinned low and high samples.
    samples: BTreeMap<String, (u64, String)>,
}

impl Oracle {
    /// Reads both pinned tables, re-deriving every byte count from the stored
    /// shape so a corrupted table cannot pass as a length.
    fn load() -> Self {
        let dir = PathBuf::from(
            env::var_os("DAFLASH_QWEN4_QA_ORACLE")
                .unwrap_or_else(|| refuse("DAFLASH_QWEN4_QA_ORACLE must name the oracle directory")),
        );
        let index = pinned(&dir.join("split1-index.tsv"), INDEX_SHA256);
        let (mut order, mut rows) = (Vec::with_capacity(TENSORS), BTreeMap::new());
        for line in index.lines().filter(|line| !line.starts_with('#')) {
            let field: Vec<&str> = line.split('\t').collect();
            assert_eq!(field.len(), 4, "index row {line:?} is not four fields");
            let dims: Vec<u64> = field[2]
                .split(',')
                .map(|dim| dim.parse().unwrap_or_else(|_| refuse(&format!("row {line:?} extent"))))
                .collect();
            let dtype = dtype(field[1]);
            let bytes: u64 = field[3]
                .parse()
                .unwrap_or_else(|_| refuse(&format!("row {line:?} bytes")));
            assert_eq!(
                stored_bytes(dtype, &dims)
                    .unwrap_or_else(|error| refuse(&format!("{}: {error}", field[0]))),
                bytes,
                "index row {} disagrees with its own shape",
                field[0]
            );
            let name = field[0].to_owned();
            assert!(rows.insert(name.clone(), Row { dtype, bytes }).is_none(), "{name} twice");
            order.push(name);
        }
        assert_eq!(order.len(), TENSORS, "the index is not the pinned split's table");
        let mut samples = BTreeMap::new();
        for line in pinned(&dir.join("split1-samples.tsv"), SAMPLES_SHA256).lines() {
            let field: Vec<&str> = line.split('\t').collect();
            assert_eq!(field.len(), 3, "sample row {line:?} is not three fields");
            let bytes: u64 = field[1]
                .parse()
                .unwrap_or_else(|_| refuse(&format!("row {line:?} bytes")));
            let row = rows
                .get(field[0])
                .unwrap_or_else(|| refuse(&format!("sample {} is not in the index", field[0])));
            assert_eq!(row.bytes, bytes, "sample {} changed length", field[0]);
            samples.insert(field[0].to_owned(), (bytes, field[2].to_owned()));
        }
        assert!(!samples.is_empty(), "the sample table is empty");
        Self { order, rows, samples }
    }

    fn dtypes(&self) -> BTreeSet<DType> {
        self.rows.values().map(|row| row.dtype).collect()
    }
}

/// One pinned table, verified against the digest this module states.
fn pinned(path: &Path, digest: &str) -> String {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| refuse(&format!("{}: {error}", path.display())));
    let got: String = Sha256::digest(text.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(got, digest, "{} is not the pinned table", path.display());
    text
}

fn dtype(name: &str) -> DType {
    match name {
        "F32" => DType::F32,
        "F16" => DType::F16,
        "Q4_K" => DType::Q4K,
        "Q5_K" => DType::Q5K,
        "Q6_K" => DType::Q6K,
        "Q8_0" => DType::Q8_0,
        "BF16" => DType::BF16,
        "IQ4_NL" => DType::IQ4NL,
        other => refuse(&format!("the index stores an unserved type {other}")),
    }
}

/// One tensor's byte count from the packing the crate decodes: an independent
/// second opinion on the index's own length column.
fn stored_bytes(dtype: DType, dims: &[u64]) -> Result<u64, String> {
    let (width, planes) = dims
        .split_first()
        .ok_or_else(|| "a tensor needs at least one extent".to_owned())?;
    let row = dtype
        .row_bytes(*width)
        .ok_or_else(|| format!("{width} values is not a {dtype:?} row"))?;
    Ok(row as u64 * planes.iter().product::<u64>())
}

/// Coverage, extents, published order and the layer cut, in one pass.
fn verify(oracle: &Oracle, tensors: &[Placed]) {
    assert_eq!(tensors.len(), TENSORS, "the upload placed another tensor count");
    let mut layers: [BTreeSet<u32>; 2] = [BTreeSet::new(), BTreeSet::new()];
    for (at, tensor) in tensors.iter().enumerate() {
        assert_eq!(
            tensor.name, oracle.order[at],
            "placement {at} is not the split's next tensor"
        );
        let row = &oracle.rows[&tensor.name];
        assert_eq!(tensor.dtype, row.dtype, "{} changed dtype", tensor.name);
        assert_eq!(tensor.payload, row.bytes, "{} changed length", tensor.name);
        assert!(tensor.card < layers.len(), "{} is on no card", tensor.name);
        if let Some(at) = layer(&tensor.name) {
            layers[tensor.card].insert(at);
        }
    }
    let mut runs = [(0u32, 0u32); 2];
    for (card, present) in layers.iter().enumerate() {
        let (first, last) = (*present.first().unwrap(), *present.last().unwrap());
        assert_eq!(
            last - first + 1,
            present.len() as u32,
            "card {card} holds {present:?}, not a contiguous run"
        );
        runs[card] = (first, last);
    }
    assert_eq!(runs[0].0, 0, "the first card starts at layer {}", runs[0].0);
    assert_eq!(runs[1].1, MTP_LAYER, "the last card ends at layer {}", runs[1].1);
    assert_eq!(runs[0].1 + 1, runs[1].0, "the cut {runs:?} is not adjacent");
    println!("qwen4_upload_cut runs={runs:?}");
    for (name, card) in [(EMBEDDING, 0), (HEAD, 1)] {
        let placed = tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| refuse(&format!("the upload placed no {name}")));
        assert_eq!(placed.card, card, "{name} is on the wrong card");
    }
    for singleton in SINGLETONS {
        let cards: Vec<usize> = tensors
            .iter()
            .filter(|tensor| tensor.name == singleton)
            .map(|tensor| tensor.card)
            .collect();
        assert_eq!(cards, [0], "{singleton} is not once on the first card");
    }
}

fn layer(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(index, _)| index.parse().ok())
}

/// The pinned sample to read back for one (card, dtype): the smallest tensor of
/// that card and dtype the sample table names.
fn sample<'a>(oracle: &Oracle, tensors: &'a [Placed], card: usize, dtype: DType) -> Option<&'a Placed> {
    tensors
        .iter()
        .filter(|tensor| {
            tensor.card == card && tensor.dtype == dtype && oracle.samples.contains_key(&tensor.name)
        })
        .min_by_key(|tensor| tensor.payload)
}

/// One complete tensor read back from its card in bounded chunks.
fn hash_card(upload: &Qwen4Upload, tensor: &Placed) -> Result<String, String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    let mut at = 0u64;
    while at < tensor.payload {
        let span = CHUNK.min((tensor.payload - at) as usize);
        upload.read_back(&tensor.name, at, &mut buf[..span])?;
        hasher.update(&buf[..span]);
        at += span as u64;
    }
    Ok(hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Free bytes on one of the resident cards.
fn free(upload: &Qwen4Upload, card: usize) -> usize {
    upload.free_bytes(card).unwrap_or_else(|error| refuse(&error))
}

/// Holds one mmproj-size allocation on the card with more free memory, reports
/// both cards while it is live, and requires the allocation to succeed.
fn reserve(upload: &Qwen4Upload, cards: &[[u8; 16]]) {
    let after_load = [free(upload, 0), free(upload, 1)];
    let card = if after_load[1] > after_load[0] { 1 } else { 0 };
    let mut live = after_load;
    upload
        .with_reserved(card, MMPROJ_BYTES, || {
            live = [free(upload, 0), free(upload, 1)];
            Ok(())
        })
        .unwrap_or_else(|error| refuse(&format!("card {card} cannot hold {MMPROJ_BYTES} bytes: {error}")));
    println!(
        "qwen4_upload_reserve card={card} uuid={} bytes={MMPROJ_BYTES} free_after_load={after_load:?} \
         free_while_reserved={live:?}",
        hex(&cards[card]),
    );
}

/// One sample of the aggregate cgroup counters this witness tracks.
#[derive(Clone, Copy)]
struct Stat {
    file: u64,
}

/// Reads `file` from the explicit aggregate path, failing closed on any read or
/// parse error rather than reporting a low value.
fn memory_stat() -> Result<Stat, String> {
    let text = fs::read_to_string(CGROUP_STAT).map_err(|error| format!("{CGROUP_STAT}: {error}"))?;
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("file ") {
            return value
                .trim()
                .parse()
                .map(|file| Stat { file })
                .map_err(|_| format!("{CGROUP_STAT}: file is {value}"));
        }
    }
    Err(format!("{CGROUP_STAT} has no file field"))
}

/// What the load's page-cache window recorded.
struct Window {
    peak: u64,
    wall: Duration,
    errors: u64,
}

/// Runs `work` with a sampler tracking the cgroup's `file` high-water mark for
/// diagnosis, and stops sampling as soon as the work returns.
fn timed_load(
    base: u64,
    work: impl FnOnce() -> Result<Qwen4Upload, String>,
) -> (Result<Qwen4Upload, String>, Window) {
    let stop = AtomicBool::new(false);
    let peak = AtomicU64::new(base);
    let errors = AtomicU64::new(0);
    let (loaded, wall) = thread::scope(|scope| {
        scope.spawn(|| {
            // One sample before the first sleep, so a short load is covered too.
            while !stop.load(Ordering::Relaxed) {
                match memory_stat() {
                    Ok(stat) => peak.fetch_max(stat.file, Ordering::Relaxed),
                    Err(_) => errors.fetch_add(1, Ordering::Relaxed),
                };
                thread::sleep(SAMPLE_INTERVAL);
            }
        });
        let started = Instant::now();
        let loaded = work();
        let wall = started.elapsed();
        stop.store(true, Ordering::Relaxed);
        (loaded, wall)
    });
    (
        loaded,
        Window {
            peak: peak.load(Ordering::Relaxed),
            wall,
            errors: errors.load(Ordering::Relaxed),
        },
    )
}
