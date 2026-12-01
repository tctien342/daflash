//! LOD-02/04 and CAC-01: the test-registered `DiskPlePack` opener over one ordered
//! four-way split.
//!
//! The fixture generates three distinct companion GGUFs and one native-width IQ4_NL
//! PLE shard, imports that PLE shard once, keeps the ordered manifest and the footer
//! pin outside the imported object, unlinks the generated PLE input, and then
//! acquires through the real opener. One bounded cache is driven by an inline
//! fixture dispatcher, so every read still runs the real `next_fill().run()` path.
//! Expected packed bytes and decoded lanes come from the fixture's own generators,
//! never from the object or the decoder under test.
//!
//! Not covered: this is a fresh open, not a fresh process, and there is no startup
//! I/O trace. No graph is bound, no original model is read, and there is no device,
//! RSS, latency or throughput measurement. The cut is source-only until an
//! authorized run of the named test.

use std::{
    cell::Cell,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}},
};

use sha2::{Digest, Sha256};

use super::{CachedDiskPlePack, DiskPlePack, ShardPin, ShardSource, ordered_revision};
use crate::{
    cache::ple_ranges::{Budget, BudgetSnapshot, Config, RangeCache, Source, Stats},
    loader::{
        ple_backing::{self, Backing, BackingPin, SourcePin, SplitPin},
        ple_io::VerifiedPleSource,
    },
    manifest::{DType, ShardIndex, Value},
    model::{
        Attention, GdnConfig, MoeConfig, NATIVE_PLE_NAME, PleConfig, QfnConfig, QfnSchema,
        QsaConfig,
    },
};

/// Native PLE width and the generated row count; 160 lanes are five IQ4_NL blocks.
const WIDTH: usize = 160;
const ROWS: usize = 197;
const ROW_BYTES: usize = 90;
const TABLE_BYTES: usize = ROWS * ROW_BYTES;
/// The generated PLE header is padded to the parser's 32-byte alignment.
const TENSOR_START: u64 = 192;
const SHARD_LEN: u64 = TENSOR_START + TABLE_BYTES as u64;
/// Pinned object geometry: 4 KiB Merkle blocks and 32 B hash nodes.
const BLOCK: usize = 4_096;
const HASH: usize = 32;
/// Five data blocks leave three non-root levels holding 5, 3 and 2 stored nodes.
const DATA_LEAVES: u64 = 5;
const STORED_HASHES: u64 = 10;
const FOOTER_BYTES: u64 = 152;
const OBJECT_LEN: u64 = SHARD_LEN + STORED_HASHES * HASH as u64 + FOOTER_BYTES;

/// One row destination plus the verifier workspace: 90 + 4_128 bytes, below the table.
const DESTINATION_BYTES: usize = ROW_BYTES;
const VERIFIER_BYTES: usize = BLOCK + HASH;
const CAP: usize = DESTINATION_BYTES + VERIFIER_BYTES;
const CACHE_CONFIG: Config = Config {
    max_flights: 1,
    demand_headroom: 0,
};

const SPLITS: u16 = 4;
const TOTAL_TENSORS: u64 = 4;
const COMPANION_SPECS: [(&str, u64); 3] = [
    ("fixture.companion_0.weight", 3),
    ("fixture.companion_1.weight", 5),
    ("fixture.companion_2.weight", 7),
];

/// Row 43 is the first row that leaves block 0; row 196 is the terminal row.
const STRADDLE_ROW: usize = 43;
const TERMINAL_ROW: usize = 196;

/// Exact halvings used as IQ4_NL block scales: 2^-4, its negation, and 2^-3.
const SCALES: [(u16, f32); 3] = [(0x2c00, 0.0625), (0xac00, -0.0625), (0x3000, 0.125)];
const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn digest(bytes: &[u8]) -> (u64, [u8; 32]) {
    (bytes.len() as u64, Sha256::digest(bytes).into())
}

fn companion_value(ordinal: usize, element: usize) -> f32 {
    ((ordinal * 31 + element * 7) % 53) as f32 * 0.125 - 3.25
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

/// Minimal valid split GGUF holding one tensor. Returns the shard and the data
/// section offset the parser derives, so the fixture can pin its own tensor start.
fn gguf(ordinal: u16, name: &str, shape: &[u64], dtype: DType, data: &[u8]) -> (Vec<u8>, usize) {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(1_u64.to_le_bytes());
    header.extend(3_u64.to_le_bytes());
    for (key, value) in [("split.no", ordinal), ("split.count", SPLITS)] {
        string(&mut header, key);
        header.extend(2_u32.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    string(&mut header, "split.tensors.count");
    header.extend(5_u32.to_le_bytes());
    header.extend((TOTAL_TENSORS as i32).to_le_bytes());
    string(&mut header, name);
    header.extend((shape.len() as u32).to_le_bytes());
    for dimension in shape {
        header.extend(dimension.to_le_bytes());
    }
    header.extend(dtype.ggml().to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    let data_at = header.len().next_multiple_of(32);
    header.resize(data_at, 0);
    header.extend(data);
    (header, data_at)
}

/// One nibble per lane, keyed by row, block and lane, so every block differs.
fn code(row: usize, block: usize, lane: usize) -> u8 {
    ((row * 5 + block * 3 + lane * 7 + (row / 16) * 11) & 15) as u8
}

fn scale(row: usize, block: usize) -> (u16, f32) {
    SCALES[(row + block) % SCALES.len()]
}

/// Packed IQ4_NL row: five blocks of one f16 scale and sixteen nibble pairs.
fn packed(row: usize) -> [u8; ROW_BYTES] {
    let mut out = [0_u8; ROW_BYTES];
    for block in 0..ROW_BYTES / 18 {
        let at = block * 18;
        out[at..at + 2].copy_from_slice(&scale(row, block).0.to_le_bytes());
        for byte in 0..16 {
            out[at + 2 + byte] = code(row, block, byte) | (code(row, block, byte + 16) << 4);
        }
    }
    out
}

/// The same row decoded from the GGML IQ4_NL codebook and the chosen scales. This is
/// the expected side: it never calls the production decoder.
fn lanes(row: usize) -> [f32; WIDTH] {
    let mut out = [0.0_f32; WIDTH];
    for block in 0..ROW_BYTES / 18 {
        let (_, step) = scale(row, block);
        for lane in 0..32 {
            out[block * 32 + lane] =
                step * f32::from(CODEBOOK[usize::from(code(row, block, lane))]);
        }
    }
    out
}

fn row_span(row: usize) -> (u64, u64) {
    let start = TENSOR_START + row as u64 * ROW_BYTES as u64;
    (start, start + ROW_BYTES as u64)
}

fn block_len(shard_len: u64, node: u64) -> usize {
    (shard_len - node * BLOCK as u64).min(BLOCK as u64) as usize
}

/// Non-root level widths: ceil-halvings of the block count below the root.
fn proof_levels(shard_len: u64) -> Vec<u64> {
    let mut counts = vec![shard_len.div_ceil(BLOCK as u64)];
    while let Some(&last) = counts.last() {
        if last <= 1 {
            break;
        }
        counts.push(last.div_ceil(2));
    }
    counts.pop();
    counts
}

/// Sibling reads for one block: a level reads only when its sibling exists.
fn proof_reads(levels: &[u64], mut node: u64) -> usize {
    let mut reads = 0;
    for count in levels {
        if (node ^ 1) < *count {
            reads += 1;
        }
        node /= 2;
    }
    reads
}

struct Companion {
    name: &'static str,
    elements: u64,
    path: PathBuf,
    pin: (u64, [u8; 32]),
    bytes: Vec<u8>,
    data_at: usize,
}

impl Companion {
    fn write(dir: &Path, ordinal: usize) -> Self {
        let (name, elements) = COMPANION_SPECS[ordinal];
        let bytes: Vec<u8> = (0..elements as usize)
            .flat_map(|element| companion_value(ordinal, element).to_le_bytes())
            .collect();
        let (shard, data_at) = gguf(ordinal as u16, name, &[elements], DType::F32, &bytes);
        let path = dir.join(format!("companion-{ordinal}.gguf"));
        fs::write(&path, &shard).unwrap();
        Self {
            name,
            elements,
            path,
            pin: digest(&shard),
            bytes,
            data_at,
        }
    }
}

struct Fixture {
    dir: PathBuf,
    companions: [Companion; 3],
    ple_path: PathBuf,
    ple: (u64, [u8; 32]),
}

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "daflash-ple-four-way-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let companions: [Companion; 3] =
            std::array::from_fn(|ordinal| Companion::write(&dir, ordinal));

        let mut table = Vec::with_capacity(TABLE_BYTES);
        for row in 0..ROWS {
            table.extend(packed(row));
        }
        assert_eq!(table.len(), TABLE_BYTES);
        let shape = [WIDTH as u64, ROWS as u64];
        let (shard, tensor_start) = gguf(3, NATIVE_PLE_NAME, &shape, DType::IQ4NL, &table);
        assert_eq!(
            tensor_start as u64, TENSOR_START,
            "the generated header must pin the 192 B tensor start"
        );
        assert_eq!(shard.len() as u64, SHARD_LEN);
        let ple_path = dir.join("generated-ple.gguf");
        fs::write(&ple_path, &shard).unwrap();
        Self {
            dir,
            companions,
            ple_path,
            ple: digest(&shard),
        }
    }

    fn companion_sum(&self) -> u64 {
        self.companions.iter().map(|companion| companion.pin.0).sum()
    }

    /// Ordered manifest: three companions by ordinal, then the PLE-only split.
    fn manifest(&self) -> [(u64, [u8; 32]); 4] {
        [
            self.companions[0].pin,
            self.companions[1].pin,
            self.companions[2].pin,
            self.ple,
        ]
    }

    fn pins<'a>(&'a self, object: &'a Path, pin: BackingPin) -> [ShardPin<'a>; 4] {
        let [first, second, third] = &self.companions;
        [
            ShardPin {
                length: first.pin.0,
                sha256: first.pin.1,
                source: ShardSource::Snapshot(&first.path),
            },
            ShardPin {
                length: second.pin.0,
                sha256: second.pin.1,
                source: ShardSource::Snapshot(&second.path),
            },
            ShardPin {
                length: third.pin.0,
                sha256: third.pin.1,
                source: ShardSource::Snapshot(&third.path),
            },
            ShardPin {
                length: self.ple.0,
                sha256: self.ple.1,
                source: ShardSource::Ple { path: object, pin },
            },
        ]
    }

    fn backing_path(&self) -> PathBuf {
        self.dir.join("packed.backing")
    }

    fn corrupt_path(&self) -> PathBuf {
        self.dir.join("corrupt.backing")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn source_pin(f: &Fixture) -> SourcePin {
    SourcePin {
        revision: ordered_revision(f.manifest().into_iter()),
        shard_sha256: f.ple.1,
        shard_len: f.ple.0,
        topology: SplitPin::Split {
            ordinal: 3,
            count: SPLITS,
            total_tensors: TOTAL_TENSORS as u32,
        },
    }
}

fn check_split(shard: &ShardIndex, ordinal: usize, total_tensors: u64) -> Result<(), String> {
    for (key, expected) in [
        ("split.no", ordinal as u64),
        ("split.count", SPLITS as u64),
        ("split.tensors.count", total_tensors),
    ] {
        let actual = match shard.metadata.get(key) {
            Some(Value::Uint(n)) => *n,
            Some(Value::Int(n)) => u64::try_from(*n).map_err(|_| format!("negative {key}"))?,
            _ => return Err(format!("shard {ordinal} has no unsigned {key}")),
        };
        if actual != expected {
            return Err(format!("shard {ordinal} {key} is {actual}, expected {expected}"));
        }
    }
    Ok(())
}

/// Private schema callback: it pins the fixture's exact shard order and descriptors
/// and returns a schema without `model::validate` and without a graph bind.
fn four_way_schema(indexes: &[&ShardIndex]) -> Result<QfnSchema, String> {
    let [first, second, third, ple] = indexes else {
        return Err(format!("expected four ordered splits, got {}", indexes.len()));
    };
    for (ordinal, shard) in [first, second, third].into_iter().enumerate() {
        let (name, elements) = COMPANION_SPECS[ordinal];
        check_split(shard, ordinal, TOTAL_TENSORS)?;
        let [tensor] = shard.tensors.as_slice() else {
            return Err(format!("companion {ordinal} must hold exactly one tensor"));
        };
        let start = TENSOR_START as usize;
        let expected = start..start + 4 * elements as usize;
        if tensor.name != name
            || tensor.dtype != DType::F32
            || tensor.shape != [elements]
            || tensor.range != expected
        {
            return Err(format!("companion {ordinal} descriptor differs from the fixture"));
        }
    }
    check_split(ple, 3, TOTAL_TENSORS)?;
    let [native] = ple.tensors.as_slice() else {
        return Err("the PLE split must hold exactly one tensor".into());
    };
    let config = fixture_config();
    let rows: u64 = config.ple.head_vocab_sizes.iter().sum();
    if native.name != NATIVE_PLE_NAME
        || native.dtype != DType::IQ4NL
        || native.shape != [config.ple.head_width, rows]
        || native.range.start as u64 != TENSOR_START
        || native.range.end as u64 != SHARD_LEN
    {
        return Err("the PLE descriptor differs from the fixture schema".into());
    }
    Ok(QfnSchema {
        config,
        native_ple_shard: 3,
        native_ple: native.clone(),
    })
}

/// The opener requires a schema from its private callback. No graph is bound here,
/// so only the PLE head geometry describes generated bytes; every other field is a
/// neutral placeholder that no executed path consumes.
fn fixture_config() -> QfnConfig {
    let vocab: [u64; 16] = std::array::from_fn(|head| 12 + u64::from(head < 5));
    let mut offsets = [0_u64; 16];
    let mut at = 0_u64;
    for (offset, size) in offsets.iter_mut().zip(vocab) {
        *offset = at;
        at += size;
    }
    assert_eq!(at, ROWS as u64, "fixture heads must cover the generated rows");
    QfnConfig {
        layers: [Attention::Gdn; 48],
        embedding_width: WIDTH as u64,
        context_length: 1,
        vocab_size: 1,
        rms_epsilon: 0.0,
        hc_count: 1,
        hc_rank: 1,
        qsa: QsaConfig {
            head_count: 1,
            kv_head_count: 1,
            key_width: 1,
            value_width: 1,
            indexer_head_count: 1,
            indexer_key_width: 1,
            indexer_top_k: 1,
            rope_dimensions: 1,
            rope_sections: [1, 0, 0, 0],
            rope_base: 1.0,
        },
        gdn: GdnConfig {
            state_size: 1,
            group_count: 1,
            time_step_rank: 1,
            inner_size: 1,
            conv_kernel: 1,
            conv_width: 1,
        },
        moe: MoeConfig {
            expert_count: 1,
            top_k: 1,
            expert_width: 1,
            shared_expert_width: 1,
        },
        ple: PleConfig {
            layer: 0,
            ngram_size: 1,
            heads_per_ngram: 1,
            conv_kernel: 1,
            head_width: WIDTH as u64,
            eos_token_id: 0,
            image_token_id: 0,
            layer_multipliers: [1, 1, 1],
            head_offsets: offsets,
            head_vocab_sizes: vocab,
        },
    }
}

/// Install one cache on the acquired pack and bind the inline fixture dispatcher to
/// it. The dispatcher records the working charge at each issue boundary, then runs
/// the real fill synchronously; no thread, service or scheduler is involved.
fn attach(
    pack: DiskPlePack,
    budget: Budget,
) -> (CachedDiskPlePack, Arc<Mutex<Vec<BudgetSnapshot>>>) {
    let slot: Arc<Mutex<Option<RangeCache<VerifiedPleSource>>>> = Arc::new(Mutex::new(None));
    let charges = Arc::new(Mutex::new(Vec::new()));
    let sampled = budget.clone();
    let wake = {
        let slot = Arc::clone(&slot);
        let charges = Arc::clone(&charges);
        move || -> Result<(), String> {
            // Clone the shared cache out of the slot and release the slot lock before
            // any read, so the dispatcher holds no lock across I/O.
            let cache = {
                let guard = slot
                    .lock()
                    .map_err(|_| "fixture dispatcher poisoned".to_string())?;
                guard
                    .as_ref()
                    .cloned()
                    .ok_or("fixture dispatcher is not bound")?
            };
            while let Some(fill) = cache.next_fill() {
                charges
                    .lock()
                    .map_err(|_| "fixture charge log poisoned".to_string())?
                    .push(sampled.snapshot());
                fill.run();
            }
            Ok(())
        }
    };
    let cached = pack.with_cache(budget, CACHE_CONFIG, wake);
    *slot.lock().unwrap() = Some(cached.cache().clone());
    (cached, charges)
}

fn fill_charge() -> BudgetSnapshot {
    BudgetSnapshot {
        cap: CAP,
        used: CAP,
        staging: VERIFIER_BYTES,
        peak: CAP,
        peak_staging: VERIFIER_BYTES,
    }
}

/// Every cache counter, so an idle cache cannot hide activity in one field.
fn counters(stats: &Stats) -> [u64; 16] {
    [
        stats.hits,
        stats.misses,
        stats.joins,
        stats.evictions,
        stats.requested,
        stats.delivered,
        stats.explicit_fetched,
        stats.fills_started,
        stats.demand_denied,
        stats.suppressed,
        stats.prefetch_started,
        stats.prefetch_useful,
        stats.prefetch_unused,
        stats.prefetch_overfetch,
        stats.prefetch_discarded_fetch,
        stats.prefetch_canceled,
    ]
}

#[test]
fn four_way_split_binds_authenticated_native_rows() {
    // Geometry this fixture pins before any I/O: derived from the constants, then
    // checked against the layout the plan requires.
    assert_eq!((WIDTH, ROWS, ROW_BYTES), (160, 197, 90));
    assert_eq!(TABLE_BYTES, 17_730);
    assert_eq!(SHARD_LEN, 17_922);
    assert_eq!(OBJECT_LEN, 18_394);
    assert_eq!(CAP, 4_218);
    assert!((CAP as u64) < TABLE_BYTES as u64, "the cap is below the table");
    assert_eq!(row_span(STRADDLE_ROW), (4_062, 4_152));
    assert_eq!(row_span(TERMINAL_ROW), (17_832, 17_922));
    assert_eq!(row_span(TERMINAL_ROW).1, SHARD_LEN);
    assert_ne!(packed(STRADDLE_ROW), packed(TERMINAL_ROW));
    assert_ne!(
        lanes(STRADDLE_ROW).map(f32::to_bits),
        lanes(TERMINAL_ROW).map(f32::to_bits)
    );

    let levels = proof_levels(SHARD_LEN);
    assert_eq!(levels, [5_u64, 3, 2]);
    assert_eq!(levels.iter().sum::<u64>(), STORED_HASHES);
    assert_eq!(SHARD_LEN.div_ceil(BLOCK as u64), DATA_LEAVES);
    let straddle_reads = proof_reads(&levels, 0) + proof_reads(&levels, 1);
    assert_eq!(straddle_reads, 6);
    let straddle_fetch = (2 * BLOCK + straddle_reads * HASH) as u64;
    assert_eq!(straddle_fetch, 8_384);
    let terminal_reads = proof_reads(&levels, 4);
    let terminal_data = block_len(SHARD_LEN, 4);
    assert_eq!((terminal_data, terminal_reads), (1_538, 1));
    let terminal_fetch = (terminal_data + terminal_reads * HASH) as u64;
    assert_eq!(terminal_fetch, 1_570);

    let f = Fixture::new();
    let backing = f.backing_path();
    let pin = ple_backing::import(&f.ple_path, &backing, source_pin(&f), 4_096).unwrap();
    assert_eq!(pin.shard_len, SHARD_LEN);
    assert_eq!(fs::metadata(&backing).unwrap().len(), OBJECT_LEN);
    // Import closed its own handle, and only the generated PLE input is removed.
    fs::remove_file(&f.ple_path).unwrap();
    assert!(!f.ple_path.exists());

    let snapshots = f.companion_sum();
    let pins = f.pins(&backing, pin);

    let short_budget = Cell::new(0);
    let error = DiskPlePack::open(&pins, snapshots - 1, |indexes| {
        short_budget.set(short_budget.get() + 1);
        four_way_schema(indexes)
    })
    .err()
    .expect("a short snapshot budget must not open");
    assert!(error.contains("non-PLE snapshots"), "{error}");
    assert_eq!(short_budget.get(), 0, "the budget is checked before the schema");

    let mut reordered = f.pins(&backing, pin);
    reordered.swap(0, 1);
    let reordered_calls = Cell::new(0);
    let error = DiskPlePack::open(&reordered, snapshots, |indexes| {
        reordered_calls.set(reordered_calls.get() + 1);
        four_way_schema(indexes)
    })
    .err()
    .expect("a reordered manifest must not open");
    assert!(error.contains("ordered generation"), "{error}");
    assert_eq!(
        reordered_calls.get(),
        0,
        "the ordered generation is checked before the schema"
    );

    let schema_calls = Cell::new(0);
    let pack = DiskPlePack::open(&pins, snapshots, |indexes| {
        schema_calls.set(schema_calls.get() + 1);
        four_way_schema(indexes)
    })
    .unwrap();
    assert_eq!(schema_calls.get(), 1);
    let footer_bytes = pack.footer_bytes();
    let snapshot_bytes = pack.snapshot_bytes();
    assert_eq!(footer_bytes, FOOTER_BYTES);
    assert_eq!(snapshot_bytes, snapshots);

    let good = Budget::new(CAP);
    let (cached, charges) = attach(pack, good.clone());
    assert_eq!(counters(&cached.cache().stats()), [0; 16]);
    assert_eq!(
        good.snapshot(),
        BudgetSnapshot {
            cap: CAP,
            ..BudgetSnapshot::default()
        }
    );

    // Companions are ordinary verified snapshots; generic lookup must not reach the
    // PLE split even though its descriptor is part of the same ordered pack.
    for companion in &f.companions {
        let view = cached.tensor(companion.name).expect("companion snapshot");
        assert_eq!(view.bytes(), companion.bytes.as_slice());
        assert_eq!(view.info().dtype, DType::F32);
        assert_eq!(view.info().shape, [companion.elements]);
        assert_eq!(view.info().range.start, companion.data_at);
        assert_eq!(
            view.info().range.end - companion.data_at,
            companion.bytes.len()
        );
    }
    assert!(
        cached.tensor(NATIVE_PLE_NAME).is_none(),
        "generic lookup never reaches the PLE split"
    );

    let row_bytes = ROW_BYTES as u64;
    let straddle = row_span(STRADDLE_ROW);
    cached
        .with_row(STRADDLE_ROW, &mut |bytes| {
            let expected = packed(STRADDLE_ROW);
            assert_eq!(bytes, expected.as_slice());
            let mut decoded = [0.0_f32; WIDTH];
            crate::kernels::decode_row(DType::IQ4NL, bytes, &mut decoded).unwrap();
            assert_eq!(
                decoded.map(f32::to_bits),
                lanes(STRADDLE_ROW).map(f32::to_bits)
            );
            Ok(())
        })
        .unwrap();
    let first = cached.cache().stats();
    assert_eq!((first.hits, first.misses, first.joins), (0, 1, 0));
    assert_eq!((first.fills_started, first.evictions), (1, 0));
    assert_eq!((first.requested, first.delivered), (row_bytes, row_bytes));
    assert_eq!(first.explicit_fetched, straddle_fetch);
    assert!(cached.cache().next_fill().is_none(), "the fill is drained");
    {
        let log = charges.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0], fill_charge());
        assert_eq!(log[0].used - log[0].staging, DESTINATION_BYTES);
    }

    // A repeat demand of the published span reads nothing.
    cached
        .with_row(STRADDLE_ROW, &mut |bytes| {
            let expected = packed(STRADDLE_ROW);
            assert_eq!(bytes, expected.as_slice());
            Ok(())
        })
        .unwrap();
    let repeat = cached.cache().stats();
    assert_eq!((repeat.hits, repeat.fills_started), (1, 1));
    assert_eq!(
        (repeat.requested, repeat.delivered),
        (2 * row_bytes, 2 * row_bytes)
    );
    assert_eq!(repeat.explicit_fetched, straddle_fetch, "a hit reads nothing");
    assert!(cached.cache().next_fill().is_none());
    assert_eq!(charges.lock().unwrap().len(), 1);

    // The terminal row needs the last 1538 data bytes and one proof sibling. The
    // one-fill cap forces the existing eviction path before it is reserved.
    let terminal_span = row_span(TERMINAL_ROW);
    cached
        .with_row(TERMINAL_ROW, &mut |bytes| {
            let expected = packed(TERMINAL_ROW);
            assert_eq!(bytes, expected.as_slice());
            let mut decoded = [0.0_f32; WIDTH];
            crate::kernels::decode_row(DType::IQ4NL, bytes, &mut decoded).unwrap();
            assert_eq!(
                decoded.map(f32::to_bits),
                lanes(TERMINAL_ROW).map(f32::to_bits)
            );
            Ok(())
        })
        .unwrap();
    let terminal = cached.cache().stats();
    assert_eq!((terminal.fills_started, terminal.evictions), (2, 1));
    assert_eq!(
        (terminal.requested, terminal.delivered),
        (3 * row_bytes, 3 * row_bytes)
    );
    assert_eq!(terminal.explicit_fetched, straddle_fetch + terminal_fetch);
    assert_eq!(
        terminal.explicit_fetched - first.explicit_fetched,
        terminal_fetch,
        "each miss reports only its own returned bytes"
    );
    assert_eq!((terminal.misses, terminal.joins), (2, 0));
    {
        let log = charges.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[1], fill_charge());
    }
    let charged = good.snapshot();
    assert_eq!((charged.used, charged.staging), (DESTINATION_BYTES, 0));
    assert_eq!((charged.peak, charged.peak_staging), (CAP, VERIFIER_BYTES));
    assert!((charged.peak as u64) < TABLE_BYTES as u64);

    // The cache counts returned data and proof bytes per fill. The same pin reopened
    // as a second handle reports that split for the same ranges; these are logical
    // returned bytes, not device traffic or filesystem attribution.
    let (opened, opened_bytes) = Backing::reopen(&backing, pin).unwrap();
    assert_eq!(opened_bytes, FOOTER_BYTES);
    assert_eq!(opened_bytes, footer_bytes);
    let control = VerifiedPleSource::new(opened);
    let straddle_range = control.backing().rows(STRADDLE_ROW as u64, 1).unwrap();
    let (span, plan) = control.plan(&straddle_range).unwrap();
    assert_eq!((span.offset, span.len), (straddle.0, ROW_BYTES));
    assert_eq!(
        (plan.workspace_len, plan.workspace_alignment),
        (VERIFIER_BYTES, 1)
    );
    assert_eq!(plan.destination_alignment, 1);
    let mut staged = vec![0_u8; ROW_BYTES];
    let mut workspace = vec![0_u8; VERIFIER_BYTES];
    let (outcome, traffic) = control.read_reported(&straddle_range, &mut staged, &mut workspace);
    assert!(outcome.result.is_ok());
    let expected = packed(STRADDLE_ROW);
    assert_eq!(staged.as_slice(), expected.as_slice());
    assert_eq!(
        (traffic.data_bytes, traffic.data_calls),
        (2 * BLOCK as u64, 2)
    );
    assert_eq!(
        (traffic.proof_bytes, traffic.proof_calls),
        (straddle_reads as u64 * HASH as u64, straddle_reads as u64)
    );
    assert_eq!(traffic.data_issued_bytes, traffic.data_bytes);
    assert_eq!(traffic.proof_issued_bytes, traffic.proof_bytes);
    assert_eq!(outcome.explicit_fetched, straddle_fetch);

    let terminal_range = control.backing().rows(TERMINAL_ROW as u64, 1).unwrap();
    let (span, plan) = control.plan(&terminal_range).unwrap();
    assert_eq!((span.offset, span.len), (terminal_span.0, ROW_BYTES));
    assert_eq!(plan.workspace_len, VERIFIER_BYTES);
    let mut staged = vec![0_u8; ROW_BYTES];
    let mut workspace = vec![0_u8; VERIFIER_BYTES];
    let (outcome, traffic) = control.read_reported(&terminal_range, &mut staged, &mut workspace);
    assert!(outcome.result.is_ok());
    let expected = packed(TERMINAL_ROW);
    assert_eq!(staged.as_slice(), expected.as_slice());
    assert_eq!(
        (traffic.data_bytes, traffic.data_calls),
        (terminal_data as u64, 1)
    );
    assert_eq!((traffic.proof_bytes, traffic.proof_calls), (HASH as u64, 1));
    assert_eq!(outcome.explicit_fetched, terminal_fetch);

    cached.cache().retire();
    assert!(cached.cache().next_fill().is_none());
    let drained = good.snapshot();
    assert_eq!((drained.used, drained.staging), (0, 0));
    assert_eq!(drained.peak, CAP);

    // One flipped stored leaf, read as the left sibling while authenticating block 1
    // of the straddle, leaves the footer and every data byte intact. Reopen accepts
    // the pinned footer, which authenticates no payload; the cold demand is rejected
    // and publishes nothing.
    let corrupt = f.corrupt_path();
    let mut object = fs::read(&backing).unwrap();
    assert_eq!(object.len() as u64, OBJECT_LEN);
    let first_leaf = SHARD_LEN as usize;
    assert_eq!(first_leaf, 17_922);
    object[first_leaf] ^= 0x80;
    fs::write(&corrupt, &object).unwrap();
    let (intact, intact_bytes) = Backing::reopen(&corrupt, pin).unwrap();
    assert_eq!(intact_bytes, FOOTER_BYTES, "only a proof byte moved");
    drop(intact);

    let corrupt_calls = Cell::new(0);
    let corrupt_pins = f.pins(&corrupt, pin);
    let corrupt_pack = DiskPlePack::open(&corrupt_pins, snapshots, |indexes| {
        corrupt_calls.set(corrupt_calls.get() + 1);
        four_way_schema(indexes)
    })
    .unwrap();
    assert_eq!(corrupt_calls.get(), 1);
    let bad = Budget::new(CAP);
    let (broken, broken_charges) = attach(corrupt_pack, bad.clone());
    assert_eq!(counters(&broken.cache().stats()), [0; 16]);
    let mut fired = false;
    let error = broken
        .with_row(STRADDLE_ROW, &mut |_bytes: &[u8]| {
            fired = true;
            Ok(())
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("Proof"), "{error}");
    assert!(!fired, "the row callback never sees unauthenticated bytes");
    let failed = broken.cache().stats();
    assert_eq!((failed.requested, failed.delivered), (row_bytes, 0));
    assert_eq!((failed.misses, failed.hits), (1, 0));
    assert_eq!((failed.fills_started, failed.evictions), (1, 0));
    assert_eq!(failed.explicit_fetched, straddle_fetch);
    assert_eq!(failed.prefetch_discarded_fetch, 0);
    assert!(broken.cache().next_fill().is_none());
    let refunded = bad.snapshot();
    assert_eq!((refunded.used, refunded.staging), (0, 0));
    assert_eq!((refunded.peak, refunded.peak_staging), (CAP, VERIFIER_BYTES));
    broken.cache().retire();
    assert!(broken.cache().next_fill().is_none());
    assert_eq!(bad.snapshot().used, 0);
    assert_eq!(broken_charges.lock().unwrap().len(), 1);

    println!(
        "four-way PLE custody: table_B={TABLE_BYTES} row_B={ROW_BYTES} straddle={straddle:?} straddle_fetch_B={straddle_fetch} terminal={terminal_span:?} terminal_fetch_B={terminal_fetch} footer_B={footer_bytes} snapshots_B={snapshot_bytes} cap_B={CAP} peak_B={} good_remaining_B={} corrupt_remaining_B={} controls=ordered-manifest+flipped-leaf",
        drained.peak,
        good.snapshot().used,
        bad.snapshot().used
    );
}
