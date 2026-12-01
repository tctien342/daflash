//! Independent #39 fixture: real generated backing → adapter → shared tickets.
use std::{
    fs::{self, OpenOptions},
    os::unix::fs::FileExt,
    sync::Arc,
    thread,
};

use sha2::{Digest, Sha256};

use super::{
    ple_backing::{Backing, SourcePin, SplitPin, import},
    ple_io::VerifiedPleSource,
};
use crate::{
    cache::ple_ranges::{Budget, BudgetSnapshot, CacheError, CompletionHold, Config, RangeCache},
    manifest::DType,
};

const ROWS: usize = 137;
const ROW_BYTES: usize = 90;
const CAP: usize = 4480;
const CONFIG: Config = Config {
    max_flights: 4,
    demand_headroom: 0,
};

fn packed_rows() -> Vec<u8> {
    (0..ROWS * 5)
        .flat_map(|i| {
            [0, 0x3c]
                .into_iter()
                .chain((0..16).map(move |j| ((i * 3 + j * 5) % 251) as u8))
        })
        .collect()
}

fn header() -> Vec<u8> {
    let name = crate::model::NATIVE_PLE_NAME.as_bytes();
    let mut header = b"GGUF\x03\0\0\0".to_vec();
    header.extend(1u64.to_le_bytes());
    header.extend(0u64.to_le_bytes());
    header.extend((name.len() as u64).to_le_bytes());
    header.extend(name);
    header.extend(2u32.to_le_bytes());
    header.extend(160u64.to_le_bytes());
    header.extend((ROWS as u64).to_le_bytes());
    header.extend(DType::IQ4NL.ggml().to_le_bytes());
    header.extend(0u64.to_le_bytes());
    header.resize(header.len().next_multiple_of(32), 0);
    header
}

fn on_worker(cache: &RangeCache<VerifiedPleSource>) -> bool {
    thread::scope(|scope| {
        scope
            .spawn(|| match cache.next_fill() {
                Some(fill) => {
                    fill.run();
                    true
                }
                None => false,
            })
            .join()
            .unwrap()
    })
}

#[test]
fn verified_cache_worker_joins_pressure_and_fails_closed() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "daflash-ple-qa-generated-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    let dir = Cleanup(dir);
    let original = dir.0.join("fixture.gguf");
    let object = dir.0.join("fixture.backing");
    let foreign = dir.0.join("other-revision.backing");
    let packed = packed_rows();
    let h = header();
    let mut shard = h.clone();
    shard.extend_from_slice(&packed);
    fs::write(&original, &shard).unwrap();
    let authority = SourcePin {
        revision: [0x59; 32],
        shard_sha256: Sha256::digest(&shard).into(),
        shard_len: shard.len() as u64,
        topology: SplitPin::Standalone,
    };
    let pin = import(&original, &object, authority, h.len()).unwrap();
    let other = import(
        &original,
        &foreign,
        SourcePin {
            revision: [0x39; 32],
            ..authority
        },
        h.len(),
    )
    .unwrap();
    fs::remove_file(original).unwrap();
    drop(shard);
    let (back, reopened) = Backing::reopen(&object, pin).unwrap();
    let (foreign, _) = Backing::reopen(&foreign, other).unwrap();
    assert!(reopened < CAP as u64 && CAP < packed.len());
    let source = Arc::new(VerifiedPleSource::new(back));
    let budget = Budget::new(CAP);
    let cache = RangeCache::new(Arc::clone(&source), budget.clone(), CONFIG);
    let foreign_source = VerifiedPleSource::new(foreign.clone());
    use crate::cache::ple_ranges::Source;
    assert_eq!(cache.identity().layout, foreign_source.identity().layout);
    assert_ne!(cache.identity().digest, foreign_source.identity().digest);
    let range = |row, count| source.backing().rows(row as u64, count).unwrap();
    let oracle = |row: usize| &packed[row * ROW_BYTES..(row + 1) * ROW_BYTES];

    // Reject a real issued capability with the same shape/bytes but the wrong revision.
    assert!(matches!(
        cache.demand(foreign.rows(45, 1).unwrap()),
        Err(CacheError::Source(_))
    ));
    let canceled = cache.demand(range(44, 3)).unwrap(); // crosses one proof block
    let survivor = cache.demand(range(45, 1)).unwrap();
    assert!(matches!(
        cache.demand(foreign.rows(45, 1).unwrap()),
        Err(CacheError::Source(_))
    ));
    drop(canceled);
    assert!(!survivor.is_ready());
    assert!(on_worker(&cache));
    assert!(survivor.is_ready());
    let leased = survivor.wait().unwrap();
    assert_eq!(leased.bytes(), oracle(45));
    assert_eq!(cache.stats().fills_started, 1);
    assert_eq!(cache.stats().joins, 1);
    assert!(cache.stats().explicit_fetched > 2 * 4096);
    assert!(matches!(
        cache.demand(foreign.rows(45, 1).unwrap()),
        Err(CacheError::Source(_))
    ));
    let hot = cache.demand(range(46, 1)).unwrap();
    assert!(hot.is_ready());
    assert_eq!(hot.wait().unwrap().bytes(), oracle(46));
    assert_eq!(cache.stats().hits, 1);
    drop(leased);

    // Cached coalesced bytes + a cold fill don't fit together: force eviction/reload.
    for row in [100, 45] {
        let waiter = cache.demand(range(row, 1)).unwrap();
        assert!(!waiter.is_ready());
        assert!(on_worker(&cache));
        assert_eq!(waiter.wait().unwrap().bytes(), oracle(row));
    }
    assert!(cache.stats().evictions > 0);
    let peak: BudgetSnapshot = budget.snapshot();
    assert!(peak.peak <= CAP);
    assert_eq!(peak.peak_staging, 4128);

    // Mutate only the generated object. Cold verified read counts traffic but must
    // not publish a lease; a warmed different row is not evidence of proof success.
    let off = h.len() + 128 * ROW_BYTES + 8;
    let f = OpenOptions::new().write(true).open(&object).unwrap();
    f.write_all_at(&[packed[off - h.len()] ^ 0x80], off as u64)
        .unwrap();
    let bad = cache.demand(range(128, 1)).unwrap();
    assert!(!bad.is_ready());
    let before = cache.stats();
    assert!(on_worker(&cache));
    assert!(matches!(bad.wait(), Err(CacheError::Source(_))));
    let after = cache.stats();
    assert!(after.explicit_fetched > before.explicit_fetched);
    assert_eq!(after.delivered, before.delivered);
    let hot = cache.demand(range(45, 1)).unwrap();
    assert!(hot.is_ready());
    let leased = hot.wait().unwrap();
    let final_consumer: CompletionHold<VerifiedPleSource> = leased.retain_for_completion();
    drop(leased);
    cache.retire();
    assert_eq!(budget.snapshot().used, ROW_BYTES);
    drop(final_consumer);
    assert_eq!(budget.snapshot().used, 0);
    drop(cache);

    // Each component alone fits; active destination + workspace is one byte over cap.
    // This is a separate test environment, not another ledger in a running generation.
    let too_small = Budget::new(4128 + ROW_BYTES - 1);
    let cache = RangeCache::new(source.clone(), too_small.clone(), CONFIG);
    let denied = cache.demand(range(4, 1)).unwrap();
    assert!(!on_worker(&cache));
    assert!(matches!(denied.wait(), Err(CacheError::Budget { .. })));
    assert_eq!(cache.stats().explicit_fetched, 0);
    assert_eq!(cache.stats().fills_started, 0);
    assert_eq!(too_small.snapshot().peak, 0);
    eprintln!(
        "synthetic verified/cache seam: restart_footer_B={reopened}, table_B={}, cap_B={CAP}, peak_B={}, explicit_returned_B={}, device_B=unavailable, rss=unavailable",
        packed.len(),
        budget.snapshot().peak,
        after.explicit_fetched
    );
}
