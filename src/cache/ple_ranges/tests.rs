use super::*;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::FileExt,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

const FILE_LEN: usize = 4096;
const CAP: usize = 200;
static NEXT: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Fault {
    Foreign,
    Short,
}

#[derive(Clone, Copy)]
struct Checked {
    generation: u8,
    span: Span,
}

struct Disk {
    generation: u8,
    path: PathBuf,
    file: File,
    reads: AtomicU64,
    gate: Mutex<Option<WorkerGate>>,
    fail: AtomicBool,
}

struct WorkerGate {
    entered: Sender<()>,
    resume: Receiver<()>,
}

struct TestGate {
    entered: Receiver<()>,
    _resume: Sender<()>, // Drop releases the worker even if an assertion unwinds.
}

impl TestGate {
    fn entered(&self) {
        self.entered.recv().unwrap();
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).unwrap();
    }
}

impl Disk {
    fn new(generation: u8) -> Arc<Self> {
        let dir = std::env::var_os("PLE_CACHE_SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "daflash-ple-cache-generated-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        for i in 0..FILE_LEN {
            file.write_all(&[pattern(i)]).unwrap();
        }
        file.flush().unwrap();
        assert_eq!(file.metadata().unwrap().len(), FILE_LEN as u64);
        // Reopen read-only and never mutate the generated backing again.
        drop(file);
        let file = File::open(&path).unwrap();
        Arc::new(Self {
            generation,
            path,
            file,
            reads: AtomicU64::new(0),
            gate: Mutex::new(None),
            fail: AtomicBool::new(false),
        })
    }

    fn hold_next_read(&self) -> TestGate {
        let (notify, entered) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        *self.gate.lock().unwrap() = Some(WorkerGate {
            entered: notify,
            resume,
        });
        TestGate {
            entered,
            _resume: release,
        }
    }

    fn range(&self, offset: u64, len: usize) -> Checked {
        Checked {
            generation: self.generation,
            span: Span { offset, len },
        }
    }
}

fn pattern(i: usize) -> u8 {
    ((i * 17 + i / 11) % 251) as u8
}

impl Source for Disk {
    type Range = Checked;
    type Error = Fault;

    fn identity(&self) -> BackingId {
        BackingId {
            digest: [self.generation; 32],
            layout: [9; 32],
        }
    }

    fn plan(&self, r: &Checked) -> Result<(Span, FillPlan), Fault> {
        if r.generation != self.generation
            || r.span.len == 0
            || r.span.end().filter(|&n| n <= FILE_LEN as u64).is_none()
        {
            return Err(Fault::Foreign);
        }
        Ok((
            r.span,
            FillPlan {
                destination_alignment: 16,
                workspace_len: 64,
                workspace_alignment: 64,
            },
        ))
    }

    fn read(&self, r: &Checked, dst: &mut [u8], stage: &mut [u8]) -> ReadOutcome<Fault> {
        assert_eq!(dst.len(), r.span.len);
        assert_eq!(dst.as_ptr().align_offset(16), 0);
        assert_eq!(stage.len(), 64);
        assert_eq!(stage.as_ptr().align_offset(64), 0);
        self.reads.fetch_add(1, Ordering::Relaxed);
        let gate = self.gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.entered.send(()).unwrap();
            let _ = gate.resume.recv();
        }
        if self.fail.swap(false, Ordering::Relaxed) {
            // Inject a short positioned read against real EOF, without mutating the file.
            let n = self.file.read_at(stage, (FILE_LEN - 4) as u64).unwrap();
            assert_eq!(n, 4);
            dst[0] = stage[0]; // An unverified byte must not become visible.
            return ReadOutcome {
                result: Err(Fault::Short),
                explicit_fetched: n as u64,
            };
        }
        // A positioned read of a real adjacent aligned extent; no full-table buffer.
        let start = r.span.offset / 64 * 64;
        let out = self.file.read_at(stage, start).unwrap();
        assert_eq!(out, 64);
        let off = (r.span.offset - start) as usize;
        dst.copy_from_slice(&stage[off..off + dst.len()]);
        ReadOutcome {
            result: Ok(()),
            explicit_fetched: 64,
        }
    }
}

fn config() -> Config {
    Config {
        max_flights: 8,
        demand_headroom: 64,
    }
}

fn exact(data: &RangeLease<Disk>, off: usize, len: usize) {
    assert_eq!(data.bytes().len(), len);
    for (i, byte) in data.bytes().iter().enumerate() {
        assert_eq!(*byte, pattern(off + i));
    }
}

#[test]
fn shared_flight_and_held_completion_under_real_disk_pressure() {
    let source = Disk::new(1);
    let budget = Budget::new(CAP);
    let cache = RangeCache::new(Arc::clone(&source), budget.clone(), config());
    let gate = source.hold_next_read();
    let canceled = cache.demand(source.range(64, 48)).unwrap();
    let fill = cache.next_fill().unwrap();
    thread::scope(|s| {
        s.spawn(|| fill.run());
        gate.entered();
        assert_eq!(budget.snapshot().used, 112);
        assert_eq!(budget.snapshot().staging, 64);
        let peer = cache.demand(source.range(80, 16)).unwrap();
        assert!(matches!(
            cache.demand(Disk::new(2).range(80, 16)),
            Err(CacheError::Source(Fault::Foreign))
        ));
        drop(canceled);
        let overlapping = cache.demand(source.range(192, 16)).unwrap();
        cache.next_fill().unwrap().run();
        exact(&overlapping.wait().unwrap(), 192, 16);
        assert_eq!(budget.snapshot().peak, 192);
        assert_eq!(budget.snapshot().peak_staging, 128);
        drop(gate);
        let peer = peer.wait().unwrap();
        exact(&peer, 80, 16);
        assert_eq!(budget.snapshot().staging, 0);
        let hit = cache.demand(source.range(96, 16)).unwrap().wait().unwrap();
        assert!(matches!(
            cache.demand(Disk::new(2).range(96, 16)),
            Err(CacheError::Source(Fault::Foreign))
        ));
        exact(&hit, 96, 16);
        assert_eq!(source.reads.load(Ordering::Relaxed), 2);
        let fence = peer.retain_for_completion();
        drop(peer);
        drop(hit);
        let b_source = Disk::new(2);
        let b = RangeCache::new(Arc::clone(&b_source), budget.clone(), config());
        cache.retire();
        assert_eq!(budget.snapshot().used, 48);
        // A new generation shares the previous generation's live charge.
        let c = b.demand(b_source.range(0, 48)).unwrap();
        let bf = b.next_fill().unwrap();
        let denied = b.demand(b_source.range(128, 48)).unwrap();
        assert!(b.next_fill().is_none());
        assert!(matches!(
            denied.wait(),
            Err(CacheError::Budget {
                needed: 112,
                available: 40
            })
        ));
        bf.run();
        exact(&c.wait().unwrap(), 0, 48);
        drop(fence);
        b.retire();
        assert_eq!(budget.snapshot().used, 0);
    });
    let counts = cache.stats();
    assert_eq!((counts.hits, counts.misses, counts.joins), (1, 2, 1));
    assert_eq!(
        (counts.requested, counts.delivered, counts.explicit_fetched),
        (96, 48, 128)
    );
    println!(
        "concurrent disk backing={FILE_LEN} cap={CAP} {:?}",
        budget.snapshot()
    );
}

#[test]
fn prefetch_use_overfetch_cancel_and_demand_priority() {
    let source = Disk::new(1);
    let budget = Budget::new(240);
    let cache = RangeCache::new(Arc::clone(&source), budget.clone(), config());
    assert!(cache.prefetch(source.range(64, 48)).unwrap());
    let demand = cache.demand(source.range(0, 16)).unwrap();
    cache.next_fill().unwrap().run(); // Demand overtakes queued prefetch.
    exact(&demand.wait().unwrap(), 0, 16);
    cache.next_fill().unwrap().run();
    for _ in 0..2 {
        exact(
            &cache.demand(source.range(80, 16)).unwrap().wait().unwrap(),
            80,
            16,
        );
    }
    assert!(cache.prefetch(source.range(192, 16)).unwrap());
    let promo = cache.demand(source.range(192, 16)).unwrap();
    assert!(cache.prefetch(source.range(256, 16)).unwrap());
    cache.next_fill().unwrap().run(); // Queued prefetch inherited demand priority.
    exact(&promo.wait().unwrap(), 192, 16);
    assert_eq!(cache.stats().prefetch_started, 1); // Promotion before I/O isn't speculative.
    let stall = cache.demand(source.range(326, 17)).unwrap();
    let held = cache.next_fill().unwrap();
    assert_eq!(budget.snapshot().used, 182); // 17-byte dst pads to 32; stage is 64.
    assert!(cache.next_fill().is_none()); // Headroom would be crossed; suppress speculation.
    assert_eq!(cache.stats().suppressed, 1);
    assert!(!cache.prefetch(source.range(320, 16)).unwrap());
    drop(held);
    assert!(matches!(stall.wait(), Err(CacheError::Abandoned)));
    assert_eq!(budget.snapshot().used, 86);
    cache.resume_prefetch();
    assert!(cache.prefetch(source.range(384, 16)).unwrap());
    let gate = source.hold_next_read();
    let issued = cache.next_fill().unwrap();
    thread::scope(|s| {
        s.spawn(|| issued.run());
        gate.entered();
        cache.cancel_prefetch(); // Already issued. Keep charge while draining.
        assert_eq!(budget.snapshot().used, 168);
        let demand = cache.demand(source.range(512, 16)).unwrap();
        let fill = cache.next_fill().unwrap();
        assert_eq!(budget.snapshot().used, 232);
        assert_eq!(budget.snapshot().staging, 128);
        assert_eq!(cache.stats().evictions, 1);
        fill.run();
        exact(&demand.wait().unwrap(), 512, 16);
        drop(gate);
    });
    cache.retire();
    let counts = cache.stats();
    assert_eq!(counts.prefetch_started, 2);
    assert_eq!(counts.prefetch_useful, 16); // Repeat hits don't reuse a new prefetch byte.
    assert_eq!(counts.prefetch_unused, 32); // Unused payload from the completed range.
    assert_eq!(counts.prefetch_overfetch, 16);
    assert_eq!(counts.prefetch_discarded_fetch, 64);
    assert_eq!(counts.prefetch_canceled, 1);
    assert_eq!(budget.snapshot().used, 0);
    println!(
        "prefetch pressure cap=240 {counts:?} {:?}",
        budget.snapshot()
    );
}

#[test]
fn failed_and_retired_reads_publish_no_partial_bytes_and_refund() {
    let source = Disk::new(1);
    let budget = Budget::new(CAP);
    let cache = RangeCache::new(Arc::clone(&source), budget.clone(), config());
    source.fail.store(true, Ordering::Relaxed);
    let a = cache.demand(source.range(0, 16)).unwrap();
    let b = cache.demand(source.range(0, 16)).unwrap();
    cache.next_fill().unwrap().run();
    for w in [a, b] {
        assert!(matches!(w.wait(), Err(CacheError::Source(Fault::Short))));
    }
    assert_eq!(budget.snapshot().used, 0);
    let a = cache.demand(source.range(0, 16)).unwrap();
    let gate = source.hold_next_read();
    let fill = cache.next_fill().unwrap();
    thread::scope(|s| {
        s.spawn(|| fill.run());
        gate.entered();
        let queued = cache.demand(source.range(64, 16)).unwrap();
        cache.retire();
        assert!(matches!(queued.wait(), Err(CacheError::Retired)));
        assert!(!a.is_ready());
        assert_eq!(budget.snapshot().used, 80);
        drop(gate);
        assert!(matches!(a.wait(), Err(CacheError::Retired)));
    });
    assert_eq!(budget.snapshot().used, 0);
    assert_eq!(cache.stats().explicit_fetched, 68);
}
