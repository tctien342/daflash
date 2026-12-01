//! CAC-01 / LOD-04: a foreground generation owner drives one demand cache.
//!
//! Readers keep only the wake sender and their ordinary cache/source leases,
//! never the join handle. Enqueue before notifying. A full channel means a wake
//! is already pending, including in the gap between an empty check and park.
//! The owner retires lookups before waking and joining, without holding a lock.
//! Issued synchronous reads finish; retirement suppresses their publication but
//! does not revoke old leases, cancel I/O, or join the slot engine. This is not
//! a worker-panic or poisoned-cache recovery mechanism.

use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, SyncSender, TrySendError, sync_channel},
    },
    thread::{self, JoinHandle},
};

use crate::cache::ple_ranges::{RangeCache, Source};

#[derive(Clone)]
pub(super) struct Wake(SyncSender<()>);

impl Wake {
    pub(super) fn notify(&self) -> Result<(), String> {
        match self.0.try_send(()) {
            Ok(()) | Err(TrySendError::Full(())) => Ok(()),
            Err(TrySendError::Disconnected(())) => Err("PLE dispatcher stopped".into()),
        }
    }
}

pub(super) fn channel() -> (Wake, Receiver<()>) {
    let (send, receive) = sync_channel(1);
    (Wake(send), receive)
}

#[must_use = "the foreground generation owner must retain the dispatcher"]
pub(super) struct Dispatcher<S: Source> {
    cache: RangeCache<S>,
    wake: Wake,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl<S: Source> Dispatcher<S> {
    pub(super) fn start(cache: RangeCache<S>, wake: Wake, work: Receiver<()>) -> io::Result<Self> {
        Self::start_with_idle(cache, wake, work, || {})
    }

    fn start_with_idle(
        cache: RangeCache<S>,
        wake: Wake,
        work: Receiver<()>,
        mut before_park: impl FnMut() + Send + 'static,
    ) -> io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let worker = thread::Builder::new()
            .name("daflash-ple-demand".into())
            .spawn({
                let cache = cache.clone();
                let stop = Arc::clone(&stop);
                move || {
                    while work.recv().is_ok() && !stop.load(Ordering::Acquire) {
                        while let Some(fill) = cache.next_fill() {
                            fill.run();
                        }
                        before_park();
                    }
                }
            })?;
        Ok(Self {
            cache,
            wake,
            stop,
            worker: Some(worker),
        })
    }

    pub(super) fn shutdown(mut self) -> thread::Result<()> {
        self.retire_and_join()
    }

    fn retire_and_join(&mut self) -> thread::Result<()> {
        let Some(worker) = self.worker.take() else {
            return Ok(());
        };
        self.cache.retire();
        self.stop.store(true, Ordering::Release);
        // A still-live reader can own other senders, so dropping ours would
        // not wake an idle worker. No channel or cache lock spans the join.
        let _ = self.wake.notify();
        worker.join()
    }
}

impl<S: Source> Drop for Dispatcher<S> {
    fn drop(&mut self) {
        let _ = self.retire_and_join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::{Mutex, mpsc::RecvTimeoutError},
        time::Duration,
    };

    use sha2::{Digest, Sha256};

    use crate::{
        cache::ple_ranges::{
            BackingId, Budget, CacheError, Config, FillPlan, ReadOutcome, Span, Waiter,
        },
        loader::{
            ple_backing::{self, BackedRange, Backing, BackingPin, SourcePin, SplitPin},
            ple_io::VerifiedPleSource,
        },
        manifest::DType,
        model::{NATIVE_PLE_NAME, QfnSchema},
    };

    use super::super::{DiskPlePack, ShardPin, ShardSource, ordered_revision};

    const WAIT: Duration = Duration::from_secs(8);
    const GATE_WAIT: Duration = Duration::from_secs(30);
    const ROW_BYTES: usize = 18;
    const WORKSPACE: usize = 4128;
    const ROWS: usize = 300;
    const OLD: usize = 0;
    const ISSUED: usize = 230;
    const QUEUED: usize = 299;
    const CONFIG: Config = Config {
        max_flights: 4,
        demand_headroom: 0,
    };

    // A held gate uses sender drop for release on every unwind path. The
    // worker also has a bounded wait if a failing assertion retains the sender.
    struct Gate<T> {
        reached: Receiver<T>,
        release: SyncSender<()>,
    }

    fn gate<T: Send>() -> (Gate<T>, impl FnOnce(T) + Send) {
        let (event, reached) = sync_channel(1);
        let (release, resume) = sync_channel(1);
        (Gate { reached, release }, move |observation| {
            if event.try_send(observation).is_ok() {
                let _ = resume.recv_timeout(GATE_WAIT);
            }
        })
    }

    fn report<T: Send + 'static>(task: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
        let (result, receive) = sync_channel(1);
        thread::spawn(move || {
            let _ = result.send(task());
        });
        receive
    }

    fn wait<S: Source>(
        waiter: Waiter<S>,
    ) -> Result<crate::cache::ple_ranges::RangeLease<S>, CacheError<S::Error>> {
        report(move || waiter.wait())
            .recv_timeout(WAIT)
            .expect("bounded waiter completion")
    }

    fn row(i: usize) -> [u8; ROW_BYTES] {
        let mut bytes = std::array::from_fn(|n| (i.wrapping_mul(37).wrapping_add(n * 11)) as u8);
        bytes[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        bytes
    }

    struct Fixture {
        dir: PathBuf,
        len: u64,
        digest: [u8; 32],
        pin: BackingPin,
    }

    impl Fixture {
        fn new() -> Self {
            let dir =
                std::env::temp_dir().join(format!("daflash-ple-dispatch-{}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            let mut bytes = b"GGUF\x03\0\0\0".to_vec();
            bytes.extend(1u64.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.extend((NATIVE_PLE_NAME.len() as u64).to_le_bytes());
            bytes.extend(NATIVE_PLE_NAME.as_bytes());
            bytes.extend(2u32.to_le_bytes());
            bytes.extend(32u64.to_le_bytes());
            bytes.extend((ROWS as u64).to_le_bytes());
            bytes.extend(DType::IQ4NL.ggml().to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            bytes.extend((0..ROWS).flat_map(row));
            let len = bytes.len() as u64;
            let digest = Sha256::digest(&bytes).into();
            let input = dir.join("generated.gguf");
            fs::write(&input, bytes).unwrap();
            let pin = ple_backing::import(
                &input,
                &dir.join("generated.ple"),
                SourcePin {
                    revision: ordered_revision([(len, digest)].into_iter()),
                    shard_sha256: digest,
                    shard_len: len,
                    topology: SplitPin::Standalone,
                },
                4096,
            )
            .unwrap();
            fs::remove_file(input).unwrap();
            Self {
                dir,
                len,
                digest,
                pin,
            }
        }

        fn object(&self) -> PathBuf {
            self.dir.join("generated.ple")
        }

        fn pack(&self, object: &Path) -> DiskPlePack {
            DiskPlePack::open(
                &[ShardPin {
                    length: self.len,
                    sha256: self.digest,
                    source: ShardSource::Ple {
                        path: object,
                        pin: self.pin,
                    },
                }],
                0,
                |indices| {
                    let [index] = indices else {
                        return Err("expected one fixture index".into());
                    };
                    let [native] = index.tensors.as_slice() else {
                        return Err("expected only native PLE".into());
                    };
                    if native.shape != [32, ROWS as u64] || native.dtype != DType::IQ4NL {
                        return Err("unexpected fixture geometry".into());
                    }
                    Ok(QfnSchema {
                        config: crate::cpu::tests::fixture_config(),
                        native_ple_shard: 0,
                        native_ple: native.clone(),
                    })
                },
            )
            .unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    /// Gate the adapter return, after the real authenticated read but before
    /// the actual cache Fill can finish and publish. Other reads are unmodified.
    struct PausedVerified<F> {
        source: VerifiedPleSource,
        gated_offset: u64,
        pause: Mutex<Option<F>>,
    }

    impl<F: FnOnce((bool, u64, [u8; ROW_BYTES])) + Send + 'static> Source for PausedVerified<F> {
        type Range = BackedRange;
        type Error = <VerifiedPleSource as Source>::Error;

        fn identity(&self) -> BackingId {
            self.source.identity()
        }
        fn plan(&self, range: &Self::Range) -> Result<(Span, FillPlan), Self::Error> {
            self.source.plan(range)
        }

        fn read(
            &self,
            range: &Self::Range,
            dst: &mut [u8],
            workspace: &mut [u8],
        ) -> ReadOutcome<Self::Error> {
            let outcome = self.source.read(range, dst, workspace);
            if range.offset() == self.gated_offset {
                let pause = self.pause.lock().unwrap().take();
                if let Some(pause) = pause {
                    pause((
                        outcome.result.is_ok(),
                        outcome.explicit_fetched,
                        dst.try_into().unwrap(),
                    ));
                }
            }
            outcome
        }
    }

    #[test]
    fn managed_dispatcher_retires_and_joins_verified_fill() {
        let fixture = Fixture::new();
        let budget = Budget::new(WORKSPACE + 2 * ROW_BYTES);

        // Real install and real CachedRows demand/wake/wait/decode, not an
        // adapter substitute. Stop its idle dispatcher with a reader alive.
        let (pack, owner) = fixture
            .pack(&fixture.object())
            .with_managed_cache(budget.clone(), CONFIG)
            .unwrap();
        let pack = Arc::new(pack);
        let observed = report({
            let pack = pack.clone();
            move || {
                let mut value = None;
                pack.with_row(OLD, &mut |bytes| {
                    value = Some(<[u8; ROW_BYTES]>::try_from(bytes).unwrap());
                    Ok(())
                })
                .unwrap();
                value
            }
        });
        assert_eq!(observed.recv_timeout(WAIT).unwrap(), Some(row(OLD)));
        assert_eq!(pack.cache().stats().delivered, ROW_BYTES as u64);
        assert_eq!(budget.snapshot().used, ROW_BYTES);
        report(move || owner.shutdown())
            .recv_timeout(WAIT)
            .unwrap()
            .unwrap();
        assert_eq!(budget.snapshot().used, 0);
        assert!(
            pack.with_row(OLD, &mut |_| panic!("retired reader delivered"))
                .is_err()
        );
        drop(pack);

        let (backing, _) = Backing::reopen(&fixture.object(), fixture.pin).unwrap();
        let old = backing.rows(OLD as u64, 1).unwrap();
        let issued = backing.rows(ISSUED as u64, 1).unwrap();
        let queued = backing.rows(QUEUED as u64, 1).unwrap();
        assert!(old.offset() + old.len() as u64 <= issued.offset());
        assert!(issued.offset() + issued.len() as u64 <= queued.offset());
        let (issued_gate, pause_issue) = gate();
        let (park_gate, pause_park) = gate();
        let cache = RangeCache::new(
            Arc::new(PausedVerified {
                source: VerifiedPleSource::new(backing),
                gated_offset: issued.offset(),
                pause: Mutex::new(Some(pause_issue)),
            }),
            budget.clone(),
            CONFIG,
        );
        let (wake, work) = channel();
        let mut pause_park = Some(pause_park);
        let owner = Dispatcher::start_with_idle(cache.clone(), wake.clone(), work, move || {
            if let Some(pause) = pause_park.take() {
                pause(());
            }
        })
        .unwrap();
        // Keep both release senders above the owner in destruction order.
        let park_gate = park_gate;
        let issued_gate = issued_gate;

        wake.notify().unwrap();
        park_gate.reached.recv_timeout(WAIT).unwrap();
        let old_waiter = cache.demand(old.clone()).unwrap();
        wake.notify().unwrap();
        assert_eq!(wake.0.try_send(()), Err(TrySendError::Full(())));
        wake.notify().unwrap(); // Full is a successful (already pending) wake.
        park_gate.release.try_send(()).unwrap();
        let lease = wait(old_waiter).unwrap();
        assert_eq!(lease.bytes(), row(OLD));

        let issued_waiter = cache.demand(issued).unwrap();
        wake.notify().unwrap();
        let (verified, fetched, dst) = issued_gate.reached.recv_timeout(WAIT).unwrap();
        assert!(verified && fetched > ROW_BYTES as u64);
        assert_eq!(dst, row(ISSUED));
        let queued_waiter = cache.demand(queued).unwrap();
        wake.notify().unwrap();
        let held = budget.snapshot();
        assert_eq!(held.used, WORKSPACE + 2 * ROW_BYTES);
        assert_eq!(held.staging, WORKSPACE);
        assert_eq!(cache.stats().fills_started, 2);
        assert!(!issued_waiter.is_ready() && !queued_waiter.is_ready());

        let joined = report(move || owner.shutdown());
        assert!(matches!(wait(queued_waiter), Err(CacheError::Retired)));
        assert!(matches!(cache.demand(old), Err(CacheError::Retired)));
        assert!(!issued_waiter.is_ready());
        assert_eq!(budget.snapshot().used, held.used);
        assert_eq!(cache.stats().delivered, ROW_BYTES as u64);
        assert!(matches!(
            joined.recv_timeout(Duration::from_millis(50)),
            Err(RecvTimeoutError::Timeout)
        ));
        issued_gate.release.try_send(()).unwrap();
        joined.recv_timeout(WAIT).unwrap().unwrap();
        assert!(matches!(wait(issued_waiter), Err(CacheError::Retired)));
        assert_eq!(cache.stats().fills_started, 2);
        assert_eq!(cache.stats().delivered, ROW_BYTES as u64);
        assert_eq!(budget.snapshot().staging, 0);
        assert_eq!(budget.snapshot().used, ROW_BYTES);
        assert_eq!(lease.bytes(), row(OLD));
        drop(lease);
        assert_eq!(budget.snapshot().used, 0);
        eprintln!(
            "managed pack read and idle stop; pending wake coalesced; queued/new/issued retired; held logical bytes {} -> {ROW_BYTES} -> 0",
            held.used
        );
    }
}
