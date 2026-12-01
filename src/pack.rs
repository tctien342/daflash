//! A pinned and schema-checked CPU weight generation. Acquisition is all-or-error.
//! Model inspection is deliberately separate from a canary that can publish text readiness.
use crate::{
    assets::{self, SHARDS},
    kernels,
    loader::{TensorView, VerifiedShard, validate_splits},
    manifest::Metadata,
    model::{self, QfnSchema},
};
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

#[cfg(test)]
pub(crate) mod disk_ple;

/// The most one warmup step advises. A hint stays a fraction of a shard so it
/// never queues readahead in front of a request that arrives beside it.
const WARM_STEP: usize = 2 << 20;
/// The most one startup pass advises across the whole pack. It caps the ranges the
/// pass asks for, not resident bytes or the I/O a hint already started, and it is a
/// small prefix on purpose: the first request still reads the rest on demand.
const WARM_BUDGET: usize = 32 << 20;
/// The pause between steps that keeps the readahead behind demand.
const WARM_PACE: Duration = Duration::from_millis(15);
/// One `cpu_set_t` worth of 64-bit words, the size `sched_setaffinity` expects.
#[cfg(target_os = "linux")]
const CPU_MASK_BITS: usize = 1024;
#[cfg(target_os = "linux")]
const CPU_MASK_WORDS: usize = CPU_MASK_BITS / 64;

/// Why one advisory warmup pass ended. Every value is an ordinary outcome: no
/// caller waits for the pass and nothing becomes unready because it stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmStop {
    /// Every mapped shard was advised within the budget.
    Done,
    /// The budget was spent with mapping left.
    Budget,
    /// A request reached admission, so the readahead gave way to it.
    Demand,
    /// The server began shutting down.
    Shutdown,
    /// This platform has no page advice, the pack holds no file mapping, or this
    /// thread was granted no CPU on the target node: the pass issued no hint.
    Unavailable,
    /// The kernel refused a hint: the pass stops instead of retrying.
    Failed,
}

impl WarmStop {
    /// The word this outcome prints as, in the one operator log line.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Budget => "budget",
            Self::Demand => "demand",
            Self::Shutdown => "shutdown",
            Self::Unavailable => "unavailable",
            Self::Failed => "failed",
        }
    }
}

/// What one warmup pass did, for the operator's log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WarmProgress {
    /// Bytes the kernel was asked to read ahead.
    pub(crate) advised: usize,
    /// The CPU the pass deferred to, when it could pin one.
    pub(crate) cpu: Option<usize>,
    pub(crate) stopped: WarmStop,
}

/// What one advise attempt did.
enum WarmStep {
    /// This many bytes were advised.
    Advised(usize),
    /// Every file mapping is fully advised.
    Exhausted,
    /// This platform has no page advice.
    Unsupported,
}

pub struct QfnPack {
    shards: Vec<VerifiedShard>,
    schema: QfnSchema,
}

impl QfnPack {
    /// `weight_budget` covers immutable weight snapshots only, not process RSS or KV.
    /// Release earlier snapshots if any later verification fails.
    pub fn open(dir: &Path, weight_budget: u64) -> Result<Self, String> {
        Self::acquire(dir, weight_budget, VerifiedShard::open)
    }

    /// Open every shard as a read-only shared mapping of its own file instead of an
    /// imported snapshot, hashing every payload first. The logical artifact-size
    /// ceiling is the same in both modes; no shard is copied, so resident bytes here
    /// are only the pages readers touch.
    ///
    /// # Safety
    /// The operator must keep every shard inode unmodified and untruncated from the
    /// open below until the last of these is dropped: this pack itself, whether or
    /// not any tensor view exists yet, and every view derived from it. Digest and
    /// identity checks refuse a source that changed before the last check but cannot
    /// prevent an external write, so a safe caller cannot waive this.
    pub unsafe fn open_file_backed(dir: &Path, weight_budget: u64) -> Result<Self, String> {
        // SAFETY: This function requires exactly the operator opt-in that
        // `VerifiedShard::open_file_backed` needs.
        unsafe { Self::open_mapped(dir, weight_budget, VerifiedShard::open_file_backed) }
    }

    /// Open every shard as a read-only shared mapping without hashing its payload:
    /// the operator's unverified statement that these files are the pinned
    /// artifact. Every other check and the immutability promise are unchanged, and
    /// each served shard prints the digest it skipped with its descriptor identity.
    ///
    /// # Safety
    /// The obligation of `open_file_backed` is unchanged; this adds the unverified
    /// content statement described above.
    pub unsafe fn open_trusted_file_backed(dir: &Path, weight_budget: u64) -> Result<Self, String> {
        // SAFETY: Same operator opt-in, plus the unverified content statement that
        // `VerifiedShard::open_trusted_file_backed` takes.
        unsafe { Self::open_mapped(dir, weight_budget, VerifiedShard::open_trusted_file_backed) }
    }

    /// The one implementation both mapped pack constructors share. `open` is one
    /// of the two unsafe mapped constructors, so this helper carries the same
    /// operator opt-in.
    unsafe fn open_mapped(
        dir: &Path,
        weight_budget: u64,
        open: unsafe fn(&Path, u64, [u8; 32]) -> Result<VerifiedShard, String>,
    ) -> Result<Self, String> {
        Self::publish(Self::acquire(dir, weight_budget, open)?)
    }

    fn acquire(
        dir: &Path,
        weight_budget: u64,
        open: unsafe fn(&Path, u64, [u8; 32]) -> Result<VerifiedShard, String>,
    ) -> Result<Self, String> {
        let paths = assets::preflight(dir, weight_budget)?;
        let shards = SHARDS
            .iter()
            .zip(paths)
            .map(|(asset, path)| {
                // SAFETY: `open_mapped` forwards the operator opt-in that the
                // selected mapped constructor requires.
                unsafe { open(&path, asset.size, asset.sha256) }
                    .map_err(|e| format!("{}: {e}", asset.filename))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::finish(shards)
    }

    /// Choose how to hold the bytes rather than asking the caller: map the pack only
    /// when the kernel reports an fs-verity seal on every shard, and otherwise copy
    /// all of them. The route is chosen once, so a failure is returned rather than
    /// retried the other way.
    pub fn open_auto(dir: &Path, weight_budget: u64) -> Result<Self, String> {
        let paths = assets::preflight(dir, weight_budget)?;
        let pins: Vec<(&Path, u64, [u8; 32])> = SHARDS
            .iter()
            .zip(&paths)
            .map(|(asset, path)| (path.as_path(), asset.size, asset.sha256))
            .collect();
        Self::publish(Self::finish(VerifiedShard::open_pack_auto(&pins)?)?)
    }

    /// Validate the ordered indices and the model schema of opened shards.
    fn finish(shards: Vec<VerifiedShard>) -> Result<Self, String> {
        let indexes: Vec<_> = shards.iter().map(VerifiedShard::index).collect();
        validate_splits(&indexes)?;
        let schema = model::validate(&indexes)?;
        Ok(Self { shards, schema })
    }

    /// Publication is the last point where a mapped source can still be refused.
    fn publish(pack: Self) -> Result<Self, String> {
        for shard in &pack.shards {
            shard.verify_unchanged()?;
        }
        Ok(pack)
    }

    pub fn schema(&self) -> &QfnSchema {
        &self.schema
    }

    /// Shard zero holds the pinned tokenizer and model configuration.
    pub fn metadata(&self) -> &Metadata {
        &self.shards[0].index().metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.shards.iter().map(|s| s.index().tensors.len()).sum()
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView> {
        self.shards.iter().find_map(|s| s.tensor(name))
    }

    /// One finite, low-priority advisory pass over the pages of this pack's mapped
    /// file shards. The startup worker runs it after it has published readiness and
    /// printed `text_ready=true`, so no request waits for it.
    ///
    /// The pass asks the kernel to read shard pages ahead in small paced steps on
    /// one CPU of the target node, and stops at the first of: the pack budget, the
    /// end of the mapped files, a request that has reached admission (`demand`), or
    /// server shutdown (`cancel`). The demand latch is checked before every step, so
    /// at most the one hint already in flight completes after a request arrives. The
    /// budget caps the ranges this pass asks for, not page-cache residency, and a
    /// hint a request interrupted can still finish; it is a preference for demand,
    /// not a barrier. It allocates nothing, reads no tensor byte in this process,
    /// takes no shard lock and pins no page.
    ///
    /// Advising needs a home: no page is read ahead unless this worker was pinned to
    /// a CPU that node 1 also lists. A snapshot pack, a platform without
    /// `MADV_WILLNEED`, a host that publishes no node 1 list, a granted mask without
    /// a CPU on that node and a refused pin all report [`WarmStop::Unavailable`],
    /// advise nothing and log the skip instead of guessing a CPU.
    pub(crate) fn warm_file_pages(
        &self,
        demand: &AtomicBool,
        cancel: &AtomicBool,
        mut observe_advised_bytes: impl FnMut(usize),
    ) -> WarmProgress {
        let latched = || {
            if cancel.load(Ordering::Acquire) {
                Some(WarmStop::Shutdown)
            } else if demand.load(Ordering::Acquire) {
                Some(WarmStop::Demand)
            } else {
                None
            }
        };
        // A request that already arrived keeps this worker off any affinity or
        // priority change: it only reports the skip.
        if let Some(stopped) = latched() {
            return WarmProgress {
                advised: 0,
                cpu: None,
                stopped,
            };
        }
        // A snapshot pack has no file to read ahead, so it issues no hint even when
        // it could pin, and nothing changes this worker's affinity for nothing.
        if self
            .shards
            .iter()
            .all(|shard| shard.file_mapping_len().is_none())
        {
            return WarmProgress {
                advised: 0,
                cpu: None,
                stopped: WarmStop::Unavailable,
            };
        }
        // The pin is a condition of the pass, not a preference: with no planner that
        // knows where these pages live, an unpinned readahead is not run at all.
        let Some(cpu) = pin_warmup_thread() else {
            return WarmProgress {
                advised: 0,
                cpu: None,
                stopped: WarmStop::Unavailable,
            };
        };
        let mut mapped = self
            .shards
            .iter()
            .filter_map(|shard| shard.file_mapping_len().map(|len| (shard, len)));
        let mut current = mapped.next();
        let mut at = 0usize;
        let mut advised_bytes = 0;
        let mut progress = paced_pass(WARM_STEP, WARM_BUDGET, WARM_PACE, latched, |want| {
            let Some((shard, len)) = current else {
                return Ok(WarmStep::Exhausted);
            };
            let want = want.min(len - at);
            match shard.advise_pages(at, want)? {
                None => Ok(WarmStep::Unsupported),
                Some(done) => {
                    advised_bytes += done;
                    observe_advised_bytes(advised_bytes);
                    at += done;
                    if at == len {
                        current = mapped.next();
                        at = 0;
                    }
                    Ok(WarmStep::Advised(done))
                }
            }
        });
        progress.cpu = Some(cpu);
        progress
    }

    /// Decode one *physical* PLE row for inspection. This is not token-to-Engram lookup.
    pub fn inspect_ple_row(&self, row: usize) -> Result<Vec<f32>, String> {
        let ple = &self.schema.native_ple;
        let view = self.shards[self.schema.native_ple_shard]
            .tensor(&ple.name)
            .ok_or("missing validated PLE mapping")?;
        decode_row(&view, row)
    }
}

/// Drive one bounded warmup pass. `halt` is asked before every step, one step
/// advises at most `step` bytes, the pass advises at most `limit` in total, and
/// `pace` is slept between steps so the readahead never runs ahead of demand. A
/// step that finishes the last mapping sleeps nothing.
fn paced_pass(
    step: usize,
    limit: usize,
    pace: Duration,
    halt: impl Fn() -> Option<WarmStop>,
    mut advise: impl FnMut(usize) -> Result<WarmStep, String>,
) -> WarmProgress {
    let mut progress = WarmProgress {
        advised: 0,
        cpu: None,
        stopped: WarmStop::Done,
    };
    loop {
        if let Some(stop) = halt() {
            progress.stopped = stop;
            return progress;
        }
        if progress.advised >= limit {
            progress.stopped = WarmStop::Budget;
            return progress;
        }
        match advise(step.min(limit - progress.advised)) {
            Ok(WarmStep::Advised(done)) => progress.advised += done,
            Ok(WarmStep::Exhausted) => return progress,
            Ok(WarmStep::Unsupported) => {
                progress.stopped = WarmStop::Unavailable;
                return progress;
            }
            Err(error) => {
                eprintln!("daflash: warmup_step error={error}");
                progress.stopped = WarmStop::Failed;
                return progress;
            }
        }
        thread::sleep(pace);
    }
}

/// Defer this worker to one CPU for the warmup pass only, and lower its priority
/// best-effort. The worker exits after the pass, no other thread is pinned, no page
/// is migrated and nothing is restored. `None` means no pass runs: an affinity
/// refusal is never followed by an unpinned hint.
#[cfg(target_os = "linux")]
fn pin_warmup_thread() -> Option<usize> {
    // This thread's own mask, not the thread-group leader's: the kernel may grant a
    // worker a narrower set than the process started with, and pinning must stay
    // inside what this thread was actually given.
    let granted = granted_cpus()?;
    let cpu = select_warmup_cpu(&granted, host_node1_cpu_list().as_deref())?;
    let mut mask = [0u64; CPU_MASK_WORDS];
    mask[cpu / 64] |= 1 << (cpu % 64);
    // SAFETY: `mask` is one `cpu_set_t` (`CPU_MASK_BITS` bits, the size the kernel
    // expects) and pid 0 addresses this thread. A refusal reports no pin, so the
    // caller runs no hint on an unpinned thread.
    let pinned = unsafe {
        libc::sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr().cast()) == 0
    };
    if !pinned {
        return None;
    }
    // SAFETY: prio 0 addresses this thread too. Linux keeps a nice value per thread,
    // so listeners and admitted requests keep their own priority; a refusal is
    // ignored because a low priority is an optimisation, not a requirement.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
    Some(cpu)
}

/// Without `sched_setaffinity` guidance the pass runs no hint and says so.
#[cfg(not(target_os = "linux"))]
fn pin_warmup_thread() -> Option<usize> {
    None
}

/// The CPU one warmup pass runs on: the lowest CPU that both this thread's granted
/// mask and node 1's own list offer. A granted set that misses node 1, or a host
/// that publishes no node 1 list, yields `None`; with no planner that knows the real
/// home of these pages, the pass does not guess a CPU.
#[cfg(any(target_os = "linux", test))]
fn select_warmup_cpu(granted: &[usize], node1: Option<&str>) -> Option<usize> {
    let shared = node1.map(cpu_list)?;
    granted.iter().copied().find(|cpu| shared.contains(cpu))
}

/// Parse a kernel CPU list such as `0-3,8,10-11` into its CPUs, ascending.
#[cfg(any(target_os = "linux", test))]
fn cpu_list(list: &str) -> Vec<usize> {
    list.split(',')
        .filter_map(|item| {
            let item = item.trim();
            let (from, to) = item.split_once('-').unwrap_or((item, item));
            Some(from.parse::<usize>().ok()?..=to.parse::<usize>().ok()?)
        })
        .flatten()
        .collect()
}

/// The CPUs this calling thread is granted, ascending, as the kernel reports them.
#[cfg(target_os = "linux")]
fn granted_cpus() -> Option<Vec<usize>> {
    let mut mask = [0u64; CPU_MASK_WORDS];
    // SAFETY: `mask` is one `cpu_set_t` and pid 0 addresses this thread. On failure
    // the mask stays zeroed, which reports no CPU instead of a guessed one.
    let rc = unsafe {
        libc::sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr().cast())
    };
    if rc != 0 {
        return None;
    }
    Some(
        mask.iter()
            .enumerate()
            .flat_map(|(word, bits)| {
                (0..64)
                    .filter(move |bit| bits & (1 << bit) != 0)
                    .map(move |bit| word * 64 + bit)
            })
            .collect(),
    )
}

/// Node 1's own CPU list, when this host publishes one.
#[cfg(target_os = "linux")]
fn host_node1_cpu_list() -> Option<String> {
    std::fs::read_to_string("/sys/devices/system/node/node1/cpulist")
        .ok()
        .map(|list| list.trim().to_owned())
}

pub fn decode_row(view: &TensorView, row: usize) -> Result<Vec<f32>, String> {
    let info = view.info();
    let width = *info.shape.first().ok_or("tensor has no dimensions")?;
    let stride = info.dtype.row_bytes(width).ok_or("invalid row width")?;
    let start = row.checked_mul(stride).ok_or("row offset overflow")?;
    let end = start.checked_add(stride).ok_or("row end overflow")?;
    let bytes = view.bytes().get(start..end).ok_or("row out of bounds")?;
    let mut values = vec![0.; usize::try_from(width).map_err(|_| "row width overflow")?];
    kernels::decode_row(info.dtype, bytes, &mut values).map_err(|e| e.to_string())?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A pass over a mapping far larger than the budget stops at the budget, one
    /// step at a time, and never advises past it.
    #[test]
    fn a_warmup_pass_is_capped_by_its_budget() {
        let steps = Mutex::new(0usize);
        let progress = paced_pass(
            WARM_STEP,
            WARM_BUDGET,
            Duration::ZERO,
            || None,
            |want| {
                *steps.lock().unwrap() += 1;
                Ok(WarmStep::Advised(want))
            },
        );
        assert_eq!(progress.advised, WARM_BUDGET);
        assert_eq!(progress.stopped, WarmStop::Budget);
        assert_eq!(*steps.lock().unwrap(), WARM_BUDGET / WARM_STEP);
    }

    /// One racing hint may complete after demand starts; the next step does not run.
    #[test]
    fn a_warmup_pass_gives_way_to_demand_after_one_in_flight_step() {
        let demand = AtomicBool::new(false);
        let progress = paced_pass(
            WARM_STEP,
            WARM_BUDGET,
            Duration::ZERO,
            || demand.load(Ordering::Acquire).then_some(WarmStop::Demand),
            |want| {
                demand.store(true, Ordering::Release);
                Ok(WarmStep::Advised(want))
            },
        );
        assert_eq!(progress.advised, WARM_STEP);
        assert_eq!(progress.stopped, WarmStop::Demand);
    }

    /// An exhausted mapping and a platform without advice end the same pass.
    #[test]
    fn a_warmup_pass_reports_exhaustion_and_a_missing_platform_hint() {
        let done = paced_pass(
            WARM_STEP,
            WARM_BUDGET,
            Duration::ZERO,
            || None,
            |_| Ok(WarmStep::Exhausted),
        );
        assert_eq!((done.advised, done.stopped), (0, WarmStop::Done));
        let skipped = paced_pass(
            WARM_STEP,
            WARM_BUDGET,
            Duration::ZERO,
            || None,
            |_| Ok(WarmStep::Unsupported),
        );
        assert_eq!(skipped.stopped, WarmStop::Unavailable);
    }

    #[test]
    fn the_warmup_cpu_must_be_granted_and_on_node_one() {
        // A thread granted the whole mask takes node 1's lowest shared CPU.
        assert_eq!(
            select_warmup_cpu(&cpu_list("0-31"), Some("16-31")),
            Some(16)
        );
        // A granted set that misses node 1 is never widened to reach it and never
        // falls back to a CPU on the wrong node: the pass is skipped and logged.
        assert_eq!(select_warmup_cpu(&cpu_list("10-15"), Some("16-31")), None);
        assert_eq!(select_warmup_cpu(&cpu_list("24-29"), Some("16-23")), None);
        // No node 1 list and an empty mask both pin nothing rather than guessing.
        assert_eq!(select_warmup_cpu(&cpu_list("10-15"), None), None);
        assert_eq!(select_warmup_cpu(&[], Some("16-31")), None);
        assert_eq!(cpu_list("0-2,5,9-10"), vec![0, 1, 2, 5, 9, 10]);
    }
}
