//! Dedicated synchronous kernel team and bounded asynchronous image admission.
//!
//! The lead worker owns the projector and runs one graph at a time. Helpers
//! borrow disjoint rows only within a synchronous kernel call. Separate image
//! requests never share mutable buffers, and publication follows the last join.

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use super::{CancelToken, Embedding, Exec, Limits, Projector, VisionError, encode};

pub(crate) struct PoolConfig {
    pub threads: usize,
    pub cores: Vec<usize>,
    /// All logical CPU IDs assigned to the decode pools.
    pub decode_cores: Vec<usize>,
    pub queue_depth: usize,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            threads: 6,
            cores: (24..30).collect(),
            decode_cores: (0..24).collect(),
            queue_depth: 1,
        }
    }
}

impl PoolConfig {
    pub(super) fn validate(&self) -> Result<(), VisionError> {
        if self.threads == 0 || self.threads != self.cores.len() || self.queue_depth == 0 {
            return Err(VisionError::Pool(
                "one core per worker and a positive queue depth are required".into(),
            ));
        }
        for (i, core) in self.cores.iter().enumerate() {
            if self.cores[..i].contains(core) || self.decode_cores.contains(core) {
                return Err(VisionError::Pool(format!(
                    "duplicate or decode-owned CPU {core}"
                )));
            }
            #[cfg(target_os = "linux")]
            let siblings = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list"
            ))
            .map_err(pool_error)?;
            #[cfg(target_os = "linux")]
            if self.cores[..i]
                .iter()
                .chain(&self.decode_cores)
                .any(|cpu| in_cpu_list(&siblings, *cpu))
            {
                return Err(VisionError::Pool(format!(
                    "CPU {core} shares a physical core with another worker or decode"
                )));
            }
        }
        Ok(())
    }
}

struct Job {
    image: Vec<u8>,
    width: usize,
    height: usize,
    limits: Limits,
    cancel: Arc<CancelToken>,
    reply: mpsc::SyncSender<Result<Embedding, VisionError>>,
}

/// One active encode and at most `queue_depth` waiting jobs. Dropping the pool
/// closes admission, cancels pending work, and joins all worker threads.
pub(crate) struct Pool {
    jobs: Option<mpsc::SyncSender<Job>>,
    leader: Option<JoinHandle<()>>,
    shutdown: Arc<CancelToken>,
}

impl Pool {
    pub(crate) fn open(projector: PathBuf, config: PoolConfig) -> Result<Self, VisionError> {
        Self::start(config, move || {
            // Read and pack on the pinned leader, so its writes first-touch the
            // packed weights on the vision node (subject to system memory policy).
            let projector = Projector::open(&projector)?;
            Ok(move |team: &Team, job: &Job, shutdown: &CancelToken| {
                let exec = Exec {
                    team,
                    cancel: &job.cancel,
                    shutdown: Some(shutdown),
                };
                encode(
                    &projector, &job.image, job.width, job.height, job.limits, &exec,
                )
            })
        })
    }

    fn start<F, Encode>(config: PoolConfig, load: F) -> Result<Self, VisionError>
    where
        F: FnOnce() -> Result<Encode, VisionError> + Send + 'static,
        Encode: Fn(&Team, &Job, &CancelToken) -> Result<Embedding, VisionError>,
    {
        config.validate()?;
        let (jobs, inbox) = mpsc::sync_channel::<Job>(config.queue_depth);
        let (ready, init) = mpsc::sync_channel(1);
        let shutdown = Arc::new(CancelToken::new());
        let stop = Arc::clone(&shutdown);
        let leader = thread::Builder::new()
            .name("vision-lead".into())
            .spawn(move || {
                let result = (|| {
                    configure_worker(config.cores[0]).map_err(pool_error)?;
                    let team = Team::start(&config.cores[1..])?;
                    Ok::<_, VisionError>((team, load()?))
                })();
                let (team, run) = match result {
                    Ok(parts) => parts,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                for job in inbox {
                    let result = if stop.is_cancelled() || job.cancel.is_cancelled() {
                        Err(VisionError::Cancelled)
                    } else {
                        catch_unwind(AssertUnwindSafe(|| run(&team, &job, &stop))).unwrap_or_else(
                            |_| Err(VisionError::Pool("vision worker panicked".into())),
                        )
                    };
                    let _ = job.reply.send(result);
                }
            })
            .map_err(pool_error)?;
        let pool = Self {
            jobs: Some(jobs),
            leader: Some(leader),
            shutdown,
        };
        init.recv()
            .map_err(|_| VisionError::Pool("vision startup stopped".into()))??;
        Ok(pool)
    }

    pub(crate) fn submit(
        &self,
        image: Vec<u8>,
        width: usize,
        height: usize,
        limits: Limits,
    ) -> Result<Ticket, VisionError> {
        let cancel = Arc::new(CancelToken::new());
        let (reply, result) = mpsc::sync_channel(1);
        let job = Job {
            image,
            width,
            height,
            limits,
            cancel: Arc::clone(&cancel),
            reply,
        };
        match self
            .jobs
            .as_ref()
            .expect("a live pool has admission")
            .try_send(job)
        {
            Ok(()) => Ok(Ticket { cancel, result }),
            Err(mpsc::TrySendError::Full(_)) => Err(VisionError::QueueFull),
            Err(mpsc::TrySendError::Disconnected(_)) => {
                Err(VisionError::Pool("vision pool stopped".into()))
            }
        }
    }
}

pub(crate) struct Ticket {
    cancel: Arc<CancelToken>,
    result: mpsc::Receiver<Result<Embedding, VisionError>>,
}

impl Ticket {
    pub(crate) fn cancel(&self) {
        self.cancel.cancel();
    }
    pub(crate) fn wait(self) -> Result<Embedding, VisionError> {
        self.wait_until(None)
    }

    /// Expiry drops the ticket and cooperatively cancels queued or active work.
    pub(crate) fn wait_until(self, deadline: Option<Instant>) -> Result<Embedding, VisionError> {
        let result = match deadline {
            None => self
                .result
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
            Some(deadline) => {
                let remaining = deadline
                    .checked_duration_since(Instant::now())
                    .ok_or(VisionError::Cancelled)?;
                self.result.recv_timeout(remaining)
            }
        };
        match result {
            Ok(output) if deadline.is_none_or(|end| Instant::now() < end) => output,
            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => Err(VisionError::Cancelled),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(VisionError::Pool("vision worker stopped".into()))
            }
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shutdown.cancel();
        self.jobs.take();
        if let Some(leader) = self.leader.take() {
            let _ = leader.join();
        }
    }
}

fn pool_error(error: io::Error) -> VisionError {
    VisionError::Pool(error.to_string())
}

#[cfg(target_os = "linux")]
fn in_cpu_list(list: &str, cpu: usize) -> bool {
    list.trim().split(',').any(|part| {
        let (lo, hi) = part.split_once('-').unwrap_or((part, part));
        matches!((lo.parse::<usize>(), hi.parse::<usize>()), (Ok(lo), Ok(hi)) if (lo..=hi).contains(&cpu))
    })
}

#[cfg(target_os = "linux")]
fn configure_worker(core: usize) -> io::Result<()> {
    if core >= libc::CPU_SETSIZE as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CPU ID exceeds cpu_set_t",
        ));
    }
    // SAFETY: `set` is initialized, `core` is in range, and PID 0 changes
    // only this worker. The sched_param lives through the system call.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) != 0 {
            return Err(io::Error::last_os_error());
        }
        let param = libc::sched_param { sched_priority: 0 };
        if libc::sched_setscheduler(0, libc::SCHED_BATCH, &param) != 0 {
            // Some containers disallow that policy. Lower this thread's priority
            // without undoing a stricter inherited nice value. On Linux these
            // PRIO_PROCESS calls with ID 0 are per-thread.
            *libc::__errno_location() = 0;
            let nice = libc::getpriority(libc::PRIO_PROCESS, 0);
            if nice == -1 && *libc::__errno_location() != 0 {
                return Err(io::Error::last_os_error());
            }
            if nice < 5 && libc::setpriority(libc::PRIO_PROCESS, 0, 5) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn configure_worker(_: usize) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "isolated vision workers require Linux",
    ))
}

type Work<'a> = Box<dyn FnOnce() + Send + 'a>;
struct Kernel {
    work: Work<'static>,
    done: mpsc::SyncSender<bool>,
}

#[derive(Default)]
pub(super) struct Team {
    inboxes: Vec<mpsc::SyncSender<Kernel>>,
    workers: Vec<JoinHandle<()>>,
}

impl Team {
    pub(super) fn start(cores: &[usize]) -> Result<Self, VisionError> {
        let mut team = Self::default();
        for &core in cores {
            let (tx, rx) = mpsc::sync_channel::<Kernel>(0);
            let (ready, init) = mpsc::sync_channel(1);
            let worker = thread::Builder::new()
                .name(format!("vision-{core}"))
                .spawn(move || {
                    let result = configure_worker(core).map_err(pool_error);
                    let failed = result.is_err();
                    if ready.send(result).is_err() || failed {
                        return;
                    }
                    for Kernel { work, done } in rx {
                        let failed = match catch_unwind(AssertUnwindSafe(work)) {
                            Ok(()) => false,
                            // A user-provided drop implementation on a panic payload
                            // must not prevent this helper from acknowledging the join.
                            Err(payload) => {
                                std::mem::forget(payload);
                                true
                            }
                        };
                        // `work` was consumed or unwound before publication.
                        let _ = done.send(failed);
                    }
                })
                .map_err(pool_error)?;
            team.inboxes.push(tx);
            team.workers.push(worker);
            init.recv()
                .map_err(|_| VisionError::Pool("vision helper startup stopped".into()))??;
        }
        Ok(team)
    }

    pub(super) fn try_for_rows<T: Send>(
        &self,
        out: &mut [T],
        stride: usize,
        f: impl Fn(usize, &mut [T]) -> Result<(), VisionError> + Sync,
    ) -> Result<(), VisionError> {
        let failure = std::sync::Mutex::new(None);
        self.for_rows(out, stride, |first, rows| {
            if let Err(error) = f(first, rows) {
                failure.lock().unwrap().get_or_insert(error);
            }
        });
        failure.into_inner().unwrap().map_or(Ok(()), Err)
    }

    /// Run `f` on disjoint ranges of complete output rows. At most one job per
    /// helper may be in flight. All borrowed data returns to the lead before
    /// this call returns, even if a helper or the lead's own closure panics.
    pub(super) fn for_rows<T: Send>(
        &self,
        out: &mut [T],
        stride: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        self.for_rows_grain(out, stride, 1, f);
    }

    /// Like `for_rows`, but skip helpers when the row grain is too small
    /// to amortize a dispatch and join. `min_rows` sets the target grain;
    /// the final chunk can be smaller.
    pub(super) fn for_rows_grain<T: Send>(
        &self,
        out: &mut [T],
        stride: usize,
        min_rows: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        assert!(stride > 0 && min_rows > 0 && out.len().is_multiple_of(stride));
        let rows = out.len() / stride;
        if rows == 0 {
            return;
        }
        let participants = (rows / min_rows).clamp(1, self.inboxes.len() + 1);
        if participants == 1 {
            f(0, out);
            return;
        }
        let chunk_rows = rows.div_ceil(participants);
        let mut chunks = out.chunks_mut(chunk_rows * stride);
        let lead = chunks.next().unwrap();
        let f = &f;
        let mut pending = Pending(Vec::with_capacity(self.inboxes.len()));
        for (i, (chunk, worker)) in chunks.zip(&self.inboxes).enumerate() {
            let first = (i + 1) * chunk_rows;
            let (done, result) = mpsc::sync_channel(1);
            let work: Work<'_> = Box::new(move || f(first, chunk));
            // SAFETY: distinct chunks are owned by each dispatched closure and
            // `f` is Sync. A successful send is immediately registered with the
            // unwind guard (preallocated). Every helper drops its closure before
            // signalling, and Pending waits on all handed-off jobs on every exit.
            let work = unsafe { std::mem::transmute::<Work<'_>, Work<'static>>(work) };
            if worker.send(Kernel { work, done }).is_err() {
                panic!("vision helper stopped");
            }
            pending.0.push(result);
        }
        let local = catch_unwind(AssertUnwindSafe(|| f(0, lead))).err();
        let remote_failed = pending.join();
        if let Some(panic) = local {
            resume_unwind(panic);
        }
        assert!(!remote_failed, "vision helper failed");
    }
}

struct Pending(Vec<mpsc::Receiver<bool>>);

impl Pending {
    fn join(&mut self) -> bool {
        let mut failed = false;
        for done in self.0.drain(..) {
            // A disconnected helper has already dropped the Kernel.
            failed |= done.recv().unwrap_or(true);
        }
        failed
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.inboxes.clear();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn cores() -> Vec<usize> {
        // SAFETY: the kernel writes exactly this initialized cpu_set_t.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set),
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&i| libc::CPU_ISSET(i, &set))
                .collect()
        }
    }

    #[test]
    fn expired_ticket_cancels_without_publishing_a_ready_result() {
        let cancel = Arc::new(CancelToken::new());
        let (reply, result) = mpsc::sync_channel(1);
        reply
            .send(Err(VisionError::Image("a ready result")))
            .unwrap();
        let ticket = Ticket {
            cancel: Arc::clone(&cancel),
            result,
        };
        assert!(matches!(
            ticket.wait_until(Some(Instant::now())),
            Err(VisionError::Cancelled)
        ));
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn workers_join_after_a_kernel_panics_and_handle_the_next_kernel() {
        let available = cores();
        let team = Team::start(&available[..available.len().min(2)]).unwrap();
        let mut out = [0; 14];
        let fail = catch_unwind(AssertUnwindSafe(|| {
            team.for_rows(&mut out, 2, |first, rows| {
                if first == 0 {
                    panic!("injected lead panic");
                }
                rows.fill(2);
            })
        }));
        assert!(fail.is_err());
        assert_eq!(*out.last().unwrap(), 2);
        team.for_rows(&mut out, 2, |first, rows| {
            for (i, pair) in rows.chunks_mut(2).enumerate() {
                pair.fill(first + i);
            }
        });
        assert_eq!(out, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]);
        assert!(
            catch_unwind(AssertUnwindSafe(|| team.for_rows(
                &mut out,
                2,
                |first, _| {
                    if first != 0 {
                        panic!("injected helper panic");
                    }
                }
            )))
            .is_err()
        );
        team.for_rows(&mut out, 2, |_, rows| rows.fill(0));
        assert_eq!(out, [0; 14]);
    }

    #[test]
    fn row_grain_keeps_small_jobs_on_lead_and_covers_large_jobs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let available = cores();
        let team = Team::start(&available[..available.len().min(2)]).unwrap();
        let calls = AtomicUsize::new(0);
        let visit = |first, rows: &mut [usize]| {
            calls.fetch_add(1, Ordering::Relaxed);
            for (i, row) in rows.chunks_exact_mut(2).enumerate() {
                row.fill(first + i + 1);
            }
        };
        let mut small = [0; 10];
        team.for_rows_grain(&mut small, 2, 3, visit);
        assert_eq!(small, [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
        assert_eq!(calls.swap(0, Ordering::Relaxed), 1);

        let mut large = [0; 16];
        team.for_rows_grain(&mut large, 2, 3, visit);
        assert_eq!(large, [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn cpu_list_accepts_linux_ranges() {
        for cpu in [1, 4, 5, 6, 12] {
            assert!(in_cpu_list("1,4-6,12\n", cpu));
        }
        assert!(!in_cpu_list("1,4-6,12\n", 7));
    }

    #[test]
    fn bounded_queue_reports_full_and_cancelled_job_does_not_start() {
        let core = cores()[0];
        let started = Arc::new(Barrier::new(2));
        let unblock = Arc::new(Barrier::new(2));
        let s = Arc::clone(&started);
        let u = Arc::clone(&unblock);
        let pool = Pool::start(
            PoolConfig {
                threads: 1,
                cores: vec![core],
                decode_cores: vec![],
                queue_depth: 1,
            },
            move || {
                Ok(move |_: &Team, job: &Job, _: &CancelToken| {
                    assert_eq!(job.image[0], 1, "cancelled queued work ran");
                    // SAFETY: CPU/policy queries have no pointers or side effects.
                    assert_eq!(unsafe { libc::sched_getcpu() } as usize, core);
                    s.wait();
                    u.wait();
                    let p = super::super::plan(&job.image, job.width, job.height, job.limits)?;
                    Ok(Embedding {
                        key: p.key,
                        grid: p.grid,
                        values: vec![],
                    })
                })
            },
        )
        .unwrap();
        let caps = Limits {
            min_tokens: 1,
            max_tokens: 1,
        };
        let active = pool.submit(vec![1; 32 * 32 * 3], 32, 32, caps).unwrap();
        started.wait();
        let pending = pool.submit(vec![2; 32 * 32 * 3], 32, 32, caps).unwrap();
        let excess = pool.submit(vec![3; 32 * 32 * 3], 32, 32, caps);
        pending.cancel();
        unblock.wait();
        assert!(matches!(excess, Err(VisionError::QueueFull)));
        assert!(active.wait().is_ok());
        assert!(matches!(pending.wait(), Err(VisionError::Cancelled)));
    }
}
