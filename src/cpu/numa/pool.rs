//! Persistent affinity-pinned worker pool for row-parallel CPU work.
//!
//! `Pool::new(&[usize])` starts one OS thread per granted CPU and pins worker
//! `i` to `cpus[i]`. A job therefore streams its rows on the node that owns
//! them, and no later migration can move it elsewhere. One worker owns one
//! queue, so `(worker, task)` names the exact thread that will run the task.
//!
//! Jobs are owned closures with owned results: `F: FnOnce() -> T + Send +
//! 'static` and `T: Send + 'static`. Nothing borrows the pool, so a job can
//! outlive the call that submitted it, and a [`Batch`] keeps its own state
//! alive until it is joined or dropped. There is no lifetime erasure and no
//! global dispatch state; a pool's only shared state is its own queues.
//!
//! Results come back in submission order, never completion order. A job that
//! panics is caught inside its worker: the rest of the batch still runs and is
//! joined before `PoolError::Panicked` is returned, and the pool stays usable.
//! Dropping a [`Batch`] waits for every job it submitted and discards the
//! values; dropping a [`Pool`] closes the queues and joins every worker.
//!
//! The pool splits work only by the entries the caller submits. It never
//! changes accumulation inside a job, so a caller that keeps row math inside
//! one job keeps its numerical order.
//!
//! Platform: pinning needs `sched_setaffinity(2)`. On other targets
//! construction fails with [`PoolError::Unsupported`] so the executor can take
//! a serial path instead of silently running unpinned.

use std::{
    cell::Cell,
    collections::VecDeque,
    fmt, io,
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
};

#[cfg(target_os = "linux")]
use std::mem::size_of_val;

/// One queued unit of work. The batch state it finishes into is generic; that
/// detail is captured inside the boxed closure, never erased by a cast.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// A pool that cannot be built, or a batch that could not return its results.
#[derive(Debug)]
pub enum PoolError {
    /// No worker was requested; a pool without a CPU has nothing to run on.
    NoCpus,
    /// This target has no per-thread CPU pinning. Linux cannot reach it.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    Unsupported,
    /// Reading the process's runnable CPU mask failed.
    AffinityRead { source: io::Error },
    /// A requested CPU is outside the mask the caller's process may run on.
    CpuOutsideMask { cpu: usize, allowed: Vec<usize> },
    /// `sched_setaffinity` refused the worker's single-CPU mask.
    Bind { cpu: usize, source: io::Error },
    /// The bind was accepted but the worker's mask is not exactly `cpu`.
    NotPinned { cpu: usize, observed: Vec<usize> },
    /// The worker thread for `cpu` could not be created.
    Spawn { cpu: usize, source: io::Error },
    /// A task named a worker the pool does not have.
    NoSuchWorker { worker: usize, workers: usize },
    /// The lowest-indexed task of the batch panicked.
    Panicked { task: usize },
    /// A task returned no value without panicking.
    Incomplete { task: usize },
    /// A job tried to submit to the pool whose worker is running it.
    Reentrant,
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCpus => f.write_str("CPU pool requires at least one granted CPU"),
            Self::Unsupported => f.write_str("CPU pool pinning needs Linux sched_setaffinity"),
            Self::AffinityRead { source } => {
                write!(f, "reading the process CPU mask failed: {source}")
            }
            Self::CpuOutsideMask { cpu, allowed } => write!(
                f,
                "CPU {cpu} is outside the mask of this process {allowed:?}; \
                 sched_setaffinity alone would widen a pinned caller out of its cores"
            ),
            Self::Bind { cpu, source } => {
                write!(f, "pinning a worker to CPU {cpu} failed: {source}")
            }
            Self::NotPinned { cpu, observed } => {
                write!(f, "worker asked for CPU {cpu} but its mask is {observed:?}")
            }
            Self::Spawn { cpu, source } => {
                write!(f, "spawning the worker for CPU {cpu} failed: {source}")
            }
            Self::NoSuchWorker { worker, workers } => {
                write!(f, "task names worker {worker} but the pool has {workers}")
            }
            Self::Panicked { task } => write!(
                f,
                "pool task {task} panicked after every other task of its batch was joined"
            ),
            Self::Incomplete { task } => write!(f, "pool task {task} returned no result"),
            Self::Reentrant => f.write_str("a pool job cannot submit to its own pool"),
        }
    }
}

impl std::error::Error for PoolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AffinityRead { source }
            | Self::Bind { source, .. }
            | Self::Spawn { source, .. } => Some(source),
            _ => None,
        }
    }
}

thread_local! {
    /// Identity of the pool whose worker is running this thread, if any. A
    /// job may submit to a different pool; only its own pool would deadlock.
    static WORKER: Cell<Option<usize>> = const { Cell::new(None) };
}

/// The CPUs this process may run on, ascending. A pool can only pin to these;
/// callers should derive their worker list from this mask rather than assume a
/// numbering, and a container cpuset can change it between processes.
pub fn allowed_cpus() -> Result<Vec<usize>, PoolError> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: an all-zero cpu_set_t is the empty mask; the call writes at
        // most the advertised extent and reports failure by return code.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let read = unsafe { libc::sched_getaffinity(0, size_of_val(&set), &mut set) };
        if read != 0 {
            return Err(PoolError::AffinityRead {
                source: io::Error::last_os_error(),
            });
        }
        Ok((0..libc::CPU_SETSIZE as usize)
            // SAFETY: `cpu` is below CPU_SETSIZE, the mask's advertised extent.
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .collect())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(PoolError::Unsupported)
    }
}

/// Pin the calling thread to exactly `cpu`, then read the mask back: a cgroup
/// or container restriction can turn an accepted request into a smaller one,
/// and a silently unpinned worker would break the homing contract.
#[cfg(target_os = "linux")]
fn pin_self(cpu: usize) -> Result<(), PoolError> {
    if cpu >= libc::CPU_SETSIZE as usize {
        return Err(PoolError::NotPinned {
            cpu,
            observed: allowed_cpus()?,
        });
    }
    // SAFETY: an all-zero cpu_set_t is the empty mask and `cpu` was range
    // checked above, so CPU_SET stays inside the mask's extent.
    let mut requested: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `requested` is a live, exclusively borrowed mask of the size the
    // kernel expects, and `cpu` is a valid bit index.
    let (set, sized) = unsafe {
        libc::CPU_SET(cpu, &mut requested);
        (&requested, size_of_val(&requested) as libc::size_t)
    };
    // SAFETY: pid 0 pins the calling thread; `set` is a live mask of `sized`
    // bytes and the kernel only reads it.
    let bound = unsafe { libc::sched_setaffinity(0, sized, set) };
    if bound != 0 {
        return Err(PoolError::Bind {
            cpu,
            source: io::Error::last_os_error(),
        });
    }
    let observed = allowed_cpus()?;
    if observed.len() != 1 || observed[0] != cpu {
        return Err(PoolError::NotPinned { cpu, observed });
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn pin_self(_cpu: usize) -> Result<(), PoolError> {
    Err(PoolError::Unsupported)
}

struct Queues {
    /// One queue per worker: index `i` is served only by the thread pinned to
    /// `cpus[i]`, so a task index is a placement, not a hint.
    jobs: Vec<VecDeque<Job>>,
    closing: bool,
}

struct Shared {
    queues: Mutex<Queues>,
    /// One per worker, waited on with `queues`; a submit wakes only its target.
    ready: Vec<Condvar>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queues> {
        // A job runs outside this lock and catches its own panic, so the only
        // way to poison it is a panic in this module's bookkeeping. Recover
        // instead of failing every later batch.
        self.queues.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Refuse new work and wake every worker so it can exit.
    fn close(&self) {
        self.lock().closing = true;
        for ready in &self.ready {
            ready.notify_all();
        }
    }
}

/// Serve one queue until the pool closes and that queue is empty.
fn serve(shared: &Shared, index: usize, identity: usize) {
    WORKER.with(|worker| worker.set(Some(identity)));
    loop {
        let job = {
            let mut queues = shared.lock();
            loop {
                // Queued work wins over shutdown: a batch submitted before the
                // pool was dropped still runs and is joined by its owner.
                if let Some(job) = queues.jobs[index].pop_front() {
                    break Some(job);
                }
                if queues.closing {
                    break None;
                }
                queues = shared.ready[index]
                    .wait(queues)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        match job {
            Some(job) => job(),
            None => return,
        }
    }
}

struct Slots<T> {
    results: Vec<Option<T>>,
    remaining: usize,
    /// Lowest submission index that panicked; deterministic across runs.
    panicked: Option<usize>,
}

struct BatchShared<T> {
    slots: Mutex<Slots<T>>,
    done: Condvar,
}

impl<T> BatchShared<T> {
    fn lock(&self) -> MutexGuard<'_, Slots<T>> {
        // Jobs write their slot outside any lock they keep and are caught
        // before reporting, so poisoning here has no inconsistent state to
        // publish.
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record one finished job. Writing the slot and decrementing `remaining`
    /// happen under the same lock, so an empty `remaining` implies every slot
    /// of a non-panicking batch is filled.
    fn finish(&self, task: usize, outcome: thread::Result<T>) {
        let mut slots = self.lock();
        match outcome {
            Ok(value) => slots.results[task] = Some(value),
            Err(_) => slots.panicked = Some(slots.panicked.map_or(task, |seen| seen.min(task))),
        }
        slots.remaining -= 1;
        drop(slots);
        self.done.notify_all();
    }

    /// Block until every job of the batch has reported, then take the slots.
    fn take(&self) -> (Vec<Option<T>>, Option<usize>) {
        let mut slots = self.lock();
        while slots.remaining != 0 {
            slots = self
                .done
                .wait(slots)
                .unwrap_or_else(PoisonError::into_inner);
        }
        (std::mem::take(&mut slots.results), slots.panicked)
    }
}

/// Jobs one pool accepted and has not yet drained.
///
/// A batch owns the results and every piece of state needed to collect them,
/// so several pools can be given work before any of them is joined. Joining
/// one batch never delays another, and dropping the handle still waits.
pub struct Batch<T> {
    shared: Arc<BatchShared<T>>,
    drained: bool,
}

impl<T> Batch<T> {
    /// Wait for every submitted job and return the results in submission
    /// order. A panicking job is reported only after the whole batch has been
    /// joined, so no job is left running behind the caller.
    pub fn join(mut self) -> Result<Vec<T>, PoolError> {
        let (results, panicked) = self.drain();
        if let Some(task) = panicked {
            return Err(PoolError::Panicked { task });
        }
        results
            .into_iter()
            .enumerate()
            .map(|(task, slot)| slot.ok_or(PoolError::Incomplete { task }))
            .collect()
    }

    fn drain(&mut self) -> (Vec<Option<T>>, Option<usize>) {
        self.drained = true;
        self.shared.take()
    }
}

impl<T> Drop for Batch<T> {
    fn drop(&mut self) {
        if !self.drained {
            // Deleting the handle must not leave jobs writing into state the
            // caller thinks is gone; discard the values, keep the join.
            let _ = self.drain();
        }
    }
}

/// Persistent pool of affinity-pinned workers, one per granted CPU.
pub struct Pool {
    shared: Arc<Shared>,
    /// The pool's own `Shared` address: distinguishes "my worker" from a
    /// worker of another pool without a global registry.
    identity: usize,
    workers: Vec<thread::JoinHandle<()>>,
}

impl Pool {
    /// Start and pin one worker per entry of `cpus`, in that order.
    ///
    /// Every worker reports its own bind before this returns, so a CPU this
    /// process cannot use is an error here instead of a job on the wrong node
    /// later. No pool is published on failure: the workers that already
    /// started are closed and joined first.
    pub fn new(cpus: &[usize]) -> Result<Self, PoolError> {
        if cpus.is_empty() {
            return Err(PoolError::NoCpus);
        }
        // `sched_setaffinity` treats a process's current mask as a hint, not a
        // ceiling: it widens up to the cgroup cpuset, so a worker asked for a
        // CPU outside the caller's mask would still bind and silently escape
        // the cores the caller was given. Check the caller's own mask first.
        let allowed = allowed_cpus()?;
        if let Some(&cpu) = cpus.iter().find(|cpu| !allowed.contains(cpu)) {
            return Err(PoolError::CpuOutsideMask { cpu, allowed });
        }
        let shared = Arc::new(Shared {
            queues: Mutex::new(Queues {
                jobs: cpus.iter().map(|_| VecDeque::new()).collect(),
                closing: false,
            }),
            ready: cpus.iter().map(|_| Condvar::new()).collect(),
        });
        let identity = Arc::as_ptr(&shared) as usize;
        let (report, reports) = mpsc::channel();
        let mut workers = Vec::with_capacity(cpus.len());
        for (index, &cpu) in cpus.iter().enumerate() {
            let spawned = thread::Builder::new()
                .name(format!("numa-cpu{cpu}"))
                .spawn({
                    let shared = Arc::clone(&shared);
                    let report = report.clone();
                    move || {
                        let bound = pin_self(cpu);
                        let pinned = bound.is_ok();
                        let _ = report.send(bound);
                        if pinned {
                            serve(&shared, index, identity);
                        }
                    }
                });
            match spawned {
                Ok(worker) => workers.push(worker),
                Err(source) => {
                    // Drop the last sender so the receiver is not held open by
                    // this frame, then stop the workers this call did start.
                    drop(report);
                    shared.close();
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(PoolError::Spawn { cpu, source });
                }
            }
        }
        drop(report);
        let mut failure = None;
        for _ in cpus {
            match reports.recv() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => failure = failure.or(Some(error)),
                Err(_) => unreachable!(
                    "each spawned worker sends its bind result before it waits for a job"
                ),
            }
        }
        match failure {
            None => Ok(Self {
                shared,
                identity,
                workers,
            }),
            Some(error) => {
                shared.close();
                for worker in workers {
                    let _ = worker.join();
                }
                Err(error)
            }
        }
    }

    /// Number of pinned workers, one per granted CPU.
    // Crate-internal type: `Pool::new` already refuses an empty CPU list, so a
    // companion `is_empty` would only ever answer `false`.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    /// Submit one job per `(worker, task)` entry and return the results in
    /// submission order.
    ///
    /// Entry `i` runs on worker `i` of the tasks vector, not on the first idle
    /// thread: the number selects the pinned CPU. A batch is validated before
    /// anything is submitted, so an out-of-range worker runs no job at all.
    pub fn run_indexed<T, F>(&self, tasks: Vec<(usize, F)>) -> Result<Vec<T>, PoolError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.begin(tasks)?.join()
    }

    /// Submit a batch without waiting for it, so work can be enqueued on every
    /// pool a caller will use before any of them is joined.
    ///
    /// A job that calls `begin` or `run_indexed` on the pool running it would
    /// wait on work that its own thread must execute; that is refused here
    /// with [`PoolError::Reentrant`] instead of deadlocking.
    pub fn begin<T, F>(&self, tasks: Vec<(usize, F)>) -> Result<Batch<T>, PoolError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        if WORKER.with(Cell::get) == Some(self.identity) {
            return Err(PoolError::Reentrant);
        }
        if let Some(worker) = tasks
            .iter()
            .map(|(worker, _)| *worker)
            .find(|&w| w >= self.len())
        {
            return Err(PoolError::NoSuchWorker {
                worker,
                workers: self.len(),
            });
        }
        let shared = Arc::new(BatchShared {
            slots: Mutex::new(Slots {
                results: (0..tasks.len()).map(|_| None).collect(),
                remaining: tasks.len(),
                panicked: None,
            }),
            done: Condvar::new(),
        });
        let mut queues = self.shared.lock();
        for (task, (worker, job)) in tasks.into_iter().enumerate() {
            let shared = Arc::clone(&shared);
            queues.jobs[worker].push_back(Box::new(move || {
                // The closure is `FnOnce`, so its captures move in and are
                // dropped by the unwind path normally; no pool invariant is
                // visible to a panicking job.
                let outcome = panic::catch_unwind(AssertUnwindSafe(job));
                shared.finish(task, outcome);
            }));
            self.shared.ready[worker].notify_one();
        }
        Ok(Batch {
            shared,
            drained: false,
        })
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.close();
        for worker in self.workers.drain(..) {
            // Jobs catch their own panics and a worker exits only once its
            // queue is empty, so this waits for the drain, not for the work.
            let _ = worker.join();
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::{
        sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    use super::{Pool, PoolError, allowed_cpus};

    /// CPU this thread runs on now, if the kernel reports one.
    fn current_cpu() -> Option<usize> {
        // SAFETY: sched_getcpu takes no arguments and reports failure as -1.
        usize::try_from(unsafe { libc::sched_getcpu() }).ok()
    }

    /// Up to `count` CPUs the process may use, ascending.
    fn cpus(count: usize) -> Vec<usize> {
        let mut granted = allowed_cpus().expect("process CPU mask");
        assert!(!granted.is_empty(), "a test process needs one CPU");
        granted.truncate(count);
        granted
    }

    /// Run a scenario off the test thread so a lost wake-up fails the test
    /// instead of hanging the suite.
    fn bounded(name: &str, body: impl FnOnce() + Send + 'static) {
        let (finished, waiting) = mpsc::channel();
        thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
            let _ = finished.send(outcome);
        });
        match waiting.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(_)) => panic!("{name}: scenario failed on its own thread"),
            Err(_) => panic!("{name}: pool did not drain within 30 s"),
        }
    }

    #[test]
    fn refuses_an_empty_cpu_list() {
        assert!(matches!(Pool::new(&[]), Err(PoolError::NoCpus)));
    }

    #[test]
    fn refuses_a_cpu_outside_the_callers_mask() {
        let granted = allowed_cpus().expect("process CPU mask");
        let Some(cpu) = (0..libc::CPU_SETSIZE as usize).find(|cpu| !granted.contains(cpu)) else {
            // This container may run on every CPU in the mask's extent.
            return;
        };
        match Pool::new(&[cpu]) {
            // `sched_setaffinity` would have widened this process out of its
            // granted cores; the pool refuses before any worker starts.
            Err(PoolError::CpuOutsideMask {
                cpu: reported,
                allowed,
            }) => {
                assert_eq!(reported, cpu);
                assert_eq!(allowed, granted);
            }
            Ok(_) => panic!("pool accepted CPU {cpu} outside {granted:?}"),
            Err(other) => panic!("unexpected refusal for CPU {cpu}: {other}"),
        }
    }

    #[test]
    fn runs_each_job_on_the_worker_it_names_and_orders_results() {
        let granted = cpus(4);
        let pool = Pool::new(&granted).expect("pin granted CPUs");
        assert_eq!(pool.len(), granted.len());
        let tasks: Vec<(usize, _)> = (0..granted.len())
            .map(|worker| (worker, move || (worker, current_cpu())))
            .collect();
        let results = pool.run_indexed(tasks).expect("drain one job per worker");
        assert_eq!(results.len(), granted.len());
        for (task, (worker, cpu)) in results.into_iter().enumerate() {
            assert_eq!(worker, task, "results follow submission order");
            assert_eq!(
                cpu,
                Some(granted[task]),
                "task {task} did not run on worker {task}"
            );
        }
    }

    #[test]
    fn a_busy_worker_does_not_run_another_workers_job() {
        let granted = cpus(2);
        if granted.len() < 2 {
            return;
        }
        bounded("worker routing", move || {
            let pool = Pool::new(&granted).expect("pin granted CPUs");
            let (zero_started, zero) = mpsc::channel::<()>();
            let (one_ran, one) = mpsc::channel::<()>();
            // The job holds only the receiver, so dropping this sender is what
            // releases it: a job that blocked its own queue would hang here.
            let (release, go) = mpsc::channel::<()>();
            let tasks: Vec<(usize, Box<dyn FnOnce() + Send>)> = vec![
                (
                    0,
                    Box::new(move || {
                        let _ = zero_started.send(());
                        let _ = go.recv();
                    }),
                ),
                (
                    1,
                    Box::new(move || {
                        let _ = one_ran.send(());
                    }),
                ),
            ];
            let batch = pool.begin(tasks).expect("enqueue both jobs");
            zero.recv_timeout(Duration::from_secs(10))
                .expect("worker 0 runs the task that names it");
            one.recv_timeout(Duration::from_secs(10))
                .expect("worker 1 runs its own task while worker 0 is busy");
            drop(release);
            batch.join().expect("drain both jobs");
        });
    }

    #[test]
    fn drains_the_batch_before_reporting_a_panicked_job() {
        let granted = cpus(2);
        if granted.len() < 2 {
            return;
        }
        let pool = Pool::new(&granted).expect("pin granted CPUs");
        let ran = Arc::new(AtomicUsize::new(0));
        let first = Arc::clone(&ran);
        let last = Arc::clone(&ran);
        let tasks: Vec<(usize, Box<dyn FnOnce() -> u32 + Send>)> = vec![
            (
                0,
                Box::new(move || {
                    first.fetch_add(1, Ordering::SeqCst);
                    1
                }),
            ),
            (1, Box::new(|| panic!("intentional job failure"))),
            (
                granted.len() - 1,
                Box::new(move || {
                    last.fetch_add(1, Ordering::SeqCst);
                    3
                }),
            ),
        ];
        match pool.run_indexed(tasks) {
            Err(PoolError::Panicked { task }) => assert_eq!(task, 1),
            Ok(values) => panic!("a panicking job returned {values:?}"),
            Err(other) => panic!("unexpected batch error: {other}"),
        }
        assert_eq!(
            ran.load(Ordering::SeqCst),
            2,
            "the other jobs of the batch still ran"
        );
        assert_eq!(
            pool.run_indexed(vec![(0, || 7u32)]).expect("pool survives"),
            [7],
            "a panic in one batch does not retire the pool"
        );
    }

    #[test]
    fn refuses_a_worker_index_the_pool_does_not_have() {
        let granted = cpus(2);
        let pool = Pool::new(&granted).expect("pin granted CPUs");
        let ran = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&ran);
        let tasks = vec![(pool.len(), move || {
            counter.fetch_add(1, Ordering::SeqCst);
        })];
        match pool.run_indexed(tasks) {
            Err(PoolError::NoSuchWorker { worker, workers }) => {
                assert_eq!(worker, pool.len());
                assert_eq!(workers, pool.len());
            }
            Ok(_) => panic!("an out-of-range worker index ran"),
            Err(other) => panic!("unexpected refusal: {other}"),
        }
        assert_eq!(
            ran.load(Ordering::SeqCst),
            0,
            "an invalid batch submits nothing"
        );
    }

    #[test]
    fn dropping_an_unjoined_batch_waits_for_every_job() {
        let granted = cpus(2);
        let pool = Pool::new(&granted).expect("pin granted CPUs");
        let done = Arc::new(AtomicUsize::new(0));
        let tasks: Vec<(usize, Box<dyn FnOnce() + Send>)> = (0..8)
            .map(|task| {
                let done = Arc::clone(&done);
                let job: Box<dyn FnOnce() + Send> = Box::new(move || {
                    done.fetch_add(1, Ordering::SeqCst);
                });
                (task % granted.len(), job)
            })
            .collect();
        drop(pool.begin(tasks).expect("enqueue"));
        assert_eq!(
            done.load(Ordering::SeqCst),
            8,
            "dropping a batch drains instead of abandoning its jobs"
        );
    }

    #[test]
    fn dropping_a_pool_stops_and_replaces_its_workers() {
        let granted = cpus(2);
        for round in 0..4u32 {
            let pool = Pool::new(&granted).expect("pin granted CPUs");
            assert_eq!(
                pool.run_indexed(vec![(0, move || round)]).expect("run"),
                [round]
            );
            drop(pool);
        }
    }

    #[test]
    fn batches_on_two_pools_can_be_enqueued_before_either_is_joined() {
        let granted = cpus(2);
        if granted.len() < 2 {
            return;
        }
        bounded("two pools", move || {
            let first = Pool::new(&granted[..1]).expect("pin first node");
            let second = Pool::new(&granted[1..]).expect("pin second node");
            // Each job waits for the other. Submitting must not wait, or the
            // barrier is never reached and this scenario times out.
            let gate = Arc::new(Barrier::new(2));
            let left = first
                .begin(vec![(0, {
                    let gate = Arc::clone(&gate);
                    move || gate.wait()
                })])
                .expect("enqueue first node");
            let right = second
                .begin(vec![(0, {
                    let gate = Arc::clone(&gate);
                    move || gate.wait()
                })])
                .expect("enqueue second node");
            left.join().expect("drain first node");
            right.join().expect("drain second node");
        });
    }

    #[test]
    fn a_job_cannot_submit_to_its_own_pool_but_may_use_another() {
        let granted = cpus(2);
        bounded("nested submission", move || {
            let own = Arc::new(Pool::new(&granted).expect("pin granted CPUs"));
            let elsewhere = if granted.len() > 1 {
                Some(Pool::new(&granted[1..]).expect("pin second CPU"))
            } else {
                None
            };
            let nested = Arc::clone(&own);
            let values = own
                .run_indexed(vec![(0, move || {
                    let inner = nested.run_indexed(vec![(0, || 0u32)]);
                    let cross = elsewhere.map(|pool| pool.run_indexed(vec![(0, || 1u32)]));
                    (inner, cross)
                })])
                .expect("outer batch");
            assert!(
                matches!(values[0].0, Err(PoolError::Reentrant)),
                "a job's own pool is refused before it enqueues"
            );
            if let Some(cross) = &values[0].1 {
                assert_eq!(
                    cross.as_ref().ok().map(Vec::as_slice),
                    Some([1u32].as_slice())
                );
            }
        });
    }
}
