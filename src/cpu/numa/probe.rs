//! DEV-01: one bounded, placement-verified read-bandwidth experiment per node
//! pair.
//!
//! Each cell asks every CPU of one node to stream a private buffer that was
//! bound to another node, and reports the aggregate rate only if the kernel
//! confirms that the pages really are where they were asked to be. A refused
//! `mbind`, a refused affinity change, a failed placement query or a page on the
//! wrong node makes the cell unavailable with its errno: no number is published
//! for a placement that could not be established.
//!
//! The figure is a bounded, buffer-sized streaming read on this host at this
//! moment, not a STREAM score. Prefetching and the shared interconnect let a
//! remote read exceed what the channel count alone suggests.

use std::{
    fmt,
    hint::black_box,
    io,
    time::{Duration, Instant},
};

use super::topology::{MemNode, Topology};

/// Rounds down the caller's byte bound and up to one page per reading CPU, so
/// every stripe is measurable and no stripe is empty.
const MIN_PAGE: usize = 4096;
const MPOL_BIND: libc::c_int = 2;

/// Bound of one cell's experiment. Every field caps work: a cell runs at most
/// `max_passes` passes over at most `max_bytes` before `target` expires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Wall-clock horizon per cell. At least one pass always runs.
    pub target: Duration,
    /// Buffer bound for one cell, rounded down to whole pages.
    pub max_bytes: usize,
    /// Cap on passes per reading thread, whatever the deadline allows.
    pub max_passes: u32,
}

impl Default for Limits {
    fn default() -> Self {
        // Larger than any last-level cache on this class of host, so a local
        // cell measures DRAM rather than cache, and small enough to allocate
        // one at a time inside the grant budget.
        Self {
            target: Duration::from_secs(1),
            max_bytes: 128 << 20,
            max_passes: 4096,
        }
    }
}

impl Limits {
    fn buffer_bytes(&self, threads: usize) -> usize {
        let page = page_size();
        let rounded = self.max_bytes / page * page;
        rounded.max(page * threads.max(1))
    }
}

/// Whether the buffer the cell measured was where the cell asked for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// `move_pages` reported every page on the target node.
    Verified,
    /// The host has one memory node, so there is nothing to bind or verify.
    Trivial,
}

/// Why a cell has no bandwidth figure. The errno is the kernel's answer, not an
/// interpretation of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unavailable {
    /// The node has no CPU in this process's effective affinity.
    NoCpus,
    Affinity {
        errno: i32,
    },
    Allocation {
        errno: i32,
    },
    /// `mbind` refused the policy. This is not evidence about the fabric.
    Bind {
        errno: i32,
    },
    /// The placement query failed, so residency is unknown.
    Query {
        errno: i32,
    },
    /// The binding was accepted but `elsewhere` of `pages` pages are not on the
    /// target node; the sample would not describe a remote or local read.
    Misfit {
        elsewhere: usize,
        pages: usize,
    },
}

impl fmt::Display for Unavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCpus => f.write_str("no CPU in this process's affinity"),
            Self::Affinity { errno } => {
                write!(f, "affinity refused (errno {errno}: {})", describe(*errno))
            }
            Self::Allocation { errno } => {
                write!(f, "allocation failed (errno {errno}: {})", describe(*errno))
            }
            Self::Bind { errno } => write!(
                f,
                "memory binding refused (errno {errno}: {})",
                describe(*errno)
            ),
            Self::Query { errno } => write!(
                f,
                "placement query failed (errno {errno}: {})",
                describe(*errno)
            ),
            Self::Misfit { elsewhere, pages } => write!(
                f,
                "bound but {elsewhere} of {pages} pages are not on the target node"
            ),
        }
    }
}

fn describe(errno: i32) -> String {
    io::Error::from_raw_os_error(errno).to_string()
}

/// One measured cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Aggregate decimal GB/s over the whole buffer.
    pub gbs: f64,
    /// Bytes read across every reading CPU.
    pub bytes: u64,
    /// Wall clock from the first thread's start to the last join.
    pub elapsed: Duration,
    pub threads: usize,
    pub placement: Placement,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    /// Node whose CPUs read.
    pub from: usize,
    /// Node the buffer was bound to.
    pub to: usize,
    pub sample: Result<Sample, Unavailable>,
}

/// `B[i][j]` for every discovered node pair, row-major over `nodes`.
#[derive(Debug, Clone, PartialEq)]
pub struct Bandwidth {
    pub nodes: Vec<usize>,
    pub cells: Vec<Cell>,
}

impl Bandwidth {
    pub fn cell(&self, from: usize, to: usize) -> Option<&Cell> {
        let row = self.nodes.iter().position(|node| *node == from)?;
        let column = self.nodes.iter().position(|node| *node == to)?;
        self.cells.get(row * self.nodes.len() + column)
    }

    pub fn measured(&self) -> impl Iterator<Item = &Cell> {
        self.cells.iter().filter(|cell| cell.sample.is_ok())
    }
}

impl fmt::Display for Bandwidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "nodes={:?}", self.nodes)?;
        for (index, cell) in self.cells.iter().enumerate() {
            if index != 0 {
                writeln!(f)?;
            }
            write!(f, "{} -> {}: ", cell.from, cell.to)?;
            match &cell.sample {
                Ok(sample) => {
                    let placement = match sample.placement {
                        Placement::Verified => "verified",
                        Placement::Trivial => "single node",
                    };
                    write!(
                        f,
                        "{:.1} GB/s, {placement}, {} threads, {:.1} MiB in {:.3} ms",
                        sample.gbs,
                        sample.threads,
                        sample.bytes as f64 / (1 << 20) as f64,
                        sample.elapsed.as_secs_f64() * 1e3,
                    )?;
                }
                Err(unavailable) => write!(f, "unavailable: {unavailable}")?,
            }
        }
        Ok(())
    }
}

/// The kernel operations one cell performs. Every failure carries its errno so
/// a refused policy is reported as refused.
pub trait Planes: Sync {
    /// Restrict the calling thread to `cpus`.
    fn pin(&self, cpus: &[usize]) -> Result<(), i32>;
    /// Bind `[base, base + len)` to `node`. The caller owns that live mapping.
    fn bind(&self, base: *mut u8, len: usize, node: usize) -> Result<(), i32>;
    /// Report the node of each page of `[base, base + len)`.
    fn page_nodes(&self, base: *const u8, len: usize) -> Result<Vec<i32>, i32>;
}

pub struct LivePlanes;

#[cfg(target_os = "linux")]
impl Planes for LivePlanes {
    fn pin(&self, cpus: &[usize]) -> Result<(), i32> {
        if cpus.is_empty() || cpus.len() > libc::CPU_SETSIZE as usize {
            return Err(libc::EINVAL);
        }
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &cpu in cpus {
            if cpu >= libc::CPU_SETSIZE as usize {
                return Err(libc::EINVAL);
            }
            // Safety: `set` is a full cpu_set_t and `cpu` is below CPU_SETSIZE.
            unsafe { libc::CPU_SET(cpu, &mut set) };
        }
        // Safety: `set` is initialized for its whole size and holds `cpus`.
        if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0
        {
            return Err(errno());
        }
        Ok(())
    }

    fn bind(&self, base: *mut u8, len: usize, node: usize) -> Result<(), i32> {
        if node >= MASK_WORDS * 64 || len == 0 {
            return Err(libc::EINVAL);
        }
        let mut mask = [0 as libc::c_ulong; MASK_WORDS];
        mask[node / 64] |= 1 << (node % 64);
        // Safety: `base` and `len` describe a live mapping owned by the caller,
        // page aligned by `mmap`, and `mask` holds MASK_WORDS live words.
        let result = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                base,
                len,
                MPOL_BIND,
                mask.as_mut_ptr(),
                MASK_WORDS * 64,
                0,
            )
        };
        if result != 0 {
            return Err(errno());
        }
        Ok(())
    }

    fn page_nodes(&self, base: *const u8, len: usize) -> Result<Vec<i32>, i32> {
        let page = page_size();
        let pages = len / page;
        if pages == 0 {
            return Err(libc::EINVAL);
        }
        let addresses = (0..pages)
            .map(|index| unsafe { base.add(index * page) } as *mut libc::c_void)
            .collect::<Vec<_>>();
        let mut status = vec![0 as libc::c_int; pages];
        // Safety: `addresses` holds `pages` live pointers into the caller's
        // mapping, `status` is the same length, and query mode passes no nodes.
        let result = unsafe {
            libc::syscall(
                libc::SYS_move_pages,
                0 as libc::pid_t,
                pages,
                addresses.as_ptr(),
                std::ptr::null::<libc::c_int>(),
                status.as_mut_ptr(),
                0,
            )
        };
        if result != 0 {
            return Err(errno());
        }
        Ok(status)
    }
}

#[cfg(not(target_os = "linux"))]
impl Planes for LivePlanes {
    fn pin(&self, _cpus: &[usize]) -> Result<(), i32> {
        Err(libc::ENOSYS)
    }

    fn bind(&self, _base: *mut u8, _len: usize, _node: usize) -> Result<(), i32> {
        Err(libc::ENOSYS)
    }

    fn page_nodes(&self, _base: *const u8, _len: usize) -> Result<Vec<i32>, i32> {
        Err(libc::ENOSYS)
    }
}

const MASK_WORDS: usize = 16;

fn errno() -> i32 {
    io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

fn page_size() -> usize {
    // Safety: sysconf has no preconditions; a non-positive answer is meaningless.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(page)
        .ok()
        .filter(|page| *page >= MIN_PAGE)
        .unwrap_or(MIN_PAGE)
}

/// Measure every node pair on this host within `limits`.
pub fn probe(topology: &Topology, limits: &Limits) -> Bandwidth {
    probe_with(topology, limits, &LivePlanes)
}

/// Measure with an explicit syscall implementation, so the orchestration can be
/// tested without a second node or a writable memory policy.
pub fn probe_with(topology: &Topology, limits: &Limits, planes: &dyn Planes) -> Bandwidth {
    let nodes = topology
        .nodes
        .iter()
        .map(|node| node.id)
        .collect::<Vec<_>>();
    // One node cannot be read remotely, so asking for a binding would test the
    // kernel's policy rather than the host's fabric.
    let single = nodes.len() == 1;
    let mut cells = Vec::with_capacity(nodes.len() * nodes.len());
    for &from in &nodes {
        for &to in &nodes {
            let sample = match topology.node(from) {
                Some(node) if node.executable() => run(node, to, single, limits, planes),
                _ => Err(Unavailable::NoCpus),
            };
            cells.push(Cell { from, to, sample });
        }
    }
    Bandwidth { nodes, cells }
}

fn run(
    node: &MemNode,
    to: usize,
    single: bool,
    limits: &Limits,
    planes: &dyn Planes,
) -> Result<Sample, Unavailable> {
    let threads = node.cpus.len();
    let len = limits.buffer_bytes(threads);
    let buffer = Buffer::new(len).map_err(|errno| Unavailable::Allocation { errno })?;
    let placement = if single {
        Placement::Trivial
    } else {
        planes
            .bind(buffer.base, len, to)
            .map_err(|errno| Unavailable::Bind { errno })?;
        Placement::Verified
    };
    // First touch happens after the binding, so each page faults on its home
    // node. Binding an already resident page does not move it, which is why the
    // query below is the only accepted evidence.
    buffer.touch();
    if !single {
        let statuses = planes
            .page_nodes(buffer.base.cast_const(), len)
            .map_err(|errno| Unavailable::Query { errno })?;
        let target = i32::try_from(to).map_err(|_| Unavailable::Query {
            errno: libc::EINVAL,
        })?;
        let elsewhere = statuses.iter().filter(|status| **status != target).count();
        if elsewhere != 0 {
            return Err(Unavailable::Misfit {
                elsewhere,
                pages: statuses.len(),
            });
        }
    }

    let start = Instant::now();
    let deadline = start + limits.target;
    let data = buffer.as_slice();
    let outcomes = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (index, &cpu) in node.cpus.iter().enumerate() {
            let stripe = &data[len * index / threads..len * (index + 1) / threads];
            handles.push(scope.spawn(move || {
                planes
                    .pin(&[cpu])
                    .map_err(|errno| Unavailable::Affinity { errno })?;
                Ok(stream(stripe, deadline, limits.max_passes))
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("reading thread panicked"))
            .collect::<Vec<_>>()
    });
    let elapsed = start.elapsed();
    let mut bytes = 0u64;
    for outcome in outcomes {
        bytes = bytes.saturating_add(outcome?);
    }
    Ok(Sample {
        gbs: gbs(bytes, elapsed),
        bytes,
        elapsed,
        threads,
        placement,
    })
}

/// One pass costs at least one read of every byte, whatever the optimizer does
/// with the sum, and the last byte is always included.
fn stream(data: &[u8], deadline: Instant, max_passes: u32) -> u64 {
    let max_passes = max_passes.max(1);
    let mut sum = 0u64;
    let mut passes = 0u32;
    loop {
        sum = sum.wrapping_add(pass(data));
        passes += 1;
        if passes >= max_passes || Instant::now() >= deadline {
            break;
        }
    }
    black_box(sum);
    passes as u64 * data.len() as u64
}

fn pass(data: &[u8]) -> u64 {
    let mut sum = 0u64;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        sum = sum.wrapping_add(u64::from_ne_bytes(
            chunk
                .try_into()
                .expect("chunks_exact(8) yields eight bytes"),
        ));
    }
    for &byte in chunks.remainder() {
        sum = sum.wrapping_add(u64::from(byte));
    }
    sum
}

/// A zero clock must not divide; the floor keeps the rate finite rather than
/// infinite, and no pass this module allows is that fast.
fn gbs(bytes: u64, elapsed: Duration) -> f64 {
    bytes as f64 / elapsed.as_secs_f64().max(1e-9) / 1e9
}

/// An anonymous mapping the probe can bind and touch. Owned here so a failed
/// cell still releases its memory.
struct Buffer {
    base: *mut u8,
    len: usize,
}

impl Buffer {
    fn new(len: usize) -> Result<Self, i32> {
        // Safety: a private anonymous mapping with no file and a positive
        // length; the result is checked for MAP_FAILED before use.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(errno());
        }
        Ok(Self {
            base: base.cast::<u8>(),
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // Safety: `base` covers `len` readable bytes owned by this mapping and
        // outlives the borrow.
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }

    /// Fault in every page once, so the measurement reads resident pages.
    fn touch(&self) {
        let base = self.base;
        // Safety: every written address is inside this live writable mapping.
        unsafe {
            for offset in (0..self.len).step_by(page_size()) {
                base.add(offset).write_volatile(1);
            }
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // Safety: this mapping came from `mmap` above and is released once.
        unsafe { libc::munmap(self.base.cast::<libc::c_void>(), self.len) };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::cpu::numa::topology::{MemNode, MemSet, Topology};

    #[derive(Debug, Default)]
    struct Calls {
        pins: Mutex<Vec<Vec<usize>>>,
        binds: Mutex<Vec<usize>>,
        queries: AtomicUsize,
    }

    struct Fake {
        pin: Result<(), i32>,
        bind: Result<(), i32>,
        query: Result<(), i32>,
        /// Pages the fake insists are on another node.
        misfit: usize,
        calls: Calls,
    }

    impl Default for Fake {
        fn default() -> Self {
            Self {
                pin: Ok(()),
                bind: Ok(()),
                query: Ok(()),
                misfit: 0,
                calls: Calls::default(),
            }
        }
    }

    impl Planes for Fake {
        fn pin(&self, cpus: &[usize]) -> Result<(), i32> {
            self.calls.pins.lock().unwrap().push(cpus.to_vec());
            self.pin
        }

        fn bind(&self, _base: *mut u8, _len: usize, node: usize) -> Result<(), i32> {
            self.calls.binds.lock().unwrap().push(node);
            self.bind
        }

        fn page_nodes(&self, _base: *const u8, len: usize) -> Result<Vec<i32>, i32> {
            self.calls.queries.fetch_add(1, Ordering::Relaxed);
            self.query?;
            let bound = *self.calls.binds.lock().unwrap().last().unwrap_or(&0);
            let pages = len / page_size();
            Ok((0..pages)
                .map(|index| {
                    if index < self.misfit {
                        i32::try_from(bound).unwrap_or(-1) + 1
                    } else {
                        i32::try_from(bound).unwrap_or(-1)
                    }
                })
                .collect())
        }
    }

    fn topology(nodes: &[(usize, &[usize], u64)]) -> Topology {
        Topology {
            cpu_model: "fixture".to_string(),
            kernel: "fixture".to_string(),
            memory_kib: 1024,
            affinity: nodes
                .iter()
                .flat_map(|(_, cpus, _)| cpus.iter())
                .copied()
                .collect(),
            mems: MemSet::Known(nodes.iter().map(|(id, _, _)| *id).collect()),
            nodes: nodes
                .iter()
                .map(|(id, cpus, memory_kib)| MemNode {
                    id: *id,
                    cpus: cpus.to_vec(),
                    cpus_online: cpus.len(),
                    memory_kib: *memory_kib,
                })
                .collect(),
            gpus: Vec::new(),
            gpu_note: None,
        }
    }

    fn limits() -> Limits {
        // One page per thread: the smallest experiment the module accepts.
        Limits {
            target: Duration::ZERO,
            max_bytes: 64 << 10,
            max_passes: 1,
        }
    }

    #[test]
    fn a_pass_reads_every_byte() {
        assert_eq!(pass(&[]), 0);
        assert_eq!(pass(&[1]), 1);
        // 8-byte words are native endian and the tail is folded in, so a byte
        // pattern that would be lost by a misaligned read still totals up.
        // Whole words are summed natively; the tail is folded in byte by byte,
        // so no byte of the buffer can be skipped.
        assert_eq!(pass(&[1; 24]), 3 * 0x0101_0101_0101_0101);
        assert_eq!(pass(&[1; 26]), 3 * 0x0101_0101_0101_0101 + 2);
        assert_eq!(pass(&[0xff; 16]), u64::MAX - 1);
    }

    #[test]
    fn bandwidth_is_decimal_gigabytes_per_second() {
        assert!((gbs(1_000_000_000, Duration::from_secs(1)) - 1.0).abs() < 1e-9);
        assert!((gbs(2_000_000_000, Duration::from_secs(2)) - 1.0).abs() < 1e-9);
        // A zero clock must not divide by zero or report infinity.
        assert!(gbs(4096, Duration::ZERO).is_finite());
    }

    #[test]
    fn one_node_host_measures_without_binding() {
        let topo = topology(&[(0, &[4, 5], 1024)]);
        let fake = Fake::default();
        let matrix = probe_with(&topo, &limits(), &fake);

        assert_eq!(matrix.nodes, vec![0]);
        let cell = matrix.cell(0, 0).unwrap();
        let sample = cell.sample.unwrap();
        assert_eq!(sample.placement, Placement::Trivial);
        assert_eq!(sample.threads, 2);
        assert!(sample.bytes > 0);
        assert!(sample.gbs.is_finite());
        // No placement step on a single-socket host, and one pin per CPU.
        assert!(fake.calls.binds.lock().unwrap().is_empty());
        assert_eq!(fake.calls.queries.load(Ordering::Relaxed), 0);
        // Reading threads start in any order, so the pins are a set.
        let mut pins = fake.calls.pins.lock().unwrap().clone();
        pins.sort();
        assert_eq!(pins, vec![vec![4], vec![5]]);
    }

    #[test]
    fn every_pair_is_measured_and_verified() {
        let topo = topology(&[(0, &[0, 1], 1024), (1, &[16, 17], 4096)]);
        let fake = Fake::default();
        let matrix = probe_with(&topo, &limits(), &fake);

        assert_eq!(matrix.nodes, vec![0, 1]);
        assert_eq!(matrix.cells.len(), 4);
        for from in 0..2 {
            for to in 0..2 {
                let cell = matrix.cell(from, to).unwrap();
                assert_eq!((cell.from, cell.to), (from, to));
                let sample = cell.sample.unwrap();
                assert_eq!(sample.placement, Placement::Verified);
            }
        }
        // Row-major, four bindings and four placement queries.
        assert_eq!(*fake.calls.binds.lock().unwrap(), vec![0, 1, 0, 1]);
        assert_eq!(fake.calls.queries.load(Ordering::Relaxed), 4);
        assert_eq!(matrix.measured().count(), 4);
    }

    #[test]
    fn a_refused_binding_publishes_no_bandwidth() {
        let topo = topology(&[(0, &[0], 1024), (1, &[16], 4096)]);
        let fake = Fake {
            bind: Err(libc::EPERM),
            ..Fake::default()
        };
        let matrix = probe_with(&topo, &limits(), &fake);

        for cell in &matrix.cells {
            assert_eq!(cell.sample, Err(Unavailable::Bind { errno: libc::EPERM }));
        }
        assert_eq!(matrix.measured().count(), 0);
        // The remote cell did not silently degrade into an unverified sample.
        let text = matrix.to_string();
        assert!(
            text.contains("unavailable: memory binding refused"),
            "{text}"
        );
        assert!(text.contains("Operation not permitted"), "{text}");
        assert!(!text.contains("GB/s"), "{text}");
    }

    #[test]
    fn refused_affinity_is_not_a_measurement() {
        let topo = topology(&[(0, &[0], 1024), (1, &[16], 4096)]);
        let fake = Fake {
            pin: Err(libc::EINVAL),
            ..Fake::default()
        };
        let matrix = probe_with(&topo, &limits(), &fake);
        for cell in &matrix.cells {
            assert_eq!(
                cell.sample,
                Err(Unavailable::Affinity {
                    errno: libc::EINVAL
                })
            );
        }
        assert_eq!(matrix.measured().count(), 0);
    }

    #[test]
    fn pages_elsewhere_are_reported_instead_of_measured() {
        let topo = topology(&[(0, &[0], 1024), (1, &[16], 4096)]);
        let fake = Fake {
            misfit: 1,
            ..Fake::default()
        };
        let matrix = probe_with(&topo, &limits(), &fake);
        for cell in &matrix.cells {
            match cell.sample {
                Err(Unavailable::Misfit { elsewhere, pages }) => {
                    assert_eq!(elsewhere, 1);
                    // The fixture buffer is the limit rounded to whole pages.
                    assert_eq!(pages, (64 << 10) / page_size());
                }
                other => panic!("expected a misfit, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_failed_placement_query_claims_nothing() {
        let topo = topology(&[(0, &[0], 1024), (1, &[16], 4096)]);
        let fake = Fake {
            query: Err(libc::EIO),
            ..Fake::default()
        };
        let matrix = probe_with(&topo, &limits(), &fake);
        for cell in &matrix.cells {
            assert_eq!(cell.sample, Err(Unavailable::Query { errno: libc::EIO }));
        }
        assert_eq!(matrix.measured().count(), 0);
    }

    #[test]
    fn a_node_without_an_allowed_cpu_runs_nothing() {
        // Node 1 exists but has no CPU in this process's affinity.
        let topo = topology(&[(0, &[0], 1024), (1, &[], 4096)]);
        let fake = Fake::default();
        let matrix = probe_with(&topo, &limits(), &fake);

        assert_eq!(matrix.cell(1, 0).unwrap().sample, Err(Unavailable::NoCpus));
        assert_eq!(matrix.cell(1, 1).unwrap().sample, Err(Unavailable::NoCpus));
        assert!(matrix.cell(1, 0).unwrap().sample.is_err());
        assert!(matrix.cell(0, 1).unwrap().sample.is_ok());
        // Only the executable node bound a buffer.
        assert_eq!(*fake.calls.binds.lock().unwrap(), vec![0, 1]);
        let text = matrix.to_string();
        assert!(text.contains("1 -> 0: unavailable: no CPU"), "{text}");
    }

    #[test]
    fn a_zero_deadline_still_runs_one_pass() {
        let topo = topology(&[(0, &[0], 1024)]);
        let fake = Fake::default();
        let matrix = probe_with(&topo, &limits(), &fake);
        let sample = matrix.cell(0, 0).unwrap().sample.unwrap();
        assert_eq!(sample.bytes, (64 << 10) as u64);
        assert!(sample.elapsed > Duration::ZERO);
    }

    #[test]
    fn the_pass_bound_is_respected() {
        let data = vec![1u8; 4096];
        let bytes = stream(&data, Instant::now() + Duration::from_secs(60), 3);
        assert_eq!(bytes, 3 * 4096);
        // A zero bound is one pass, not zero.
        assert_eq!(stream(&data, Instant::now(), 0), 4096);
    }

    #[test]
    fn a_buffer_is_page_sized_and_released() {
        let buffer = Buffer::new(3 * page_size()).unwrap();
        assert_eq!(buffer.as_slice().len(), 3 * page_size());
        buffer.touch();
        let data = buffer.as_slice();
        assert!(data.iter().step_by(page_size()).all(|byte| *byte == 1));
        assert!(data[1..page_size()].iter().all(|byte| *byte == 0));
        // Drop releases the mapping; the fixture below reuses the address space
        // many times without exhausting it.
        for _ in 0..64 {
            drop(Buffer::new(page_size()).unwrap());
        }
    }

    /// Needs a real second node and a writable memory policy. Run only inside a
    /// granted window: `cargo test --offline --locked --lib numa -- --ignored`.
    #[test]
    #[ignore = "live probe: needs a granted window with a writable memory policy"]
    fn live_probe_reports_the_host_matrix() {
        let topology = Topology::discover(&super::super::topology::LiveHost).unwrap();
        let matrix = probe(&topology, &Limits::default());
        println!("{topology}\n{matrix}");
        assert!(!matrix.cells.is_empty());
    }
}
