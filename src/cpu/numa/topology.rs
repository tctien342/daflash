//! DEV-01: effective NUMA topology, memory policy and GPU locality, read only.
//!
//! Discovery reads sysfs, procfs, this process's effective CPU affinity and its
//! allowed memory nodes. It binds nothing and changes no policy, so a denied
//! query is reported as denied rather than worked around. A single-socket host
//! is the degenerate case: one node, one CPU list and no placement step.
//!
//! `identity` is the cache key SCH-06 needs: the same reported host produces the
//! same string, and the string carries the CPU model, memory configuration, node
//! CPUs, allowed memory nodes, kernel and device locality.

use std::{
    fmt, fs, io,
    path::{Path, PathBuf},
};

/// The kernel does not support more CPUs than this; a larger id is corruption.
const MAX_CPUS: usize = 8192;
const NODE_ROOT: &str = "/sys/devices/system/node";
const PCI_ROOT: &str = "/sys/bus/pci/devices";
/// `MPOL_F_MEMS_ALLOWED`: report the memory nodes this process may allocate on.
const MPOL_F_MEMS_ALLOWED: libc::c_ulong = 4;
/// Wide enough for every node id Linux supports, and read back by bit.
const MASK_WORDS: usize = 16;

/// The read-only environment discovery consumes.
///
/// The two syscall methods return this process's *effective* restrictions, which
/// sysfs cannot report: a `taskset` or cgroup change is visible here even when
/// `cpuset.cpus.effective` still lists more. A fixture implementation stands in
/// for the host so discovery can be tested without one.
pub trait Host {
    fn read(&self, path: &Path) -> io::Result<String>;
    /// Entry names inside `dir`, without `.` or `..`.
    fn entries(&self, dir: &Path) -> io::Result<Vec<String>>;
    /// Sorted ascending CPU ids this thread may run on.
    fn affinity(&self) -> io::Result<Vec<usize>>;
    /// Node ids this process may allocate on.
    fn mems_allowed(&self) -> io::Result<Vec<usize>>;
}

pub struct LiveHost;

#[cfg(target_os = "linux")]
impl Host for LiveHost {
    fn read(&self, path: &Path) -> io::Result<String> {
        fs::read_to_string(path)
    }

    fn entries(&self, dir: &Path) -> io::Result<Vec<String>> {
        let mut names = Vec::new();
        for entry in fs::read_dir(dir)? {
            names.push(entry?.file_name().to_string_lossy().into_owned());
        }
        // The topology identity must not depend on directory order.
        names.sort();
        Ok(names)
    }

    fn affinity(&self) -> io::Result<Vec<usize>> {
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // Safety: `set` is a full writable cpu_set_t and the size describes it.
        if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) }
            != 0
        {
            return Err(io::Error::last_os_error());
        }
        // Safety: the kernel filled `set` and every index is below CPU_SETSIZE.
        Ok((0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .collect())
    }

    fn mems_allowed(&self) -> io::Result<Vec<usize>> {
        let mut mask = [0 as libc::c_ulong; MASK_WORDS];
        // Safety: MPOL_F_MEMS_ALLOWED requires a null mode and address, and
        // `mask` is a live array of MASK_WORDS words with maxnode below 1024.
        let result = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                std::ptr::null::<libc::c_int>(),
                mask.as_mut_ptr(),
                MASK_WORDS * 64,
                std::ptr::null::<libc::c_void>(),
                MPOL_F_MEMS_ALLOWED,
            )
        };
        if result != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(nodes_in(&mask))
    }
}

#[cfg(not(target_os = "linux"))]
impl Host for LiveHost {
    fn read(&self, _path: &Path) -> io::Result<String> {
        Err(unsupported())
    }

    fn entries(&self, _dir: &Path) -> io::Result<Vec<String>> {
        Err(unsupported())
    }

    fn affinity(&self) -> io::Result<Vec<usize>> {
        Err(unsupported())
    }

    fn mems_allowed(&self) -> io::Result<Vec<usize>> {
        Err(unsupported())
    }
}

#[cfg(not(target_os = "linux"))]
fn unsupported() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "NUMA discovery needs Linux sysfs, affinity and memory policy",
    )
}

/// One memory node as this process may actually use it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemNode {
    pub id: usize,
    /// Node CPU list ∩ effective affinity. Empty means no work can run here.
    pub cpus: Vec<usize>,
    /// Length of the node CPU list before the affinity intersection.
    pub cpus_online: usize,
    pub memory_kib: u64,
}

impl MemNode {
    /// A node can host a pool only if this process may run on at least one CPU.
    pub fn executable(&self) -> bool {
        !self.cpus.is_empty()
    }
}

/// Node ids this process may allocate on, or why that could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemSet {
    Known(Vec<usize>),
    /// The query failed; the set is unknown, not empty.
    Denied(String),
}

impl MemSet {
    /// `Some(true)` when memory may be bound to `node`; `None` when the query
    /// itself failed, which is not evidence that binding would be refused.
    pub fn allows(&self, node: usize) -> Option<bool> {
        match self {
            Self::Known(nodes) => Some(nodes.contains(&node)),
            Self::Denied(_) => None,
        }
    }
}

/// A display or 3D controller as PCI sysfs reports it. Read only: no driver is
/// opened, so this is locality information, not a usable device handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    pub pci: String,
    pub class: u32,
    /// `numa_node` from PCI sysfs; `None` when the file is absent or `-1`.
    pub node: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    pub cpu_model: String,
    pub kernel: String,
    /// Container-visible memory total, not the host's.
    pub memory_kib: u64,
    /// Effective affinity, sorted and deduplicated.
    pub affinity: Vec<usize>,
    pub mems: MemSet,
    pub nodes: Vec<MemNode>,
    pub gpus: Vec<Gpu>,
    /// Set when PCI enumeration or a device read failed. `gpus` is then empty
    /// because locality is unknown, not because the host has no accelerator.
    pub gpu_note: Option<String>,
}

#[derive(Debug)]
pub enum TopologyError {
    Read { path: PathBuf, source: io::Error },
    Parse { path: PathBuf, detail: &'static str },
    Affinity(io::Error),
    NoExecutableCpus,
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, source } => write!(f, "reading {}: {source}", path.display()),
            Self::Parse { path, detail } => write!(f, "parsing {}: {detail}", path.display()),
            Self::Affinity(source) => write!(f, "reading the effective CPU affinity: {source}"),
            Self::NoExecutableCpus => {
                write!(f, "no NUMA node has a CPU in this process's affinity")
            }
        }
    }
}

impl Topology {
    pub fn discover(host: &dyn Host) -> Result<Self, TopologyError> {
        let mut affinity = host.affinity().map_err(TopologyError::Affinity)?;
        affinity.sort_unstable();
        affinity.dedup();
        if affinity.is_empty() {
            return Err(TopologyError::NoExecutableCpus);
        }
        let mems = match host.mems_allowed() {
            Ok(nodes) => MemSet::Known(nodes),
            Err(error) => MemSet::Denied(error.to_string()),
        };

        let root = Path::new(NODE_ROOT);
        let online_path = root.join("online");
        let online = read(host, &online_path)?;
        let node_ids = parse_cpu_list(&online).map_err(|detail| TopologyError::Parse {
            path: online_path.clone(),
            detail,
        })?;
        let mut nodes = Vec::with_capacity(node_ids.len());
        for id in node_ids {
            let base = root.join(format!("node{id}"));
            let cpulist_path = base.join("cpulist");
            let cpulist = read(host, &cpulist_path)?;
            let cpulist = parse_cpu_list(&cpulist).map_err(|detail| TopologyError::Parse {
                path: cpulist_path.clone(),
                detail,
            })?;
            let meminfo_path = base.join("meminfo");
            let meminfo = read(host, &meminfo_path)?;
            let memory_kib =
                parse_node_memory(&meminfo, id).ok_or_else(|| TopologyError::Parse {
                    path: meminfo_path.clone(),
                    detail: "no MemTotal line in kB",
                })?;
            let cpus = cpulist
                .iter()
                .copied()
                .filter(|cpu| affinity.binary_search(cpu).is_ok())
                .collect();
            nodes.push(MemNode {
                id,
                cpus,
                cpus_online: cpulist.len(),
                memory_kib,
            });
        }
        if !nodes.iter().any(MemNode::executable) {
            return Err(TopologyError::NoExecutableCpus);
        }

        let cpuinfo_path = Path::new("/proc/cpuinfo");
        let cpuinfo = read(host, cpuinfo_path)?;
        let cpu_model = parse_cpu_model(&cpuinfo).ok_or_else(|| TopologyError::Parse {
            path: cpuinfo_path.to_path_buf(),
            detail: "no model name line",
        })?;
        let kernel_path = Path::new("/proc/sys/kernel/osrelease");
        let kernel = read(host, kernel_path)?.trim().to_string();
        let meminfo_path = Path::new("/proc/meminfo");
        let meminfo = read(host, meminfo_path)?;
        let memory_kib =
            parse_total_kib(&meminfo, "MemTotal:").ok_or_else(|| TopologyError::Parse {
                path: meminfo_path.to_path_buf(),
                detail: "no MemTotal line in kB",
            })?;

        let (gpus, gpu_note) = match probe_gpus(host) {
            Ok(gpus) => (gpus, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };

        Ok(Self {
            cpu_model,
            kernel,
            memory_kib,
            affinity,
            mems,
            nodes,
            gpus,
            gpu_note,
        })
    }

    pub fn node(&self, id: usize) -> Option<&MemNode> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// Nodes that may host a worker pool, in ascending id order.
    pub fn executable_nodes(&self) -> impl Iterator<Item = &MemNode> {
        self.nodes.iter().filter(|node| node.executable())
    }

    /// SCH-06 cache key: every reported figure that changes placement.
    pub fn identity(&self) -> String {
        let mems = match &self.mems {
            MemSet::Known(nodes) => format_cpus(nodes),
            MemSet::Denied(_) => "denied".to_string(),
        };
        let nodes = self
            .nodes
            .iter()
            .map(|node| {
                format!(
                    "{}:[{}]{}",
                    node.id,
                    format_cpus(&node.cpus),
                    node.memory_kib
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let gpus = self
            .gpus
            .iter()
            .map(|gpu| match gpu.node {
                Some(node) => format!("{}@{node}", gpu.pci),
                None => format!("{}@none", gpu.pci),
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "cpu={};kernel={};mem_kib={};affinity={};mems={mems};nodes={nodes};gpus={gpus}",
            self.cpu_model,
            self.kernel,
            self.memory_kib,
            format_cpus(&self.affinity),
        )
    }
}

impl fmt::Display for Topology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.identity())
    }
}

/// Locality of every display controller PCI sysfs reports.
///
/// A failure anywhere makes the whole set unavailable: a partial list would
/// understate which node carries accelerators, so it is reported as unknown.
pub fn probe_gpus(host: &dyn Host) -> Result<Vec<Gpu>, TopologyError> {
    let dir = Path::new(PCI_ROOT);
    let names = host.entries(dir).map_err(|source| TopologyError::Read {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut gpus = Vec::new();
    for name in names {
        let base = dir.join(name.as_str());
        let class_path = base.join("class");
        let class = read(host, &class_path)?;
        let class = parse_pci_class(&class).ok_or_else(|| TopologyError::Parse {
            path: class_path.clone(),
            detail: "not a PCI class code",
        })?;
        if !is_display(class) {
            continue;
        }
        // A kernel without NUMA support omits the file; that is no locality
        // information rather than a failed probe.
        let node = host
            .read(&base.join("numa_node"))
            .ok()
            .and_then(|text| parse_numa_node(&text));
        gpus.push(Gpu {
            pci: name,
            class,
            node,
        });
    }
    // Enumeration order is a directory artifact, not a host property.
    gpus.sort_by(|left, right| left.pci.cmp(&right.pci));
    Ok(gpus)
}

fn read(host: &dyn Host, path: &Path) -> Result<String, TopologyError> {
    host.read(path).map_err(|source| TopologyError::Read {
        path: path.to_path_buf(),
        source,
    })
}

/// Parse a sysfs CPU/node list such as `0-15,32-47` into sorted unique ids.
fn parse_cpu_list(text: &str) -> Result<Vec<usize>, &'static str> {
    let text = text.trim();
    if text.is_empty() {
        return Err("empty list");
    }
    let mut cpus = Vec::new();
    for item in text.split(',') {
        let item = item.trim();
        if item.is_empty() {
            return Err("empty element");
        }
        match item.split_once('-') {
            Some((start, end)) => {
                let start = parse_cpu_id(start)?;
                let end = parse_cpu_id(end)?;
                if start > end {
                    return Err("reversed range");
                }
                cpus.extend(start..=end);
            }
            None => cpus.push(parse_cpu_id(item)?),
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

fn parse_cpu_id(text: &str) -> Result<usize, &'static str> {
    let text = text.trim();
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("not a CPU number");
    }
    let cpu = text
        .parse::<usize>()
        .map_err(|_| "CPU number out of range")?;
    if cpu >= MAX_CPUS {
        return Err("CPU number above the kernel maximum");
    }
    Ok(cpu)
}

/// Inverse of [`parse_cpu_list`], for identities and reports.
fn format_cpus(cpus: &[usize]) -> String {
    let mut sorted = cpus.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut text = String::new();
    let mut index = 0;
    while index < sorted.len() {
        let start = sorted[index];
        let mut end = start;
        while index + 1 < sorted.len() && sorted[index + 1] == end + 1 {
            index += 1;
            end = sorted[index];
        }
        if !text.is_empty() {
            text.push(',');
        }
        if start == end {
            text.push_str(&start.to_string());
        } else {
            text.push_str(&format!("{start}-{end}"));
        }
        index += 1;
    }
    text
}

/// A `MemTotal`-shaped field: the unit is part of the value and must be `kB`.
fn parse_total_kib(text: &str, field: &str) -> Option<u64> {
    let line = text.lines().find(|line| line.starts_with(field))?;
    let value = line.split_once(':')?.1.trim();
    value.trim_end_matches("kB").trim().parse().ok()
}

fn parse_node_memory(text: &str, id: usize) -> Option<u64> {
    parse_total_kib(text, &format!("Node {id} MemTotal:"))
}

fn parse_cpu_model(text: &str) -> Option<String> {
    let line = text.lines().find(|line| line.starts_with("model name"))?;
    let model = line.split_once(':')?.1.trim();
    (!model.is_empty()).then(|| model.to_string())
}

fn parse_pci_class(text: &str) -> Option<u32> {
    let text = text.trim();
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))?;
    u32::from_str_radix(digits, 16).ok()
}

/// Class 0x0300xx is a VGA controller and 0x0302xx a 3D controller.
fn is_display(class: u32) -> bool {
    matches!(class & 0x00ff_ff00, 0x0003_0000 | 0x0003_0200)
}

fn parse_numa_node(text: &str) -> Option<usize> {
    usize::try_from(text.trim().parse::<i32>().ok()?).ok()
}

fn nodes_in(mask: &[libc::c_ulong]) -> Vec<usize> {
    let bits = libc::c_ulong::BITS as usize;
    (0..mask.len() * bits)
        .filter(|bit| mask[bit / bits] >> (bit % bits) & 1 == 1)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        files: Vec<(PathBuf, String)>,
        dirs: Vec<(PathBuf, Vec<String>)>,
        affinity: Vec<usize>,
        mems: Result<Vec<usize>, i32>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                files: Vec::new(),
                dirs: Vec::new(),
                affinity: (0..32).collect(),
                mems: Ok(vec![0, 1]),
            }
        }

        /// Overrides an earlier entry, so a test can corrupt one field of the
        /// reference host without rebuilding it.
        fn file(mut self, path: &str, text: &str) -> Self {
            let path = PathBuf::from(path);
            self.files.retain(|(name, _)| *name != path);
            self.files.push((path, text.to_string()));
            self
        }

        fn dir(mut self, path: &str, names: &[&str]) -> Self {
            let path = PathBuf::from(path);
            self.dirs.retain(|(name, _)| *name != path);
            self.dirs
                .push((path, names.iter().map(|name| (*name).to_string()).collect()));
            self
        }

        fn affinity(mut self, cpus: &[usize]) -> Self {
            self.affinity = cpus.to_vec();
            self
        }

        fn denial(self, errno: i32) -> Self {
            Self {
                mems: Err(errno),
                ..self
            }
        }
    }

    impl Host for Fixture {
        fn read(&self, path: &Path) -> io::Result<String> {
            self.files
                .iter()
                .find(|(name, _)| name.as_path() == path)
                .map(|(_, text)| text.clone())
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, path.display().to_string()))
        }

        fn entries(&self, dir: &Path) -> io::Result<Vec<String>> {
            self.dirs
                .iter()
                .find(|(name, _)| name.as_path() == dir)
                .map(|(_, names)| names.clone())
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, dir.display().to_string()))
        }

        fn affinity(&self) -> io::Result<Vec<usize>> {
            Ok(self.affinity.clone())
        }

        fn mems_allowed(&self) -> io::Result<Vec<usize>> {
            self.mems.clone().map_err(io::Error::from_raw_os_error)
        }
    }

    /// The reference guest without PCI: node 0 has two of four channels and node
    /// 1 has four.
    fn host_core() -> Fixture {
        Fixture::new()
            .file("/sys/devices/system/node/online", "0-1\n")
            .file("/sys/devices/system/node/node0/cpulist", "0-15,32-47\n")
            .file(
                "/sys/devices/system/node/node0/meminfo",
                "Node 0 MemTotal:       65834600 kB\nNode 0 MemFree:       21719448 kB\n",
            )
            .file("/sys/devices/system/node/node1/cpulist", "16-31\n")
            .file(
                "/sys/devices/system/node/node1/meminfo",
                "Node 1 MemTotal:       93549000 kB\n",
            )
            .file(
                "/proc/cpuinfo",
                "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-2683 v4 @ 2.10GHz\n\n",
            )
            .file("/proc/sys/kernel/osrelease", "7.0.14-14-pve\n")
            .file(
                "/proc/meminfo",
                "MemTotal:       159383552 kB\nMemFree: 1 kB\n",
            )
    }

    /// Both accelerators attach to node 1; the NIC is not a display device, and
    /// the second controller reports no locality at all.
    fn guest() -> Fixture {
        host_core()
            .file("/sys/bus/pci/devices/0000:82:00.0/class", "0x030000\n")
            .file("/sys/bus/pci/devices/0000:82:00.0/numa_node", "1\n")
            .file("/sys/bus/pci/devices/0000:84:00.0/class", "0x030200\n")
            .file("/sys/bus/pci/devices/0000:84:00.0/numa_node", "-1\n")
            .file("/sys/bus/pci/devices/0000:00:1f.6/class", "0x020000\n")
            .dir(
                "/sys/bus/pci/devices",
                &["0000:82:00.0", "0000:84:00.0", "0000:00:1f.6"],
            )
    }

    #[test]
    fn cpu_lists_parse_sysfs_ranges() {
        assert_eq!(parse_cpu_list("0-3,7"), Ok(vec![0, 1, 2, 3, 7]));
        assert_eq!(parse_cpu_list(" 5 \n"), Ok(vec![5]));
        // Overlapping and repeated entries describe one set.
        assert_eq!(parse_cpu_list("0-2,1-3,3"), Ok(vec![0, 1, 2, 3]));
        assert_eq!(parse_cpu_list("0"), Ok(vec![0]));
    }

    #[test]
    fn malformed_cpu_lists_are_rejected() {
        assert_eq!(parse_cpu_list(""), Err("empty list"));
        assert_eq!(parse_cpu_list("   "), Err("empty list"));
        assert_eq!(parse_cpu_list("3-1"), Err("reversed range"));
        assert_eq!(parse_cpu_list("0,,1"), Err("empty element"));
        assert_eq!(parse_cpu_list("0,"), Err("empty element"));
        assert_eq!(parse_cpu_list("x"), Err("not a CPU number"));
        assert_eq!(parse_cpu_list("-3"), Err("not a CPU number"));
        assert_eq!(parse_cpu_list("0-"), Err("not a CPU number"));
        // A corrupt bound must not become an allocation request.
        assert_eq!(
            parse_cpu_list("0-99999999"),
            Err("CPU number above the kernel maximum")
        );
    }

    #[test]
    fn cpu_lists_round_trip_through_their_printed_form() {
        for cpus in [
            vec![0, 1, 2, 3, 7, 9, 10],
            vec![0],
            (0..32).collect(),
            vec![15, 16],
        ] {
            let printed = format_cpus(&cpus);
            assert_eq!(parse_cpu_list(&printed), Ok(cpus.clone()), "{printed}");
        }
        assert_eq!(format_cpus(&[3, 1, 2, 2]), "1-3");
        assert_eq!(format_cpus(&[]), "");
    }

    #[test]
    fn discovery_intersects_node_cpus_with_effective_affinity() {
        // Only cores 0-9 are granted, so node 1 has memory but no CPU here.
        let topology = Topology::discover(&guest().affinity(&(0..10).collect::<Vec<_>>())).unwrap();
        assert_eq!(topology.affinity, (0..10).collect::<Vec<_>>());
        assert_eq!(topology.nodes.len(), 2);

        let node0 = topology.node(0).unwrap();
        assert_eq!(node0.cpus, (0..10).collect::<Vec<_>>());
        // The granted set, not the reported one, sizes the executable CPUs.
        assert_eq!(node0.cpus_online, 32);
        assert_eq!(node0.memory_kib, 65_834_600);
        assert!(node0.executable());

        let node1 = topology.node(1).unwrap();
        assert!(node1.cpus.is_empty());
        assert!(!node1.executable());
        assert_eq!(node1.memory_kib, 93_549_000);

        assert_eq!(
            topology
                .executable_nodes()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![0]
        );
        assert_eq!(topology.mems, MemSet::Known(vec![0, 1]));
        assert_eq!(topology.mems.allows(0), Some(true));
        assert_eq!(topology.mems.allows(7), Some(false));
        assert_eq!(
            topology.cpu_model,
            "Intel(R) Xeon(R) CPU E5-2683 v4 @ 2.10GHz"
        );
        assert_eq!(topology.kernel, "7.0.14-14-pve");
        assert_eq!(topology.memory_kib, 159_383_552);
    }

    #[test]
    fn identity_carries_the_asymmetry_and_is_stable() {
        let topology = Topology::discover(&guest()).unwrap();
        let identity = topology.identity();
        assert_eq!(identity, Topology::discover(&guest()).unwrap().identity());
        assert_eq!(identity, topology.to_string());
        assert!(
            identity.contains("nodes=0:[0-15]65834600,1:[16-31]93549000"),
            "{identity}"
        );
        assert!(identity.contains("affinity=0-31"), "{identity}");
        assert!(identity.contains("mems=0-1"), "{identity}");
        assert!(
            identity.contains("gpus=0000:82:00.0@1,0000:84:00.0@none"),
            "{identity}"
        );
        // A different granted CPU set must not reuse the profile.
        let narrower = Topology::discover(&guest().affinity(&[0, 1])).unwrap();
        assert_ne!(narrower.identity(), identity);
    }

    #[test]
    fn gpu_locality_comes_from_pci_sysfs_only() {
        let topology = Topology::discover(&guest()).unwrap();
        assert_eq!(topology.gpu_note, None);
        assert_eq!(
            topology.gpus,
            vec![
                Gpu {
                    pci: "0000:82:00.0".to_string(),
                    class: 0x030_000,
                    node: Some(1),
                },
                // -1 means the device has no NUMA locality, not node 0.
                Gpu {
                    pci: "0000:84:00.0".to_string(),
                    class: 0x030_200,
                    node: None,
                },
            ]
        );

        let unreadable = Topology::discover(&host_core()).unwrap();
        assert!(unreadable.gpus.is_empty());
        assert!(
            unreadable
                .gpu_note
                .as_deref()
                .is_some_and(|note| note.contains("/sys/bus/pci/devices")),
            "{:?}",
            unreadable.gpu_note
        );
    }

    #[test]
    fn denied_memory_policy_is_unknown_not_refused() {
        let topology = Topology::discover(&guest().denial(libc::EPERM)).unwrap();
        match &topology.mems {
            MemSet::Denied(note) => assert!(note.contains("Operation not permitted"), "{note}"),
            other => panic!("expected a denial, got {other:?}"),
        }
        // Unknown allows nothing to be claimed in either direction.
        assert_eq!(topology.mems.allows(0), None);
        assert_eq!(topology.mems.allows(9), None);
        assert!(topology.identity().contains("mems=denied"));
        // Execution is still possible, so discovery must not fail.
        assert_eq!(topology.executable_nodes().count(), 2);
    }

    #[test]
    fn a_node_without_an_allowed_cpu_still_reports_its_memory() {
        let topology = Topology::discover(&guest().affinity(&[20, 21])).unwrap();
        assert_eq!(
            topology
                .executable_nodes()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(topology.node(0).unwrap().memory_kib, 65_834_600);
        assert!(!topology.node(0).unwrap().executable());
    }

    #[test]
    fn unreadable_or_corrupt_topology_fails_with_its_path() {
        let missing = Fixture::new().affinity(&[0]);
        let error = Topology::discover(&missing).unwrap_err();
        assert!(
            matches!(&error, TopologyError::Read { path, .. } if path.ends_with("node/online")),
            "{error}"
        );

        let corrupt = guest().file("/sys/devices/system/node/node1/cpulist", "16-1\n");
        let error = Topology::discover(&corrupt).unwrap_err();
        assert!(
            matches!(&error, TopologyError::Parse { path, detail: "reversed range" } if path.ends_with("node1/cpulist")),
            "{error}"
        );

        let no_memtotal = guest().file(
            "/sys/devices/system/node/node0/meminfo",
            "Node 0 MemFree: 1 kB\n",
        );
        let error = Topology::discover(&no_memtotal).unwrap_err();
        assert!(
            matches!(&error, TopologyError::Parse { path, .. } if path.ends_with("node0/meminfo")),
            "{error}"
        );
    }

    #[test]
    fn no_node_in_affinity_is_an_error_not_an_empty_topology() {
        let error = Topology::discover(&guest().affinity(&[64])).unwrap_err();
        assert!(matches!(error, TopologyError::NoExecutableCpus), "{error}");

        let error = Topology::discover(&guest().affinity(&[])).unwrap_err();
        assert!(matches!(error, TopologyError::NoExecutableCpus), "{error}");
    }
}
