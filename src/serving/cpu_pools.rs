//! DEV-02 M5/M6: CPU execution pools.
//!
//! [`CpuSelection`] is what the route asked for. With neither `--cpu-threads`
//! nor `--numa-policy` the CPU route takes [`CpuSelection::Auto`]: every CPU in
//! the affinity-intersected topology, local for one executable node and spread
//! over the nodes otherwise. `--cpu-threads 1` is [`CpuSelection::Serial`] and
//! reads no topology at all. An explicit count of two or more is a
//! [`CpuPoolConfig`], which [`CpuPoolConfig::build`] resolves into the one
//! executor this process shares between its owner route, its canary and every
//! session. Selection reads the live topology once, takes CPU ids from this
//! process's effective affinity and refuses an impossible request instead of
//! falling back to serial, to another node or to a wider mask. A host the
//! automatic selection cannot read or pin fails the build; it does not serve
//! serial after the listener is already up. Nothing here builds an arena, a
//! homing plan, a migration or a bandwidth probe, and nothing changes the
//! process's own affinity.

use crate::cpu::numa::{
    CpuExecution,
    topology::{LiveHost, Topology},
};
use std::sync::Arc;

/// The most pool threads one process may ask for.
pub const MAX_POOL_THREADS: usize = 1024;

/// How a thread count maps onto the host's NUMA nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumaPolicy {
    /// One pool on the lowest node that can hold every thread.
    Local,
    /// One pool per used node, threads dealt round robin over them.
    Spread,
}

impl NumaPolicy {
    /// The name the telemetry schema publishes.
    pub fn label(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Spread => "spread",
        }
    }
}

/// What the CPU route asked for. The absent flag is not the serial route any
/// more: on the CPU route it selects every runnable CPU, resolved once at build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSelection {
    /// `--cpu-threads 1`: one graph on the caller's thread, no topology read.
    Serial,
    /// No count and no policy: every runnable CPU, chosen at build from the
    /// affinity-intersected topology. A platform that cannot report one, or a
    /// process allowed a single CPU, stays serial.
    Auto,
    /// `--cpu-threads N`, N at least two, with the operator's policy.
    Fixed(CpuPoolConfig),
}

impl CpuSelection {
    /// Resolve the choice once, on the build worker. `Ok(None)` is the serial
    /// route; a selection this host cannot honour is an error, never a quiet
    /// fallback to serial or to another node.
    pub fn build(self) -> Result<Option<CpuPoolSet>, String> {
        match self {
            Self::Serial => Ok(None),
            Self::Auto => auto_set(),
            Self::Fixed(config) => config.build().map(Some),
        }
    }
}

/// The automatic selection against the live host. A host whose topology cannot
/// be read fails here, before any worker starts, instead of quietly serving
/// serial behind the operator's back.
fn auto_set() -> Result<Option<CpuPoolSet>, String> {
    // Without sysfs, affinity and memory policy there is no mask to intersect,
    // so the automatic route is the serial one on that platform.
    if !cfg!(target_os = "linux") {
        return Ok(None);
    }
    let topology = Topology::discover(&LiveHost).map_err(|error| error.to_string())?;
    match auto_groups(&topology)? {
        None => Ok(None),
        Some(config) => config.build_on(&topology).map(Some),
    }
}

/// Every CPU this process may run on as one pool request: local for a single
/// executable node and spread over the nodes otherwise. One runnable CPU is the
/// serial route, so it requests no pool at all.
fn auto_groups(topology: &Topology) -> Result<Option<CpuPoolConfig>, String> {
    let nodes: Vec<_> = topology.executable_nodes().collect();
    let threads: usize = nodes.iter().map(|node| node.cpus.len()).sum();
    if threads < 2 {
        return Ok(None);
    }
    let policy = if nodes.len() == 1 {
        NumaPolicy::Local
    } else {
        NumaPolicy::Spread
    };
    CpuPoolConfig::new(threads, policy).map(Some)
}

/// A parsed pool opt-in. The value decides nothing until [`Self::build`]
/// resolves it against this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuPoolConfig {
    threads: usize,
    policy: NumaPolicy,
}

impl CpuPoolConfig {
    /// `threads` is positive and bounded; `policy` is what the operator asked
    /// for, and local is only a default the caller passes in.
    pub fn new(threads: usize, policy: NumaPolicy) -> Result<Self, String> {
        if threads == 0 || threads > MAX_POOL_THREADS {
            return Err(format!("--cpu-threads must be 1..={MAX_POOL_THREADS}"));
        }
        Ok(Self { threads, policy })
    }

    pub fn threads(self) -> usize {
        self.threads
    }

    pub fn policy(self) -> NumaPolicy {
        self.policy
    }

    /// Build the one pool set this process serves from. The startup worker calls
    /// this once; the returned executor is shared, never rebuilt per request.
    pub fn build(self) -> Result<CpuPoolSet, String> {
        let topology = Topology::discover(&LiveHost).map_err(|error| error.to_string())?;
        self.build_on(&topology)
    }

    fn build_on(self, topology: &Topology) -> Result<CpuPoolSet, String> {
        let groups = self.groups(topology)?;
        let selected: Vec<(u32, &[usize])> = groups
            .iter()
            .map(|group| (group.node, group.cpus.as_slice()))
            .collect();
        // `on_nodes` checks the live node/CPU membership again before any worker
        // starts, so a selection that no longer holds is an error, not a fallback.
        let execution = CpuExecution::on_nodes(&selected)?;
        Ok(CpuPoolSet {
            execution: Arc::new(execution),
            groups,
            policy: self.policy.label(),
        })
    }

    /// The deterministic groups this policy selects: lowest ids first, one pool
    /// per used node, and no CPU in two pools.
    fn groups(self, topology: &Topology) -> Result<Vec<PoolGroup>, String> {
        let nodes: Vec<_> = topology.executable_nodes().collect();
        let allowed: usize = nodes.iter().map(|node| node.cpus.len()).sum();
        if self.threads > allowed {
            return Err(format!(
                "--cpu-threads {} exceeds the {allowed} CPUs this process may run on",
                self.threads
            ));
        }
        match self.policy {
            NumaPolicy::Local => {
                let node = nodes
                    .iter()
                    .find(|node| node.cpus.len() >= self.threads)
                    .ok_or_else(|| {
                        format!(
                            "no NUMA node allows {} CPUs for one local pool",
                            self.threads
                        )
                    })?;
                Ok(vec![PoolGroup {
                    node: node.id as u32,
                    cpus: node.cpus[..self.threads].to_vec(),
                }])
            }
            NumaPolicy::Spread => {
                // Deal one CPU per turn over the sorted nodes and let a node that
                // runs out drop out of the rotation. Every thread gets its own
                // CPU, and a node never receives one outside its allowed list.
                let mut assigned: Vec<Vec<usize>> = nodes.iter().map(|_| Vec::new()).collect();
                let mut dealt = 0;
                let mut cursor = 0;
                while dealt < self.threads {
                    let index = cursor % nodes.len();
                    cursor += 1;
                    let taken = assigned[index].len();
                    if taken == nodes[index].cpus.len() {
                        continue;
                    }
                    assigned[index].push(nodes[index].cpus[taken]);
                    dealt += 1;
                }
                Ok(nodes
                    .iter()
                    .zip(assigned)
                    .filter(|(_, cpus)| !cpus.is_empty())
                    .map(|(node, cpus)| PoolGroup {
                        node: node.id as u32,
                        cpus,
                    })
                    .collect())
            }
        }
    }
}

/// One pool's node and the CPU ids its workers are pinned to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolGroup {
    pub node: u32,
    pub cpus: Vec<usize>,
}

/// The built pool set: one executor every session on the route shares, and the
/// groups it actually pinned.
pub struct CpuPoolSet {
    execution: Arc<CpuExecution>,
    groups: Vec<PoolGroup>,
    policy: &'static str,
}

impl CpuPoolSet {
    /// The shared executor. Cloning the handle shares the workers; it never
    /// starts a second pool.
    pub fn execution(&self) -> Arc<CpuExecution> {
        Arc::clone(&self.execution)
    }

    pub fn groups(&self) -> &[PoolGroup] {
        &self.groups
    }

    /// The policy the telemetry report publishes: the operator's for an explicit
    /// count, and the node shape the automatic selection resolved to.
    pub fn policy(&self) -> &'static str {
        self.policy
    }

    /// The threads this set pinned, one per selected CPU.
    pub fn threads(&self) -> usize {
        self.groups.iter().map(|group| group.cpus.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::numa::topology::{Gpu, MemNode, MemSet};

    fn node(id: usize, cpus: &[usize]) -> MemNode {
        MemNode {
            id,
            cpus: cpus.to_vec(),
            cpus_online: cpus.len(),
            memory_kib: 1,
        }
    }

    /// Node 0 may run work, node 1 has memory but no allowed CPU, node 2 may run.
    fn host() -> Topology {
        Topology {
            cpu_model: "fixture".into(),
            kernel: "fixture".into(),
            memory_kib: 1,
            affinity: vec![4, 5, 6, 7, 8, 9],
            mems: MemSet::Known(vec![0, 1, 2]),
            nodes: vec![node(0, &[4, 5]), node(1, &[]), node(2, &[6, 7, 8])],
            gpus: Vec::<Gpu>::new(),
            gpu_note: None,
        }
    }

    #[test]
    fn local_takes_the_lowest_node_that_holds_every_thread() {
        let local = |threads| CpuPoolConfig::new(threads, NumaPolicy::Local).unwrap();
        // The excluded node is skipped, not sized: node 0 holds two of three.
        assert_eq!(
            local(2).groups(&host()).unwrap(),
            vec![PoolGroup {
                node: 0,
                cpus: vec![4, 5]
            }]
        );
        // Only node 2 can hold three, so the lowest node that fits wins.
        assert_eq!(
            local(3).groups(&host()).unwrap(),
            vec![PoolGroup {
                node: 2,
                cpus: vec![6, 7, 8]
            }]
        );
        // More threads than any one node allows is refused, even when their sum
        // could hold them: local is one pool, not a silent spread.
        let error = local(4).groups(&host()).unwrap_err();
        assert!(error.contains("no NUMA node"), "{error}");
        assert_eq!(
            CpuPoolConfig::new(0, NumaPolicy::Local).unwrap_err(),
            "--cpu-threads must be 1..=1024"
        );
        assert!(CpuPoolConfig::new(1025, NumaPolicy::Spread).is_err());
    }

    #[test]
    fn spread_deals_threads_round_robin_over_the_allowed_cpus() {
        let spread = |threads| CpuPoolConfig::new(threads, NumaPolicy::Spread).unwrap();
        // One thread per turn over the executable nodes in ascending order; the
        // node with no allowed CPU is not a candidate, so the third thread
        // returns to the first node.
        assert_eq!(
            spread(3).groups(&host()).unwrap(),
            vec![
                PoolGroup {
                    node: 0,
                    cpus: vec![4, 5]
                },
                PoolGroup {
                    node: 2,
                    cpus: vec![6]
                },
            ]
        );
        assert_eq!(spread(1).groups(&host()).unwrap()[0].cpus, vec![4]);
        let all = spread(5).groups(&host()).unwrap();
        assert_eq!(
            all,
            vec![
                PoolGroup {
                    node: 0,
                    cpus: vec![4, 5]
                },
                PoolGroup {
                    node: 2,
                    cpus: vec![6, 7, 8]
                },
            ]
        );
        // No CPU appears twice and every one is inside the granted mask.
        let mut seen = all
            .iter()
            .flat_map(|group| group.cpus.clone())
            .collect::<Vec<_>>();
        seen.sort_unstable();
        assert_eq!(seen, vec![4, 5, 6, 7, 8]);
        // The granted mask bounds the request, including its sum over nodes.
        assert!(spread(6).groups(&host()).unwrap_err().contains("exceeds"));
    }

    #[test]
    fn auto_takes_every_runnable_cpu_and_spreads_over_partial_nodes() {
        // Five runnable CPUs over two executable nodes: the excluding node is
        // not a candidate, so the automatic route spreads over the other two.
        let host = host();
        let config = auto_groups(&host).unwrap().unwrap();
        assert_eq!((config.threads(), config.policy()), (5, NumaPolicy::Spread));
        assert_eq!(
            config.groups(&host).unwrap(),
            vec![
                PoolGroup {
                    node: 0,
                    cpus: vec![4, 5]
                },
                PoolGroup {
                    node: 2,
                    cpus: vec![6, 7, 8]
                },
            ]
        );
        // The automatic request is the explicit one an operator would write.
        assert_eq!(
            CpuPoolConfig::new(5, NumaPolicy::Spread)
                .unwrap()
                .groups(&host)
                .unwrap(),
            config.groups(&host).unwrap()
        );
    }

    #[test]
    fn auto_is_local_on_one_node_and_serial_with_one_runnable_cpu() {
        let single = Topology {
            nodes: vec![node(0, &[4, 5, 6]), node(1, &[])],
            affinity: vec![4, 5, 6],
            ..host()
        };
        let config = auto_groups(&single).unwrap().unwrap();
        assert_eq!((config.threads(), config.policy()), (3, NumaPolicy::Local));
        assert_eq!(
            config.groups(&single).unwrap(),
            vec![PoolGroup {
                node: 0,
                cpus: vec![4, 5, 6]
            }]
        );

        // One runnable CPU is a pool of one: the serial route costs nothing and
        // adds no thread, so the automatic selection requests no pool at all.
        let one = Topology {
            nodes: vec![node(0, &[4]), node(1, &[])],
            affinity: vec![4],
            ..host()
        };
        assert!(auto_groups(&one).unwrap().is_none());
        assert!(CpuSelection::Serial.build().unwrap().is_none());
    }

    #[test]
    fn an_exhausted_node_leaves_the_rotation_instead_of_overflowing() {
        let topology = Topology {
            nodes: vec![node(0, &[0]), node(1, &[1, 2, 3])],
            affinity: vec![0, 1, 2, 3],
            ..host()
        };
        assert_eq!(
            CpuPoolConfig::new(4, NumaPolicy::Spread)
                .unwrap()
                .groups(&topology)
                .unwrap(),
            vec![
                PoolGroup {
                    node: 0,
                    cpus: vec![0]
                },
                PoolGroup {
                    node: 1,
                    cpus: vec![1, 2, 3]
                },
            ]
        );
    }
}
