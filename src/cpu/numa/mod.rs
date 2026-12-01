//! DEV-02: explicit CPU row execution. A session never changes its execution plan mid-step.

mod arena;
pub(super) mod homed;
mod placement;
mod plan;
mod pool;
pub mod probe;
pub mod topology;

pub use homed::{HomeNode, HomedWeights, HomingPlan};
use pool::Pool;
#[cfg(test)]
pub(super) use pool::allowed_cpus;
use std::{collections::BTreeSet, fmt, ops::Range};

/// Owns worker threads and immutable placement policy, shared by sessions on one pack.
/// Construct on the latency-tolerant startup path; existing CPU constructors remain serial.
pub struct CpuExecution {
    pools: Vec<Pool>,
    worker_starts: Vec<usize>,
    workers: usize,
    nodes: Option<Vec<u32>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Worker {
    pool: usize,
    lane: usize,
}

impl fmt::Debug for CpuExecution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuExecution")
            .field("pools", &self.pools.len())
            .field("workers", &self.pools.iter().map(Pool::len).sum::<usize>())
            .finish()
    }
}

impl CpuExecution {
    /// Bind a single pool to exactly the supplied CPUs. No memory placement or
    /// process affinity changes are made by this constructor.
    pub fn single_node(cpus: &[usize]) -> Result<Self, String> {
        Self::with_pools(&[cpus])
    }

    /// Build one pool per supplied CPU group. The caller selects disjoint node
    /// groups. This constructor makes no claim about the residency of weights.
    pub fn with_pools(cpus: &[&[usize]]) -> Result<Self, String> {
        if cpus.is_empty() || cpus.iter().any(|group| group.is_empty()) {
            return Err("CPU execution requires a nonempty group for every pool".into());
        }
        let mut seen = BTreeSet::new();
        if cpus
            .iter()
            .flat_map(|group| group.iter())
            .any(|cpu| !seen.insert(cpu))
        {
            return Err("CPU execution groups must not share CPUs".into());
        }
        let mut worker_starts = Vec::with_capacity(cpus.len());
        let mut workers = 0;
        let mut pools = Vec::with_capacity(cpus.len());
        for group in cpus {
            worker_starts.push(workers);
            workers += group.len();
            pools.push(Pool::new(group).map_err(|e| e.to_string())?);
        }
        Ok(Self {
            pools,
            worker_starts,
            workers,
            nodes: None,
        })
    }

    /// Pin each pool to CPUs belonging to its Linux node. The order is the
    /// index space of the matching homing plan, not weight acquisition order.
    pub fn on_nodes(groups: &[(u32, &[usize])]) -> Result<Self, String> {
        let host = topology::Topology::discover(&topology::LiveHost).map_err(|e| e.to_string())?;
        let mut seen = BTreeSet::new();
        for &(id, cpus) in groups {
            if !seen.insert(id) {
                return Err(format!("duplicate pool for NUMA node {id}"));
            }
            let node = host
                .node(id as usize)
                .ok_or_else(|| format!("unknown NUMA node {id}"))?;
            if cpus.iter().any(|cpu| !node.cpus.contains(cpu)) {
                return Err(format!(
                    "pool CPUs {cpus:?} are not all allowed on NUMA node {id}"
                ));
            }
        }
        let cpus: Vec<_> = groups.iter().map(|&(_, cpus)| cpus).collect();
        let mut execution = Self::with_pools(&cpus)?;
        execution.nodes = Some(groups.iter().map(|&(id, _)| id).collect());
        Ok(execution)
    }

    pub(super) fn nodes(&self) -> Option<&[u32]> {
        self.nodes.as_deref()
    }

    fn worker(&self, ordinal: usize) -> Worker {
        let pool = self
            .worker_starts
            .partition_point(|&start| start <= ordinal)
            - 1;
        Worker {
            pool,
            lane: ordinal - self.worker_starts[pool],
        }
    }

    /// Row order is the output merge order. Skip dispatch when a partition would
    /// contain less than 32 KiB of packed weights per participating worker.
    pub(super) fn row_tasks(&self, rows: usize, row_bytes: usize) -> Vec<(Worker, Range<usize>)> {
        let workers = self
            .workers
            .min(rows.saturating_mul(row_bytes) / (32 * 1024));
        if workers < 2 {
            return Vec::new();
        }
        splits(0..rows, workers)
            .enumerate()
            .map(|(index, rows)| (self.worker(index), rows))
            .collect()
    }

    pub(super) fn worker_count(&self) -> usize {
        self.workers
    }

    pub(super) fn node_row_tasks(
        &self,
        pool: usize,
        rows: Range<usize>,
        row_bytes: usize,
    ) -> impl Iterator<Item = (Worker, Range<usize>)> {
        let workers = self.pools[pool]
            .len()
            .min((rows.len().saturating_mul(row_bytes) / (32 * 1024)).max(1));
        splits(rows, workers)
            .enumerate()
            .map(move |(lane, rows)| (Worker { pool, lane }, rows))
    }

    pub(super) fn expert_worker(&self, home: Option<usize>, ordinal: usize) -> Worker {
        match home {
            Some(pool) => Worker {
                pool,
                lane: ordinal % self.pools[pool].len(),
            },
            None => self.worker(ordinal % self.workers),
        }
    }

    pub(super) fn pool_count(&self) -> usize {
        self.pools.len()
    }

    pub(super) fn run_indexed<T, F>(&self, jobs: Vec<(Worker, F)>) -> Result<Vec<T>, String>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        if self.pools.len() == 1 {
            return self.pools[0]
                .run_indexed(jobs.into_iter().map(|(w, job)| (w.lane, job)).collect())
                .map_err(|e| e.to_string());
        }
        let count = jobs.len();
        let mut groups: Vec<Vec<_>> = (0..self.pools.len()).map(|_| Vec::new()).collect();
        for (index, (worker, job)) in jobs.into_iter().enumerate() {
            groups[worker.pool].push((worker.lane, move || (index, job())));
        }
        // Queue all nodes before waiting for any node. On any error, dropping
        // previously enqueued batches drains them before returning to the caller.
        let batches = self
            .pools
            .iter()
            .zip(groups)
            .filter(|(_, jobs)| !jobs.is_empty())
            .map(|(pool, jobs)| pool.begin(jobs))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
        for batch in batches {
            for (index, value) in batch.join().map_err(|e| e.to_string())? {
                results[index] = Some(value);
            }
        }
        results
            .into_iter()
            .map(|value| value.ok_or_else(|| "CPU row job did not return a result".into()))
            .collect()
    }
}

fn splits(rows: Range<usize>, workers: usize) -> impl Iterator<Item = Range<usize>> {
    let base = rows.len() / workers;
    let extra = rows.len() % workers;
    (0..workers).filter_map(move |i| {
        let start = rows.start + i * base + i.min(extra);
        let end = start + base + usize::from(i < extra);
        (start < end).then_some(start..end)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn groups_enqueue_before_join_and_restore_submission_order() {
        use std::{sync::mpsc, time::Duration};

        let cpus = allowed_cpus().unwrap();
        let Some((a, b)) = cpus
            .split_first()
            .and_then(|(a, rest)| rest.first().map(|b| (a, b)))
        else {
            return;
        };
        assert!(CpuExecution::with_pools(&[&[*a], &[*a]]).is_err());
        let exec = CpuExecution::with_pools(&[&[*a], &[*b]]).unwrap();
        let (tx, rx) = mpsc::channel();
        let jobs: Vec<(Worker, Box<dyn FnOnce() -> usize + Send>)> = vec![
            (
                exec.worker(1),
                Box::new(move || {
                    tx.send(()).unwrap();
                    20
                }),
            ),
            (
                exec.worker(0),
                Box::new(move || {
                    rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    10
                }),
            ),
            (exec.worker(1), Box::new(|| 21)),
        ];
        assert_eq!(exec.run_indexed(jobs).unwrap(), [20, 10, 21]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn error_drains_every_group_and_leaves_pools_reusable() {
        use std::{sync::mpsc, time::Duration};

        let cpus = allowed_cpus().unwrap();
        let [a, b, ..] = cpus.as_slice() else {
            return;
        };
        let exec = CpuExecution::with_pools(&[&[*a], &[*b]]).unwrap();
        let (panicking, panic_started) = mpsc::channel();
        let (done, other_finished) = mpsc::channel();
        let jobs: Vec<(Worker, Box<dyn FnOnce() -> usize + Send>)> = vec![
            (
                exec.worker(0),
                Box::new(move || {
                    panicking.send(()).unwrap();
                    panic!("first group failed");
                }),
            ),
            (
                exec.worker(1),
                Box::new(move || {
                    panic_started.recv_timeout(Duration::from_secs(5)).unwrap();
                    done.send(()).unwrap();
                    21
                }),
            ),
        ];
        assert!(exec.run_indexed(jobs).is_err());
        assert_eq!(other_finished.try_recv(), Ok(()));
        assert_eq!(exec.run_indexed(vec![(exec.worker(0), || 3)]).unwrap(), [3]);
        assert_eq!(exec.run_indexed(vec![(exec.worker(1), || 4)]).unwrap(), [4]);
    }

    #[test]
    fn splits_uneven_rows_once_in_order() {
        assert_eq!(splits(5..16, 3).collect::<Vec<_>>(), [5..9, 9..13, 13..16]);
        assert_eq!(splits(1..3, 4).collect::<Vec<_>>(), [1..2, 2..3]);
    }
}
