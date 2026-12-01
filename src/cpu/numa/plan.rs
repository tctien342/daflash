//! Deterministic weight homing and per-token traffic planning (CAC-01 / CAC-02).
//!
//! This module is pure. It reads no sysfs, maps no file and calls no kernel: the caller
//! supplies the measured nodes, the modeled weight groups and their routing weight, and
//! receives immutable homes, row intervals and traffic shares. Node indices are the
//! caller's ordering; mapping an index to a Linux node ID, touching a page and querying
//! real residency are the caller's duties (see [`super::placement`]).
//!
//! Invariants:
//! - A routed expert is homed whole. Its gate, up and down planes are one unit and share
//!   one node; the caller sums their bytes before planning.
//! - Dense tensors are split into disjoint, contiguous and exhaustive whole-row intervals.
//!   An interior cut starts on a page boundary of the real mapped address, so no page is
//!   owned by two homes.
//! - Planning is integer-only and reads no live occupancy: the same inputs produce the same
//!   plan on every run, independent of allocation or timing.
//! - Fold order is the caller's serial route order, unchanged. Several selected experts may
//!   share a node, but their outputs are folded one at a time in that order and never
//!   pre-summed, so a homed run keeps the serial accumulation order.
#![allow(dead_code)] // callers bind these APIs in their own slice

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

/// Traffic unit: one byte read every token, in parts per million of a full read.
const PPM: u128 = 1_000_000;

/// One target node as measured by the caller: its local read bandwidth `B[i][i]` in bytes
/// per second, and the bytes this plan may home on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NodeSpec {
    pub bandwidth: u64,
    pub capacity: u64,
}

/// One indivisible routing unit. `route_ppm` is the expected per-token routing weight in
/// parts per million; `1_000_000` means always selected. Uniform routing is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertUnit {
    pub layer: u32,
    pub expert: u32,
    /// Gate, up and down bytes of this expert, already summed by the caller.
    pub bytes: u64,
    pub route_ppm: u32,
}

impl ExpertUnit {
    fn units(self) -> Result<u128, PlanError> {
        (self.bytes as u128)
            .checked_mul(self.route_ppm as u128)
            .ok_or(PlanError::Overflow)
    }
}

/// A dense tensor read on every token, split by whole rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DenseSpec {
    pub rows: u64,
    /// Bytes per row, as the bound view already computes it.
    pub row_bytes: u64,
    /// `Some(address % page)` requires page-aligned cuts in a shared
    /// mapping. `None` allows every row boundary: each private arena owns
    /// its destination pages independently of the source alignment.
    pub start_phase: Option<u64>,
}

/// A whole-row block of one dense tensor with exactly one home.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowInterval {
    pub node: usize,
    pub first_row: u64,
    pub end_row: u64,
    /// Tensor-relative byte offset of the first row.
    pub start_byte: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DensePlacement {
    pub index: usize,
    pub rows: u64,
    pub row_bytes: u64,
    pub start_phase: Option<u64>,
    /// A shared layout whose interior cuts lie on page boundaries.
    pub page_aligned: bool,
    pub intervals: Vec<RowInterval>,
}

/// One expert and its single home node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertHome {
    pub layer: u32,
    pub expert: u32,
    pub node: usize,
    pub bytes: u64,
}

/// One step of the retained serial fold: the expert's own home, in route order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FoldStep {
    pub expert: u32,
    pub node: usize,
}

/// What a node's warm-up thread first-touches, in plan-local terms the caller resolves
/// against its own mapped ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TouchTarget {
    Expert {
        layer: u32,
        expert: u32,
    },
    Dense {
        index: usize,
        first_row: u64,
        end_row: u64,
    },
    Replica {
        index: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FirstTouch {
    pub node: usize,
    pub bytes: u64,
    pub target: TouchTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NodeTraffic {
    pub index: usize,
    pub bandwidth: u64,
    pub capacity: u64,
    /// Bytes read per token expected on this node if the plan were exact, in ppm-scaled units.
    pub target_units: u128,
    /// Same units, from the homes this plan actually assigned.
    pub units: u128,
    /// Homed dense blocks and whole experts.
    pub weight_bytes: u64,
    /// Replicated small tensors, charged to memory and reported apart from homed traffic.
    pub replica_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Share {
    pub target_ppm: u32,
    pub achieved_ppm: u32,
}

impl Share {
    /// Achieved minus target, in parts per million. Positive means the node carries more
    /// traffic than its local bandwidth share.
    pub(crate) fn deviation_ppm(self) -> i64 {
        self.achieved_ppm as i64 - self.target_ppm as i64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanError {
    NoNodes,
    ZeroBandwidth {
        node: usize,
    },
    BadPage {
        page: u64,
    },
    BadDense {
        index: usize,
    },
    BadRouteShare {
        layer: u32,
        expert: u32,
        route_ppm: u32,
    },
    DuplicateExpert {
        layer: u32,
        expert: u32,
    },
    ExpertTooLarge {
        layer: u32,
        expert: u32,
        bytes: u64,
        capacity: u64,
    },
    WeightCapacity {
        node: usize,
        bytes: u64,
        capacity: u64,
    },
    UnknownExpert {
        layer: u32,
        expert: u32,
    },
    Overflow,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoNodes => f.write_str("weight plan has no target node"),
            Self::ZeroBandwidth { node } => write!(f, "node {node} has no measured bandwidth"),
            Self::BadPage { page } => write!(f, "page size {page} is not a supported power of two"),
            Self::BadDense { index } => write!(f, "dense tensor {index} has invalid geometry"),
            Self::BadRouteShare {
                layer,
                expert,
                route_ppm,
            } => write!(
                f,
                "layer {layer} expert {expert} has routing weight {route_ppm} ppm"
            ),
            Self::DuplicateExpert { layer, expert } => {
                write!(f, "layer {layer} expert {expert} is planned twice")
            }
            Self::ExpertTooLarge {
                layer,
                expert,
                bytes,
                capacity,
            } => write!(
                f,
                "layer {layer} expert {expert} needs {bytes} bytes, larger than the {capacity}-byte node"
            ),
            Self::WeightCapacity {
                node,
                bytes,
                capacity,
            } => write!(
                f,
                "node {node} would hold {bytes} weight bytes over its {capacity}-byte capacity"
            ),
            Self::UnknownExpert { layer, expert } => {
                write!(f, "layer {layer} expert {expert} has no home")
            }
            Self::Overflow => f.write_str("weight plan byte or traffic count overflow"),
        }
    }
}

impl std::error::Error for PlanError {}

/// An immutable placement plan. Build once before serving; reuse for every token.
#[derive(Debug)]
pub(crate) struct PlacementPlan {
    page: u64,
    total_units: u128,
    replica_budget: u64,
    replicated: Vec<(usize, u64)>,
    experts: BTreeMap<(u32, u32), ExpertHome>,
    dense: Vec<DensePlacement>,
    nodes: Vec<NodeTraffic>,
}

/// Assign one home per expert and one row interval per node and dense tensor.
///
/// Experts are placed heaviest-first into the node with the largest remaining traffic
/// deficit, so expected bytes per node track `bandwidth` rather than expert count. A node
/// that cannot hold the next unit by capacity is skipped; a unit no node can hold fails
/// the whole plan. `replicas` are accepted in caller order while they fit
/// `replica_budget` on every node and its capacity.
pub(crate) fn plan(
    nodes: &[NodeSpec],
    experts: &[ExpertUnit],
    dense: &[DenseSpec],
    replicas: &[u64],
    replica_budget: u64,
    page: u64,
) -> Result<PlacementPlan, PlanError> {
    if nodes.is_empty() {
        return Err(PlanError::NoNodes);
    }
    if !page.is_power_of_two() || page < 512 {
        return Err(PlanError::BadPage { page });
    }
    let mut bandwidth_total = 0u128;
    for (index, node) in nodes.iter().enumerate() {
        if node.bandwidth == 0 {
            return Err(PlanError::ZeroBandwidth { node: index });
        }
        bandwidth_total = bandwidth_total
            .checked_add(node.bandwidth as u128)
            .ok_or(PlanError::Overflow)?;
    }

    let mut seen = BTreeSet::new();
    let mut units = Vec::with_capacity(experts.len());
    for unit in experts {
        if unit.route_ppm as u128 > PPM {
            return Err(PlanError::BadRouteShare {
                layer: unit.layer,
                expert: unit.expert,
                route_ppm: unit.route_ppm,
            });
        }
        if !seen.insert((unit.layer, unit.expert)) {
            return Err(PlanError::DuplicateExpert {
                layer: unit.layer,
                expert: unit.expert,
            });
        }
        units.push(unit.units()?);
    }

    let mut acc: Vec<NodeAcc> = (0..nodes.len()).map(|_| NodeAcc::default()).collect();
    let mut placements = Vec::with_capacity(dense.len());
    for (index, spec) in dense.iter().enumerate() {
        let placement = split_dense(index, spec, nodes, bandwidth_total, page)?;
        for interval in &placement.intervals {
            let node = &mut acc[interval.node];
            node.weight_bytes = node
                .weight_bytes
                .checked_add(interval.bytes)
                .ok_or(PlanError::Overflow)?;
            node.units = node
                .units
                .checked_add(interval.bytes as u128 * PPM)
                .ok_or(PlanError::Overflow)?;
        }
        placements.push(placement);
    }
    for (index, node) in nodes.iter().enumerate() {
        if acc[index].weight_bytes > node.capacity {
            return Err(PlanError::WeightCapacity {
                node: index,
                bytes: acc[index].weight_bytes,
                capacity: node.capacity,
            });
        }
    }

    let mut total_units = acc
        .iter()
        .try_fold(0u128, |sum, node| sum.checked_add(node.units))
        .ok_or(PlanError::Overflow)?;
    for unit in &units {
        total_units = total_units.checked_add(*unit).ok_or(PlanError::Overflow)?;
    }
    let targets: Vec<u128> = nodes
        .iter()
        .map(|node| total_units * node.bandwidth as u128 / bandwidth_total)
        .collect();

    let mut order: Vec<usize> = (0..experts.len()).collect();
    order.sort_by(|&a, &b| {
        let (left, right) = (&experts[a], &experts[b]);
        units[b]
            .cmp(&units[a])
            .then(left.layer.cmp(&right.layer))
            .then(left.expert.cmp(&right.expert))
    });
    let mut homes = BTreeMap::new();
    for index in order {
        let unit = experts[index];
        let mut best: Option<usize> = None;
        for (node, spec) in nodes.iter().enumerate() {
            if acc[node]
                .weight_bytes
                .checked_add(unit.bytes)
                .ok_or(PlanError::Overflow)?
                > spec.capacity
            {
                continue;
            }
            let deficit = targets[node] as i128 - acc[node].units as i128;
            match best {
                Some(current)
                    if deficit <= targets[current] as i128 - acc[current].units as i128 => {}
                _ => best = Some(node),
            }
        }
        let node = best.ok_or(PlanError::ExpertTooLarge {
            layer: unit.layer,
            expert: unit.expert,
            bytes: unit.bytes,
            capacity: nodes.iter().map(|n| n.capacity).max().unwrap_or(0),
        })?;
        acc[node].weight_bytes += unit.bytes;
        acc[node].units += units[index];
        homes.insert(
            (unit.layer, unit.expert),
            ExpertHome {
                layer: unit.layer,
                expert: unit.expert,
                node,
                bytes: unit.bytes,
            },
        );
    }

    let mut replicated = Vec::new();
    for (index, &bytes) in replicas.iter().enumerate() {
        let mut fits = true;
        for (node, spec) in nodes.iter().enumerate() {
            let Some(replica) = acc[node].replica_bytes.checked_add(bytes) else {
                fits = false;
                break;
            };
            let Some(weight) = acc[node].weight_bytes.checked_add(replica) else {
                fits = false;
                break;
            };
            if replica > replica_budget || weight > spec.capacity {
                fits = false;
                break;
            }
        }
        if fits {
            for node in &mut acc {
                node.replica_bytes += bytes;
            }
            replicated.push((index, bytes));
        }
    }

    Ok(PlacementPlan {
        page,
        total_units,
        replica_budget,
        replicated,
        experts: homes,
        dense: placements,
        nodes: nodes
            .iter()
            .enumerate()
            .map(|(index, spec)| NodeTraffic {
                index,
                bandwidth: spec.bandwidth,
                capacity: spec.capacity,
                target_units: targets[index],
                units: acc[index].units,
                weight_bytes: acc[index].weight_bytes,
                replica_bytes: acc[index].replica_bytes,
            })
            .collect(),
    })
}

#[derive(Default)]
struct NodeAcc {
    units: u128,
    weight_bytes: u64,
    replica_bytes: u64,
}

impl PlacementPlan {
    pub(crate) fn page(&self) -> u64 {
        self.page
    }

    pub(crate) fn nodes(&self) -> &[NodeTraffic] {
        &self.nodes
    }

    pub(crate) fn total_units(&self) -> u128 {
        self.total_units
    }

    pub(crate) fn replica_budget(&self) -> u64 {
        self.replica_budget
    }

    /// Small tensors accepted for replication on every node, in caller order.
    pub(crate) fn replica_sizes(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.replicated.iter().copied()
    }

    pub(crate) fn dense(&self) -> &[DensePlacement] {
        &self.dense
    }

    pub(crate) fn home(&self, layer: u32, expert: u32) -> Option<usize> {
        self.experts.get(&(layer, expert)).map(|home| home.node)
    }

    /// Target and achieved share of per-token read traffic for one node.
    pub(crate) fn share_ppm(&self, node: usize) -> Option<Share> {
        let traffic = self.nodes.get(node)?;
        let share = |units: u128| (units * PPM / self.total_units) as u32;
        Some(Share {
            target_ppm: share(traffic.target_units),
            achieved_ppm: share(traffic.units),
        })
    }

    /// The executor's fold list: `selected` experts in the caller's serial route order,
    /// each with the node that computes it. The order is copied unchanged; the caller folds
    /// the returned experts one after another and never sums a node's experts first. The
    /// shared expert is not routed: it is planned as a dense tensor and folded after the
    /// selected experts, exactly as the serial MoE does.
    pub(crate) fn fold_order(
        &self,
        layer: u32,
        selected: &[u32],
    ) -> Result<Vec<FoldStep>, PlanError> {
        selected
            .iter()
            .map(|&expert| {
                let node = self
                    .home(layer, expert)
                    .ok_or(PlanError::UnknownExpert { layer, expert })?;
                Ok(FoldStep { expert, node })
            })
            .collect()
    }

    /// Warm-up work per node, in the first-touch policy: each range is faulted by a thread
    /// pinned to its home node before serving, walking each node's list in order. This
    /// reports the policy only; it touches nothing, evicts nothing and migrates nothing.
    pub(crate) fn first_touch(&self) -> Vec<FirstTouch> {
        let mut touch = Vec::new();
        for (node, traffic) in self.nodes.iter().enumerate() {
            for placement in &self.dense {
                for interval in &placement.intervals {
                    if interval.node != node {
                        continue;
                    }
                    touch.push(FirstTouch {
                        node,
                        bytes: interval.bytes,
                        target: TouchTarget::Dense {
                            index: placement.index,
                            first_row: interval.first_row,
                            end_row: interval.end_row,
                        },
                    });
                }
            }
            for home in self.experts.values() {
                if home.node == node {
                    touch.push(FirstTouch {
                        node,
                        bytes: home.bytes,
                        target: TouchTarget::Expert {
                            layer: home.layer,
                            expert: home.expert,
                        },
                    });
                }
            }
            if traffic.replica_bytes != 0 {
                for &(index, bytes) in &self.replicated {
                    touch.push(FirstTouch {
                        node,
                        bytes,
                        target: TouchTarget::Replica { index },
                    });
                }
            }
        }
        touch
    }
}

/// Split one dense tensor by rows in proportion to node bandwidth. Shared
/// mappings need page boundaries; distinct private arenas need only row cuts.
fn split_dense(
    index: usize,
    spec: &DenseSpec,
    nodes: &[NodeSpec],
    bandwidth_total: u128,
    page: u64,
) -> Result<DensePlacement, PlanError> {
    if spec.rows == 0 || spec.row_bytes == 0 || spec.start_phase.is_some_and(|phase| phase >= page)
    {
        return Err(PlanError::BadDense { index });
    }
    let total_bytes = spec
        .rows
        .checked_mul(spec.row_bytes)
        .ok_or(PlanError::Overflow)?;
    let count = nodes.len() as u64;
    let mut intervals = Vec::with_capacity(nodes.len());
    let mut first_row = 0u64;
    let mut cumulative_bandwidth = 0u128;
    for (node, spec_node) in nodes.iter().enumerate() {
        cumulative_bandwidth += spec_node.bandwidth as u128;
        let reserve = count - 1 - node as u64;
        let end_row = if reserve == 0 {
            spec.rows
        } else {
            if spec.rows <= first_row.saturating_add(reserve) {
                continue; // too few rows left to give this node a block
            }
            let aim = (total_bytes as u128 * cumulative_bandwidth / bandwidth_total) as u64;
            let cut = match spec.start_phase {
                Some(phase) => aligned_cut(spec, phase, page, aim, first_row, spec.rows - reserve),
                None => Some((aim / spec.row_bytes).clamp(first_row + 1, spec.rows - reserve)),
            };
            match cut {
                Some(row) => row,
                None => continue, // this node's share folds into the next one
            }
        };
        if end_row <= first_row {
            continue;
        }
        let rows = end_row - first_row;
        intervals.push(RowInterval {
            node,
            first_row,
            end_row,
            start_byte: first_row
                .checked_mul(spec.row_bytes)
                .ok_or(PlanError::Overflow)?,
            bytes: rows
                .checked_mul(spec.row_bytes)
                .ok_or(PlanError::Overflow)?,
        });
        first_row = end_row;
    }
    let page_aligned = spec.start_phase.is_some_and(|phase| {
        intervals.iter().skip(1).all(|interval| {
            (phase as u128 + interval.start_byte as u128).is_multiple_of(page as u128)
        })
    });
    Ok(DensePlacement {
        index,
        rows: spec.rows,
        row_bytes: spec.row_bytes,
        start_phase: spec.start_phase,
        page_aligned,
        intervals,
    })
}

/// The largest row at or below `aim` bytes, above `first_row`, and not past `max_row`,
/// whose start lies on a page boundary of the mapped address.
fn aligned_cut(
    spec: &DenseSpec,
    phase: u64,
    page: u64,
    aim: u64,
    first_row: u64,
    max_row: u64,
) -> Option<u64> {
    let gcd = gcd(spec.row_bytes, page);
    if !phase.is_multiple_of(gcd) {
        return None; // no row can start a page for this mapping
    }
    let stride = page / gcd;
    let mut remainder = 0u64;
    while !(phase as u128 + remainder as u128 * spec.row_bytes as u128).is_multiple_of(page as u128)
    {
        remainder += 1;
        if remainder >= stride {
            return None;
        }
    }
    let top = (aim / spec.row_bytes).min(max_row);
    if top < remainder {
        return None;
    }
    let cut = remainder + (top - remainder) / stride * stride;
    (cut > first_row).then_some(cut)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(bandwidth: u64, capacity: u64) -> NodeSpec {
        NodeSpec {
            bandwidth,
            capacity,
        }
    }

    fn expert(layer: u32, expert: u32, bytes: u64, route_ppm: u32) -> ExpertUnit {
        ExpertUnit {
            layer,
            expert,
            bytes,
            route_ppm,
        }
    }

    #[test]
    fn uneven_bandwidth_assigns_whole_experts_to_exact_byte_targets() {
        // 34:68 GB/s is the reference host's one-third / two-thirds split.
        let nodes = [node(34, 1 << 40), node(68, 1 << 40)];
        let experts: Vec<_> = (0..3).map(|e| expert(0, e, 300, PPM as u32)).collect();
        let plan = plan(&nodes, &experts, &[], &[], 0, 4096).unwrap();
        let homes: Vec<_> = (0..3).map(|e| plan.home(0, e).unwrap()).collect();
        assert_eq!(homes, [1, 0, 1]);
        assert_eq!(
            plan.nodes()
                .iter()
                .map(|n| n.weight_bytes)
                .collect::<Vec<_>>(),
            [300, 600]
        );
        for node in plan.nodes() {
            let share = plan.share_ppm(node.index).unwrap();
            assert_eq!(share.deviation_ppm(), 0, "node {}", node.index);
        }
        assert_eq!(plan.share_ppm(0).unwrap().target_ppm, 333_333);
        assert_eq!(plan.share_ppm(1).unwrap().achieved_ppm, 666_666);
    }

    #[test]
    fn routing_weight_not_expert_count_drives_the_traffic_split() {
        let nodes = [node(1, 1 << 40), node(2, 1 << 40)];
        // One hot expert outweighs the two cold ones; bytes are equal.
        let experts = [
            expert(1, 7, 100, 900_000),
            expert(1, 2, 100, 50_000),
            expert(1, 9, 100, 50_000),
        ];
        let plan = plan(&nodes, &experts, &[], &[], 0, 4096).unwrap();
        assert_eq!(plan.home(1, 7), Some(1));
        assert_eq!(plan.home(1, 2), Some(0));
        assert_eq!(plan.total_units(), 100 * PPM);
        assert_eq!(plan.nodes()[1].units, 90 * PPM);
        assert_eq!(plan.nodes()[0].units, 10 * PPM);
    }

    #[test]
    fn expert_group_is_one_unit_even_with_several_planes_and_capacity_skips_a_node() {
        let nodes = [node(10, 800), node(90, 10_000)];
        // Gate+up+down already summed by the caller: a single 900-byte unit.
        let experts = [expert(3, 11, 900, PPM as u32)];
        let plan = plan(&nodes, &experts, &[], &[], 0, 4096).unwrap();
        assert_eq!(plan.home(3, 11), Some(1), "node 0 cannot hold 900 bytes");
        assert_eq!(plan.nodes()[0].weight_bytes, 0);
        assert_eq!(plan.nodes()[1].weight_bytes, 900);
        assert_eq!(plan.nodes()[1].units, 900 * PPM);
    }

    #[test]
    fn dense_intervals_cover_every_row_once_and_cut_on_page_boundaries() {
        let nodes = [node(1, 1 << 30), node(3, 1 << 30)];
        let dense = [DenseSpec {
            rows: 1024,
            row_bytes: 64,
            start_phase: Some(0),
        }];
        let plan = plan(&nodes, &[], &dense, &[], 0, 4096).unwrap();
        let placement = &plan.dense()[0];
        assert!(placement.page_aligned);
        assert_eq!(
            placement
                .intervals
                .iter()
                .map(|i| (i.node, i.first_row, i.end_row))
                .collect::<Vec<_>>(),
            [(0, 0, 256), (1, 256, 1024)]
        );
        assert_eq!(placement.intervals[0].bytes, 16_384);
        assert_eq!(placement.intervals[1].bytes, 49_152);
        let mut row = 0;
        for interval in &placement.intervals {
            assert_eq!(interval.first_row, row);
            assert_eq!(interval.start_byte, row * 64);
            assert_eq!(interval.end_row - interval.first_row, interval.bytes / 64);
            row = interval.end_row;
        }
        assert_eq!(row, 1024);
    }

    #[test]
    fn private_arena_splits_at_whole_rows_even_off_page_grid() {
        let nodes = [node(1, 1 << 30), node(1, 1 << 30)];
        let dense = [DenseSpec {
            rows: 22,
            row_bytes: 88,
            start_phase: None,
        }];
        let plan = plan(&nodes, &[], &dense, &[], 0, 4096).unwrap();
        let ranges = &plan.dense()[0].intervals;
        assert_eq!(ranges.len(), 2);
        assert_eq!(
            (ranges[0].node, ranges[0].first_row, ranges[0].end_row),
            (0, 0, 11)
        );
        assert_eq!(
            (ranges[1].node, ranges[1].first_row, ranges[1].end_row),
            (1, 11, 22)
        );
        assert_eq!(ranges[1].start_byte, 968);
    }

    #[test]
    fn unaligned_mapping_phase_offset_keeps_interior_cuts_page_exact() {
        let nodes = [node(1, 1 << 30), node(1, 1 << 30)];
        // Row starts are page-aligned when 64 + r * 64 is a multiple of 4096.
        let dense = [DenseSpec {
            rows: 512,
            row_bytes: 64,
            start_phase: Some(64),
        }];
        let plan = plan(&nodes, &[], &dense, &[], 0, 4096).unwrap();
        let placement = &plan.dense()[0];
        assert!(placement.page_aligned);
        assert_eq!(placement.intervals.len(), 2);
        for interval in placement.intervals.iter().skip(1) {
            assert_eq!(
                (placement.start_phase.unwrap() + interval.start_byte) % 4096,
                0,
                "cut at row {}",
                interval.first_row
            );
        }
    }

    #[test]
    fn a_phase_off_the_page_grid_leaves_the_tensor_whole_on_the_widest_node() {
        let nodes = [node(1, 1 << 30), node(4, 1 << 30)];
        let dense = [DenseSpec {
            rows: 512,
            row_bytes: 64,
            start_phase: Some(36), // 36 is not a multiple of gcd(64, 4096) == 64
        }];
        let plan = plan(&nodes, &[], &dense, &[], 0, 4096).unwrap();
        let placement = &plan.dense()[0];
        assert_eq!(placement.intervals.len(), 1);
        assert_eq!(placement.intervals[0].node, 1);
        assert_eq!(placement.intervals[0].end_row, 512);
    }

    #[test]
    fn a_tensor_too_small_to_cut_on_a_page_boundary_is_not_split() {
        let nodes = [node(1, 1 << 30), node(1, 1 << 30), node(1, 1 << 30)];
        let dense = [DenseSpec {
            rows: 40,
            row_bytes: 96,
            start_phase: Some(0),
        }];
        let plan = plan(&nodes, &[], &dense, &[], 0, 4096).unwrap();
        let placement = &plan.dense()[0];
        assert_eq!(placement.intervals.len(), 1);
        assert_eq!(placement.intervals[0].end_row, 40);
    }

    #[test]
    fn replicas_are_per_node_charged_to_memory_and_accepted_in_caller_order() {
        let nodes = [node(1, 40_000), node(1, 40_000)];
        let dense = [DenseSpec {
            rows: 256,
            row_bytes: 64,
            start_phase: Some(0),
        }];
        let plan = plan(&nodes, &[], &dense, &[600, 600, 400], 1_000, 4096).unwrap();
        assert_eq!(
            plan.replica_sizes().collect::<Vec<_>>(),
            [(0, 600), (2, 400)]
        );
        assert_eq!(plan.replica_budget(), 1_000);
        for node in plan.nodes() {
            assert_eq!(node.replica_bytes, 1_000);
            assert_eq!(node.weight_bytes, 8_192);
            assert!(node.weight_bytes + node.replica_bytes <= node.capacity);
        }
        let touch = plan.first_touch();
        assert!(
            touch
                .iter()
                .any(|t| matches!(t.target, TouchTarget::Replica { index: 2 }))
        );
        assert!(
            !touch
                .iter()
                .any(|t| matches!(t.target, TouchTarget::Replica { index: 1 }))
        );
        assert!(
            touch
                .iter()
                .any(|t| matches!(t.target, TouchTarget::Replica { index: 2 }) && t.bytes == 400)
        );
    }

    #[test]
    fn fold_order_is_the_serial_route_order_and_never_reorders_by_home() {
        let nodes = [node(1, 1 << 30), node(1, 1 << 30)];
        let experts = [
            expert(5, 3, 100, PPM as u32),
            expert(5, 1, 100, PPM as u32),
            expert(5, 2, 100, PPM as u32),
        ];
        let plan = plan(&nodes, &experts, &[], &[], 0, 4096).unwrap();
        // The router's own weight-descending order, not expert index order.
        let steps = plan.fold_order(5, &[3, 1, 2]).unwrap();
        assert_eq!(
            steps.iter().map(|s| s.expert).collect::<Vec<_>>(),
            [3, 1, 2]
        );
        for step in &steps {
            assert_eq!(step.node, plan.home(5, step.expert).unwrap());
        }
        assert_eq!(
            plan.fold_order(5, &[3, 4]),
            Err(PlanError::UnknownExpert {
                layer: 5,
                expert: 4
            })
        );
    }

    #[test]
    fn first_touch_lists_every_homed_range_on_its_own_node_in_order() {
        let nodes = [node(1, 1 << 30), node(1, 1 << 30)];
        let experts = [expert(0, 0, 10, PPM as u32), expert(0, 1, 10, PPM as u32)];
        let dense = [DenseSpec {
            rows: 128,
            row_bytes: 64,
            start_phase: Some(0),
        }];
        let plan = plan(&nodes, &experts, &dense, &[], 0, 4096).unwrap();
        let touch = plan.first_touch();
        assert_eq!(touch.len(), 4);
        // One node's ranges are walked together: its row block, then its whole experts.
        assert_eq!(
            touch.iter().map(|t| t.node).collect::<Vec<_>>(),
            [0, 0, 1, 1]
        );
        for (entry, expected) in touch.iter().zip([4_096u64, 10, 4_096, 10]) {
            assert_eq!(entry.bytes, expected);
        }
        for entry in &touch {
            match entry.target {
                TouchTarget::Dense {
                    index,
                    first_row,
                    end_row,
                } => {
                    let interval = plan.dense()[index]
                        .intervals
                        .iter()
                        .find(|i| i.first_row == first_row && i.end_row == end_row)
                        .expect("touch target is a planned interval");
                    assert_eq!(entry.node, interval.node);
                    assert_eq!(entry.bytes, interval.bytes);
                }
                TouchTarget::Expert { layer, expert } => {
                    assert_eq!(Some(entry.node), plan.home(layer, expert));
                }
                other => panic!("unexpected touch target {other:?}"),
            }
        }
        assert_eq!(touch[3].node, 1);
        assert!(matches!(
            touch[3].target,
            TouchTarget::Expert { expert: 1, .. }
        ));
    }

    #[test]
    fn invalid_inputs_fail_closed_instead_of_planning_a_partial_home() {
        assert_eq!(
            plan(&[], &[], &[], &[], 0, 4096).map(|_| ()),
            Err(PlanError::NoNodes)
        );
        assert_eq!(
            plan(&[node(0, 1)], &[], &[], &[], 0, 4096).map(|_| ()),
            Err(PlanError::ZeroBandwidth { node: 0 })
        );
        assert_eq!(
            plan(&[node(1, 1)], &[], &[], &[], 0, 3_000).map(|_| ()),
            Err(PlanError::BadPage { page: 3_000 })
        );
        assert_eq!(
            plan(
                &[node(1, 1 << 20)],
                &[expert(0, 0, 10, 1_000_001)],
                &[],
                &[],
                0,
                4096
            )
            .map(|_| ()),
            Err(PlanError::BadRouteShare {
                layer: 0,
                expert: 0,
                route_ppm: 1_000_001
            })
        );
        assert_eq!(
            plan(
                &[node(1, 1 << 20)],
                &[expert(0, 0, 10, 1), expert(0, 0, 10, 1)],
                &[],
                &[],
                0,
                4096
            )
            .map(|_| ()),
            Err(PlanError::DuplicateExpert {
                layer: 0,
                expert: 0
            })
        );
        assert_eq!(
            plan(&[node(1, 64)], &[expert(0, 0, 128, 1)], &[], &[], 0, 4096).map(|_| ()),
            Err(PlanError::ExpertTooLarge {
                layer: 0,
                expert: 0,
                bytes: 128,
                capacity: 64
            })
        );
        assert_eq!(
            plan(
                &[node(1, 64)],
                &[],
                &[DenseSpec {
                    rows: 2,
                    row_bytes: 64,
                    start_phase: Some(0)
                }],
                &[],
                0,
                4096
            )
            .map(|_| ()),
            Err(PlanError::WeightCapacity {
                node: 0,
                bytes: 128,
                capacity: 64
            })
        );
        assert_eq!(
            plan(
                &[node(1, 1 << 20)],
                &[],
                &[DenseSpec {
                    rows: 0,
                    row_bytes: 64,
                    start_phase: Some(0)
                }],
                &[],
                0,
                4096
            )
            .map(|_| ()),
            Err(PlanError::BadDense { index: 0 })
        );
    }

    #[test]
    fn a_single_node_plan_homes_everything_with_no_split() {
        let nodes = [node(68, 1 << 40)];
        let experts = [expert(0, 0, 10, 500_000), expert(0, 1, 10, 500_000)];
        let dense = [DenseSpec {
            rows: 256,
            row_bytes: 64,
            start_phase: Some(0),
        }];
        let plan = plan(&nodes, &experts, &dense, &[8], 1 << 20, 4096).unwrap();
        assert_eq!(plan.dense()[0].intervals.len(), 1);
        assert_eq!(plan.home(0, 1), Some(0));
        assert_eq!(plan.share_ppm(0).unwrap().achieved_ppm, PPM as u32);
        assert_eq!(plan.replica_sizes().collect::<Vec<_>>(), [(0, 8)]);
        assert_eq!(plan.first_touch().len(), 4);
    }
}
