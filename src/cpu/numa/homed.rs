//! Pack-local placement. Plan and account before constructing any private mappings.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

use crate::{loader::TensorView, model::visit_weight_descriptors, pack::QfnPack};

use super::{
    arena::Arena,
    placement,
    plan::{self, DenseSpec, ExpertUnit, NodeSpec},
};

/// A Linux node and the budget explicitly available for private weight storage on it.
#[derive(Clone, Copy, Debug)]
pub struct HomeNode {
    pub id: u32,
    pub local_bytes_per_second: u64,
    pub capacity_bytes: u64,
}

struct Piece {
    pool: usize,
    source: Range<usize>,
    dest: usize,
}

struct TensorPlan {
    source: TensorView,
    /// Dense intervals are whole rows in order. Expert intervals are whole planes in order.
    pieces: Vec<Piece>,
    dense_stride: Option<usize>,
}

/// Checked source views and the exact destination allocation sizes. Planning does
/// not fault weight pages or reserve host resources. The caller admits the sizes
/// against workload, cgroup, and per-node limits before constructing a layout.
pub struct HomingPlan<'a> {
    pack: &'a QfnPack,
    nodes: Vec<HomeNode>,
    tensors: Vec<TensorPlan>,
    sizes: Vec<usize>,
    weight_bytes: Vec<u64>,
    traffic: Vec<(u32, u32)>,
}

impl<'a> HomingPlan<'a> {
    /// Home all streamed matrix weights and routed expert triples in the first
    /// `routed_layers` layers. The two gather tables and startup-only vectors
    /// remain mapped. The full layout uses `pack.schema().config.layers.len()`.
    /// A reduced layer count is explicitly partial placement.
    pub fn new(
        pack: &'a QfnPack,
        nodes: &[HomeNode],
        routed_layers: usize,
        total_budget_bytes: u64,
    ) -> Result<Self, String> {
        let cfg = &pack.schema().config;
        if routed_layers > cfg.layers.len() {
            return Err("routed layer limit exceeds model layers".into());
        }
        let ids: BTreeSet<_> = nodes.iter().map(|node| node.id).collect();
        if ids.len() != nodes.len() || ids.len() < 2 {
            return Err("homing needs at least two distinct nodes; use one pool without placement otherwise".into());
        }
        let page = placement::page_size().map_err(|e| e.to_string())?;
        let mut tensors = Vec::new();
        let mut dense = Vec::new();
        let mut routed: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();
        let count = cfg.moe.expert_count as usize;
        visit_weight_descriptors(|name, shape, _| {
            // Gathered cold tables and vectors decoded at bind time are not streamed
            // matrices. Report them as outside the placement coverage.
            if matches!(name, "token_embd.weight" | crate::model::NATIVE_PLE_NAME)
                || shape.len() < 2
            {
                return Ok(());
            }
            let layer = if shape.len() == 3 {
                let (block, suffix) = name
                    .strip_prefix("blk.")
                    .and_then(|s| s.split_once('.'))
                    .ok_or_else(|| format!("unexpected plane tensor {name}"))?;
                if !matches!(
                    suffix,
                    "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
                ) || shape[2] != cfg.moe.expert_count
                {
                    return Err(format!("unexpected expert layout {name}"));
                }
                let layer = block.parse::<u32>().map_err(|e| e.to_string())?;
                if layer as usize >= routed_layers {
                    return Ok(());
                }
                Some(layer)
            } else {
                None
            };
            let source = pack
                .tensor(name)
                .ok_or_else(|| format!("missing validated tensor {name}"))?;
            let stride = source
                .info()
                .dtype
                .row_bytes(shape[0])
                .ok_or_else(|| format!("invalid row size: {name}"))?;
            let plane_bytes = stride
                .checked_mul(shape[1] as usize)
                .ok_or("plane byte count overflow")?;
            let index = tensors.len();
            let dense_stride = if let Some(layer) = layer {
                if plane_bytes.checked_mul(count) != Some(source.bytes().len()) {
                    return Err(format!("unexpected expert bytes: {name}"));
                }
                routed.entry(layer).or_default().push((index, plane_bytes));
                None
            } else {
                if plane_bytes != source.bytes().len() {
                    return Err(format!("unexpected matrix bytes: {name}"));
                }
                dense.push((
                    index,
                    DenseSpec {
                        rows: shape[1],
                        row_bytes: stride as u64,
                        start_phase: None,
                    },
                ));
                Some(stride)
            };
            tensors.push(TensorPlan {
                source,
                pieces: Vec::new(),
                dense_stride,
            });
            Ok(())
        })?;

        let mut experts = Vec::new();
        // Uniform expected selection count, not the softmax mixing weight.
        let route_ppm = (1_000_000 * cfg.moe.top_k / cfg.moe.expert_count) as u32;
        for (&layer, group) in &routed {
            if group.len() != 3 {
                return Err(format!("incomplete expert triple for layer {layer}"));
            }
            let bytes = group.iter().map(|&(_, bytes)| bytes as u64).sum();
            experts.extend((0..count as u32).map(|expert| ExpertUnit {
                layer,
                expert,
                bytes,
                route_ppm,
            }));
        }
        let dense_specs: Vec<_> = dense.iter().map(|&(_, spec)| spec).collect();
        let specs: Vec<_> = nodes
            .iter()
            .map(|n| NodeSpec {
                bandwidth: n.local_bytes_per_second,
                capacity: n.capacity_bytes,
            })
            .collect();
        let plan = plan::plan(&specs, &experts, &dense_specs, &[], 0, page as u64)
            .map_err(|e| e.to_string())?;
        let mut sizes = vec![0usize; nodes.len()];
        let mut add = |index: usize, pool: usize, source: Range<usize>| -> Result<(), String> {
            let dest = sizes[pool]
                .checked_next_multiple_of(64)
                .ok_or("arena alignment overflow")?;
            sizes[pool] = dest
                .checked_add(source.len())
                .ok_or("arena byte count overflow")?;
            tensors[index].pieces.push(Piece { pool, source, dest });
            Ok(())
        };
        for ((index, _), placement) in dense.into_iter().zip(plan.dense()) {
            for rows in &placement.intervals {
                let start = rows.start_byte as usize;
                add(index, rows.node, start..start + rows.bytes as usize)?;
            }
        }
        for (&layer, group) in &routed {
            for expert in 0..count {
                let pool = plan
                    .home(layer, expert as u32)
                    .ok_or("missing expert placement")?;
                for &(index, bytes) in group {
                    add(index, pool, expert * bytes..(expert + 1) * bytes)?;
                }
            }
        }
        let mut total = 0u64;
        for (size, node) in sizes.iter_mut().zip(nodes) {
            *size = size
                .checked_next_multiple_of(page)
                .ok_or("arena page alignment overflow")?;
            if *size as u64 > node.capacity_bytes {
                return Err(format!(
                    "NUMA node {} needs {} bytes including arena padding, budget {}",
                    node.id, size, node.capacity_bytes
                ));
            }
            total = total
                .checked_add(*size as u64)
                .ok_or("total arena byte overflow")?;
        }
        if total > total_budget_bytes {
            return Err(format!(
                "NUMA plan needs {total} arena bytes, budget {total_budget_bytes}"
            ));
        }
        let weight_bytes = plan.nodes().iter().map(|n| n.weight_bytes).collect();
        let traffic = (0..nodes.len())
            .map(|i| {
                let share = plan.share_ppm(i).expect("plan node index");
                (share.target_ppm, share.achieved_ppm)
            })
            .collect();
        Ok(Self {
            pack,
            nodes: nodes.to_vec(),
            tensors,
            sizes,
            weight_bytes,
            traffic,
        })
    }

    /// Exact page-rounded allocations, including padding, in node order.
    pub fn allocation_bytes(&self) -> &[usize] {
        &self.sizes
    }

    /// Logical copied weight bytes and expected (target, planned) read shares in ppm.
    pub fn weight_bytes(&self) -> &[u64] {
        &self.weight_bytes
    }
    pub fn traffic_ppm(&self) -> &[(u32, u32)] {
        &self.traffic
    }

    /// Materialize fresh bound arenas. Refusal or any nonlocal page rejects
    /// the layout; the original pack stays read-only and no shared page is moved.
    pub fn place(self) -> Result<HomedWeights<'a>, String> {
        let mut arenas = Vec::with_capacity(self.nodes.len());
        for (pool, (&len, node)) in self.sizes.iter().zip(&self.nodes).enumerate() {
            if len == 0 {
                arenas.push(None);
                continue;
            }
            let mut segments: Vec<_> = self
                .tensors
                .iter()
                .flat_map(|tensor| {
                    tensor
                        .pieces
                        .iter()
                        .filter(move |piece| piece.pool == pool)
                        .map(|piece| (piece.dest, &tensor.source.bytes()[piece.source.clone()]))
                })
                .collect();
            segments.sort_unstable_by_key(|(offset, _)| *offset);
            let arena = Arena::copy(node.id, len, &segments).map_err(|e| e.to_string())?;
            arenas.push(Some(Arc::new(arena)));
        }
        let mut tensors = BTreeMap::new();
        for tensor in self.tensors {
            let segments = tensor
                .pieces
                .into_iter()
                .map(|p| {
                    let arena =
                        Arc::clone(arenas[p.pool].as_ref().expect("nonempty planned arena"));
                    (
                        p.source,
                        HomeSlice {
                            arena,
                            pool: p.pool,
                            start: p.dest,
                        },
                    )
                })
                .collect::<Vec<_>>();
            let homes = match tensor.dense_stride {
                Some(stride) => TensorHomes::Dense(
                    segments
                        .into_iter()
                        .map(|(bytes, slice)| RowHome {
                            rows: bytes.start / stride..bytes.end / stride,
                            slice,
                        })
                        .collect(),
                ),
                None => {
                    TensorHomes::Experts(segments.into_iter().map(|(_, slice)| slice).collect())
                }
            };
            tensors.insert(tensor.source.info().name.clone(), Arc::new(homes));
        }
        Ok(HomedWeights {
            pack: self.pack,
            nodes: self.nodes.into_iter().map(|n| n.id).collect(),
            arenas,
            tensors,
        })
    }
}

/// Immutable weight layout bound to this exact pack. CPU sessions and their
/// queued jobs retain their own references to the copied ranges.
pub struct HomedWeights<'a> {
    pub(in crate::cpu) pack: &'a QfnPack,
    pub(in crate::cpu) nodes: Vec<u32>,
    arenas: Vec<Option<Arc<Arena>>>,
    pub(in crate::cpu) tensors: BTreeMap<String, Arc<TensorHomes>>,
}

impl HomedWeights<'_> {
    /// Recheck every arena page. Reports verified arena bytes by Linux node,
    /// including alignment padding. Does not query the remaining file cache.
    pub fn verify_residency(&self) -> Result<Vec<(u32, u64)>, String> {
        self.arenas
            .iter()
            .zip(&self.nodes)
            .map(|(arena, &node)| {
                let Some(arena) = arena else {
                    return Ok((node, 0));
                };
                let report = arena.verify().map_err(|e| e.to_string())?;
                Ok((node, report.homed_bytes))
            })
            .collect()
    }
}

pub(in crate::cpu) enum TensorHomes {
    Dense(Vec<RowHome>),
    Experts(Vec<HomeSlice>),
}

pub(in crate::cpu) struct RowHome {
    pub(in crate::cpu) rows: Range<usize>,
    pub(in crate::cpu) slice: HomeSlice,
}

pub(in crate::cpu) struct HomeSlice {
    arena: Arc<Arena>,
    pub(in crate::cpu) pool: usize,
    start: usize,
}

#[cfg(all(test, target_os = "linux"))]
mod tests;

impl HomeSlice {
    pub(in crate::cpu) fn bytes(&self, range: Range<usize>) -> &[u8] {
        &self.arena.bytes()[self.start + range.start..self.start + range.end]
    }
}
