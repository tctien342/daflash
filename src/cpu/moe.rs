//! Softmax over all experts, normalized top-K and a separately gated shared expert.
use crate::kernels::q5_linked::{Q5DownOutcome, Q5DownPolicy, offer_q5_down};
use std::sync::Arc;

use super::{
    CpuError, finite,
    numa::CpuExecution,
    packed::{Binding, Packed},
    sigmoid, silu, zeros,
};

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod q5_routed_tests;

struct Expert {
    gate: Packed,
    up: Packed,
    down: Packed,
}

impl Expert {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn run_miss(&self, expert: Option<usize>, x: &[f32]) -> Result<Vec<f32>, CpuError> {
        self.run(
            expert.unwrap_or(0),
            x,
            expert.map(|_| Q5DownPolicy::portable()).as_ref(),
            #[cfg(test)]
            None,
        )
    }

    fn serial_view(&self) -> Self {
        Self {
            gate: self.gate.serial_view(),
            up: self.up.serial_view(),
            down: self.down.serial_view(),
        }
    }

    fn run(
        &self,
        plane: usize,
        x: &[f32],
        routed_policy: Option<&Q5DownPolicy<'_>>,
        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))] mut observe: Option<
            &mut q5_routed_tests::DownWitness,
        >,
    ) -> Result<Vec<f32>, CpuError> {
        let routed = routed_policy.is_some();
        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
        let routed = routed && !routed_policy.is_some_and(Q5DownPolicy::ordered_fixture);
        let (gate, mut up) = if routed {
            self.gate.mv_expert_gate_up(&self.up, plane, x)?
        } else {
            (self.gate.mv_plane(plane, x)?, self.up.mv_plane(plane, x)?)
        };
        for (u, g) in up.iter_mut().zip(gate) {
            *u *= silu(g);
        }
        let offered = routed_policy
            .map(|policy| offer_q5_down(self.down.q5_down_plane(plane), &up, policy))
            .transpose()
            .map_err(|err| self.down.error(err.to_string()))?;
        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
        if let Some(witness) = observe.as_mut() {
            witness.offer(plane, &up, offered.as_ref().expect("routed offer"));
        }
        let output = match offered {
            Some(Q5DownOutcome::Completed { output, .. }) => output,
            Some(Q5DownOutcome::Declined(_)) | None if routed => {
                self.down.mv_expert_plane(plane, &up)?
            }
            Some(Q5DownOutcome::Declined(_)) | None => self.down.mv_plane(plane, &up)?,
        };
        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
        if let Some(witness) = observe {
            witness.output(&output);
        }
        Ok(output)
    }
}

/// The shared expert is the final rank and has no routed plane ID.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
type GpuRank = (Option<usize>, f32, Option<Vec<f32>>);

// A CPU wave is a self-contained row dependency graph. Each selected rank owns
// its intermediate and final rows; worker jobs can progress without another
// specific lane entering the wave. No nested submission or cross-pool wait.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod miss_wave {
    use super::*;
    use crate::cpu::packed::RowActivation;
    use std::{
        collections::VecDeque,
        ops::Range,
        sync::{Condvar, Mutex, MutexGuard, OnceLock},
    };

    const GATE_ROWS: usize = 128;
    const DOWN_ROWS: usize = 256;

    struct Weights {
        expert: Expert,
        gate: Arc<RowActivation>,
        up: Arc<RowActivation>,
        routed: bool,
    }

    impl Weights {
        fn new(expert: &Expert, input: &[f32], routed: bool) -> Result<Self, CpuError> {
            let gate = Arc::new(expert.gate.prepare_wave(input, routed)?);
            let up = if expert.gate.same_activation(&expert.up) {
                Arc::clone(&gate)
            } else {
                Arc::new(expert.up.prepare_wave(input, routed)?)
            };
            Ok(Self {
                expert: expert.serial_view(),
                gate,
                up,
                routed,
            })
        }
    }

    struct Rank {
        kind: usize,
        plane: usize,
        down: OnceLock<RowActivation>,
    }

    struct Output {
        hidden: Vec<f32>,
        gates_left: usize,
        down: Vec<f32>,
    }

    enum Rows {
        Gate(Range<usize>),
        Down(Range<usize>),
    }

    struct Tile {
        slot: usize,
        rows: Rows,
    }

    struct Pending {
        ready: VecDeque<Tile>,
        in_flight: usize,
        cancelled: bool,
        outputs: Vec<Output>,
    }

    struct Wave {
        weights: [Option<Weights>; 2],
        ranks: Vec<Rank>,
        queue: Mutex<Pending>,
        changed: Condvar,
    }

    impl Wave {
        fn lock(&self) -> MutexGuard<'_, Pending> {
            // A worker unwind also drops the cancellation guard, even if the
            // panic occurred with the queue held. The batch will not publish.
            self.queue.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn take(&self) -> Option<Tile> {
            let mut queue = self.lock();
            loop {
                if queue.cancelled {
                    return None;
                }
                if let Some(tile) = queue.ready.pop_front() {
                    queue.in_flight += 1;
                    return Some(tile);
                }
                if queue.in_flight == 0 {
                    return None;
                }
                // A current producer still holds a tile. Waiting never
                // depends on a lane that has not entered this batch.
                queue = self.changed.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        }

        fn run_tile(&self, tile: Tile) -> Result<(), CpuError> {
            let rank = &self.ranks[tile.slot];
            let w = self.weights[rank.kind]
                .as_ref()
                .expect("prepared rank weights");
            match tile.rows {
                Rows::Gate(rows) => {
                    let gate =
                        w.expert
                            .gate
                            .project_wave_rows(rank.plane, rows.clone(), &w.gate)?;
                    let mut up = w
                        .expert
                        .up
                        .project_wave_rows(rank.plane, rows.clone(), &w.up)?;
                    for (u, g) in up.iter_mut().zip(gate) {
                        *u *= silu(g);
                    }
                    let hidden = {
                        let mut queue = self.lock();
                        let slot = &mut queue.outputs[tile.slot];
                        slot.hidden[rows].copy_from_slice(&up);
                        slot.gates_left -= 1;
                        (slot.gates_left == 0).then(|| std::mem::take(&mut slot.hidden))
                    };
                    if let Some(hidden) = hidden {
                        // Last gate tile owns this prepared operand. Keep the
                        // tile in flight while encoding, and expose down work
                        // only once the immutable operand is published.
                        let operand = w.expert.down.prepare_wave(&hidden, w.routed)?;
                        assert!(rank.down.set(operand).is_ok());
                        let mut queue = self.lock();
                        queue
                            .ready
                            .extend(tiles(w.expert.down.rows(), DOWN_ROWS).map(|rows| Tile {
                                slot: tile.slot,
                                rows: Rows::Down(rows),
                            }));
                        self.changed.notify_all();
                    }
                }
                Rows::Down(rows) => {
                    let input = rank.down.get().expect("down work after preparation");
                    let result =
                        w.expert
                            .down
                            .project_wave_rows(rank.plane, rows.clone(), input)?;
                    self.lock().outputs[tile.slot].down[rows].copy_from_slice(&result);
                }
            }
            let mut queue = self.lock();
            queue.in_flight -= 1;
            if queue.in_flight == 0 {
                self.changed.notify_all();
            }
            Ok(())
        }

        fn drain(&self) -> Result<(), CpuError> {
            struct Cancel<'a>(Option<&'a Wave>);
            impl Drop for Cancel<'_> {
                fn drop(&mut self) {
                    if let Some(wave) = self.0 {
                        wave.lock().cancelled = true;
                        wave.changed.notify_all();
                    }
                }
            }
            let mut guard = Cancel(Some(self));
            while let Some(tile) = self.take() {
                self.run_tile(tile)?;
            }
            guard.0 = None;
            Ok(())
        }
    }

    fn tiles(rows: usize, grain: usize) -> impl Iterator<Item = Range<usize>> {
        (0..rows)
            .step_by(grain)
            .map(move |start| start..rows.min(start + grain))
    }

    /// One batch over the only configured pool. A different home/execution
    /// policy keeps the existing V5 dispatch rather than moving a projection.
    pub(super) fn project(
        moe: &Moe,
        execution: &CpuExecution,
        input: &[f32],
        misses: &[(usize, Option<usize>)],
    ) -> Result<Option<Vec<Vec<f32>>>, CpuError> {
        if execution.pool_count() != 1 || execution.worker_count() < 2 {
            return Ok(None);
        }
        let mut weights = [None, None];
        let mut ranks = Vec::with_capacity(misses.len());
        let mut outputs = Vec::with_capacity(misses.len());
        let mut ready = VecDeque::new();
        for (slot, &(_, expert)) in misses.iter().enumerate() {
            let w = moe.miss_weights(expert);
            let plane = expert.unwrap_or(0);
            if w.gate.rows() != w.up.rows()
                || !w.gate.wave_plane(plane, 0)?
                || !w.up.wave_plane(plane, 0)?
                || !w.down.wave_plane(plane, 0)?
            {
                return Ok(None);
            }
            let kind = usize::from(expert.is_none());
            if weights[kind].is_none() {
                weights[kind] = Some(Weights::new(w, input, expert.is_some())?);
            }
            ranks.push(Rank {
                kind,
                plane,
                down: OnceLock::new(),
            });
            let hidden = w.gate.rows();
            outputs.push(Output {
                hidden: zeros(hidden)?,
                gates_left: hidden.div_ceil(GATE_ROWS),
                down: zeros(w.down.rows())?,
            });
            ready.extend(tiles(hidden, GATE_ROWS).map(|rows| Tile {
                slot,
                rows: Rows::Gate(rows),
            }));
        }
        let wave = Arc::new(Wave {
            weights,
            ranks,
            queue: Mutex::new(Pending {
                ready,
                in_flight: 0,
                cancelled: false,
                outputs,
            }),
            changed: Condvar::new(),
        });
        let jobs = (0..execution.worker_count())
            .map(|lane| {
                let wave = Arc::clone(&wave);
                (execution.expert_worker(None, lane), move || wave.drain())
            })
            .collect();
        for result in execution
            .run_indexed(jobs)
            .map_err(|err| moe.router.error(err))?
        {
            result?;
        }
        let mut queue = wave.lock();
        debug_assert!(queue.ready.is_empty() && queue.in_flight == 0 && !queue.cancelled);
        Ok(Some(
            std::mem::take(&mut queue.outputs)
                .into_iter()
                .map(|o| o.down)
                .collect(),
        ))
    }
}

pub(super) struct Moe {
    router: Packed,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    hybrid_router: std::sync::OnceLock<Option<Arc<crate::kernels::exact_f32::ExactF32Rows>>>,
    routed: Expert,
    shared_router: Packed,
    shared: Expert,
    k: usize,
    execution: Option<Arc<CpuExecution>>,
}

impl Moe {
    pub(super) fn load(
        source: Binding<'_>,
        layer: usize,
        width: usize,
        hidden: usize,
        shared: usize,
        count: usize,
        k: usize,
    ) -> Result<Self, CpuError> {
        let get = |suffix, dims: &[usize]| {
            Packed::bind(source, &format!("blk.{layer}.ffn_{suffix}.weight"), dims)
        };
        Ok(Self {
            router: get("gate_inp", &[width, count])?,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            hybrid_router: std::sync::OnceLock::new(),
            routed: Expert {
                gate: get("gate_exps", &[width, hidden, count])?,
                up: get("up_exps", &[width, hidden, count])?,
                down: get("down_exps", &[hidden, width, count])?,
            },
            shared_router: get("gate_inp_shexp", &[width])?,
            shared: Expert {
                gate: get("gate_shexp", &[width, shared])?,
                up: get("up_shexp", &[width, shared])?,
                down: get("down_shexp", &[shared, width])?,
            },
            k,
            execution: source.execution.cloned(),
        })
    }

    pub(super) fn run(&self, x: &[f32]) -> Result<Vec<f32>, CpuError> {
        if let Some(execution) = &self.execution {
            if execution.worker_count() > 1
                && (self.k > 1 || self.routed.gate.expert_home(0).is_some())
            {
                return self.run_workers(x, execution);
            }
        }
        self.run_inner(
            x,
            &Q5DownPolicy::portable(),
            #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
            None,
        )
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn hybrid_router_logits(&self, x: &[f32]) -> Result<Vec<f32>, CpuError> {
        match self
            .hybrid_router
            .get_or_init(|| self.router.compact_router())
        {
            Some(packed) => self.router.mv_compact_router(x, packed),
            None => self.router.mv(x),
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn route_hybrid(&self, x: &[f32]) -> Result<(Vec<(usize, f32)>, f32), CpuError> {
        self.route_projected(x, self.hybrid_router_logits(x)?)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn route_projected(
        &self,
        x: &[f32],
        logits: Vec<f32>,
    ) -> Result<(Vec<(usize, f32)>, f32), CpuError> {
        Ok((
            route_with_selection::<true>(logits, self.k)?,
            sigmoid(self.shared_router.mv(x)?[0]),
        ))
    }

    /// Hits stay in CUDA rank order. The coordinator submits CPU misses to
    /// the same execution handle bound to every host projection in this graph.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn run_gpu(
        &self,
        x: &[f32],
        layer: usize,
        gpu: &mut crate::gpu_experts::GpuExperts<'_>,
        router: Option<&mut crate::gpu_experts::HcDevice>,
    ) -> Result<Vec<f32>, CpuError> {
        use super::eval_profile::{Op, measure};
        let (ranks, weight) = self.gpu_route(x, layer, router)?;
        let slots = measure(Op::CudaExpert, || {
            gpu.project_layer(layer, x, ranks.iter().map(|&(id, _)| id))
        });
        self.complete_gpu(x, layer, gpu, ranks, weight, slots)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn run_gpu_prefill(
        &self,
        inputs: &[&[f32]],
        layer: usize,
        gpu: &mut crate::gpu_experts::GpuExperts<'_>,
        mut router: Option<&mut crate::gpu_experts::HcDevice>,
        whole_layer: bool,
    ) -> Result<Vec<Vec<f32>>, CpuError> {
        use super::eval_profile::{Op, measure};
        let routes = match router.as_deref_mut() {
            Some(router) if whole_layer && router.has_prefill_router() => {
                self.gpu_route_prefill(inputs, layer, router)?
            }
            _ => inputs
                .iter()
                .map(|&x| self.gpu_route(x, layer, router.as_deref_mut()))
                .collect::<Result<Vec<_>, _>>()?,
        };
        let ids: Vec<Vec<usize>> = routes
            .iter()
            .map(|(ranks, _)| ranks.iter().map(|&(id, _)| id).collect())
            .collect();
        let work: Vec<_> = inputs
            .iter()
            .copied()
            .zip(ids.iter().map(Vec::as_slice))
            .collect();
        if whole_layer && gpu.prefill_folds_on_device() {
            let weights: Vec<_> = routes
                .iter()
                .flat_map(|(ranks, shared)| {
                    ranks
                        .iter()
                        .map(|&(_, weight)| weight)
                        .chain(std::iter::once(*shared))
                })
                .collect();
            return measure(Op::CudaExpert, || {
                gpu.project_prefill_folded(layer, &work, &weights)
            })
            .map_err(|error| self.router.error(error));
        }
        let outputs = measure(Op::CudaExpert, || {
            if whole_layer {
                gpu.project_prefill_long(layer, &work)
            } else {
                gpu.project_prefill_layer(layer, &work)
            }
        })
        .map_err(|error| self.router.error(error))?;
        if whole_layer && outputs.iter().flatten().any(Option::is_none) {
            return Err(CpuError::Graph("incomplete whole-layer expert result"));
        }
        if outputs.len() != inputs.len() {
            return Err(CpuError::Graph("expert prefill output cardinality"));
        }
        inputs
            .iter()
            .zip(routes)
            .zip(outputs)
            .map(|((&x, (ranks, weight)), slots)| {
                self.complete_gpu(x, layer, gpu, ranks, weight, slots)
            })
            .collect()
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn gpu_route_prefill(
        &self,
        inputs: &[&[f32]],
        layer: usize,
        router: &mut crate::gpu_experts::HcDevice,
    ) -> Result<Vec<(Vec<(usize, f32)>, f32)>, CpuError> {
        use super::eval_profile::{Op, measure};
        measure(Op::Router, || {
            let mut logits = inputs
                .iter()
                .map(|_| zeros(self.router.rows()))
                .collect::<Result<Vec<_>, _>>()?;
            router
                .project_router_prefill(layer, inputs, &mut logits)
                .map_err(CpuError::GpuRouter)?;
            inputs
                .iter()
                .zip(logits)
                .map(|(&x, scores)| self.route_projected(x, scores))
                .collect()
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn gpu_route(
        &self,
        x: &[f32],
        layer: usize,
        router: Option<&mut crate::gpu_experts::HcDevice>,
    ) -> Result<(Vec<(usize, f32)>, f32), CpuError> {
        use super::eval_profile::{Op, measure};
        measure(Op::Router, || match router {
            Some(router) => {
                let mut logits = zeros(self.router.rows())?;
                router
                    .project_router(layer, x, &mut logits)
                    .map_err(CpuError::GpuRouter)?;
                self.route_projected(x, logits)
            }
            None => self.route_hybrid(x),
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn complete_gpu(
        &self,
        x: &[f32],
        layer: usize,
        gpu: &mut crate::gpu_experts::GpuExperts<'_>,
        ranks: Vec<(usize, f32)>,
        weight: f32,
        slots: Vec<Option<Vec<f32>>>,
    ) -> Result<Vec<f32>, CpuError> {
        use super::eval_profile::{Op, measure};
        let mut rows = gpu_rank_slots(ranks, weight, slots)?;
        measure(Op::ExpertMiss, || self.fill_gpu_misses(x, &mut rows))?;
        let rows: Vec<_> = rows
            .into_iter()
            .map(|(_, weight, row)| (weight, row.expect("all misses resolved")))
            .collect();
        if let Some(output) = measure(Op::CudaExpert, || gpu.combine(layer, &rows)) {
            return Ok(output);
        }
        measure(Op::HostCombine, || {
            let mut output = zeros(x.len())?;
            for (weight, row) in rows {
                add_weighted(&mut output, row, weight);
            }
            Ok(output)
        })
    }

    /// Fill only missing slots, from outside the CPU execution pool. Keep
    /// results private until the whole wave succeeds, including late fallback.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn fill_gpu_misses(&self, x: &[f32], rows: &mut [GpuRank]) -> Result<(), CpuError> {
        let misses: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(rank, slot)| slot.2.is_none().then_some((rank, slot.0)))
            .collect();
        if misses.is_empty() {
            return Ok(());
        }
        let output = match &self.execution {
            Some(execution) if misses.len() > 1 => {
                match miss_wave::project(self, execution, x, &misses)? {
                    Some(output) => output,
                    None => self.project_misses_v5(execution, x, &misses)?,
                }
            }
            Some(execution) if misses[0].1.is_none() => {
                self.project_misses_v5(execution, x, &misses)?
            }
            _ => misses
                .iter()
                .map(|&(_, expert)| self.miss_weights(expert).run_miss(expert, x))
                .collect::<Result<Vec<_>, _>>()?,
        };
        for ((rank, _), output) in misses.into_iter().zip(output) {
            rows[rank].2 = Some(output);
        }
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn miss_weights(&self, expert: Option<usize>) -> &Expert {
        if expert.is_some() {
            &self.routed
        } else {
            &self.shared
        }
    }

    /// Incompatible NUMA placements keep the original home-aware jobs.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn project_misses_v5(
        &self,
        execution: &CpuExecution,
        x: &[f32],
        misses: &[(usize, Option<usize>)],
    ) -> Result<Vec<Vec<f32>>, CpuError> {
        let input: Arc<[f32]> = Arc::from(x);
        let mut lanes = vec![0; execution.pool_count()];
        let jobs = misses
            .iter()
            .map(|&(rank, expert)| {
                let weights = self.miss_weights(expert);
                let home = weights.gate.expert_home(expert.unwrap_or(0));
                let lane = home.map_or(rank, |pool| {
                    let lane = lanes[pool];
                    lanes[pool] += 1;
                    lane
                });
                let weights = weights.serial_view();
                let input = Arc::clone(&input);
                (execution.expert_worker(home, lane), move || {
                    weights.run_miss(expert, &input)
                })
            })
            .collect();
        execution
            .run_indexed(jobs)
            .map_err(|err| self.router.error(err))?
            .into_iter()
            .collect()
    }

    fn run_workers(&self, x: &[f32], execution: &CpuExecution) -> Result<Vec<f32>, CpuError> {
        let select = || route(self.router.mv(x)?, self.k);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let selected = super::eval_profile::measure(super::eval_profile::Op::Router, select)?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let selected = select()?;
        let input: Arc<[f32]> = Arc::from(x);
        let mut lanes = vec![0; execution.pool_count()];
        let jobs = selected
            .iter()
            .enumerate()
            .map(|(ordinal, &(expert, _))| {
                // Loan full expert planes, with no nested row dispatch from a pool worker.
                let weights = self.routed.serial_view();
                let input = Arc::clone(&input);
                let home = self.routed.gate.expert_home(expert);
                let ordinal = if let Some(pool) = home {
                    let lane = lanes[pool];
                    lanes[pool] += 1;
                    lane
                } else {
                    ordinal
                };
                let worker = execution.expert_worker(home, ordinal);
                (worker, move || {
                    weights.run(
                        expert,
                        &input,
                        Some(&Q5DownPolicy::portable()),
                        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
                        None,
                    )
                })
            })
            .collect();
        let execute = || {
            execution
                .run_indexed(jobs)
                .map_err(|err| self.router.error(err))
        };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let projected =
            super::eval_profile::measure(super::eval_profile::Op::CpuRoutedExperts, execute)?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let projected = execute()?;
        let mut output = zeros(x.len())?;
        // Pool completion order is not accumulation order. Apply exactly the
        // original routed sequence, with the shared expert after the last one.
        for ((_, weight), values) in selected.into_iter().zip(projected) {
            add_weighted(&mut output, values?, weight);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        super::eval_profile::measure(super::eval_profile::Op::CpuSharedExpert, || {
            self.add_shared(x, &mut output)
        })?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        self.add_shared(x, &mut output)?;
        Ok(output)
    }

    fn run_inner(
        &self,
        x: &[f32],
        routed_policy: &Q5DownPolicy<'_>,
        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))] mut observe: Option<
            &mut q5_routed_tests::DownWitness,
        >,
    ) -> Result<Vec<f32>, CpuError> {
        let mut output = zeros(x.len())?;
        for (expert, weight) in route(self.router.mv(x)?, self.k)? {
            let projected = self.routed.run(
                expert,
                x,
                Some(routed_policy),
                #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
                observe.as_deref_mut(),
            )?;
            add_weighted(&mut output, projected, weight);
        }
        self.add_shared(x, &mut output)?;
        Ok(output)
    }

    fn add_shared(&self, x: &[f32], output: &mut [f32]) -> Result<(), CpuError> {
        let shared_gate = sigmoid(self.shared_router.mv(x)?[0]);
        let shared = self.shared.run(
            0,
            x,
            None,
            #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
            None,
        )?;
        add_weighted(output, shared, shared_gate);
        Ok(())
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn gpu_rank_slots(
    ranks: Vec<(usize, f32)>,
    shared_weight: f32,
    slots: Vec<Option<Vec<f32>>>,
) -> Result<Vec<GpuRank>, CpuError> {
    if slots.len().checked_sub(1) != Some(ranks.len()) {
        return Err(CpuError::Graph(
            "GPU expert slot count differs from routed ranks plus shared",
        ));
    }
    Ok(ranks
        .into_iter()
        .map(|(id, weight)| (Some(id), weight))
        .chain(std::iter::once((None, shared_weight)))
        .zip(slots)
        .map(|((id, weight), output)| (id, weight, output))
        .collect())
}

fn add_weighted(output: &mut [f32], projected: Vec<f32>, weight: f32) {
    for (out, value) in output.iter_mut().zip(projected) {
        *out += value * weight;
    }
}

fn route(logits: Vec<f32>, k: usize) -> Result<Vec<(usize, f32)>, CpuError> {
    route_with_selection::<false>(logits, k)
}

fn route_with_selection<const PARTIAL: bool>(
    mut logits: Vec<f32>,
    k: usize,
) -> Result<Vec<(usize, f32)>, CpuError> {
    finite(&logits, "expert router")?;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in &mut logits {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = sum.recip();
    let mut weights: Vec<_> = logits
        .into_iter()
        .enumerate()
        .map(|(i, w)| (i, w * inv))
        .collect();
    let order = |(i, a): &(usize, f32), (j, b): &(usize, f32)| b.total_cmp(a).then(i.cmp(j));
    if PARTIAL && k < weights.len() {
        // Compare the normalized weights, not the original logits: rounded
        // probabilities can tie even when logits did not.
        weights.select_nth_unstable_by(k, order);
        weights.truncate(k);
    }
    weights.sort_unstable_by(order);
    weights.truncate(k);
    let kept = weights.iter().map(|(_, w)| *w).sum::<f32>();
    for (_, w) in &mut weights {
        *w /= kept;
    }
    // Pinned pack: no expert-weights scale, no bias, all selected experts are used.
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn gpu_projection_preserves_routed_slots_and_appends_shared() {
        let ranks = vec![(13, 0.5), (2, 0.25), (9, 0.25)];
        let rows = gpu_rank_slots(
            ranks.clone(),
            0.75,
            vec![Some(vec![1.0]), None, Some(vec![2.0]), Some(vec![3.0])],
        )
        .unwrap();
        assert_eq!(
            rows,
            [
                (Some(13), 0.5, Some(vec![1.0])),
                (Some(2), 0.25, None),
                (Some(9), 0.25, Some(vec![2.0])),
                (None, 0.75, Some(vec![3.0])),
            ],
        );
        assert_eq!(
            gpu_rank_slots(vec![], 0.75, vec![None]).unwrap(),
            [(None, 0.75, None)],
        );
        for count in [0, 3, 5] {
            assert!(matches!(
                gpu_rank_slots(ranks.clone(), 0.75, vec![None; count]),
                Err(CpuError::Graph(_))
            ));
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn one_routed_miss_only_fills_its_rank() {
        let shard = super::super::tests::fixture_weights(&super::super::tests::fixture_config());
        let source = |name: &str| shard.tensor(name);
        let cpus = super::super::numa::allowed_cpus().unwrap();
        let execution = Arc::new(CpuExecution::single_node(&cpus[..cpus.len().min(2)]).unwrap());
        let moe = Moe::load(
            Binding {
                source: &source,
                execution: Some(&execution),
                homes: None,
            },
            0,
            16,
            2,
            2,
            3,
            2,
        )
        .unwrap();
        let x = [0.25; 16];
        let gate = &moe.routed.gate;
        let up = &moe.routed.up;
        assert_eq!(
            gate.mv_expert_gate_up(up, 1, &x).unwrap(),
            (
                gate.mv_expert_plane(1, &x).unwrap(),
                up.mv_expert_plane(1, &x).unwrap()
            ),
        );
        let other_execution = up.serial_view();
        assert_eq!(
            gate.mv_expert_gate_up(&other_execution, 1, &x).unwrap(),
            (
                gate.mv_expert_plane(1, &x).unwrap(),
                other_execution.mv_expert_plane(1, &x).unwrap()
            ),
        );
        assert!(gate.mv_expert_gate_up(up, 3, &x).is_err());
        let expected = moe
            .routed
            .serial_view()
            .run(1, &x, Some(&Q5DownPolicy::portable()), None)
            .unwrap();
        let mut ranks = [
            (Some(2), 0.4, Some(vec![3.0; 16])),
            (Some(1), 0.6, None),
            (None, 0.1, Some(vec![5.0; 16])),
        ];
        moe.fill_gpu_misses(&x, &mut ranks).unwrap();
        assert_eq!(
            ranks,
            [
                (Some(2), 0.4, Some(vec![3.0; 16])),
                (Some(1), 0.6, Some(expected)),
                (None, 0.1, Some(vec![5.0; 16])),
            ]
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn miss_waves_keep_slots_and_do_not_publish_partial_results() {
        let shard = super::super::tests::fixture_weights(&super::super::tests::fixture_config());
        let source = |name: &str| shard.tensor(name);
        let cpus = super::super::numa::allowed_cpus().unwrap();
        let execution = Arc::new(CpuExecution::single_node(&cpus[..cpus.len().min(2)]).unwrap());
        let moe = Moe::load(
            Binding {
                source: &source,
                execution: Some(&execution),
                homes: None,
            },
            0,
            16,
            2,
            2,
            3,
            2,
        )
        .unwrap();
        let ranks = [
            (Some(2), 0.4, Some(vec![3.0; 16])),
            (Some(1), 0.6, None),
            (None, 0.1, None),
            (Some(0), 0.3, None),
            (Some(1), 0.2, None),
        ];
        // Independent callers may share the executor, not rank state.
        std::thread::scope(|scope| {
            for x in [[0.25; 16], [-0.5; 16]] {
                let moe = &moe;
                let mut actual = ranks.clone();
                scope.spawn(move || {
                    let expected = actual.clone().map(|(id, w, out)| {
                        (
                            id,
                            w,
                            out.or_else(|| {
                                Some(moe.miss_weights(id).serial_view().run_miss(id, &x).unwrap())
                            }),
                        )
                    });
                    moe.fill_gpu_misses(&x, &mut actual).unwrap();
                    assert_eq!(actual, expected);
                    for (a, b) in actual.iter().zip(expected.iter()) {
                        assert_eq!(a.1.to_bits(), b.1.to_bits());
                        assert!(
                            a.2.as_ref()
                                .unwrap()
                                .iter()
                                .zip(b.2.as_ref().unwrap())
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }
                });
            }
        });
        let mut invalid = ranks;
        invalid[3].0 = Some(99);
        let unchanged = invalid.clone();
        assert!(moe.fill_gpu_misses(&[0.25; 16], &mut invalid).is_err());
        assert_eq!(invalid, unchanged);
    }

    #[test]
    fn hybrid_selection_preserves_cutoff_ties_and_weight_bits() {
        for logits in [
            (0..512)
                .map(|i| ((i * 47) % 97) as f32 / 128.)
                .collect::<Vec<_>>(),
            vec![1.; 512],
            vec![0., -110., -130., -105., -1000.],
        ] {
            for k in [0, 1, 3, 10, logits.len(), logits.len() + 1] {
                let all = route(logits.clone(), k).unwrap();
                let picked = route_with_selection::<true>(logits.clone(), k).unwrap();
                assert_eq!(all.len(), picked.len());
                for (a, b) in all.iter().zip(&picked) {
                    assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()));
                }
            }
        }
    }

    #[test]
    fn cpu_moe_stable_full_softmax_top_k_with_selected_renormalization() {
        let r = route(vec![11., 10., 11., -20., 12.], 3).unwrap();
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [4, 0, 2]);
        let low = 1. / (2. + std::f32::consts::E);
        for ((_, actual), expected) in r.iter().zip([1. - 2. * low, low, low]) {
            assert!((actual - expected).abs() < 2e-7);
        }
    }
}
