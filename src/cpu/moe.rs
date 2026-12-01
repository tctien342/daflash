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
        let gate = self.gate.mv_plane(plane, x)?;
        let mut up = self.up.mv_plane(plane, x)?;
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
            Some(Q5DownOutcome::Declined(_)) | None => self.down.mv_plane(plane, &up)?,
        };
        #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
        if let Some(witness) = observe {
            witness.output(&output);
        }
        Ok(output)
    }
}

pub(super) struct Moe {
    router: Packed,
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

    /// The existing CPU path remains the fallback on every cache miss.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn run_gpu(
        &self,
        x: &[f32],
        layer: usize,
        gpu: &mut crate::gpu_experts::GpuExperts<'_>,
    ) -> Result<Vec<f32>, CpuError> {
        let ranks = route(self.router.mv(x)?, self.k)?;
        let policy = Q5DownPolicy::portable();
        let mut rows = Vec::with_capacity(ranks.len() + 1);
        for (expert, weight) in ranks {
            let row = match gpu.routed(layer, expert, x) {
                Some(row) => row,
                None => self.routed.run(
                    expert,
                    x,
                    Some(&policy),
                    #[cfg(test)]
                    None,
                )?,
            };
            rows.push((weight, row));
        }
        let weight = sigmoid(self.shared_router.mv(x)?[0]);
        let row = match gpu.shared(layer, x) {
            Some(row) => row,
            None => self.shared.run(
                0,
                x,
                None,
                #[cfg(test)]
                None,
            )?,
        };
        rows.push((weight, row));
        if let Some(output) = gpu.combine(layer, &rows) {
            return Ok(output);
        }
        let mut output = zeros(x.len())?;
        for (weight, row) in rows {
            for (out, value) in output.iter_mut().zip(row) {
                *out += value * weight;
            }
        }
        Ok(output)
    }

    fn run_workers(&self, x: &[f32], execution: &CpuExecution) -> Result<Vec<f32>, CpuError> {
        let selected = route(self.router.mv(x)?, self.k)?;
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
        let projected = execution
            .run_indexed(jobs)
            .map_err(|err| self.router.error(err))?;
        let mut output = zeros(x.len())?;
        // Pool completion order is not accumulation order. Apply exactly the
        // original routed sequence, with the shared expert after the last one.
        for ((_, weight), values) in selected.into_iter().zip(projected) {
            add_weighted(&mut output, values?, weight);
        }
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

fn add_weighted(output: &mut [f32], projected: Vec<f32>, weight: f32) {
    for (out, value) in output.iter_mut().zip(projected) {
        *out += value * weight;
    }
}

fn route(mut logits: Vec<f32>, k: usize) -> Result<Vec<(usize, f32)>, CpuError> {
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
    weights.sort_unstable_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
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
