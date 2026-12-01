//! Softmax over all experts, normalized top-K and a separately gated shared expert.
use super::{
    CpuError, finite,
    packed::{Packed, TensorSource},
    sigmoid, silu, zeros,
};

struct Expert {
    gate: Packed,
    up: Packed,
    down: Packed,
}

impl Expert {
    fn run(&self, plane: usize, x: &[f32]) -> Result<Vec<f32>, CpuError> {
        let gate = self.gate.mv_plane(plane, x)?;
        let mut up = self.up.mv_plane(plane, x)?;
        for (u, g) in up.iter_mut().zip(gate) {
            *u *= silu(g);
        }
        self.down.mv_plane(plane, &up)
    }
}

pub(super) struct Moe {
    router: Packed,
    routed: Expert,
    shared_router: Packed,
    shared: Expert,
    k: usize,
}

impl Moe {
    pub(super) fn load(
        source: TensorSource<'_>,
        layer: usize,
        width: usize,
        hidden: usize,
        shared: usize,
        count: usize,
        k: usize,
    ) -> Result<Self, CpuError> {
        let get = |suffix, dims: &[usize]| {
            Packed::load(source, &format!("blk.{layer}.ffn_{suffix}.weight"), dims)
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
        })
    }

    pub(super) fn run(&self, x: &[f32]) -> Result<Vec<f32>, CpuError> {
        let mut output = zeros(x.len())?;
        for (expert, weight) in route(self.router.mv(x)?, self.k)? {
            for (out, value) in output.iter_mut().zip(self.routed.run(expert, x)?) {
                *out += value * weight;
            }
        }
        let shared_gate = sigmoid(self.shared_router.mv(x)?[0]);
        for (out, value) in output.iter_mut().zip(self.shared.run(0, x)?) {
            *out += value * shared_gate;
        }
        Ok(output)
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
