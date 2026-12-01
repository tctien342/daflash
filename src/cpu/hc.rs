//! Per-stream normalization, low-rank reduction, and residual injection.
use super::{
    CpuError,
    packed::{Packed, TensorSource},
    rms, sigmoid, silu, zeros,
};

pub(super) struct Mixer {
    norm: Vec<f32>,
    down: Packed,
    up: Packed,
    inject: Option<Packed>,
    // The pinned DSV4_HC_PRE kernel contracts the stream mix; the output mixer is
    // built without that fusion (`il = -1`), so its mul/add stays separate.
    fused: bool,
}

impl Mixer {
    pub(super) fn load(
        source: TensorSource<'_>,
        prefix: &str,
        width: usize,
        count: usize,
        rank: usize,
        head: bool,
    ) -> Result<Self, CpuError> {
        let hc = width * count;
        let get = |suffix, dims: &[usize]| {
            Packed::load(source, &format!("{prefix}{suffix}.weight"), dims)
        };
        Ok(Self {
            norm: get("norm", &[hc])?.decode()?,
            down: get("down", &[hc, rank])?,
            up: get("up", &[rank, hc])?,
            inject: if head {
                None
            } else {
                Some(get("inject", &[hc, count])?)
            },
            fused: !head,
        })
    }

    pub(super) fn mix(
        &self,
        x: &[f32],
        width: usize,
        eps: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), CpuError> {
        let count = x.len() / width;
        let inv = 1.0 / count as f32;
        let mut normalized = x.to_vec();
        for (s, gamma) in normalized
            .chunks_exact_mut(width)
            .zip(self.norm.chunks_exact(width))
        {
            rms(s, gamma, eps);
        }
        let mut lo = self.down.mv(&normalized)?;
        lo.iter_mut().for_each(|x| *x = silu(*x * inv));
        let gate = self.up.mv(&lo)?;
        let mixed = reduce(&normalized, &gate, width, self.fused)?;
        let mut inject = match &self.inject {
            Some(w) => w.mv(&normalized)?,
            None => Vec::new(),
        };
        inject.iter_mut().for_each(|x| *x = 2.0 * sigmoid(*x * inv));
        Ok((mixed, inject))
    }
}

fn reduce(x: &[f32], gate: &[f32], width: usize, fused: bool) -> Result<Vec<f32>, CpuError> {
    let accumulate = |acc: f32, v: f32, g: f32| {
        if fused {
            v.mul_add(sigmoid(g), acc)
        } else {
            acc + v * sigmoid(g)
        }
    };
    let mut mixed = zeros(width)?;
    for (stream, gs) in x.chunks_exact(width).zip(gate.chunks_exact(width)) {
        for ((acc, &v), &g) in mixed.iter_mut().zip(stream).zip(gs) {
            *acc = accumulate(*acc, v, g);
        }
    }
    let inv = 1.0 / (x.len() / width) as f32;
    mixed.iter_mut().for_each(|x| *x *= inv);
    Ok(mixed)
}

pub(super) fn scatter(x: &mut [f32], update: &[f32], inject: &[f32]) {
    for (stream, &w) in x.chunks_exact_mut(update.len()).zip(inject) {
        for (out, &y) in stream.iter_mut().zip(update) {
            *out += w * y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_hc_mean_gates_and_residual_injection() {
        let mut x = [1.0, 2.0, 4.0, 8.0];
        // Each channel has a different mix gate. sigmoid(log(3)) = 3/4.
        let g = [0.0, 3f32.ln(), 0.0, -3f32.ln()];
        let y = reduce(&x, &g, 2, true).unwrap();
        for (a, b) in y.iter().zip([1.25, 1.75]) {
            assert!((a - b).abs() < 1e-6);
        }
        scatter(&mut x, &y, &[0.5, 1.5]);
        assert_eq!(x, [1.625, 2.875, 5.875, 10.625]);
    }

    #[test]
    fn cpu_hc_stream_mix_fuses_only_the_layer_mixers() {
        // 1.5*sigmoid(4) + 0.7*sigmoid(-0.5): the second product rounds differently when
        // its add is fused, so the two accumulation orders are distinguishable.
        let (x, g) = ([1.5, 0.7], [4.0, -0.5]);
        let fused = 0.7f32.mul_add(sigmoid(-0.5), 1.5f32.mul_add(sigmoid(4.0), 0.0)) * 0.5;
        let separate = (1.5 * sigmoid(4.0) + 0.7 * sigmoid(-0.5)) * 0.5;
        assert_ne!(fused, separate);
        assert_eq!(reduce(&x, &g, 1, true).unwrap()[0], fused);
        assert_eq!(reduce(&x, &g, 1, false).unwrap()[0], separate);

        // The pinned DSV4_HC_POST kernel keeps its residual add separate, so the
        // scatter must not fuse either.
        let mut residual = [1.5];
        scatter(&mut residual, &[0.7], &[0.999_999_94]);
        assert_eq!(residual[0], 1.5 + 0.7 * 0.999_999_94);
        assert_ne!(residual[0], 0.7f32.mul_add(0.999_999_94, 1.5));
    }
}
