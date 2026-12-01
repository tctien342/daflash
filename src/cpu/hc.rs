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
        let mixed = reduce(&normalized, &gate, width)?;
        let mut inject = match &self.inject {
            Some(w) => w.mv(&normalized)?,
            None => Vec::new(),
        };
        inject.iter_mut().for_each(|x| *x = 2.0 * sigmoid(*x * inv));
        Ok((mixed, inject))
    }
}

fn reduce(x: &[f32], gate: &[f32], width: usize) -> Result<Vec<f32>, CpuError> {
    let mut mixed = zeros(width)?;
    for (stream, gs) in x.chunks_exact(width).zip(gate.chunks_exact(width)) {
        for ((acc, &x), &g) in mixed.iter_mut().zip(stream).zip(gs) {
            *acc += x * sigmoid(g);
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
        let y = reduce(&x, &g, 2).unwrap();
        for (a, b) in y.iter().zip([1.25, 1.75]) {
            assert!((a - b).abs() < 1e-6);
        }
        scatter(&mut x, &y, &[0.5, 1.5]);
        assert_eq!(x, [1.625, 2.875, 5.875, 10.625]);
    }
}
