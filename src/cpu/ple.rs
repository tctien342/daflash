//! Native IQ4_NL PLE gathers and the layer's gated/dilated residual branch.
use crate::model::PleConfig;

use super::{
    CpuError, finite,
    packed::{Binding, Packed},
    ple_source::{PleTable, TableSource},
    rms, sigmoid, silu, zeros,
};

#[cfg(test)]
#[path = "ple_checkpoint.rs"]
mod checkpoint;

pub(super) struct Ple {
    config: PleConfig,
    table: PleTable,
    key: Packed,
    value: Packed,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

#[derive(Debug)]
pub(super) struct PleState {
    // Most recent predecessor first. EOS is also the start pad.
    previous: [u32; 2],
    normalized: Vec<f32>,
    next: usize,
    channels: usize,
}

pub(super) struct PleUpdate {
    token: u32,
    normalized: Vec<f32>,
}

impl PleUpdate {
    pub(super) fn slice_row(&self) -> &[f32] {
        &self.normalized
    }

    pub(super) fn from_slice(token: u32, normalized: Vec<f32>) -> Self {
        Self { token, normalized }
    }
}

#[cfg(test)]
impl PleUpdate {
    pub(super) fn logical_payload_bytes(&self) -> usize {
        size_of_val(self.normalized.as_slice()) + size_of_val(&self.token)
    }
}

impl Ple {
    pub(super) fn load(
        source: Binding<'_>,
        table: TableSource<'_>,
        config: PleConfig,
        width: usize,
        count: usize,
    ) -> Result<Self, CpuError> {
        let channels = width * count;
        let h = config.head_width as usize;
        if config.ngram_size as usize != config.layer_multipliers.len()
            || config.ngram_size != 3
            || h * config.head_offsets.len() != width
            || config.heads_per_ngram as usize * (config.ngram_size as usize - 1)
                != config.head_offsets.len()
        {
            return Err(CpuError::Graph("inconsistent PLE geometry"));
        }
        let load = |suffix, dims: &[usize]| {
            Packed::bind(
                source,
                &format!("blk.{}.ple_{suffix}.weight", config.layer),
                dims,
            )
        };
        Ok(Self {
            config,
            table: PleTable::load(source, table, h)?,
            key: load("key", &[width, channels])?,
            value: load("value", &[width, width])?,
            norm_key: load("norm_key", &[channels])?.decode()?,
            norm_query: load("norm_query", &[channels])?.decode()?,
            norm_conv: load("norm_conv", &[channels])?.decode()?,
            conv: load("conv1d", &[config.conv_kernel as usize, channels])?.decode()?,
        })
    }

    pub(super) fn state(&self) -> Result<PleState, CpuError> {
        PleState::new(
            self.config.eos_token_id as u32,
            self.norm_key.len(),
            self.config.conv_kernel as usize,
            self.config.ngram_size as usize,
        )
    }

    pub(super) fn prepare(
        &self,
        state: &PleState,
        token: u32,
        residual: &mut [f32],
        width: usize,
        eps: f32,
    ) -> Result<PleUpdate, CpuError> {
        let mut heads = zeros(width)?;
        let hash_rows = rows(&self.config, token, state.previous);
        for (row, head) in hash_rows
            .into_iter()
            .zip(heads.chunks_exact_mut(self.config.head_width as usize))
        {
            self.table.read_row_into(row, head)?;
        }
        let mut key = self.key.mv(&heads)?;
        let value = self.value.mv(&heads)?;
        let mut query = residual.to_vec();
        let mut normalized = zeros(residual.len())?;
        let scale = 1.0 / (width as f32).sqrt();
        for i in (0..residual.len()).step_by(width) {
            let r = i..i + width;
            rms(&mut key[r.clone()], &self.norm_key[r.clone()], eps);
            rms(&mut query[r.clone()], &self.norm_query[r.clone()], eps);
            let score = key[r.clone()]
                .iter()
                .zip(&query[r.clone()])
                .map(|(&k, &q)| k * q)
                .sum::<f32>()
                * scale;
            if !score.is_finite() {
                return Err(CpuError::NonFinite("PLE gate"));
            }
            let gate = signed_gate(score);
            for (out, v) in normalized[r.clone()].iter_mut().zip(&value) {
                *out = gate * v;
            }
            rms(&mut normalized[r.clone()], &self.norm_conv[r], eps);
            for (j, &v) in value.iter().enumerate() {
                let c = i + j;
                let k = self.config.conv_kernel as usize;
                let conv = state.convolve(
                    c,
                    normalized[c],
                    &self.conv[c * k..(c + 1) * k],
                    self.config.ngram_size as usize,
                );
                residual[c] += gate * v + silu(conv);
            }
        }
        finite(&normalized, "PLE history")?;
        finite(residual, "PLE residual")?;
        Ok(PleUpdate { token, normalized })
    }
}

// Wrapping multiplication is essential: the products are 64-bit *unsigned* and
// the modulo operates on the XOR result, even if the high bit is set.
fn rows(p: &PleConfig, token: u32, previous: [u32; 2]) -> [usize; 16] {
    let eos = p.eos_token_id;
    let newest = u64::from(previous[0]);
    let oldest = if newest == eos {
        eos
    } else {
        u64::from(previous[1])
    };
    let bigram = u64::from(token).wrapping_mul(p.layer_multipliers[0])
        ^ newest.wrapping_mul(p.layer_multipliers[1]);
    let trigram = bigram ^ oldest.wrapping_mul(p.layer_multipliers[2]);
    std::array::from_fn(|i| {
        let mixed = if i < p.heads_per_ngram as usize {
            bigram
        } else {
            trigram
        };
        (mixed % p.head_vocab_sizes[i] + p.head_offsets[i]) as usize
    })
}

fn signed_gate(score: f32) -> f32 {
    // IEEE signum at ±0 is not torch/ggml sgn at ±0.
    let root = score.abs().max(1e-6).sqrt();
    sigmoid(if score == 0.0 {
        0.0
    } else {
        root.copysign(score)
    })
}

impl PleState {
    pub(super) fn logical_payload_bytes(&self) -> usize {
        size_of_val(self.normalized.as_slice()) + size_of_val(&self.previous)
    }

    fn new(eos: u32, channels: usize, kernel: usize, dilation: usize) -> Result<Self, CpuError> {
        Ok(Self {
            previous: [eos; 2],
            normalized: zeros(channels * (kernel - 1) * dilation)?,
            next: 0,
            channels,
        })
    }

    fn convolve(&self, channel: usize, current: f32, taps: &[f32], dilation: usize) -> f32 {
        let len = self.normalized.len() / self.channels;
        let mut total = 0.0;
        for (i, &tap) in taps.iter().enumerate() {
            let back = (taps.len() - 1 - i) * dilation;
            let sample = if back == 0 {
                current
            } else {
                self.normalized[((self.next + len - back) % len) * self.channels + channel]
            };
            total += sample * tap;
        }
        total
    }

    pub(super) fn commit(&mut self, update: PleUpdate) {
        if !self.normalized.is_empty() {
            let start = self.next * self.channels;
            self.normalized[start..start + self.channels].copy_from_slice(&update.normalized);
            self.next = (self.next + 1) % (self.normalized.len() / self.channels);
        }
        self.previous = [update.token, self.previous[0]];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_ple_pinned_hash_keeps_eos_context_and_cuts_its_successor() {
        let config = PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            head_width: 160,
            eos_token_id: 248044,
            image_token_id: 248056,
            layer_multipliers: [23703573157769, 20109073645365, 8052911324071],
            head_offsets: [
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            head_vocab_sizes: [
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        };
        let eos = config.eos_token_id as u32;
        // Independent integer oracle: (t*m0 xor prev*m1 [xor prev2*m2]) % head_vocab + head_offset.
        assert_eq!(
            rows(&config, 123, [eos; 2]),
            [
                19991442, 35773710, 47404574, 63876269, 93312783, 117256139, 133919058, 144199064,
                168416363, 188577563, 218298233, 240000618, 242956453, 267138661, 295472052,
                319181751
            ]
        );
        assert_eq!(rows(&config, eos, [345, 123])[8], 165036836);
        assert_eq!(rows(&config, 321, [eos, 345])[8], 167924222);
        assert_eq!(rows(&config, 321, [eos, 345]), rows(&config, 321, [eos; 2]));
        let mut wide = config;
        wide.layer_multipliers = [u64::MAX, 2, 3];
        assert_eq!(
            rows(&wide, 2, [1, 1])[0],
            ((u64::MAX - 3) % 20000003) as usize
        );
    }

    #[test]
    fn cpu_ple_dilated_conv_cold_start_wrap_and_eos_does_not_reset_conv() {
        let mut state = PleState::new(99, 2, 4, 3).unwrap();
        let taps = [2.0, -1.0, 3.0, 1.0];
        for (step, want) in [1., 2., 3., 7., 11., 15., 18., 21., 24., 29., 34.]
            .into_iter()
            .enumerate()
        {
            let current = step as f32 + 1.0;
            assert_eq!(state.convolve(0, current, &taps, 3), want);
            assert_eq!(state.convolve(1, -current, &taps, 3), -want);
            state.commit(PleUpdate {
                token: if step == 5 { 99 } else { step as u32 },
                normalized: vec![current, -current],
            });
        }
        assert_eq!(signed_gate(-0.0), 0.5);
        assert!((signed_gate(4.) - 0.880797).abs() < 1e-6);
        assert!((signed_gate(-4.) - 0.119203).abs() < 1e-6);
    }
}
