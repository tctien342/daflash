//! Bounded, owned work for CPU GDN. Only the caller assembles successor state.

use super::{
    CpuExecution, DeltaInputs, Geometry, conv_into, conv_step, copied, delta_step, zeroed,
};
use std::{mem::size_of, ops::Range};

/// Maximum in-flight f32 scratch for one delta wave, excluding the canonical
/// successor, its readout and the prior state. A wave drains before the next.
const HEAD_SCRATCH_BYTES: usize = 2 << 20;
/// Maximum in-flight f32 scratch for the whole convolution phase.
const CONV_SCRATCH_BYTES: usize = 1 << 20;
const DISPATCH_ERROR: &str = "GDN worker batch did not complete";

pub(super) fn conv(
    history: &[f32],
    input: &[f32],
    weights: &[f32],
    geometry: &Geometry,
    execution: Option<&CpuExecution>,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let channels = geometry.channels();
    let kernel = geometry.kernel;
    let taps = kernel - 1;
    // Per job and channel: input, weights, history, activated, next history.
    let bytes_per_channel = kernel.saturating_mul(3 * size_of::<f32>());
    if let Some(execution) = execution
        && channels.saturating_mul(bytes_per_channel) <= CONV_SCRATCH_BYTES
    {
        let tasks = execution.row_tasks(channels, bytes_per_channel);
        if !tasks.is_empty() {
            let mut jobs = Vec::new();
            jobs.try_reserve_exact(tasks.len())
                .map_err(|_| DISPATCH_ERROR)?;
            for (worker, range) in tasks {
                let len = range.len();
                let x = copied(&input[range.clone()])?;
                let w = copied(&weights[scaled(&range, kernel)])?;
                let h = copied(&history[scaled(&range, taps)])?;
                let mut y = zeroed(len)?;
                let mut next = zeroed(len * taps)?;
                jobs.push((worker, move || {
                    conv_into(&h, &x, &w, kernel, &mut y, &mut next);
                    (range, y, next)
                }));
            }
            let mut activated = zeroed(channels)?;
            let mut next = zeroed(geometry.conv_len())?;
            for (range, y, h) in execution.run_indexed(jobs).map_err(|_| DISPATCH_ERROR)? {
                next[scaled(&range, taps)].copy_from_slice(&h);
                activated[range].copy_from_slice(&y);
            }
            return Ok((activated, next));
        }
    }
    conv_step(history, input, weights, kernel, channels)
}

fn scaled(range: &Range<usize>, stride: usize) -> Range<usize> {
    range.start * stride..range.end * stride
}

pub(super) fn delta(
    prior: &[f32],
    inputs: &DeltaInputs<'_>,
    geometry: &Geometry,
    execution: Option<&CpuExecution>,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let width = geometry.width;
    let heads = geometry.value_heads;
    let cells = width * width;
    // Tile payload includes copied q/k/v and an independent readout row.
    let bytes_per_head = cells
        .saturating_add(width.saturating_mul(4))
        .saturating_mul(size_of::<f32>());
    let wave_heads = heads.min(HEAD_SCRATCH_BYTES / bytes_per_head);
    if let Some(execution) = execution
        && wave_heads >= 2
        && !execution.row_tasks(wave_heads, bytes_per_head).is_empty()
    {
        return delta_waves(
            prior,
            inputs,
            geometry,
            execution,
            wave_heads,
            bytes_per_head,
        );
    }
    let mut state = copied(prior)?;
    let mut readout = zeroed(geometry.value_dim())?;
    delta_step(&mut state, inputs, geometry, &mut readout);
    Ok((state, readout))
}

fn delta_waves(
    prior: &[f32],
    inputs: &DeltaInputs<'_>,
    geometry: &Geometry,
    execution: &CpuExecution,
    wave_heads: usize,
    bytes_per_head: usize,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let width = geometry.width;
    let heads = geometry.value_heads;
    let stride = geometry.value_dim();
    let mut state = zeroed(prior.len())?;
    let mut readout = zeroed(stride)?;
    let simd = avx2();
    for start in (0..heads).step_by(wave_heads) {
        let count = wave_heads.min(heads - start);
        let mut tasks = execution.row_tasks(count, bytes_per_head);
        if tasks.is_empty() {
            tasks.push((execution.expert_worker(None, 0), 0..count));
        }
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(tasks.len())
            .map_err(|_| DISPATCH_ERROR)?;
        for (worker, range) in tasks {
            let mut tiles = Vec::new();
            tiles
                .try_reserve_exact(range.len())
                .map_err(|_| DISPATCH_ERROR)?;
            for head in range.map(|index| start + index) {
                tiles.push(HeadTile::new(head, prior, inputs, geometry)?);
            }
            jobs.push((worker, move || {
                for tile in &mut tiles {
                    tile.run(simd);
                }
                tiles
            }));
        }
        // Queue and join with the existing pool. On failure no job can outlive
        // run_indexed, and the incomplete successor is dropped, not published.
        for tiles in execution.run_indexed(jobs).map_err(|_| DISPATCH_ERROR)? {
            for tile in tiles {
                let base = tile.head * width;
                for (i, row) in tile.state.chunks_exact(width).enumerate() {
                    state[i * stride + base..i * stride + base + width].copy_from_slice(row);
                }
                readout[base..base + width].copy_from_slice(&tile.readout);
            }
        }
    }
    Ok((state, readout))
}

struct HeadTile {
    head: usize,
    state: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    decay: f32,
    beta: f32,
    readout: Vec<f32>,
}

impl HeadTile {
    fn new(
        head: usize,
        prior: &[f32],
        inputs: &DeltaInputs<'_>,
        geometry: &Geometry,
    ) -> Result<Self, &'static str> {
        let width = geometry.width;
        let base = head * width;
        let source = (head % geometry.key_heads) * width;
        let mut state = Vec::new();
        state
            .try_reserve_exact(width * width)
            .map_err(|_| "gdn: cannot allocate a head tile")?;
        for row in prior.chunks_exact(geometry.value_dim()) {
            state.extend_from_slice(&row[base..base + width]);
        }
        Ok(Self {
            head,
            state,
            q: copied(&inputs.q[source..source + width])?,
            k: copied(&inputs.k[source..source + width])?,
            v: copied(&inputs.v[base..base + width])?,
            decay: inputs.decay[head],
            beta: inputs.beta[head],
            readout: zeroed(width)?,
        })
    }

    fn run(&mut self, avx2: bool) {
        let width = self.q.len();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if avx2 {
            // The private constructor gives each tile one whole head, valid
            // inputs and independent writable buffers; the common ISA test
            // included every online CPU before jobs were sent to the pool.
            unsafe {
                super::simd::delta_head_avx2(
                    &mut self.state,
                    &self.q,
                    &self.k,
                    &self.v,
                    self.decay,
                    self.beta,
                    1.0 / (width as f32).sqrt(),
                    &mut self.readout,
                );
            }
            return;
        }
        let _ = avx2;
        delta_step(
            &mut self.state,
            &DeltaInputs {
                q: &self.q,
                k: &self.k,
                v: &self.v,
                decay: std::slice::from_ref(&self.decay),
                beta: std::slice::from_ref(&self.beta),
            },
            &Geometry {
                width,
                key_heads: 1,
                value_heads: 1,
                kernel: 1,
            },
            &mut self.readout,
        );
    }
}

fn avx2() -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        crate::kernels::avx2_available()
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        false
    }
}
