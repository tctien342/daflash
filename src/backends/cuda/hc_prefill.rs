//! Exact HC prompt batch workspace. No state carries between mixes.
use super::*;

// CUDA backend bound; eval admission may impose a smaller width.
const MAX_BATCH: usize = 512;
const RESULT: usize = WIDTH + STREAMS;
const FLOATS: usize = 3 * CHANNELS + RANK + RESULT;
const BYTES_PER_TOKEN: usize = FLOATS * 4 + ENC;
type Mixed = (Vec<f32>, Vec<f32>);

#[derive(Clone, Copy)]
pub(super) struct Workspace {
    capacity: usize,
    x: CUdeviceptr,
    norm: CUdeviceptr,
    lo: CUdeviceptr,
    gate: CUdeviceptr,
    result: CUdeviceptr,
    encoded: CUdeviceptr,
    bad: CUdeviceptr,
    entries: [CUfunction; 6],
}

#[repr(usize)]
#[derive(Clone, Copy)]
enum Batch {
    Rms,
    Encode8,
    Q8,
    Silu,
    F32,
    Reduce,
}

const SYMBOLS: [&CStr; 6] = [
    c"daflash_hc_prefill_rms_v1",
    c"daflash_prefill_encode_q8_v1",
    c"daflash_prefill_proj_q8_v1",
    c"daflash_hc_prefill_silu_v1",
    c"daflash_prefill_proj_f32_v1",
    c"daflash_hc_prefill_reduce_v1",
];

fn extent(capacity: usize) -> Result<usize, String> {
    if !(1..=MAX_BATCH).contains(&capacity) {
        return Err("HC prefill capacity is outside 1–512".into());
    }
    Ok(BYTES_PER_TOKEN * capacity + size_of::<u32>())
}

impl Workspace {
    fn new(base: CUdeviceptr, capacity: usize, entries: [CUfunction; 6]) -> Self {
        let mut offset = base;
        let mut take = |bytes| {
            let ptr = offset;
            offset += (bytes * capacity) as u64;
            ptr
        };
        Self {
            capacity,
            x: take(CHANNELS * 4),
            norm: take(CHANNELS * 4),
            lo: take(RANK * 4),
            gate: take(CHANNELS * 4),
            result: take(RESULT * 4),
            encoded: take(ENC),
            bad: offset,
            entries,
        }
    }
}

impl HcDevice {
    /// Charge reusable chunk scratch before either expert arena reads GPU headroom.
    pub(crate) fn reserve_prefill(&mut self, capacity: usize) -> Result<(), String> {
        let bytes = extent(capacity)?;
        if self.prefill.is_some() || self.stats.mixes != 0 {
            return Err("HC prefill workspace requires a fresh eval".into());
        }
        let (driver, context) = (self.driver, self.live()?);
        // SAFETY: all handles belong to this eval's live context; no work is in flight.
        let reserved = unsafe {
            scoped(&driver, context, || {
                let mut entries = [ptr::null_mut(); SYMBOLS.len()];
                for (out, symbol) in entries.iter_mut().zip(SYMBOLS) {
                    *out = optional_entry(&driver, self.module, symbol)?
                        .ok_or_else(|| format!("HC prefill image is missing {symbol:?}"))?;
                }
                if free_bytes(&driver)?.saturating_sub(bytes) < HEADROOM {
                    return Err("GPU HC prefill workspace would leave less than 1 GiB free".into());
                }
                let base = allocate(&driver, bytes)?;
                Ok(Workspace::new(base, capacity, entries))
            })
        };
        self.prefill = Some(reserved.map_err(|error| self.fail_prefill(error))?);
        self.stats.scratch_bytes += bytes as u64;
        Ok(())
    }

    /// Drop the single batch allocation; scalar weights and spans are disjoint.
    pub(crate) fn release_prefill(&mut self) -> Result<(), String> {
        let (driver, context) = (self.driver, self.live()?);
        let space = self.prefill.take().ok_or("no HC prompt scratch to free")?;
        // SAFETY: each successful HC batch synchronized before returning, and
        // `x` is the base of the one allocation owned by this live context.
        let freed = unsafe {
            scoped(&driver, context, || {
                check((driver.mem_free)(space.x), "free HC prompt scratch")
            })
        };
        freed.map_err(|err| self.fail_prefill(err))?;
        self.stats.scratch_bytes -= extent(space.capacity)? as u64;
        Ok(())
    }

    /// Stage all rows in one packet, run each projection once over that batch,
    /// then settle status and outputs before another mixer may use this context.
    pub(crate) fn mix_prefill(
        &mut self,
        layer: usize,
        ffn: bool,
        rows: &[&[f32]],
    ) -> Result<Vec<Mixed>, String> {
        let s = self.prefill.ok_or("HC prefill workspace is not admitted")?;
        if layer >= LAYERS
            || !(1..=s.capacity).contains(&rows.len())
            || rows
                .iter()
                .any(|x| x.len() != CHANNELS || x.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid HC prefill layer, row count or values".into());
        }
        let count = rows.len();
        let mut input = Vec::new();
        input
            .try_reserve_exact(count * CHANNELS)
            .map_err(|_| "allocate HC prefill input")?;
        rows.iter().for_each(|row| input.extend_from_slice(row));
        let mut output = vec![0.0; count * RESULT];
        let mix = self.mixes[layer * 2 + usize::from(ffn)];
        let (driver, context) = (self.driver, self.live()?);
        // SAFETY: the bounded host and device extents match `count`; transfer
        // calls are synchronous and all compute is on the ordered default stream.
        let result = unsafe {
            scoped(&driver, context, || {
                self.enqueue_prefill(s, mix, count, &input, &mut output)
            })
        };
        result.map_err(|error| self.fail_prefill(error))?;
        self.stats.mixes += count as u64;
        self.stats.launches += 8;
        self.stats.h2d_bytes += (input.len() * 4) as u64;
        self.stats.d2h_bytes += (output.len() * 4 + 4) as u64;
        Ok(output
            .chunks_exact(RESULT)
            .map(|row| (row[..WIDTH].to_vec(), row[WIDTH..].to_vec()))
            .collect())
    }

    fn fail_prefill(&mut self, error: String) -> String {
        if let Some(mixer) = &self.mixer {
            mixer.poison();
        }
        match self.retire() {
            Ok(()) => error,
            Err(close) => format!("{error}; {close}"),
        }
    }

    /// SAFETY: caller checked dimensions and owns all spans in the current
    /// context. Every operation is on its default stream, with one end fence.
    unsafe fn enqueue_prefill(
        &self,
        s: Workspace,
        mix: Mix,
        count: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), String> {
        let d = &self.driver;
        let [gamma, down, up, inject] = mix.weights;
        let eps = self.eps.to_bits() as u64;
        let n = count as u64;
        // SAFETY: this workspace layout has separate packed and float spans;
        // encode(up) overwrites encode(down) only after the down projection.
        unsafe {
            check(
                (d.memcpy_h_to_d)(s.x, input.as_ptr().cast(), std::mem::size_of_val(input)),
                "HC prefill upload",
            )?;
            check((d.mem_set_d32)(s.bad, 0, 1), "HC prefill clear status")?;
            self.launch_prefill(
                s,
                Batch::Rms,
                [STREAMS, count],
                256,
                &mut [s.x, gamma, s.norm, eps],
            )?;
            self.encode_prefill(s, s.norm, CHANNELS, count)?;
            self.project_prefill(
                s,
                Batch::Q8,
                [down, s.encoded, s.lo],
                CHANNELS,
                RANK,
                count,
                ENC,
                RANK,
            )?;
            self.launch_prefill(
                s,
                Batch::Silu,
                [RANK.div_ceil(256), count],
                256,
                &mut [s.lo],
            )?;
            self.encode_prefill(s, s.lo, RANK, count)?;
            self.project_prefill(
                s,
                Batch::Q8,
                [up, s.encoded, s.gate],
                RANK,
                CHANNELS,
                count,
                ENC,
                CHANNELS,
            )?;
            self.project_prefill(
                s,
                Batch::F32,
                [inject, s.norm, s.result + (WIDTH * 4) as u64],
                CHANNELS,
                STREAMS,
                count,
                CHANNELS * 4,
                RESULT,
            )?;
            self.launch_prefill(
                s,
                Batch::Reduce,
                [WIDTH / 256, count],
                256,
                &mut [s.norm, s.gate, s.result],
            )?;
            check((d.ctx_synchronize)(), "HC prefill settle")?;
            let mut bad = 0u32;
            check(
                (d.memcpy_d_to_h)(ptr::from_mut(&mut bad).cast(), s.bad, 4),
                "HC prefill status",
            )?;
            if bad != 0 {
                return Err(format!("HC prefill encoder status {bad:#x}"));
            }
            check(
                (d.memcpy_d_to_h)(
                    output.as_mut_ptr().cast(),
                    s.result,
                    std::mem::size_of_val(output),
                ),
                "HC prefill readback",
            )?;
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err("non-finite HC prefill output".into());
        }
        Ok(())
    }

    /// SAFETY: exact destination, bounded input and the shared batch ABI.
    unsafe fn encode_prefill(
        &self,
        s: Workspace,
        x: CUdeviceptr,
        width: usize,
        count: usize,
    ) -> Result<(), String> {
        // Geometry matches the common batch encoder.
        unsafe {
            self.launch_prefill(
                s,
                Batch::Encode8,
                [width / 32, count],
                32,
                &mut [
                    x,
                    s.encoded,
                    width as u64,
                    count as u64,
                    width as u64,
                    ENC as u64,
                    s.bad,
                ],
            )
        }
    }

    /// SAFETY: exact dimensions, buffers and entry for the shared batch ABI.
    #[allow(clippy::too_many_arguments)]
    unsafe fn project_prefill(
        &self,
        s: Workspace,
        entry: Batch,
        [w, x, y]: [CUdeviceptr; 3],
        width: usize,
        rows: usize,
        count: usize,
        input_pitch: usize,
        output_pitch: usize,
    ) -> Result<(), String> {
        // Each projection variant's row/token tile is determined by its entry.
        let (out_tile, token_tile, threads) = match entry {
            Batch::Q8 => (32, 8, 256),
            Batch::F32 => (8, 8, 256),
            _ => unreachable!("only projection entries have a row/token tile"),
        };
        unsafe {
            self.launch_prefill(
                s,
                entry,
                [rows.div_ceil(out_tile), count.div_ceil(token_tile)],
                threads,
                &mut [
                    w,
                    x,
                    y,
                    width as u64,
                    rows as u64,
                    count as u64,
                    input_pitch as u64,
                    output_pitch as u64,
                ],
            )
        }
    }

    /// SAFETY: entry ABI, geometry and extents were matched by the enqueue site.
    unsafe fn launch_prefill<const N: usize>(
        &self,
        s: Workspace,
        entry: Batch,
        [gx, gy]: [usize; 2],
        threads: usize,
        args: &mut [u64; N],
    ) -> Result<(), String> {
        // Parameters are read synchronously by the driver; device spans are
        // context-owned until the final settlement or context retirement.
        let mut params = args.each_mut().map(|x| ptr::from_mut(x).cast());
        check(
            unsafe {
                (self.driver.launch_kernel)(
                    s.entries[entry as usize],
                    gx as u32,
                    gy as u32,
                    1,
                    threads as u32,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            SYMBOLS[entry as usize]
                .to_str()
                .expect("static ASCII CUDA symbol"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_prefill_workspace_covers_tail_and_capacity_without_overlap() {
        for capacity in [1, 7, 32, 512] {
            let s = Workspace::new(256, capacity, [ptr::null_mut(); SYMBOLS.len()]);
            for (from, to, size) in [
                (s.x, s.norm, CHANNELS * 4),
                (s.norm, s.lo, CHANNELS * 4),
                (s.lo, s.gate, RANK * 4),
                (s.gate, s.result, CHANNELS * 4),
                (s.result, s.encoded, RESULT * 4),
                (s.encoded, s.bad, ENC),
            ] {
                assert_eq!(to - from, (capacity * size) as u64);
                assert_eq!(to % 4, 0);
            }
            assert_eq!(s.bad - s.x + 4, extent(capacity).unwrap() as u64);
        }
        for invalid in [0, 513, usize::MAX] {
            assert!(extent(invalid).is_err());
        }
    }
}
