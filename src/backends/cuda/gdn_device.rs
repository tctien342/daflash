//! One evaluation's packed GDN layers and two device-resident state banks.
//!
//! All launches for one layer are ordered on the private context's default
//! stream. Only the inactive bank is written. Ordered, synchronous prepare
//! calls share one workspace; commit swaps the bank for the whole token.

use super::*;
use crate::{model::Attention, pack::QfnPack};

const INPUT: usize = 2560;
const CHANNELS: usize = 10240;
const HEADS: usize = 48;
const WIDTH: usize = 128;
const VALUE: usize = HEADS * WIDTH;
const HISTORY: usize = CHANNELS * 3;
const MATRIX: usize = WIDTH * VALUE;
const BANK: usize = MATRIX + HISTORY;
const ENC: usize = VALUE / 32 * 34; // also holds 2560/256 * 292 (Q8_K)
const SCRATCH: usize = (2 * INPUT + 2 * CHANNELS + 3 * VALUE + 2 * HEADS + 1) * 4 + ENC;

#[repr(usize)]
#[derive(Clone, Copy)]
enum Entry {
    EncodeK,
    Encode8,
    ProjectK,
    Project8,
    ProjectF32,
    Conv,
    L2,
    Delta,
    Gate,
}
const SYMBOLS: [&CStr; 9] = [
    c"daflash_gdn_encode_q8k_v1",
    c"daflash_gdn_encode_q8_v1",
    c"daflash_gdn_proj_q6k_v1",
    c"daflash_gdn_proj_q8_v1",
    c"daflash_gdn_proj_f32_v1",
    c"daflash_gdn_conv_v1",
    c"daflash_gdn_l2_v1",
    c"daflash_gdn_delta_v1",
    c"daflash_gdn_gate_v1",
];

const WEIGHTS: [(&str, &[usize], DType); 9] = [
    ("attn_qkv.weight", &[INPUT, CHANNELS], DType::Q6K),
    ("attn_gate.weight", &[INPUT, VALUE], DType::Q6K),
    ("ssm_alpha.weight", &[INPUT, HEADS], DType::F32),
    ("ssm_beta.weight", &[INPUT, HEADS], DType::F32),
    ("ssm_out.weight", &[VALUE, INPUT], DType::Q8_0),
    ("ssm_dt.bias", &[HEADS], DType::F32),
    ("ssm_a", &[HEADS], DType::F32),
    ("ssm_conv1d.weight", &[4, CHANNELS], DType::F32),
    ("ssm_norm.weight", &[WIDTH], DType::F32),
];

#[derive(Clone, Copy)]
struct Layer {
    index: usize,
    weights: [CUdeviceptr; WEIGHTS.len()],
    bank: [CUdeviceptr; 2],
    q8_inner: bool,
}

#[derive(Default, Clone, Copy)]
struct Scratch {
    x: CUdeviceptr,
    encoded: CUdeviceptr,
    qkv: CUdeviceptr,
    z: CUdeviceptr,
    alpha: CUdeviceptr,
    beta: CUdeviceptr,
    activated: CUdeviceptr,
    readout: CUdeviceptr,
    gated: CUdeviceptr,
    y: CUdeviceptr,
    bad: CUdeviceptr,
}
impl Scratch {
    fn new(base: CUdeviceptr) -> Self {
        let mut offset = 0;
        let mut floats = |words| {
            let ptr = base + offset;
            offset += words * 4;
            ptr
        };
        let mut result = Self {
            x: floats(INPUT as u64),
            qkv: floats(CHANNELS as u64),
            z: floats(VALUE as u64),
            alpha: floats(HEADS as u64),
            beta: floats(HEADS as u64),
            activated: floats(CHANNELS as u64),
            readout: floats(VALUE as u64),
            gated: floats(VALUE as u64),
            y: floats(INPUT as u64),
            bad: floats(1),
            encoded: 0,
        };
        result.encoded = base + offset;
        assert_eq!(offset as usize + ENC, SCRATCH);
        result
    }
}

#[derive(Default)]
struct Frontier {
    pos: usize,
    staged: usize,
}
impl Frontier {
    // The first layer of a repeated token restarts staging at layer zero;
    // no previously prepared successor can be accidentally published.
    fn admits(&mut self, pos: usize, slot: usize) -> bool {
        if pos != self.pos {
            return false;
        }
        if slot == 0 {
            self.staged = 0;
        }
        slot == self.staged
    }

    fn complete(&self, pos: usize, layers: usize) -> bool {
        self.pos == pos && self.staged == layers
    }
}

#[derive(Default, Copy, Clone)]
pub(crate) struct GdnStats {
    pub layers: usize,
    pub weights_bytes: usize,
    pub state_bytes: usize,
    pub scratch_bytes: usize,
    pub free_bytes: usize,
    pub launches: u64,
    pub prepared_layers: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
}

pub(crate) struct GdnDevice {
    driver: Driver,
    library: *mut c_void,
    context: CUcontext,
    functions: [CUfunction; SYMBOLS.len()],
    layers: Vec<Layer>,
    scratch: Scratch,
    frontier: Frontier,
    eps: f32,
    stats: GdnStats,
}

impl GdnDevice {
    pub(crate) fn open(
        cubin: &Path,
        uuid: [u8; 16],
        pack: &QfnPack,
        all: bool,
    ) -> Result<Self, String> {
        let cfg = &pack.schema().config;
        let g = &cfg.gdn;
        if (
            cfg.embedding_width,
            g.state_size,
            g.group_count,
            g.time_step_rank,
            g.inner_size,
            g.conv_kernel,
            g.conv_width,
        ) != (
            INPUT as u64,
            WIDTH as u64,
            16,
            HEADS as u64,
            VALUE as u64,
            4,
            CHANNELS as u64,
        ) || cfg.rms_epsilon != f64::from(1e-6f32)
        {
            return Err("GPU GDN requires pinned QFN geometry".into());
        }
        let indices: Vec<_> = cfg
            .layers
            .iter()
            .enumerate()
            .filter(|(layer, a)| **a == Attention::Gdn && (all || *layer == 0))
            .map(|(layer, _)| layer)
            .collect();
        if indices.len() != if all { 36 } else { 1 } {
            return Err("unsupported GDN layer schedule".into());
        }
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "GDN cubin path contains a NUL byte")?;
        let library = load()?;
        // SAFETY: fresh libcuda handle; there is no live owned context yet.
        let driver = match unsafe { Driver::resolve(library) } {
            Ok(driver) => driver,
            Err(err) => {
                // SAFETY: no resolved procedures will be used after this.
                unsafe { libc::dlclose(library) };
                return Err(err);
            }
        };
        let mut owner = Self {
            driver,
            library,
            context: ptr::null_mut(),
            functions: [ptr::null_mut(); SYMBOLS.len()],
            layers: Vec::with_capacity(indices.len()),
            scratch: Scratch::default(),
            frontier: Frontier::default(),
            eps: cfg.rms_epsilon as f32,
            stats: GdnStats::default(),
        };
        no_foreign_context(&driver)?;
        // SAFETY: shared SM120 lookup validates UUID and capability. Output is one private context.
        unsafe {
            let card = super::qsa_device::find(&driver, uuid)?;
            check(
                (driver.ctx_create)(&mut owner.context, 0, card),
                "GDN context create",
            )?;
            if owner.context.is_null() {
                return Err("GDN context create returned null".into());
            }
            check(
                (driver.ctx_set_current)(ptr::null_mut()),
                "leave new GDN context",
            )?;
            scoped(&driver, owner.context, || {
                owner.admit(&image, pack, &indices)
            })?;
        }
        Ok(owner)
    }

    /// SAFETY: self.context is current and has no prior allocations or module.
    unsafe fn admit(
        &mut self,
        image: &CStr,
        pack: &QfnPack,
        indices: &[usize],
    ) -> Result<(), String> {
        // SAFETY: this context owns every output handle. Views remain alive through synchronous transfers.
        unsafe {
            let d = &self.driver;
            let mut module = ptr::null_mut();
            check(
                (d.module_load)(&mut module, image.as_ptr()),
                "GDN module load",
            )?;
            for (function, symbol) in self.functions.iter_mut().zip(SYMBOLS) {
                check(
                    (d.module_get_function)(function, module, symbol.as_ptr()),
                    symbol.to_str().unwrap(),
                )?;
                if function.is_null() {
                    return Err("null GDN function".into());
                }
            }
            self.scratch = Scratch::new(allocate(d, SCRATCH)?);
            for &index in indices {
                let mut layer = Layer {
                    index,
                    weights: [0; WEIGHTS.len()],
                    bank: [0; 2],
                    q8_inner: false,
                };
                for (i, &(suffix, shape, dtype)) in WEIGHTS.iter().enumerate() {
                    let name = format!("blk.{index}.{suffix}");
                    let view = pack
                        .tensor(&name)
                        .ok_or_else(|| format!("missing {name}"))?;
                    if i == 0 {
                        layer.q8_inner = view.info().dtype == DType::Q8_0;
                    }
                    let dtype = if layer.q8_inner && i < 2 {
                        DType::Q8_0
                    } else {
                        dtype
                    };
                    let bytes = view.bytes();
                    let extent = dtype
                        .row_bytes(shape[0] as u64)
                        .and_then(|stride| stride.checked_mul(shape.get(1).copied().unwrap_or(1)));
                    if view.info().dtype != dtype
                        || !view
                            .info()
                            .shape
                            .iter()
                            .copied()
                            .eq(shape.iter().map(|&n| n as u64))
                        || extent != Some(bytes.len())
                    {
                        return Err(format!("invalid GPU GDN tensor {name}"));
                    }
                    layer.weights[i] = allocate(d, bytes.len())?;
                    check(
                        (d.memcpy_h_to_d)(layer.weights[i], bytes.as_ptr().cast(), bytes.len()),
                        "GDN weight upload",
                    )?;
                    self.stats.weights_bytes += bytes.len();
                }
                for dest in &mut layer.bank {
                    *dest = allocate(d, BANK * 4)?;
                }
                // The initial committed bank represents the empty prefix.
                // Conv and delta fill every element of the private bank before
                // it can be published, including at the first step.
                check(
                    (d.mem_set_d32)(layer.bank[0], 0, BANK),
                    "zero GDN committed state",
                )?;
                self.layers.push(layer);
            }
            check((d.ctx_synchronize)(), "finish GDN admission")?;
            self.stats.layers = self.layers.len();
            self.stats.state_bytes = self.layers.len() * 2 * BANK * 4;
            self.stats.scratch_bytes = SCRATCH;
            self.stats.free_bytes = free_bytes(d)?;
            if self.stats.free_bytes < HEADROOM {
                return Err("GPU GDN admission would leave less than 1 GiB free".into());
            }
        }
        Ok(())
    }

    pub(crate) fn manages(&self, index: usize) -> bool {
        self.layers
            .binary_search_by_key(&index, |l| l.index)
            .is_ok()
    }

    pub(crate) fn prepare(
        &mut self,
        pos: usize,
        index: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        if self.context.is_null() {
            return Err("GDN eval device retired".into());
        }
        let slot = self
            .layers
            .binary_search_by_key(&index, |l| l.index)
            .map_err(|_| "unbound GPU GDN layer")?;
        if x.len() != INPUT {
            return Err(format!(
                "expected {INPUT} GDN input values, got {}",
                x.len()
            ));
        }
        if !x.iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU GDN input".into());
        }
        if !self.frontier.admits(pos, slot) {
            return Err(format!(
                "GDN layer {index} (slot {slot}) requested at {pos}, committed {}, staged {}",
                self.frontier.pos, self.frontier.staged,
            ));
        }
        let layer = self.layers[slot];
        let d = self.driver;
        // SAFETY: the layer and scratch are this context's live, disjoint spans. One call at a time.
        let last = slot + 1 == self.layers.len();
        let result = unsafe {
            scoped(&d, self.context, || {
                let y = self.stage(layer, x)?;
                if last && pos == 0 {
                    self.stats.free_bytes = self.stats.free_bytes.min(free_bytes(&d)?);
                    if self.stats.free_bytes < HEADROOM {
                        return Err("GPU GDN warm session would leave less than 1 GiB free".into());
                    }
                }
                Ok(y)
            })
        };
        let y = match result {
            Ok(y) => y,
            Err(error) => {
                let error = format!(
                    "{error}; GDN position {pos}, layer {index}, staged {}, decoded layers {}, launches {}",
                    self.frontier.staged, self.stats.prepared_layers, self.stats.launches,
                );
                return Err(match self.retire() {
                    Ok(()) => error,
                    Err(close) => format!("{error}; {close}"),
                });
            }
        };
        self.frontier.staged += 1;
        self.stats.prepared_layers += 1;
        Ok(y)
    }

    pub(crate) fn ready(&self, pos: usize) -> bool {
        !self.context.is_null() && self.frontier.complete(pos, self.layers.len())
    }

    pub(crate) fn commit(&mut self, pos: usize) {
        assert!(self.ready(pos));
        self.frontier.pos += 1;
        self.frontier.staged = 0;
    }

    pub(crate) fn committed(&self) -> usize {
        self.frontier.pos
    }
    pub(crate) fn stats(&self) -> GdnStats {
        self.stats
    }

    /// SAFETY: current context owns the layer, scratch and function entries;
    /// layer.bank[pos % 2] is initialized and the other bank is private.
    unsafe fn stage(&mut self, layer: Layer, x: &[f32]) -> Result<Vec<f32>, String> {
        let s = self.scratch;
        let d = self.driver;
        let out = layer.weights[4];
        // SAFETY: each entry consumes the fixed extents described by its ABI.
        unsafe {
            check(
                (d.memcpy_h_to_d)(s.x, x.as_ptr().cast(), std::mem::size_of_val(x)),
                "GDN stage input",
            )?;
            check((d.mem_set_d32)(s.bad, 0, 1), "GDN clear status")?;
            self.stats.h2d_bytes += (INPUT * 4) as u64;
            self.project_inputs(layer)?;
            self.recurrence(layer)?;
            self.project_out(out)?;
            let mut y = vec![0.0f32; INPUT];
            self.settle(&mut y)?;
            self.stats.d2h_bytes += (INPUT * 4 + 4) as u64;
            Ok(y)
        }
    }

    /// SAFETY: current context, prepared x and cleared status in the live scratch.
    unsafe fn project_inputs(&mut self, layer: Layer) -> Result<(), String> {
        let s = self.scratch;
        let [qkv, z, alpha, beta, ..] = layer.weights;
        // SAFETY: fixed inputs and packed rows from this context; FP encoding is reused by both inner matrices.
        unsafe {
            let projection = if layer.q8_inner {
                self.launch(
                    Entry::Encode8,
                    INPUT / 32,
                    32,
                    &mut [s.x, s.encoded, INPUT as u64, s.bad],
                )?;
                Entry::Project8
            } else {
                self.launch(
                    Entry::EncodeK,
                    INPUT / 256,
                    32,
                    &mut [s.x, s.encoded, s.bad],
                )?;
                Entry::ProjectK
            };
            for (entry, w, input, y, width, rows) in [
                (projection, qkv, s.encoded, s.qkv, INPUT, CHANNELS),
                (projection, z, s.encoded, s.z, INPUT, VALUE),
                (Entry::ProjectF32, alpha, s.x, s.alpha, INPUT, HEADS),
                (Entry::ProjectF32, beta, s.x, s.beta, INPUT, HEADS),
            ] {
                self.project(entry, w, input, y, width, rows)?;
            }
        }
        Ok(())
    }

    /// SAFETY: current context with projected scratch and live source/dest banks.
    unsafe fn recurrence(&mut self, layer: Layer) -> Result<(), String> {
        let s = self.scratch;
        let [_, _, _, _, _, dt, a, conv, norm] = layer.weights;
        let source = layer.bank[self.frontier.pos % 2];
        let dest = layer.bank[1 - self.frontier.pos % 2];
        let eps = u64::from(self.eps.to_bits());
        // SAFETY: all pointers are live, with oldest-first history at the tail of each bank.
        unsafe {
            self.launch(
                Entry::Conv,
                80,
                128,
                &mut [
                    s.qkv,
                    source + (MATRIX * 4) as u64,
                    conv,
                    dest + (MATRIX * 4) as u64,
                    s.activated,
                    s.bad,
                ],
            )?;
            self.launch(Entry::L2, 32, 128, &mut [s.activated, eps, s.bad])?;
            self.launch(
                Entry::Delta,
                HEADS,
                WIDTH,
                &mut [
                    s.activated,
                    s.alpha,
                    s.beta,
                    dt,
                    a,
                    source,
                    dest,
                    s.readout,
                    s.bad,
                ],
            )?;
            self.launch(
                Entry::Gate,
                HEADS,
                WIDTH,
                &mut [s.readout, s.z, norm, eps, s.gated, s.bad],
            )?;
        }
        Ok(())
    }

    /// SAFETY: current context, gated activations and output matrix are live.
    unsafe fn project_out(&mut self, out: CUdeviceptr) -> Result<(), String> {
        let s = self.scratch;
        // SAFETY: fixed geometry of the output projection and its Q8_0 encoder.
        unsafe {
            self.launch(
                Entry::Encode8,
                VALUE / 32,
                32,
                &mut [s.gated, s.encoded, VALUE as u64, s.bad],
            )?;
            self.project(Entry::Project8, out, s.encoded, s.y, VALUE, INPUT)
        }
    }

    /// SAFETY: current context and a fully queued GDN scratch.
    unsafe fn settle(&self, y: &mut [f32]) -> Result<(), String> {
        assert_eq!(y.len(), INPUT);
        let s = self.scratch;
        let d = &self.driver;
        // SAFETY: status and output are fixed-size, live spans; sync before reading.
        unsafe {
            check((d.ctx_synchronize)(), "GDN finish layer")?;
            let mut bad = 0u32;
            check(
                (d.memcpy_d_to_h)(ptr::from_mut(&mut bad).cast(), s.bad, 4),
                "GDN read status",
            )?;
            if bad != 0 {
                return Err(format!("GPU GDN numeric error ({bad:#x})"));
            }
            check(
                (d.memcpy_d_to_h)(y.as_mut_ptr().cast(), s.y, INPUT * 4),
                "GDN read output",
            )?;
            if !y.iter().all(|x| x.is_finite()) {
                return Err("non-finite GPU GDN projection".into());
            }
            Ok(())
        }
    }

    /// SAFETY: fixed shape, all spans live in the current GDN context.
    unsafe fn project(
        &mut self,
        entry: Entry,
        weight: u64,
        input: u64,
        output: u64,
        width: usize,
        rows: usize,
    ) -> Result<(), String> {
        // SAFETY: projections consume three device pointers followed by two u32s.
        unsafe {
            self.launch(
                entry,
                rows.div_ceil(8),
                256,
                &mut [weight, input, output, width as u64, rows as u64],
            )
        }
    }

    /// SAFETY: current context, matching entry ABI/geometry and live spans.
    unsafe fn launch<const N: usize>(
        &mut self,
        entry: Entry,
        grid: usize,
        block: usize,
        arguments: &mut [u64; N],
    ) -> Result<(), String> {
        // Linux x86-64 is little endian. For u32/f32 the driver reads the low
        // four bytes; each pointer argument consumes its full 64-bit slot.
        let mut params = arguments.each_mut().map(|x| ptr::from_mut(x).cast());
        // SAFETY: cuLaunchKernel consumes its declared parameters synchronously;
        // the allocated buffers outlive all enqueued work.
        check(
            unsafe {
                (self.driver.launch_kernel)(
                    self.functions[entry as usize],
                    grid as u32,
                    1,
                    1,
                    block as u32,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            SYMBOLS[entry as usize].to_str().unwrap(),
        )?;
        self.stats.launches += 1;
        Ok(())
    }

    pub(crate) fn close(mut self) -> Result<(), String> {
        self.retire()
    }

    fn retire(&mut self) -> Result<(), String> {
        let context = mem::replace(&mut self.context, ptr::null_mut());
        let library = mem::replace(&mut self.library, ptr::null_mut());
        // SAFETY: these private handles are taken once; context destruction
        // retires its module and all allocations before dropping the library.
        unsafe {
            if !context.is_null() {
                check((self.driver.ctx_destroy)(context), "GDN destroy context")?;
            }
            if !library.is_null() {
                libc::dlclose(library);
            }
        }
        Ok(())
    }
}

impl Drop for GdnDevice {
    fn drop(&mut self) {
        let _ = self.retire();
    }
}

#[cfg(test)]
#[path = "gdn_qualification.rs"]
mod qualification;
