//! One evaluation's ninety-six HC mixes, each as one staged device pass.
//!
//! Both mixes of every layer are immutable weight sets uploaded once. One
//! synchronous workspace in the eval's mixer context: a mix stages the
//! caller's finite `[10240]` stream into the workspace, runs the fixed chain
//! on the default stream, synchronizes, and reads its status, mixed `[2560]`
//! and injected `[4]` back. Weights are never rewritten and no state survives
//! a call, so there is no frontier between calls. A failed device step retires
//! the session; a refused request leaves it usable.
//!
//! The context is a lease: `open` creates the card's own, `open_in` shares the
//! eval's, and the bound router and the captured graph set drain and retire
//! inside it before the lease is dropped. Cleanup that cannot be confirmed poisons the
//! context so no device attaches to it again, and a pinned span is never freed
//! while a transfer into it may still be pending.

use super::{qsa_context::MixerContext, router_device::RouterReplay, *};
use crate::{loader::TensorView, pack::QfnPack};
use std::rc::Rc;

#[path = "hc_prefill.rs"]
mod prefill;

const WIDTH: usize = 2560;
const STREAMS: usize = 4;
const CHANNELS: usize = WIDTH * STREAMS;
const RANK: usize = 320;
const LAYERS: usize = 48;
/// The largest Q8_0 encoding this session stages: one 10,240-value set.
const ENC: usize = CHANNELS / 32 * 34;
const SCRATCH: usize = (3 * CHANNELS + RANK + WIDTH + STREAMS + 1) * 4 + ENC;
const INPUT_BYTES: usize = CHANNELS * 4;
const RESULT_BYTES: usize = (WIDTH + STREAMS + 1) * 4;
type Handle = *mut c_void;

#[derive(Clone, Copy)]
struct GraphDriver {
    stream_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    stream_sync: unsafe extern "C" fn(Handle) -> c_int,
    stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
    begin: unsafe extern "C" fn(Handle, c_uint) -> c_int,
    end: unsafe extern "C" fn(Handle, *mut Handle) -> c_int,
    instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int,
    destroy_graph: unsafe extern "C" fn(Handle) -> c_int,
    destroy_exec: unsafe extern "C" fn(Handle) -> c_int,
    launch: unsafe extern "C" fn(Handle, Handle) -> c_int,
    alloc_host: unsafe extern "C" fn(*mut Handle, size_t, c_uint) -> c_int,
    free_host: unsafe extern "C" fn(Handle) -> c_int,
    upload: unsafe extern "C" fn(CUdeviceptr, *const c_void, size_t, Handle) -> c_int,
    readback: unsafe extern "C" fn(Handle, CUdeviceptr, size_t, Handle) -> c_int,
    memset: unsafe extern "C" fn(CUdeviceptr, c_uint, size_t, Handle) -> c_int,
}

impl GraphDriver {
    /// SAFETY: library is the live CUDA Driver handle.
    unsafe fn resolve(library: Handle) -> Result<Self, String> {
        // SAFETY: all signatures match the Driver entry point named here.
        unsafe {
            Ok(Self {
                stream_create: symbol(library, "cuStreamCreate")?,
                stream_sync: symbol(library, "cuStreamSynchronize")?,
                stream_destroy: symbol(library, "cuStreamDestroy_v2")?,
                begin: symbol(library, "cuStreamBeginCapture_v2")?,
                end: symbol(library, "cuStreamEndCapture")?,
                instantiate: symbol(library, "cuGraphInstantiateWithFlags")?,
                destroy_graph: symbol(library, "cuGraphDestroy")?,
                destroy_exec: symbol(library, "cuGraphExecDestroy")?,
                launch: symbol(library, "cuGraphLaunch")?,
                alloc_host: symbol(library, "cuMemHostAlloc")?,
                free_host: symbol(library, "cuMemFreeHost")?,
                upload: symbol(library, "cuMemcpyHtoDAsync_v2")?,
                readback: symbol(library, "cuMemcpyDtoHAsync_v2")?,
                memset: symbol(library, "cuMemsetD32Async")?,
            })
        }
    }
}

/// One stream, one pair of pinned spans and one executable per immutable mix.
/// A replay borrows both spans until stream settlement; no work overlaps.
struct GraphReplay {
    api: GraphDriver,
    stream: Handle,
    host: Handle,
    execs: Vec<Handle>,
    pending: bool,
}

impl GraphReplay {
    fn new(api: GraphDriver) -> Self {
        Self {
            api,
            stream: ptr::null_mut(),
            host: ptr::null_mut(),
            execs: Vec::with_capacity(2 * LAYERS),
            pending: false,
        }
    }

    fn result_ptr(&self) -> Handle {
        self.host.cast::<u8>().wrapping_add(INPUT_BYTES).cast()
    }

    /// Destroys every handle this replay owns inside the current context. A
    /// stream that may still hold a submitted graph is drained first; an
    /// unconfirmed drain keeps the pinned span live instead of freeing a
    /// possible transfer target.
    ///
    /// SAFETY: the owning context is current and only this replay uses these
    /// handles.
    unsafe fn retire_current(self) -> Result<(), String> {
        // SAFETY: inherited from the caller; each handle retires once.
        unsafe {
            if self.pending {
                check((self.api.stream_sync)(self.stream), "HC drain graph")?;
            }
            let mut result = Ok(());
            for exec in self.execs {
                result = result.and(check(
                    (self.api.destroy_exec)(exec),
                    "HC destroy graph executable",
                ));
            }
            if !self.stream.is_null() {
                result = result.and(check(
                    (self.api.stream_destroy)(self.stream),
                    "HC destroy graph stream",
                ));
            }
            if !self.host.is_null() {
                result = result.and(check(
                    (self.api.free_host)(self.host),
                    "HC free pinned host spans",
                ));
            }
            result
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy)]
enum Entry {
    Rms,
    Silu,
    Reduce,
    Encode8,
    Project8,
    ProjectF32,
}
// The two encoder and two projection entries are `gdn_projection.cu`'s
// unchanged ones; only the three HC entries belong to `hc.cu`.
const SYMBOLS: [&CStr; 6] = [
    c"daflash_hc_rms_v1",
    c"daflash_hc_silu_v1",
    c"daflash_hc_reduce_v1",
    c"daflash_gdn_encode_q8_v1",
    c"daflash_gdn_proj_q8_v1",
    c"daflash_gdn_proj_f32_v1",
];

const WEIGHTS: [(&str, &[usize], DType); 4] = [
    ("norm.weight", &[CHANNELS], DType::F32),
    ("down.weight", &[CHANNELS, RANK], DType::Q8_0),
    ("up.weight", &[RANK, CHANNELS], DType::Q8_0),
    ("inject.weight", &[CHANNELS, STREAMS], DType::F32),
];

#[derive(Clone, Copy)]
struct Mix {
    weights: [CUdeviceptr; WEIGHTS.len()],
}

#[derive(Default, Clone, Copy)]
struct Scratch {
    x: CUdeviceptr,
    normalized: CUdeviceptr,
    lo: CUdeviceptr,
    gate: CUdeviceptr,
    mixed: CUdeviceptr,
    injection: CUdeviceptr,
    bad: CUdeviceptr,
    encoded: CUdeviceptr,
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
            x: floats(CHANNELS as u64),
            normalized: floats(CHANNELS as u64),
            lo: floats(RANK as u64),
            gate: floats(CHANNELS as u64),
            mixed: floats(WIDTH as u64),
            injection: floats(STREAMS as u64),
            bad: floats(1),
            encoded: 0,
        };
        result.encoded = base + offset;
        assert_eq!(offset as usize + ENC, SCRATCH);
        result
    }
}

/// Session counters: `weights_bytes` is the immutable upload, every other byte
/// field is one mix's payload, and `scratch_bytes` is the fixed workspace.
#[derive(Default, Clone, Copy)]
pub(crate) struct HcStats {
    pub weights_bytes: u64,
    pub scratch_bytes: u64,
    pub mixes: u64,
    pub launches: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
}

pub(crate) struct HcDevice {
    /// A copy of the lease's function table for the synchronous `&self` paths;
    /// the lease owns the library and context handles.
    driver: Driver,
    mixer: Option<Rc<MixerContext>>,
    uuid: [u8; 16],
    functions: [CUfunction; SYMBOLS.len()],
    /// The exact `down` and `inject` entries; absent from an older image.
    fast: Option<[CUfunction; 2]>,
    /// The exact fused output projection and mix; absent from an older image.
    fused: Option<(CUfunction, usize)>,
    joined: Option<CUfunction>,
    module: CUmodule,
    prefill: Option<prefill::Workspace>,
    mixes: Vec<Mix>,
    scratch: Scratch,
    graph: Option<GraphReplay>,
    router: Option<RouterReplay>,
    eps: f32,
    stats: HcStats,
}

impl HcDevice {
    pub(crate) fn open(pack: &QfnPack, cubin: &Path, uuid: [u8; 16]) -> Result<Self, String> {
        Self::open_mode(pack, cubin, uuid, true, None)
    }

    /// Opens against the eval's mixer context instead of creating one.
    pub(crate) fn open_in(
        pack: &QfnPack,
        cubin: &Path,
        uuid: [u8; 16],
        shared: Option<&Rc<MixerContext>>,
    ) -> Result<Self, String> {
        Self::open_mode(pack, cubin, uuid, true, shared)
    }

    #[cfg(test)]
    pub(crate) fn open_direct(
        pack: &QfnPack,
        cubin: &Path,
        uuid: [u8; 16],
    ) -> Result<Self, String> {
        Self::open_mode(pack, cubin, uuid, false, None)
    }

    fn open_mode(
        pack: &QfnPack,
        cubin: &Path,
        uuid: [u8; 16],
        capture: bool,
        shared: Option<&Rc<MixerContext>>,
    ) -> Result<Self, String> {
        let cfg = &pack.schema().config;
        if (
            cfg.layers.len(),
            cfg.hc_count,
            cfg.embedding_width,
            cfg.hc_rank,
        ) != (LAYERS, STREAMS as u64, WIDTH as u64, RANK as u64)
        {
            return Err("GPU HC requires pinned QFN geometry".into());
        }
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "HC cubin path contains a NUL byte")?;
        // The lease loads the driver, creates the card's context and leaves it
        // uncurrent; sharing one attaches to the eval's existing context.
        let mixer = MixerContext::attach(uuid, shared)?;
        let mut owner = Self {
            driver: mixer.driver(),
            mixer: Some(mixer),
            uuid,
            functions: [ptr::null_mut(); SYMBOLS.len()],
            fast: None,
            fused: None,
            joined: None,
            module: ptr::null_mut(),
            prefill: None,
            mixes: Vec::with_capacity(LAYERS * 2),
            scratch: Scratch::default(),
            graph: None,
            router: None,
            eps: cfg.rms_epsilon as f32,
            stats: HcStats::default(),
        };
        let (driver, context) = (owner.driver, owner.live()?);
        // SAFETY: the lease left no foreign context current; every handle
        // admitted below belongs to this session's context.
        unsafe {
            scoped(&driver, context, || {
                owner.admit(&image, pack)?;
                if capture {
                    owner.build_graphs()?;
                }
                Ok(())
            })?;
        }
        if let Some(graph) = &owner.graph {
            println!(
                "gpu_hc_graph execs={} pinned_bytes={}",
                graph.execs.len(),
                INPUT_BYTES + RESULT_BYTES
            );
        }
        Ok(owner)
    }

    /// The live mixer context, or why this session can take no more work. A
    /// device sharing the context poisons it when its own cleanup cannot be
    /// confirmed, and no session may submit into a poisoned context.
    fn live(&self) -> Result<CUcontext, String> {
        let mixer = self.mixer.as_ref().ok_or("HC eval device retired")?;
        if !mixer.is_live() {
            return Err("HC mixer context is poisoned".into());
        }
        Ok(mixer.raw())
    }

    /// The driver library this session's modules load through.
    fn library(&self) -> Result<*mut c_void, String> {
        match self.mixer.as_ref() {
            Some(mixer) => Ok(mixer.library()),
            None => Err("HC eval device retired".into()),
        }
    }

    /// SAFETY: the session's context is current and has no prior allocations or module.
    unsafe fn admit(&mut self, image: &CStr, pack: &QfnPack) -> Result<(), String> {
        // SAFETY: this context owns every output handle. Views remain alive through synchronous transfers.
        unsafe {
            let d = &self.driver;
            let mut module = ptr::null_mut();
            check(
                (d.module_load)(&mut module, image.as_ptr()),
                "HC module load",
            )?;
            self.module = module;
            for (function, symbol) in self.functions.iter_mut().zip(SYMBOLS) {
                check(
                    (d.module_get_function)(function, module, symbol.as_ptr()),
                    symbol.to_str().unwrap(),
                )?;
                if function.is_null() {
                    return Err("null HC function".into());
                }
            }
            let down = optional_entry(d, module, c"daflash_hc_down_v2")?;
            let inject = optional_entry(d, module, c"daflash_hc_inject_v2")?;
            match (down, inject) {
                (Some(down), Some(inject)) => self.fast = Some([down, inject]),
                (None, None) => {}
                _ => return Err("HC image binds one fast projection but not the other".into()),
            }
            self.joined = optional_entry(d, module, c"daflash_hc_up_inject_v1")?;
            self.fused = match optional_entry(d, module, c"daflash_hc_up_reduce_v2")? {
                Some(entry) => Some((entry, WIDTH.div_ceil(8))),
                None => optional_entry(d, module, c"daflash_hc_up_reduce_v1")?
                    .map(|entry| (entry, CHANNELS.div_ceil(8))),
            };
            self.scratch = Scratch::new(allocate(d, SCRATCH)?);
            for layer in 0..LAYERS {
                for ffn in [false, true] {
                    let prefix = format!("blk.{layer}.hc_{}_", if ffn { "ffn" } else { "attn" });
                    let mut mix = Mix {
                        weights: [0; WEIGHTS.len()],
                    };
                    for (slot, &(suffix, shape, dtype)) in WEIGHTS.iter().enumerate() {
                        let name = format!("{prefix}{suffix}");
                        let view = pack
                            .tensor(&name)
                            .ok_or_else(|| format!("missing {name}"))?;
                        let bytes = packed_extent(&view, dtype, shape)?;
                        mix.weights[slot] = allocate(d, bytes)?;
                        check(
                            (d.memcpy_h_to_d)(
                                mix.weights[slot],
                                view.bytes().as_ptr().cast(),
                                bytes,
                            ),
                            "HC weight upload",
                        )?;
                        self.stats.weights_bytes += bytes as u64;
                    }
                    self.mixes.push(mix);
                }
            }
            check((d.ctx_synchronize)(), "finish HC admission")?;
            self.stats.scratch_bytes = SCRATCH as u64;
            if free_bytes(d)? < HEADROOM {
                return Err("GPU HC admission would leave less than 1 GiB free".into());
            }
        }
        Ok(())
    }

    pub(crate) fn mix(
        &mut self,
        layer: usize,
        ffn: bool,
        x: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        match self.attempt(layer, ffn, x) {
            Ok(mixed) => {
                self.stats.mixes += 1;
                Ok(mixed)
            }
            // No token continues on bad data: every error takes the session with it.
            Err(error) => {
                let error = format!(
                    "{error}; HC layer {layer}, ffn {ffn}, mixes {}, launches {}",
                    self.stats.mixes, self.stats.launches,
                );
                Err(match self.retire() {
                    Ok(()) => error,
                    Err(close) => format!("{error}; {close}"),
                })
            }
        }
    }

    fn attempt(
        &mut self,
        layer: usize,
        ffn: bool,
        x: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let context = self.live()?;
        // Two stages per layer, attention first: slot `2*layer + ffn`.
        let slot = layer
            .checked_mul(2)
            .and_then(|slot| slot.checked_add(ffn as usize))
            .filter(|&slot| slot < self.mixes.len())
            .ok_or_else(|| format!("unbound GPU HC mix at layer {layer}, ffn {ffn}"))?;
        if x.len() != CHANNELS {
            return Err(format!(
                "expected {CHANNELS} HC input values, got {}",
                x.len()
            ));
        }
        if !x.iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU HC input".into());
        }
        let mix = self.mixes[slot];
        let d = self.driver;
        // SAFETY: the mix, workspace and entries are this context's own live
        // spans and one call at a time enters it.
        unsafe {
            scoped(&d, context, || {
                if self.graph.is_some() {
                    self.replay_graph(slot, x)
                } else {
                    self.stage(mix, x)
                }
            })
        }
    }

    pub(crate) fn admit_router(
        &mut self,
        pack: &QfnPack,
        image: &Path,
        prefill_capacity: Option<usize>,
    ) -> Result<(), String> {
        if self.router.is_some() {
            return Err("CUDA router requires a live HC session without a router".into());
        }
        let context = self.live()?;
        let library = self.library()?;
        let d = self.driver;
        // SAFETY: HC leases the library and context exclusively. Record the
        // replay before admission so retire handles partial allocations.
        let result = unsafe {
            scoped(&d, context, || {
                self.router = Some(RouterReplay::new(library)?);
                self.router
                    .as_mut()
                    .unwrap()
                    .admit(&d, image, pack, self.uuid, prefill_capacity)
            })
        };
        if let Err(error) = result {
            return Err(self.retire_router_error(error));
        }
        Ok(())
    }

    pub(crate) fn has_router(&self) -> bool {
        self.router.is_some()
    }

    pub(crate) fn project_router(
        &mut self,
        layer: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let context = self.live()?;
        let replay = self
            .router
            .as_mut()
            .ok_or("no router bound to live HC context")?;
        let d = self.driver;
        // SAFETY: the replay cannot escape this HC owner or run concurrently.
        // No HC buffers are shared, and both streams settle at their boundary.
        let result = unsafe { scoped(&d, context, || replay.project_current(layer, input, out)) };
        result.map_err(|error| self.retire_router_error(error))
    }

    pub(crate) fn has_prefill_router(&self) -> bool {
        self.router.as_ref().is_some_and(RouterReplay::is_prefill)
    }

    pub(crate) fn project_router_prefill(
        &mut self,
        layer: usize,
        inputs: &[&[f32]],
        scores: &mut [Vec<f32>],
    ) -> Result<(), String> {
        let context = self.live()?;
        let replay = self
            .router
            .as_mut()
            .ok_or("no router bound to live HC context")?;
        let d = self.driver;
        // SAFETY: HC exclusively owns the replay and keeps its staging spans
        // live through settlement or retirement on failure.
        let result = unsafe {
            scoped(&d, context, || {
                replay.project_prefill_current(d.launch_kernel, layer, inputs, scores)
            })
        };
        result.map_err(|error| self.retire_router_error(error))
    }

    fn retire_router_error(&mut self, error: String) -> String {
        match self.retire() {
            Ok(()) => error,
            Err(close) => format!("{error}; {close}"),
        }
    }

    pub(crate) fn stats(&self) -> HcStats {
        self.stats
    }

    /// SAFETY: the session context is current and all fixed workspaces exist.
    unsafe fn build_graphs(&mut self) -> Result<(), String> {
        // SAFETY: current context and live library; publish all owned handles
        // as they are acquired so a setup failure retires the partial session.
        unsafe {
            let api = GraphDriver::resolve(self.library()?)?;
            self.graph = Some(GraphReplay::new(api));
            let g = self.graph.as_mut().unwrap();
            const NON_BLOCKING: u32 = 1;
            check(
                (api.stream_create)(&mut g.stream, NON_BLOCKING),
                "HC graph stream",
            )?;
            check(
                (api.alloc_host)(&mut g.host, INPUT_BYTES + RESULT_BYTES, 0),
                "HC pinned host spans",
            )?;
            if g.stream.is_null() || g.host.is_null() {
                return Err("HC graph storage returned null".into());
            }
            let (stream, host, result) = (g.stream, g.host, g.result_ptr());
            let s = self.scratch;
            for slot in 0..self.mixes.len() {
                check((api.begin)(stream, 0), "HC graph begin capture")?;
                let captured = (|| {
                    check(
                        (api.upload)(s.x, host, INPUT_BYTES, stream),
                        "HC graph input",
                    )?;
                    check((api.memset)(s.bad, 0, 1, stream), "HC graph clear status")?;
                    self.enqueue_mix(self.mixes[slot], stream)?;
                    check(
                        (api.readback)(result, s.mixed, RESULT_BYTES, stream),
                        "HC graph result",
                    )
                })();
                // End even on enqueue failure: retirement must never leave a
                // capture active on the caller thread.
                let mut graph = ptr::null_mut();
                let ended = check((api.end)(stream, &mut graph), "HC graph end capture");
                let built = captured.and(ended).and_then(|()| {
                    if graph.is_null() {
                        return Err("HC capture returned null graph".into());
                    }
                    let mut exec = ptr::null_mut();
                    check(
                        (api.instantiate)(&mut exec, graph, 0),
                        "HC graph instantiate",
                    )?;
                    if exec.is_null() {
                        return Err("HC graph returned null executable".into());
                    }
                    self.graph.as_mut().unwrap().execs.push(exec);
                    Ok(())
                });
                if !graph.is_null() {
                    let destroyed = check((api.destroy_graph)(graph), "HC destroy captured graph");
                    built.and(destroyed)?;
                } else {
                    built?;
                }
            }
        }
        Ok(())
    }

    fn replay_graph(&mut self, slot: usize, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let g = self.graph.as_mut().expect("graph dispatch selected");
        let exec = g.execs[slot];
        // SAFETY: pinned host and device spans cannot be reused until stream
        // settlement. On submit/settle failure retirement drains or retains
        // pinned backing instead of exposing the result to this caller.
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(), g.host.cast(), INPUT_BYTES);
            g.pending = true;
            check((g.api.launch)(exec, g.stream), "HC replay graph")?;
            check((g.api.stream_sync)(g.stream), "HC settle graph")?;
            g.pending = false;
            let result = g.result_ptr().cast::<u32>();
            let bad = *result.add(WIDTH + STREAMS);
            if bad != 0 {
                return Err(format!("GPU HC numeric error ({bad:#x})"));
            }
            let values = std::slice::from_raw_parts(result.cast::<f32>(), WIDTH + STREAMS);
            if !values.iter().all(|x| x.is_finite()) {
                return Err("non-finite GPU HC output".into());
            }
            self.stats.launches += 1;
            self.stats.h2d_bytes += INPUT_BYTES as u64;
            self.stats.d2h_bytes += RESULT_BYTES as u64;
            Ok((values[..WIDTH].to_vec(), values[WIDTH..].to_vec()))
        }
    }

    /// SAFETY: the session's context is current and owns every span this pass touches.
    unsafe fn stage(&mut self, mix: Mix, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let s = self.scratch;
        let d = self.driver;
        // SAFETY: live spans, synchronous transfer from a checked input.
        unsafe {
            check(
                (d.memcpy_h_to_d)(s.x, x.as_ptr().cast(), INPUT_BYTES),
                "HC stage input",
            )?;
            check((d.mem_set_d32)(s.bad, 0, 1), "HC clear status")?;
            self.stats.h2d_bytes += INPUT_BYTES as u64;
            self.enqueue_mix(mix, ptr::null_mut())?;
            let mut mixed = vec![0.0f32; WIDTH];
            let mut injection = vec![0.0f32; STREAMS];
            self.settle(&mut mixed, &mut injection)?;
            // Seven entries without the fused output projection and mix.
            self.stats.launches += if self.joined.is_some() {
                6
            } else if self.fused.is_some() {
                7
            } else {
                8
            };
            self.stats.d2h_bytes += RESULT_BYTES as u64;
            Ok((mixed, injection))
        }
    }

    /// SAFETY: fixed device buffers and a current context owning the stream.
    unsafe fn enqueue_mix(&self, mix: Mix, stream: Handle) -> Result<(), String> {
        let s = self.scratch;
        let [gamma, down, up, inject] = mix.weights;
        let eps = u64::from(self.eps.to_bits());
        // SAFETY: each entry consumes its checked fixed spans in stream order.
        unsafe {
            self.launch(
                Entry::Rms,
                STREAMS,
                256,
                stream,
                &mut [s.x, gamma, s.normalized, eps],
            )?;
            self.encode(s.normalized, CHANNELS, stream)?;
            if let Some([entry, _]) = self.fast {
                self.launch_raw(
                    entry,
                    RANK,
                    256,
                    stream,
                    &mut [down, s.encoded, s.lo],
                    "fast HC down",
                )?;
            } else {
                self.project(
                    Entry::Project8,
                    down,
                    s.encoded,
                    s.lo,
                    CHANNELS,
                    RANK,
                    stream,
                )?;
                self.launch(Entry::Silu, RANK.div_ceil(256), 256, stream, &mut [s.lo])?;
            }
            self.encode(s.lo, RANK, stream)?;
            if let Some(entry) = self.joined {
                return self.launch_raw(
                    entry,
                    STREAMS + WIDTH.div_ceil(8),
                    256,
                    stream,
                    &mut [up, s.encoded, s.normalized, s.mixed, s.injection, inject],
                    "parallel HC up and inject",
                );
            }
            // The injection row reads only `normalized`, so it can run before the
            // bottleneck's output projection; the fused entry that replaces that
            // projection and the mix rewrites `injection` in place after it.
            if let Some([_, entry]) = self.fast {
                self.launch_raw(
                    entry,
                    STREAMS,
                    256,
                    stream,
                    &mut [inject, s.normalized, s.injection],
                    "fast HC inject",
                )?;
            } else {
                self.project(
                    Entry::ProjectF32,
                    inject,
                    s.normalized,
                    s.injection,
                    CHANNELS,
                    STREAMS,
                    stream,
                )?;
            }
            if let Some((entry, grid)) = self.fused {
                self.launch_raw(
                    entry,
                    grid,
                    256,
                    stream,
                    &mut [up, s.encoded, s.normalized, s.mixed, s.injection],
                    "fused HC up",
                )
            } else {
                self.project(
                    Entry::Project8,
                    up,
                    s.encoded,
                    s.gate,
                    RANK,
                    CHANNELS,
                    stream,
                )?;
                self.launch(
                    Entry::Reduce,
                    WIDTH.div_ceil(256),
                    256,
                    stream,
                    &mut [s.normalized, s.gate, s.mixed, s.injection],
                )
            }
        }
    }

    /// SAFETY: current context with `x` holding `width` staged values.
    unsafe fn encode(&self, x: CUdeviceptr, width: usize, stream: Handle) -> Result<(), String> {
        let (encoded, bad) = (self.scratch.encoded, self.scratch.bad);
        // SAFETY: the encoder reads `width` staged values into its own span and
        // reports into the cleared status.
        unsafe {
            self.launch(
                Entry::Encode8,
                width / 32,
                32,
                stream,
                &mut [x, encoded, width as u64, bad],
            )
        }
    }

    /// SAFETY: fixed shape, all spans live in the current HC context.
    unsafe fn project(
        &self,
        entry: Entry,
        weight: CUdeviceptr,
        input: CUdeviceptr,
        output: CUdeviceptr,
        width: usize,
        rows: usize,
        stream: Handle,
    ) -> Result<(), String> {
        // SAFETY: projections consume three device pointers followed by two u32s.
        unsafe {
            self.launch(
                entry,
                rows.div_ceil(8),
                256,
                stream,
                &mut [weight, input, output, width as u64, rows as u64],
            )
        }
    }

    /// SAFETY: current context, a fully queued mix and the cleared status.
    unsafe fn settle(&self, mixed: &mut [f32], injection: &mut [f32]) -> Result<(), String> {
        assert_eq!(mixed.len(), WIDTH);
        assert_eq!(injection.len(), STREAMS);
        let s = self.scratch;
        let d = &self.driver;
        // SAFETY: status and both outputs are fixed-size live spans; sync before reading.
        unsafe {
            check((d.ctx_synchronize)(), "HC finish mix")?;
            let mut bad = 0u32;
            check(
                (d.memcpy_d_to_h)(ptr::from_mut(&mut bad).cast(), s.bad, 4),
                "HC read status",
            )?;
            if bad != 0 {
                return Err(format!("GPU HC numeric error ({bad:#x})"));
            }
            check(
                (d.memcpy_d_to_h)(mixed.as_mut_ptr().cast(), s.mixed, WIDTH * 4),
                "HC read mixed",
            )?;
            check(
                (d.memcpy_d_to_h)(injection.as_mut_ptr().cast(), s.injection, STREAMS * 4),
                "HC read injection",
            )?;
            if !mixed.iter().chain(injection.iter()).all(|x| x.is_finite()) {
                return Err("non-finite GPU HC output".into());
            }
            Ok(())
        }
    }

    /// SAFETY: current context, matching entry ABI/geometry and live spans.
    unsafe fn launch<const N: usize>(
        &self,
        entry: Entry,
        grid: usize,
        block: usize,
        stream: Handle,
        arguments: &mut [u64; N],
    ) -> Result<(), String> {
        // SAFETY: inherited caller contract and entry is from this module.
        unsafe {
            self.launch_raw(
                self.functions[entry as usize],
                grid,
                block,
                stream,
                arguments,
                SYMBOLS[entry as usize].to_str().unwrap(),
            )
        }
    }

    /// SAFETY: same launch contract as `launch`, for a resolved fixed-shape symbol.
    unsafe fn launch_raw<const N: usize>(
        &self,
        entry: CUfunction,
        grid: usize,
        block: usize,
        stream: Handle,
        arguments: &mut [u64; N],
        name: &str,
    ) -> Result<(), String> {
        // Linux x86-64 is little endian. For u32/f32 the driver reads the low
        // four bytes; each pointer argument consumes its full 64-bit slot.
        let mut params = arguments.each_mut().map(|x| ptr::from_mut(x).cast());
        // SAFETY: cuLaunchKernel consumes its declared parameters synchronously;
        // the allocated buffers outlive all enqueued work.
        check(
            unsafe {
                (self.driver.launch_kernel)(
                    entry,
                    grid as u32,
                    1,
                    1,
                    block as u32,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            name,
        )
    }

    pub(crate) fn close(mut self) -> Result<(), String> {
        if let Some(router) = &self.router {
            router.report();
        }
        self.retire()
    }

    fn retire(&mut self) -> Result<(), String> {
        let Some(mixer) = self.mixer.take() else {
            return Ok(());
        };
        let (driver, context) = (self.driver, mixer.raw());
        let router_result = if let Some(router) = self.router.take() {
            // SAFETY: the replay is context-local and cannot outlive HC.
            unsafe { scoped(&driver, context, || router.retire_current()) }
        } else {
            Ok(())
        };
        let graph_result = if let Some(graph) = self.graph.take() {
            // SAFETY: these spans are owned here and retire before the context.
            unsafe { scoped(&driver, context, || graph.retire_current()) }
        } else {
            Ok(())
        };
        // Both cleanups ran; the lease is dropped either way. A context whose
        // cleanup was not confirmed stays poisoned, so no device attaches to it.
        let cleanup = router_result.and(graph_result);
        if cleanup.is_err() {
            mixer.poison();
        }
        cleanup.and(MixerContext::release(mixer))
    }
}

impl Drop for HcDevice {
    fn drop(&mut self) {
        let _ = self.retire();
    }
}

/// One optional entry of this image: an image built before the entry existed
/// carries no symbol for it, which the Driver reports as `NOT_FOUND`.
///
/// SAFETY: `module` is the image loaded into the current context and the result
/// is used only as that context's own function.
unsafe fn optional_entry(
    d: &Driver,
    module: Handle,
    symbol: &CStr,
) -> Result<Option<CUfunction>, String> {
    const NOT_FOUND: c_int = 500; // CUDA_ERROR_NOT_FOUND
    let name = symbol.to_str().unwrap();
    let mut function = ptr::null_mut();
    // SAFETY: inherited from the caller.
    let status = unsafe { (d.module_get_function)(&mut function, module, symbol.as_ptr()) };
    if status == NOT_FOUND {
        return Ok(None);
    }
    check(status, name)?;
    if function.is_null() {
        return Err(format!("null {name} entry"));
    }
    Ok(Some(function))
}

/// The exact packed extent of one typed view, or why it is not that tensor.
fn packed_extent(view: &TensorView, dtype: DType, shape: &[usize]) -> Result<usize, String> {
    let info = view.info();
    let extent = dtype
        .row_bytes(shape[0] as u64)
        .and_then(|stride| stride.checked_mul(shape.get(1).copied().unwrap_or(1)));
    let shaped = info
        .shape
        .iter()
        .copied()
        .eq(shape.iter().map(|&n| n as u64));
    if info.dtype != dtype || !shaped || extent != Some(view.bytes().len()) {
        return Err(format!("invalid GPU HC tensor {}", info.name));
    }
    Ok(view.bytes().len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static KEPT: AtomicU64 = AtomicU64::new(0);
    static ORDER: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn fail_sync(_: Handle) -> c_int {
        719
    }
    unsafe extern "C" fn fail_one(_: Handle) -> c_int {
        801
    }
    unsafe extern "C" fn keep(_: Handle) -> c_int {
        KEPT.fetch_add(1, Ordering::Relaxed);
        0
    }
    /// Records one cleanup stage, in the order the teardown runs them.
    fn stage(code: u64) -> c_int {
        ORDER.store(ORDER.load(Ordering::Relaxed) << 4 | code, Ordering::Relaxed);
        0
    }
    unsafe extern "C" fn destroy_exec(_: Handle) -> c_int {
        stage(1)
    }
    unsafe extern "C" fn destroy_stream(_: Handle) -> c_int {
        stage(2)
    }
    unsafe extern "C" fn free_host(_: Handle) -> c_int {
        stage(3)
    }
    unsafe extern "C" fn fail_create(_: *mut Handle, _: c_uint) -> c_int {
        801
    }
    unsafe extern "C" fn fail_begin(_: Handle, _: c_uint) -> c_int {
        801
    }
    unsafe extern "C" fn fail_end(_: Handle, _: *mut Handle) -> c_int {
        801
    }
    unsafe extern "C" fn fail_instantiate(_: *mut Handle, _: Handle, _: u64) -> c_int {
        801
    }
    unsafe extern "C" fn fail_alloc(_: *mut Handle, _: size_t, _: c_uint) -> c_int {
        801
    }
    unsafe extern "C" fn fail_launch(_: Handle, _: Handle) -> c_int {
        801
    }
    unsafe extern "C" fn fail_upload(
        _: CUdeviceptr,
        _: *const c_void,
        _: size_t,
        _: Handle,
    ) -> c_int {
        801
    }
    unsafe extern "C" fn fail_readback(_: Handle, _: CUdeviceptr, _: size_t, _: Handle) -> c_int {
        801
    }
    unsafe extern "C" fn fail_memset(_: CUdeviceptr, _: c_uint, _: size_t, _: Handle) -> c_int {
        801
    }

    fn api(
        destroy_exec: unsafe extern "C" fn(Handle) -> c_int,
        stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
        free_host: unsafe extern "C" fn(Handle) -> c_int,
    ) -> GraphDriver {
        GraphDriver {
            stream_create: fail_create,
            stream_sync: fail_sync,
            stream_destroy,
            begin: fail_begin,
            end: fail_end,
            instantiate: fail_instantiate,
            destroy_graph: fail_one,
            destroy_exec,
            launch: fail_launch,
            alloc_host: fail_alloc,
            free_host,
            upload: fail_upload,
            readback: fail_readback,
            memset: fail_memset,
        }
    }

    #[test]
    fn graph_failed_drain_keeps_pinned_host_and_destroys_nothing() {
        let mut staging = vec![0.0f32; (INPUT_BYTES + RESULT_BYTES) / 4];
        let replay = GraphReplay {
            api: api(keep, keep, keep),
            stream: ptr::dangling_mut(),
            host: staging.as_mut_ptr().cast(),
            execs: vec![ptr::dangling_mut(), ptr::dangling_mut()],
            pending: true,
        };
        // SAFETY: this stub has no real context or transfer; every handle is
        // opaque and the staging allocation stands in for the pinned span.
        let error = unsafe { replay.retire_current() }.unwrap_err();
        assert!(error.contains("HC drain graph"));
        assert_eq!(KEPT.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn graph_teardown_destroys_execs_stream_then_pinned_host() {
        let mut staging = vec![0.0f32; (INPUT_BYTES + RESULT_BYTES) / 4];
        let replay = GraphReplay {
            api: api(destroy_exec, destroy_stream, free_host),
            stream: ptr::dangling_mut(),
            host: staging.as_mut_ptr().cast(),
            execs: vec![ptr::dangling_mut(), ptr::dangling_mut()],
            pending: false,
        };
        // SAFETY: settled stub handles and a staging allocation, as above.
        unsafe { replay.retire_current() }.unwrap();
        // Two executables, then the stream, then the pinned span.
        assert_eq!(ORDER.load(Ordering::Relaxed), 0x1123);
    }
}
