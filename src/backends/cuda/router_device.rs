//! DEV-02 / KER-02: one eval's exact GPU0 routed-gate projection.
//!
//! The HC session leases the eval's CUDA context and owns this replay's
//! lifetime. The router has its own module, immutable weights, stream and
//! pinned input/result pair, and each layer has an executable with fixed
//! addresses. A call borrows both host spans until its private stream settles;
//! host top-K and expert execution see only the completed F32 scores. No token
//! state lives here and a failed submission retires the device, not the CPU
//! route.

use super::*;
use crate::pack::QfnPack;

const WIDTH: usize = 2560;
const ROWS: usize = 512;
const LAYERS: usize = 48;
const WORDS: usize = WIDTH * ROWS;
const WEIGHTS: usize = WORDS * size_of::<u16>();
const INPUT: usize = WIDTH * size_of::<f32>();
const OUTPUT: usize = ROWS * size_of::<f32>();
const ENTRY: &CStr = c"daflash_router_f32_v1";
const BLOCK: u32 = 128;
const GRID: u32 = ROWS as u32 / (BLOCK / 32);
type Handle = *mut c_void;

struct ReplayApi {
    stream_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    sync: unsafe extern "C" fn(Handle) -> c_int,
    begin: unsafe extern "C" fn(Handle, c_uint) -> c_int,
    end: unsafe extern "C" fn(Handle, *mut Handle) -> c_int,
    instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int,
    destroy_graph: unsafe extern "C" fn(Handle) -> c_int,
    destroy_exec: unsafe extern "C" fn(Handle) -> c_int,
    launch: unsafe extern "C" fn(Handle, Handle) -> c_int,
    alloc_host: unsafe extern "C" fn(*mut Handle, size_t, c_uint) -> c_int,
    free_host: unsafe extern "C" fn(Handle) -> c_int,
    upload: unsafe extern "C" fn(CUdeviceptr, *const c_void, size_t, Handle) -> c_int,
    host_device_ptr: unsafe extern "C" fn(*mut CUdeviceptr, Handle, c_uint) -> c_int,
}

impl ReplayApi {
    /// SAFETY: the library is the live CUDA driver handle.
    unsafe fn resolve(library: Handle) -> Result<Self, String> {
        // SAFETY: field types match the named Driver ABI functions.
        unsafe {
            Ok(Self {
                stream_create: symbol(library, "cuStreamCreate")?,
                sync: symbol(library, "cuStreamSynchronize")?,
                begin: symbol(library, "cuStreamBeginCapture_v2")?,
                end: symbol(library, "cuStreamEndCapture")?,
                instantiate: symbol(library, "cuGraphInstantiateWithFlags")?,
                destroy_graph: symbol(library, "cuGraphDestroy")?,
                destroy_exec: symbol(library, "cuGraphExecDestroy")?,
                launch: symbol(library, "cuGraphLaunch")?,
                alloc_host: symbol(library, "cuMemHostAlloc")?,
                free_host: symbol(library, "cuMemFreeHost")?,
                upload: symbol(library, "cuMemcpyHtoDAsync_v2")?,
                host_device_ptr: symbol(library, "cuMemHostGetDevicePointer_v2")?,
            })
        }
    }
}

/// Context-local state. Its HC owner publishes the allocation before
/// admission, then drains it before the session drops the context lease on
/// every exit.
pub(super) struct RouterReplay {
    api: ReplayApi,
    stream: Handle,
    host: Handle,
    execs: Vec<Handle>,
    pending: bool,
    calls: u64,
}

impl RouterReplay {
    /// SAFETY: the HC owner supplies the live library and tracks this value
    /// until cleanup inside its context.
    pub(super) unsafe fn new(library: Handle) -> Result<Self, String> {
        Ok(Self {
            // SAFETY: guaranteed live by the calling context owner.
            api: unsafe { ReplayApi::resolve(library)? },
            stream: ptr::null_mut(),
            host: ptr::null_mut(),
            execs: Vec::with_capacity(LAYERS),
            pending: false,
            calls: 0,
        })
    }

    /// SAFETY: the owning HC context is current, with no prior router
    /// allocations. The owner can retire this replay on partial admission.
    pub(super) unsafe fn admit(
        &mut self,
        d: &Driver,
        cubin: &Path,
        pack: &QfnPack,
        uuid: [u8; 16],
    ) -> Result<(), String> {
        let cfg = &pack.schema().config;
        if (cfg.layers.len(), cfg.embedding_width, cfg.moe.expert_count)
            != (LAYERS, WIDTH as u64, ROWS as u64)
        {
            return Err("CUDA router requires the pinned QFN geometry".into());
        }
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "router cubin path contains a NUL byte")?;
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        let mut words = Vec::with_capacity(WORDS);
        // SAFETY: handles and device spans belong only to this context; pack
        // views and packed bytes are borrowed through each synchronous upload.
        unsafe {
            if free_bytes(d)? < HEADROOM + LAYERS * WEIGHTS + INPUT {
                return Err("router backing would exhaust CUDA headroom".into());
            }
            check(
                (d.module_load)(&mut module, image.as_ptr()),
                "load router cubin",
            )?;
            if module.is_null() {
                return Err("router cubin returned a null module".into());
            }
            check(
                (d.module_get_function)(&mut function, module, ENTRY.as_ptr()),
                "bind exact router entry",
            )?;
            if function.is_null() {
                return Err("router cubin returned a null function".into());
            }
            check(
                (self.api.stream_create)(&mut self.stream, 1),
                "create router replay stream",
            )?;
            check(
                // CU_MEMHOSTALLOC_DEVICEMAP. Only the score tail is written by the kernel.
                (self.api.alloc_host)(&mut self.host, INPUT + OUTPUT, 2),
                "allocate pinned router spans",
            )?;
            if self.stream.is_null() || self.host.is_null() {
                return Err("router stream or pinned allocation is null".into());
            }
            let weights = allocate(d, LAYERS * WEIGHTS)?;
            let input = allocate(d, INPUT)?;
            let mut mapped = 0;
            check(
                (self.api.host_device_ptr)(&mut mapped, self.host, 0),
                "map router scores",
            )?;
            if mapped == 0 {
                return Err("router host mapping returned a null device pointer".into());
            }
            let output = mapped + INPUT as u64;
            for layer in 0..LAYERS {
                let name = format!("blk.{layer}.ffn_gate_inp.weight");
                let view = pack
                    .tensor(&name)
                    .ok_or_else(|| format!("missing {name}"))?;
                pack_weights(
                    view.info().dtype,
                    &view.info().shape,
                    view.bytes(),
                    &mut words,
                )
                .map_err(|error| format!("{name}: {error}"))?;
                let weight = weights + (layer * WEIGHTS) as u64;
                check(
                    (d.memcpy_h_to_d)(weight, words.as_ptr().cast(), WEIGHTS),
                    "upload exact router weights",
                )?;
                self.capture(d, function, weight, input, output)?;
            }
            // The replay stream is nonblocking relative to the synchronous
            // upload's default stream; finish admission before any replay.
            check((d.ctx_synchronize)(), "settle router weight admission")?;
            if free_bytes(d)? < HEADROOM {
                return Err("router backing consumed reserved CUDA headroom".into());
            }
        }
        let id: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
        println!(
            "gpu_router uuid={id} layers={LAYERS} weights_bytes={} scratch_bytes={} pinned_bytes={} context=hc readback=mapped",
            LAYERS * WEIGHTS,
            INPUT,
            INPUT + OUTPUT,
        );
        Ok(())
    }

    fn result_ptr(&self) -> Handle {
        self.host.cast::<u8>().wrapping_add(INPUT).cast()
    }

    /// SAFETY: current context owns all handles/spans; all fixed pointer
    /// operands outlive the resulting executable.
    unsafe fn capture(
        &mut self,
        driver: &Driver,
        function: CUfunction,
        weights: CUdeviceptr,
        input: CUdeviceptr,
        output: CUdeviceptr,
    ) -> Result<(), String> {
        let mut params = [weights, input, output];
        let mut args = params.each_mut().map(|p| (p as *mut CUdeviceptr).cast());
        let api = &self.api;
        let s = self.stream;
        // SAFETY: the pointers address exactly the three kernel parameters;
        // capture copies the parameter words. End capture even after failure.
        unsafe {
            check((api.begin)(s, 2), "begin router graph capture")?;
            let body = (|| {
                check(
                    (api.upload)(input, self.host, INPUT, s),
                    "capture router input",
                )?;
                check(
                    (driver.launch_kernel)(
                        function,
                        GRID,
                        1,
                        1,
                        BLOCK,
                        1,
                        1,
                        0,
                        s,
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "capture exact router projection with mapped scores",
                )
            })();
            let mut graph = ptr::null_mut();
            let end = check((api.end)(s, &mut graph), "end router graph capture");
            let result = body.and(end).and_then(|()| {
                if graph.is_null() {
                    return Err("router capture returned a null graph".into());
                }
                let mut exec = ptr::null_mut();
                check(
                    (api.instantiate)(&mut exec, graph, 0),
                    "instantiate router graph",
                )?;
                if exec.is_null() {
                    return Err("router graph instantiate returned null".into());
                }
                self.execs.push(exec);
                Ok(())
            });
            if !graph.is_null() {
                result.and(check(
                    (api.destroy_graph)(graph),
                    "destroy captured router graph",
                ))
            } else {
                result
            }
        }
    }

    /// SAFETY: the owning HC context is current. Admission succeeded and
    /// neither the stream nor its graph operands are available to other work.
    pub(super) unsafe fn project_current(
        &mut self,
        layer: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if input.len() != WIDTH || out.len() != ROWS || layer >= LAYERS {
            return Err(
                "CUDA router requires one whole input row and score row at a bound layer".into(),
            );
        }
        // SAFETY: these extents are exact and disjoint. Pinned spans remain
        // live until the graph settles or the owner drains on failure.
        unsafe {
            ptr::copy_nonoverlapping(input.as_ptr(), self.host.cast(), WIDTH);
            self.pending = true;
            check(
                (self.api.launch)(self.execs[layer], self.stream),
                "launch router projection",
            )?;
            check((self.api.sync)(self.stream), "settle router projection")?;
            self.pending = false;
            ptr::copy_nonoverlapping(self.result_ptr().cast(), out.as_mut_ptr(), ROWS);
        }
        self.calls += 1;
        Ok(())
    }

    pub(super) fn report(&self) {
        println!(
            "gpu_router calls={} input_bytes={INPUT} score_bytes={OUTPUT}",
            self.calls
        );
    }

    /// SAFETY: the owning HC context is current. This is the only access to
    /// the replay and the owning context is destroyed after cleanup.
    pub(super) unsafe fn retire_current(mut self) -> Result<(), String> {
        // SAFETY: do not free a possible DMA target on a failed drain.
        // Device spans, stream and module retire with the owning context.
        unsafe {
            if self.pending {
                check((self.api.sync)(self.stream), "drain router stream")?;
            }
            let mut result = Ok(());
            for exec in self.execs.drain(..) {
                result = result.and(check(
                    (self.api.destroy_exec)(exec),
                    "destroy router executable",
                ));
            }
            if !self.host.is_null() {
                result = result.and(check(
                    (self.api.free_host)(self.host),
                    "free pinned router spans",
                ));
            }
            result
        }
    }
}

fn pack_weights(
    dtype: DType,
    shape: &[u64],
    bytes: &[u8],
    out: &mut Vec<u16>,
) -> Result<(), String> {
    if dtype != DType::F32 || shape != [WIDTH as u64, ROWS as u64] || bytes.len() != WORDS * 4 {
        return Err("CUDA router requires an exact F32 [2560,512] weight matrix".into());
    }
    out.clear();
    for word in bytes.chunks_exact(4) {
        if word[0] | word[1] != 0 {
            return Err("CUDA router requires zero low bits in every F32 weight".into());
        }
        out.push(u16::from_le_bytes([word[2], word[3]]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_failed_settlement_never_publishes_or_frees_uncertain_dma() {
        unsafe extern "C" fn launch(_: Handle, _: Handle) -> c_int {
            0
        }
        unsafe extern "C" fn fail_sync(_: Handle) -> c_int {
            719
        }
        unsafe extern "C" fn record_cleanup(_: Handle) -> c_int {
            CLEANUPS.fetch_add(1, Ordering::Relaxed);
            0
        }
        unsafe extern "C" fn init(_: *mut Handle, _: c_uint) -> c_int {
            801
        }
        unsafe extern "C" fn begin(_: Handle, _: c_uint) -> c_int {
            801
        }
        unsafe extern "C" fn end(_: Handle, _: *mut Handle) -> c_int {
            801
        }
        unsafe extern "C" fn instantiate(_: *mut Handle, _: Handle, _: u64) -> c_int {
            801
        }
        unsafe extern "C" fn alloc(_: *mut Handle, _: size_t, _: c_uint) -> c_int {
            801
        }
        unsafe extern "C" fn upload(
            _: CUdeviceptr,
            _: *const c_void,
            _: size_t,
            _: Handle,
        ) -> c_int {
            801
        }
        unsafe extern "C" fn host_device_ptr(_: *mut CUdeviceptr, _: Handle, _: c_uint) -> c_int {
            801
        }
        static CLEANUPS: AtomicU64 = AtomicU64::new(0);
        let mut staging = vec![0.0f32; WIDTH + ROWS];
        let mut replay = RouterReplay {
            api: ReplayApi {
                stream_create: init,
                sync: fail_sync,
                begin,
                end,
                instantiate,
                destroy_graph: record_cleanup,
                destroy_exec: record_cleanup,
                launch,
                alloc_host: alloc,
                free_host: record_cleanup,
                upload,
                host_device_ptr,
            },
            stream: ptr::null_mut(),
            host: staging.as_mut_ptr().cast(),
            execs: vec![ptr::null_mut()],
            pending: false,
            calls: 0,
        };
        let mut out = [123.0; ROWS];
        // SAFETY: this stub has no real context or DMA and accepts opaque handles;
        // the staging allocation and input/output extents are valid.
        unsafe {
            assert!(replay.project_current(0, &[1.0; WIDTH], &mut out).is_err());
            assert!(replay.pending);
            assert_eq!(replay.calls, 0);
            assert_eq!(out, [123.0; ROWS]);
            assert!(replay.retire_current().is_err());
        }
        assert_eq!(CLEANUPS.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn router_packs_only_lossless_f32_words() {
        let shape = [WIDTH as u64, ROWS as u64];
        let mut input = vec![0; WORDS * 4];
        let mut words = Vec::new();
        input[..4].copy_from_slice(&(-0.0f32).to_le_bytes());
        input[4..8].copy_from_slice(&1.25f32.to_le_bytes());
        pack_weights(DType::F32, &shape, &input, &mut words).unwrap();
        assert_eq!(words.len(), WORDS);
        assert_eq!(&words[..2], &[0x8000, 0x3fa0]);
        assert!(pack_weights(DType::BF16, &shape, &input, &mut words).is_err());
        assert!(
            pack_weights(DType::F32, &[ROWS as u64, WIDTH as u64], &input, &mut words).is_err()
        );
        assert!(pack_weights(DType::F32, &shape, &input[1..], &mut words).is_err());
        input[WORDS * 4 - 4] = 1;
        assert!(pack_weights(DType::F32, &shape, &input, &mut words).is_err());
    }
}
