//! DEV-02 / KER-02: one eval's exact GPU0 routed-gate projection.
//!
//! The HC session leases the eval's CUDA context and owns this replay's
//! lifetime. The router has its own module, immutable weights, stream and
//! pinned input/result pair. Scalar replays use fixed per-layer graphs;
//! prefill uses one live batch launch at a time. A call borrows both host
//! spans until its private stream settles;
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
const PREFILL_ENTRY: &CStr = c"daflash_router_f32_prefill_v1";
const TOKEN_TILE: usize = 4;
const MAX_PREFILL: usize = TOKEN_TILE * 65535; // CUDA grid.y limit.
const BLOCK: u32 = 128;
const GRID: u32 = ROWS as u32 / (BLOCK / 32);
type Handle = *mut c_void;
type LaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    Handle,
    *mut Handle,
    *mut Handle,
) -> c_int;

struct Prefill {
    capacity: usize,
    function: CUfunction,
    weights: CUdeviceptr,
    input: CUdeviceptr,
    output: CUdeviceptr,
}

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
    prefill: Option<Prefill>,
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
            prefill: None,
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
        prefill_capacity: Option<usize>,
    ) -> Result<(), String> {
        let capacity = prefill_capacity.unwrap_or(1);
        if !(1..=MAX_PREFILL).contains(&capacity) {
            return Err("invalid CUDA router prefill capacity".into());
        }
        let input_bytes = capacity * INPUT;
        let pinned_bytes = input_bytes + capacity * OUTPUT;
        let entry = if prefill_capacity.is_some() {
            PREFILL_ENTRY
        } else {
            ENTRY
        };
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
            if free_bytes(d)? < HEADROOM + LAYERS * WEIGHTS + input_bytes {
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
                (d.module_get_function)(&mut function, module, entry.as_ptr()),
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
                (self.api.alloc_host)(&mut self.host, pinned_bytes, 2),
                "allocate pinned router spans",
            )?;
            if self.stream.is_null() || self.host.is_null() {
                return Err("router stream or pinned allocation is null".into());
            }
            let weights = allocate(d, LAYERS * WEIGHTS)?;
            let input = allocate(d, input_bytes)?;
            let mut mapped = 0;
            check(
                (self.api.host_device_ptr)(&mut mapped, self.host, 0),
                "map router scores",
            )?;
            if mapped == 0 {
                return Err("router host mapping returned a null device pointer".into());
            }
            let output = mapped + input_bytes as u64;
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
                if prefill_capacity.is_none() {
                    self.capture(d, function, weight, input, output)?;
                }
            }
            if prefill_capacity.is_some() {
                self.prefill = Some(Prefill {
                    capacity,
                    function,
                    weights,
                    input,
                    output,
                });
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
            input_bytes,
            pinned_bytes,
        );
        if self.is_prefill() {
            println!("gpu_router_prefill capacity={capacity} token_tile={TOKEN_TILE}");
        }
        Ok(())
    }

    pub(super) fn is_prefill(&self) -> bool {
        self.prefill.is_some()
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
        if self.is_prefill() || input.len() != WIDTH || out.len() != ROWS || layer >= LAYERS {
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

    /// SAFETY: the owning HC context is current, admission succeeded, and
    /// the stream and staging spans are exclusively borrowed by this call.
    pub(super) unsafe fn project_prefill_current(
        &mut self,
        launch: LaunchKernel,
        layer: usize,
        inputs: &[&[f32]],
        scores: &mut [Vec<f32>],
    ) -> Result<(), String> {
        let p = self.prefill.as_ref().ok_or("no batched router bound")?;
        let count = inputs.len();
        if self.pending
            || layer >= LAYERS
            || count > p.capacity
            || count != scores.len()
            || inputs.iter().any(|row| row.len() != WIDTH)
            || scores.iter().any(|row| row.len() != ROWS)
        {
            return Err("invalid CUDA router prefill layer or row extents".into());
        }
        if count == 0 {
            return Ok(());
        }
        let mut params = [p.weights + (layer * WEIGHTS) as u64, p.input, p.output];
        let mut tokens = count as c_uint;
        let [weights, input, output] = params.each_mut().map(|p| (p as *mut CUdeviceptr).cast());
        let mut args = [weights, input, output, (&mut tokens as *mut c_uint).cast()];
        // SAFETY: validated token-major rows fit the admitted pinned spans.
        // Only the live input prefix is uploaded and scores start after the
        // full input capacity. Driver launch copies the four ABI arguments;
        // on upload, launch or sync failure HC retires without publishing.
        unsafe {
            let host = self.host.cast::<f32>();
            for (i, row) in inputs.iter().enumerate() {
                ptr::copy_nonoverlapping(row.as_ptr(), host.add(i * WIDTH), WIDTH);
            }
            self.pending = true;
            check(
                (self.api.upload)(p.input, self.host, count * INPUT, self.stream),
                "upload router prefill input",
            )?;
            check(
                launch(
                    p.function,
                    GRID,
                    count.div_ceil(TOKEN_TILE) as u32,
                    1,
                    BLOCK,
                    1,
                    1,
                    0,
                    self.stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "launch router prefill projection",
            )?;
            check(
                (self.api.sync)(self.stream),
                "settle router prefill projection",
            )?;
            self.pending = false;
            let mapped_scores = host.add(p.capacity * WIDTH);
            for (i, row) in scores.iter_mut().enumerate() {
                ptr::copy_nonoverlapping(mapped_scores.add(i * ROWS), row.as_mut_ptr(), ROWS);
            }
        }
        self.calls += 1;
        Ok(())
    }

    pub(super) fn report(&self) {
        if self.is_prefill() {
            println!("gpu_router_prefill batches={}", self.calls);
            return;
        }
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

    static CLEANUPS: AtomicU64 = AtomicU64::new(0);

    fn stub_api() -> ReplayApi {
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
        ReplayApi {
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
        }
    }

    #[test]
    fn router_failed_settlement_never_publishes_or_frees_uncertain_dma() {
        let mut staging = vec![0.0f32; WIDTH + ROWS];
        let mut replay = RouterReplay {
            api: stub_api(),
            stream: ptr::null_mut(),
            host: staging.as_mut_ptr().cast(),
            execs: vec![ptr::null_mut()],
            prefill: None,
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
    fn router_prefill_stages_groups_and_tails_only_after_settlement() {
        const CAPACITY: usize = 8;
        struct Stream {
            bytes: usize,
            launches: usize,
            fail_sync: bool,
        }
        unsafe extern "C" fn upload(
            dst: CUdeviceptr,
            src: *const c_void,
            bytes: size_t,
            stream: Handle,
        ) -> c_int {
            // SAFETY: the test supplies separate host/device arrays and the Stream stub.
            unsafe {
                if bytes > CAPACITY * INPUT {
                    return 1;
                }
                ptr::copy_nonoverlapping(src.cast::<u8>(), dst as *mut u8, bytes);
                (*stream.cast::<Stream>()).bytes = bytes;
            }
            0
        }
        unsafe extern "C" fn launch(
            _: CUfunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            shared: c_uint,
            stream: Handle,
            args: *mut Handle,
            _: *mut Handle,
        ) -> c_int {
            // SAFETY: the production call supplies the leaf's four ABI arguments;
            // the fake pointers below address the live test allocations.
            unsafe {
                let stream = &mut *stream.cast::<Stream>();
                let tokens = *(*args.add(3)).cast::<c_uint>() as usize;
                if tokens == 0
                    || tokens > CAPACITY
                    || stream.bytes != tokens * INPUT
                    || (gx, gy, gz, bx, by, bz, shared)
                        != (GRID, tokens.div_ceil(4) as u32, 1, 128, 1, 1, 0)
                    || *(*args).cast::<CUdeviceptr>() != (3 * WEIGHTS) as u64
                {
                    return 1;
                }
                let input = *(*args.add(1)).cast::<CUdeviceptr>() as *const f32;
                let scores = *(*args.add(2)).cast::<CUdeviceptr>() as *mut f32;
                for t in 0..tokens {
                    for row in 0..ROWS {
                        *scores.add(t * ROWS + row) =
                            *input.add(t * WIDTH + WIDTH - 1) + row as f32;
                    }
                }
                stream.launches += 1;
            }
            0
        }
        unsafe extern "C" fn sync(stream: Handle) -> c_int {
            // SAFETY: the test supplies its live Stream stub.
            if unsafe { (*stream.cast::<Stream>()).fail_sync } {
                719
            } else {
                0
            }
        }
        let mut pinned = vec![-1.0f32; CAPACITY * (WIDTH + ROWS)];
        let mut device = vec![-2.0f32; CAPACITY * WIDTH];
        let mut stream = Stream {
            bytes: 0,
            launches: 0,
            fail_sync: false,
        };
        let host = pinned.as_mut_ptr();
        let mut replay = RouterReplay {
            api: ReplayApi {
                upload,
                sync,
                ..stub_api()
            },
            stream: (&raw mut stream).cast(),
            host: host.cast(),
            execs: vec![],
            prefill: Some(Prefill {
                capacity: CAPACITY,
                function: ptr::null_mut(),
                weights: 0,
                input: device.as_mut_ptr() as CUdeviceptr,
                output: host.wrapping_add(CAPACITY * WIDTH) as CUdeviceptr,
            }),
            pending: false,
            calls: 0,
        };
        let rows: Vec<_> = (0..CAPACITY)
            .map(|t| vec![1000.0 * t as f32; WIDTH])
            .collect();
        let inputs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        let mut scores = vec![vec![-3.0; ROWS]; CAPACITY];
        // SAFETY: the fake driver owns no CUDA state; all test spans are live.
        unsafe {
            assert!(
                replay
                    .project_prefill_current(launch, 3, &[], &mut [])
                    .is_ok()
            );
            assert!(
                replay
                    .project_prefill_current(launch, 3, &[&inputs[0][1..]], &mut scores[..1])
                    .is_err()
            );
            assert!(
                replay
                    .project_prefill_current(launch, LAYERS, &inputs, &mut scores)
                    .is_err()
            );
            assert!(
                replay
                    .project_prefill_current(launch, 3, &inputs[..1], &mut scores)
                    .is_err()
            );
            assert!(
                replay
                    .project_prefill_current(launch, 3, &[inputs[0]; CAPACITY + 1], &mut scores)
                    .is_err()
            );
            assert!(
                replay
                    .project_prefill_current(launch, 3, &inputs[..1], &mut [vec![-3.0; ROWS - 1]])
                    .is_err()
            );
            assert_eq!(stream.launches, 0);
            assert_eq!(stream.bytes, 0);
            assert!(pinned.iter().all(|&value| value == -1.0));
            for (pass, count) in [CAPACITY, 7, 6, 5, 1].into_iter().enumerate() {
                let live = &inputs[CAPACITY - count..];
                pinned.fill(-1.0);
                device.fill(-2.0);
                scores.iter_mut().for_each(|row| row.fill(-3.0));
                replay
                    .project_prefill_current(launch, 3, live, &mut scores[..count])
                    .unwrap();
                assert_eq!(stream.launches, pass + 1);
                assert!(device[count * WIDTH..].iter().all(|&value| value == -2.0));
                assert!(
                    pinned[CAPACITY * WIDTH + count * ROWS..]
                        .iter()
                        .all(|&value| value == -1.0)
                );
                for (t, row) in scores.iter().enumerate() {
                    for (r, &score) in row.iter().enumerate() {
                        assert_eq!(
                            score,
                            if t < count {
                                live[t][WIDTH - 1] + r as f32
                            } else {
                                -3.0
                            }
                        );
                    }
                }
            }
            (*replay.stream.cast::<Stream>()).fail_sync = true;
            scores[0].fill(-3.0);
            assert!(
                replay
                    .project_prefill_current(launch, 3, &inputs[..1], &mut scores[..1])
                    .is_err()
            );
            assert!(replay.pending);
            assert_eq!(replay.calls, 5);
            assert!(scores[0].iter().all(|&value| value == -3.0));
        }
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
