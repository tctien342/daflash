//! DEV-01 / DEV-02 / KER-04: eval-only Q6_K vocabulary projection.
//!
//! One context on the caller's first visible SM120 card retains the pinned
//! packed head and a reusable Q8_K/logits workspace. The caller owns activation
//! preparation and token commit. A call returns only after readback.
//!
//! The evaluation may hand this session a shared mixer context; it then owns
//! only its function, backing and workspace, and a failed call poisons the
//! shared owner before giving up its lease.

use super::qsa_context::MixerContext;
use super::*;
use crate::pack::QfnPack;
use std::rc::Rc;

const WIDTH: usize = 2560;
const ROWS: usize = 248_320;
const WEIGHTS: usize = ROWS * (WIDTH / 256) * 210;
const Q8K: usize = (WIDTH / 256) * 292;
const LOGITS: usize = ROWS * size_of::<f32>();
const ENTRY: &CStr = c"daflash_head_q6k_v2";
const BLOCK: u32 = 256;
const ROWS_PER_BLOCK: u32 = BLOCK / 8;

pub(crate) struct HeadDevice {
    /// This evaluation's lease on the context that owns every span below.
    mixer: Option<Rc<MixerContext>>,
    driver: Driver,
    context: CUcontext,
    function: CUfunction,
    weights: CUdeviceptr,
    activation: CUdeviceptr,
    output: CUdeviceptr,
    calls: u64,
}

impl HeadDevice {
    /// Opens a private mixer context for the caller's first card and leases it.
    pub(crate) fn open(pack: &QfnPack, cubin: &Path, uuid: [u8; 16]) -> Result<Self, String> {
        Self::open_in(pack, cubin, uuid, None)
    }

    /// Leases the caller's shared mixer context, or creates one when `shared`
    /// is `None`. The pinned extent is checked first, so a refused pack never
    /// touches a context a sibling device is using.
    pub(crate) fn open_in(
        pack: &QfnPack,
        cubin: &Path,
        uuid: [u8; 16],
        shared: Option<&Rc<MixerContext>>,
    ) -> Result<Self, String> {
        let view = pack
            .tensor("output.weight")
            .ok_or("missing output.weight")?;
        let cfg = &pack.schema().config;
        check_weights(
            cfg.embedding_width,
            cfg.vocab_size,
            view.info().dtype,
            &view.info().shape,
            view.bytes().len(),
        )?;
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "head cubin path contains a NUL byte")?;
        let mixer = MixerContext::attach(uuid, shared)?;
        let driver = mixer.driver();
        let mut head = Self {
            context: mixer.raw(),
            mixer: Some(mixer),
            driver,
            function: ptr::null_mut(),
            weights: 0,
            activation: 0,
            output: 0,
            calls: 0,
        };
        // SAFETY: attach returned this card's context, either the caller's or
        // one created on this thread, and left it not current. Admission runs
        // with it current and restores that null boundary.
        let admitted =
            unsafe { scoped(&driver, head.context, || head.admit(&image, view.bytes())) };
        let (before, after) = match admitted {
            Ok(admitted) => admitted,
            Err(error) => return Err(head.fail(error)),
        };
        let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
        println!(
            "gpu_head uuid={uuid} weights_bytes={WEIGHTS} scratch_bytes={} free_before={before} free_after={after}",
            Q8K + LOGITS
        );
        Ok(head)
    }

    /// SAFETY: self.context is current. A private context is fresh; a shared
    /// one may already hold sibling devices' modules and allocations, which
    /// stay valid until the last lease destroys the context. Every handle
    /// written here is this session's own. The mapped host bytes are live
    /// through the sync copy.
    unsafe fn admit(&mut self, image: &CStr, bytes: &[u8]) -> Result<(usize, usize), String> {
        let d = &self.driver;
        let mut module = ptr::null_mut();
        // SAFETY: current context and exact validated spans; failures unwind
        // through the context owner, which also owns module/allocation teardown.
        unsafe {
            let before = free_bytes(d)?;
            if before < HEADROOM + WEIGHTS + Q8K + LOGITS {
                return Err("head backing would exhaust CUDA headroom".into());
            }
            check(
                (d.module_load)(&mut module, image.as_ptr()),
                "load head cubin",
            )?;
            if module.is_null() {
                return Err("head cubin returned a null module".into());
            }
            check(
                (d.module_get_function)(&mut self.function, module, ENTRY.as_ptr()),
                "resolve Q6_K head entry",
            )?;
            if self.function.is_null() {
                return Err("head cubin returned a null function".into());
            }
            for (ptr, len) in [
                (&mut self.weights, WEIGHTS),
                (&mut self.activation, Q8K),
                (&mut self.output, LOGITS),
            ] {
                check((d.mem_alloc)(ptr, len), "allocate head backing")?;
                if *ptr == 0 {
                    return Err("head allocation returned a null span".into());
                }
            }
            check(
                (d.memcpy_h_to_d)(self.weights, bytes.as_ptr().cast(), WEIGHTS),
                "upload Q6_K head",
            )?;
            let after = free_bytes(d)?;
            if after < HEADROOM {
                return Err("head backing consumed reserved CUDA headroom".into());
            }
            Ok((before, after))
        }
    }

    /// `q8k` is the host-prepared wire encoding, never raw F32. Every backend
    /// error retires this session; callers must not retry a partial graph step.
    pub(crate) fn project(&mut self, q8k: &[u8], out: &mut [f32]) -> Result<(), String> {
        if q8k.len() != Q8K || out.len() != ROWS {
            return Err("Q6_K head requires a whole Q8_K input and vocabulary output".into());
        }
        let Some(mixer) = &self.mixer else {
            return Err("CUDA head session was retired".into());
        };
        // A sibling device that failed has left the shared context's state
        // unknown; launch nothing and return no logits from it.
        if !mixer.is_live() {
            return Err("CUDA head shares a poisoned mixer context".into());
        }
        let d = &self.driver;
        // SAFETY: both host slices have checked extents and stay alive through
        // the synchronous copies. The kernel uses only owned device spans in
        // this private context. No work is pending on successful return.
        let result = unsafe {
            scoped(d, self.context, || {
                check(
                    (d.memcpy_h_to_d)(self.activation, q8k.as_ptr().cast(), Q8K),
                    "stage prepared Q8_K head input",
                )?;
                launch_pointers(
                    d,
                    self.function,
                    &mut [self.weights, self.activation, self.output],
                    (ROWS as u32).div_ceil(ROWS_PER_BLOCK),
                    BLOCK,
                )?;
                check((d.ctx_synchronize)(), "settle Q6_K head")?;
                check(
                    (d.memcpy_d_to_h)(out.as_mut_ptr().cast(), self.output, LOGITS),
                    "read vocabulary logits",
                )
            })
        };
        if let Err(error) = result {
            return Err(self.fail(error));
        }
        self.calls += 1;
        Ok(())
    }

    /// A healthy close hands the lease back without marking the context.
    pub(crate) fn close(mut self) -> Result<(), String> {
        println!(
            "gpu_head calls={} operand_bytes={Q8K} logits_bytes={LOGITS}",
            self.calls
        );
        self.release()
    }

    /// A failed call leaves the shared context's state unknown, so mark it
    /// before giving up this lease. The primary error survives a failed
    /// destroy, which is reported by the lease that actually consumes it.
    fn fail(&mut self, error: String) -> String {
        if let Some(mixer) = &self.mixer {
            mixer.poison();
        }
        match self.release() {
            Ok(()) => error,
            Err(close) => format!("{error}; {close}"),
        }
    }

    /// Gives up the lease once; the last lease destroys the context and
    /// unloads the driver library through its owner. `None` means already
    /// retired.
    fn release(&mut self) -> Result<(), String> {
        let Some(mixer) = self.mixer.take() else {
            return Ok(());
        };
        self.context = ptr::null_mut();
        MixerContext::release(mixer)
    }
}

impl Drop for HeadDevice {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn check_weights(
    width: u64,
    vocab: u64,
    dtype: DType,
    shape: &[u64],
    bytes: usize,
) -> Result<(), String> {
    if (width, vocab, dtype, bytes) != (WIDTH as u64, ROWS as u64, DType::Q6K, WEIGHTS)
        || shape != [WIDTH as u64, ROWS as u64]
    {
        return Err("CUDA head requires the pinned Q6_K output.weight[2560,248320]".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_checks_exact_pinned_extent() {
        let (width, vocab) = (WIDTH as u64, ROWS as u64);
        assert!(check_weights(width, vocab, DType::Q6K, &[width, vocab], WEIGHTS).is_ok());
        assert!(check_weights(width, vocab, DType::Q6K, &[vocab, width], WEIGHTS).is_err());
        assert!(check_weights(width, vocab, DType::Q6K, &[width, vocab], WEIGHTS - 1).is_err());
        assert!(check_weights(width, vocab, DType::Q8_0, &[width, vocab], WEIGHTS).is_err());
    }
}
