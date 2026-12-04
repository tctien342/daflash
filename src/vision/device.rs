//! One-card CUDA encoder for the pinned projector: the device adapter.
//!
//! The image is `src/backends/cuda/qwen4_vision.cu`, built outside Cargo and
//! loaded with `dlopen`, so no CPU build, test or release binary links CUDA or
//! cuBLAS. This module owns the one handle, the one stream and the one
//! workspace the image allocates, and keeps the learned positions the graph
//! needs. A staged F16 matrix keeps its stored width on the card; the image
//! widens it exactly into its single `f32` scratch immediately before the
//! product that reads it.
//!
//! The weight plan belongs to the image: its `q4v_tensors` entry point names
//! every tensor in upload order, and this side looks each name up in the
//! checked GGUF index and verifies dtype, element count, row width and byte
//! span before the upload. The projector metadata is the same one
//! [`super::Projector`] validates, minus the CPU panel packing, and the tile
//! geometry (`N_LAYER`, `N_EMBD`, `N_FF`, `N_HEAD`, `PATCH`, `MERGE`) must match
//! the compiled image.
//!
//! Numerical contract: the configured ggml FP32 fallback — F16 weights widened
//! exactly to `f32` (`ggml_vec_dot_f16_f32`'s operand type), `f32` products and
//! accumulation — with attention materialized in a bounded query tile and float
//! Q/K/V, i.e. the pinned mtmd graph with flash attention off.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_long, c_void},
    os::unix::fs::FileExt,
    path::Path,
    ptr,
};

use super::{
    VisionError,
    gguf::{self, MERGER_IN, N_EMBD, POS_SIDE},
    graph,
    image::Prepared,
};
use crate::manifest::DType;

/// ABI revision of `qwen4_vision.cu` this adapter understands.
const ABI: c_int = 1;
/// Hard ceiling for one card's weights plus workspace at the 1024-token cap.
/// The image keeps F16 matrices, one reusable f32 widen scratch and the bounded
/// attention tile under it; the plan is refused before any allocation if not.
const DEVICE_CAP: u64 = 1536 * 1024 * 1024;
/// Name width of one plan entry, including its terminator.
const NAME: usize = 64;

/// One weight slot of the device plan: an `f32` vector, or an F16 matrix whose
/// rows are output channels of `columns` values each.
#[repr(C)]
#[derive(Clone, Copy)]
struct Slot {
    name: [c_char; NAME],
    count: c_long,
    kind: c_int,
    columns: c_int,
}

impl Slot {
    fn name(&self) -> String {
        // SAFETY: the image writes a terminated name into this fixed buffer.
        unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[repr(C)]
struct Config {
    projection_dim: c_int,
    max_tokens: c_int,
}

/// The image's entry points, resolved once per open.
struct Api {
    abi: unsafe extern "C" fn() -> c_int,
    slots: unsafe extern "C" fn(c_int, *mut Slot, c_int) -> c_int,
    plan: unsafe extern "C" fn(*const Config, *mut c_long, *mut c_long, *mut c_long) -> c_int,
    open: unsafe extern "C" fn(*const Config, *mut *mut c_void, *mut c_char, c_int) -> c_int,
    upload: unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_long) -> c_int,
    finish: unsafe extern "C" fn(*mut c_void, *mut c_char, c_int) -> c_int,
    encode: unsafe extern "C" fn(
        *mut c_void,
        *const f32,
        c_int,
        c_int,
        *const f32,
        *mut f32,
        c_long,
    ) -> c_int,
    stats: unsafe extern "C" fn(
        *mut c_void,
        *mut u64,
        *mut u64,
        *mut u64,
        *mut u64,
        *mut u64,
        *mut c_char,
        c_int,
    ) -> c_int,
    error: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    close: unsafe extern "C" fn(*mut c_void),
}

/// One loaded `qwen4_vision.so` and its reference count of open encoders.
struct Library {
    handle: *mut c_void,
    api: Api,
}

impl Library {
    fn open(path: &Path) -> Result<Self, VisionError> {
        let text = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| VisionError::Pool("the image path has a NUL byte".into()))?;
        // SAFETY: `text` is a terminated path; a null result is checked and the
        // diagnostic read from `dlerror`.
        let handle = unsafe { libc::dlopen(text.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(VisionError::Pool(format!(
                "{}: {}",
                path.display(),
                dlerror()
            )));
        }
        let library = Self {
            handle,
            api: Api {
                abi: Self::symbol(handle, "q4v_abi")?,
                slots: Self::symbol(handle, "q4v_tensors")?,
                plan: Self::symbol(handle, "q4v_plan")?,
                open: Self::symbol(handle, "q4v_open")?,
                upload: Self::symbol(handle, "q4v_upload")?,
                finish: Self::symbol(handle, "q4v_finish")?,
                encode: Self::symbol(handle, "q4v_encode")?,
                stats: Self::symbol(handle, "q4v_stats")?,
                error: Self::symbol(handle, "q4v_error")?,
                close: Self::symbol(handle, "q4v_close")?,
            },
        };
        // SAFETY: the ABI symbol is one of the resolved entry points.
        let abi = unsafe { (library.api.abi)() };
        if abi != ABI {
            return Err(VisionError::Pool(format!(
                "{}: encoder ABI {abi}, this build expects {ABI}",
                path.display()
            )));
        }
        Ok(library)
    }

    /// Resolve one entry point of the image into its exact signature.
    fn symbol<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, VisionError> {
        let text = CString::new(name).expect("static symbol name");
        // SAFETY: `handle` is a loaded image and `text` is a terminated name.
        let pointer = unsafe { libc::dlsym(handle, text.as_ptr()) };
        if pointer.is_null() {
            return Err(VisionError::Pool(format!("{name}: {}", dlerror())));
        }
        // SAFETY: every entry point is a C function pointer of this shape; a
        // wrong signature would be an ABI revision mismatch, checked by `abi`.
        Ok(unsafe { std::mem::transmute_copy(&pointer) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: every encoder of this image is closed before the library drops.
        unsafe { libc::dlclose(self.handle) };
    }
}

fn dlerror() -> String {
    // SAFETY: `dlerror` returns a terminated diagnostic or clears it.
    let message = unsafe { libc::dlerror() };
    if message.is_null() {
        return "unknown loader error".into();
    }
    // SAFETY: the loader owns a terminated string for this call.
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

/// One card reading: the handle's own arena, the card identity, and free memory
/// before this encoder allocated anything, after the last encode, and at its
/// lowest sampled point — which includes one in-flight sample taken while an
/// encode's work is still queued. The arena is exact; the card figures are
/// samples, and `free_min` is a sampled minimum rather than a true high-water
/// mark.
pub(crate) struct Reading {
    pub arena: u64,
    pub card: String,
    pub total: u64,
    pub free_before: u64,
    pub free_after: u64,
    pub free_min: u64,
}

impl Reading {
    pub(crate) fn mib(bytes: u64) -> f64 {
        bytes as f64 / (1024.0 * 1024.0)
    }
}

/// One card's encoder: the image's handle and workspace, the learned positions
/// and the projection width of the staged projector.
pub(crate) struct DeviceEncoder {
    handle: *mut c_void,
    position: Vec<f32>,
    projection_dim: usize,
    max_tokens: usize,
    library: Library,
}

impl DeviceEncoder {
    /// Stage the projector at `path` into one card. Only the caller's visible
    /// card is used, and the image refuses anything but exactly one.
    pub(crate) fn open(
        image: &Path,
        projector: &Path,
        max_tokens: usize,
    ) -> Result<Self, VisionError> {
        let library = Library::open(image)?;
        let (file, source, index) = gguf::device_source(projector)?;
        let projection_dim = projection(&index)?;
        let slots = plan(&library.api, projection_dim)?;
        let config = Config {
            projection_dim: projection_dim as c_int,
            max_tokens: max_tokens.min(i32::MAX as usize) as c_int,
        };
        let (mut weights, mut workspace, mut arena) = (0 as c_long, 0 as c_long, 0 as c_long);
        // SAFETY: the config is a plain struct and the outs are writable locals.
        let planned =
            unsafe { (library.api.plan)(&config, &mut weights, &mut workspace, &mut arena) };
        if planned != 0 || arena <= 0 {
            return Err(VisionError::Pool(format!(
                "the image has no plan for {} projection values at {} tokens",
                projection_dim, max_tokens
            )));
        }
        if arena as u64 > DEVICE_CAP {
            return Err(VisionError::Pool(format!(
                "the plan needs {arena} bytes at {max_tokens} tokens, over the {DEVICE_CAP}-byte cap"
            )));
        }
        let mut handle = ptr::null_mut();
        let mut message = [0 as c_char; 256];
        // SAFETY: the config is a plain struct and `handle`/`message` are valid.
        let status = unsafe {
            (library.api.open)(
                &config,
                &mut handle,
                message.as_mut_ptr(),
                message.len() as c_int,
            )
        };
        if status != 0 || handle.is_null() {
            return Err(VisionError::Pool(format!(
                "{}: {} (the plan needs {arena} bytes of device memory)",
                image.display(),
                text(&message)
            )));
        }
        let mut encoder = Self {
            handle,
            position: Vec::new(),
            projection_dim,
            max_tokens,
            library,
        };
        encoder.stage(&file, &index, &slots)?;
        gguf::ensure_unchanged(projector, &file, &source)?;
        Ok(encoder)
    }

    fn stage(
        &mut self,
        file: &std::fs::File,
        index: &crate::manifest::ShardIndex,
        slots: &[Slot],
    ) -> Result<(), VisionError> {
        for (position, slot) in slots.iter().enumerate() {
            let name = slot.name();
            let info = index
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .ok_or_else(|| VisionError::Asset(format!("pinned tensor {name} is missing")))?;
            let stored = stored(file, info, slot)?;
            // SAFETY: the buffer holds this slot's bytes in its stored width.
            let status = unsafe {
                (self.library.api.upload)(
                    self.handle,
                    position as c_int,
                    stored.as_ptr().cast(),
                    slot.count as c_long,
                )
            };
            if status != 0 {
                return Err(self.last_error(&name));
            }
        }
        let mut message = [0 as c_char; 256];
        // SAFETY: `handle` is open and `message` is writable.
        let status = unsafe {
            (self.library.api.finish)(self.handle, message.as_mut_ptr(), message.len() as c_int)
        };
        if status != 0 {
            return Err(VisionError::Pool(format!(
                "device weight review: {}",
                text(&message)
            )));
        }
        self.position = positions(file, index)?;
        Ok(())
    }

    /// Encode one prepared image. The grid must fit the token cap this encoder
    /// was opened with; the result is `PROJ_DIM` values per image token in the
    /// reference token order.
    pub(crate) fn encode(&mut self, prepared: &Prepared) -> Result<graph::Output, VisionError> {
        let grid = prepared.grid;
        let patches = grid.patches();
        if prepared.input.len() != grid.width * grid.height * 3 {
            return Err(VisionError::Pool(format!(
                "the prepared image is {} values, {}x{} needs {}",
                prepared.input.len(),
                grid.width,
                grid.height,
                grid.width * grid.height * 3
            )));
        }
        if grid.tokens() > self.max_tokens {
            return Err(VisionError::Pool(format!(
                "{}x{} needs {} image tokens, the encoder is capped at {}",
                grid.width,
                grid.height,
                grid.tokens(),
                self.max_tokens
            )));
        }
        let positions = graph::merged_positions(&self.position, grid.patches_x(), grid.patches_y());
        if positions.len() != patches * N_EMBD {
            return Err(VisionError::Pool(format!(
                "the merged position table is {} values, {patches} patches need {}",
                positions.len(),
                patches * N_EMBD
            )));
        }
        let mut values = vec![0f32; grid.tokens() * self.projection_dim];
        // SAFETY: both host buffers are exactly the sizes the image validates
        // against the grid and the projection width.
        let status = unsafe {
            (self.library.api.encode)(
                self.handle,
                prepared.input.as_ptr(),
                grid.width as c_int,
                grid.height as c_int,
                positions.as_ptr(),
                values.as_mut_ptr(),
                values.len() as c_long,
            )
        };
        if status != 0 {
            return Err(self.last_error("encode"));
        }
        Ok(graph::Output { values })
    }

    /// The handle's own arena in bytes: padded weights plus bounded workspace,
    /// kept separate from the card-wide readings beside it.
    pub(crate) fn device_bytes(&self) -> u64 {
        self.reading().arena
    }

    /// Card name and PCI address, its total memory, free memory after the last
    /// encode, free memory before this encoder allocated anything, and the lowest
    /// of the sampled readings since then.
    pub(crate) fn reading(&self) -> Reading {
        let (mut arena, mut total, mut before, mut now, mut lowest) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut name = [0 as c_char; 128];
        // SAFETY: `handle` is open and every pointer is a writable local.
        let status = unsafe {
            (self.library.api.stats)(
                self.handle,
                &mut arena,
                &mut total,
                &mut before,
                &mut now,
                &mut lowest,
                name.as_mut_ptr(),
                name.len() as c_int,
            )
        };
        if status != 0 {
            return Reading {
                arena,
                card: String::new(),
                total,
                free_before: before,
                free_after: now,
                free_min: lowest,
            };
        }
        Reading {
            arena,
            card: text(&name),
            total,
            free_before: before,
            free_after: now,
            free_min: lowest,
        }
    }

    fn last_error(&self, what: &str) -> VisionError {
        // SAFETY: `handle` is open; the image owns a terminated diagnostic.
        let message = unsafe { CStr::from_ptr((self.library.api.error)(self.handle)) };
        VisionError::Pool(format!("{what}: {}", message.to_string_lossy()))
    }
}

impl Drop for DeviceEncoder {
    fn drop(&mut self) {
        // SAFETY: the handle came from this image, which outlives the call.
        unsafe { (self.library.api.close)(self.handle) };
    }
}

fn text(message: &[c_char]) -> String {
    // SAFETY: the image writes a terminated message into this buffer.
    unsafe { CStr::from_ptr(message.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// The projection width of the staged projector, from the merger's last matrix.
fn projection(index: &crate::manifest::ShardIndex) -> Result<usize, VisionError> {
    let info = index
        .tensors
        .iter()
        .find(|tensor| tensor.name == "mm.2.weight")
        .ok_or_else(|| VisionError::Asset("pinned tensor mm.2.weight is missing".into()))?;
    let width: u64 = info.shape[..info.shape.len() - 1].iter().product();
    let rows = *info.shape.last().unwrap_or(&0);
    let expected = gguf::DEVICE_PROJECTION as u64;
    if width != MERGER_IN as u64 || rows != expected || info.dtype != DType::F16 {
        return Err(VisionError::Asset(format!(
            "pinned tensor mm.2.weight is {:?} {:?}, expected F16 [{MERGER_IN}, {expected}]",
            info.dtype, info.shape
        )));
    }
    // The metadata and the tensor must name the same width.
    let declared = index.metadata.get("clip.vision.projection_dim");
    if declared != Some(&crate::manifest::Value::Uint(rows)) {
        return Err(VisionError::Asset(format!(
            "pinned metadata projection_dim is {declared:?}, mm.2.weight has {rows} rows"
        )));
    }
    Ok(rows as usize)
}

/// The image's weight plan for this projection width.
fn plan(api: &Api, projection_dim: usize) -> Result<Vec<Slot>, VisionError> {
    // SAFETY: a null buffer asks only for the count.
    let count = unsafe { (api.slots)(projection_dim as c_int, ptr::null_mut(), 0) };
    if count <= 0 {
        return Err(VisionError::Pool(format!(
            "the image has no plan for projection width {projection_dim}"
        )));
    }
    let mut slots = vec![
        Slot {
            name: [0; NAME],
            count: 0,
            kind: 0,
            columns: 0,
        };
        count as usize
    ];
    // SAFETY: the buffer holds `count` entries, the size the image reported.
    let written = unsafe { (api.slots)(projection_dim as c_int, slots.as_mut_ptr(), count) };
    if written != count {
        return Err(VisionError::Pool(
            "the image's plan changed between calls".into(),
        ));
    }
    Ok(slots)
}

/// One plan slot's pinned bytes in the width the device keeps: the projector's
/// own F16 bytes for a matrix, its f32 values for a norm or bias vector. The
/// device widens a matrix into its single scratch, exactly, just before the
/// product that reads it.
fn stored(
    file: &std::fs::File,
    info: &crate::manifest::TensorInfo,
    slot: &Slot,
) -> Result<Vec<u8>, VisionError> {
    let elements: u64 = info.shape.iter().product();
    let count = slot.count as u64;
    if elements != count {
        return Err(VisionError::Asset(format!(
            "pinned tensor {} is {:?}, the device plan wants {count} values",
            info.name, info.shape
        )));
    }
    match (slot.kind, info.dtype) {
        (1, DType::F16) => {
            let width: u64 = info.shape[..info.shape.len() - 1].iter().product();
            if width != slot.columns as u64 {
                return Err(VisionError::Asset(format!(
                    "pinned tensor {} has {width}-value rows, the device plan wants {}",
                    info.name, slot.columns
                )));
            }
        }
        (0, DType::F32) => {}
        (kind, dtype) => {
            return Err(VisionError::Asset(format!(
                "pinned tensor {} is {dtype:?}, the device plan wants kind {kind}",
                info.name
            )));
        }
    }
    // The pinned range must be exactly this slot's bytes: the device copies
    // `count` values of that width from this buffer.
    let width_bytes = if slot.kind == 1 { 2 } else { 4 };
    if info.range.len() as u64 != count * width_bytes {
        return Err(VisionError::Asset(format!(
            "pinned tensor {} spans {} bytes, {} values of {width_bytes} need {}",
            info.name,
            info.range.len(),
            count,
            count * width_bytes
        )));
    }
    let mut bytes = vec![0u8; info.range.len()];
    file.read_exact_at(&mut bytes, info.range.start as u64)
        .map_err(|e| VisionError::Asset(format!("{}: {e}", info.name)))?;
    Ok(bytes)
}

/// The learned position grid, transposed to the encoder's `[row][N_EMBD]` order.
fn positions(
    file: &std::fs::File,
    index: &crate::manifest::ShardIndex,
) -> Result<Vec<f32>, VisionError> {
    let name = "v.position_embd.weight";
    let info = index
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| VisionError::Asset(format!("pinned tensor {name} is missing")))?;
    let rows = POS_SIDE * POS_SIDE;
    if info.dtype != DType::F32 || info.shape != [N_EMBD as u64, rows as u64] {
        return Err(VisionError::Asset(format!(
            "pinned tensor {name} is {:?} {:?}, expected F32 [{N_EMBD}, {rows}]",
            info.dtype, info.shape
        )));
    }
    let mut bytes = vec![0u8; info.range.len()];
    file.read_exact_at(&mut bytes, info.range.start as u64)
        .map_err(|e| VisionError::Asset(format!("{name}: {e}")))?;
    // The pinned tensor is `[N_EMBD, rows]` with the channel contiguous; the
    // graph indexes it as `[row, N_EMBD]`.
    let mut values = vec![0f32; rows * N_EMBD];
    for row in 0..rows {
        for channel in 0..N_EMBD {
            let at = (channel + N_EMBD * row) * 4;
            values[row * N_EMBD + channel] =
                f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        }
    }
    Ok(values)
}

/// The candidate runner. It is ignored like every asset-dependent probe: it
/// needs the built image, the operator's projector and one leased card.
#[cfg(test)]
#[cfg(test)]
mod runner {
    use std::{ffi::c_int, fs, path::Path, path::PathBuf, ptr, time::Instant};

    use super::{DEVICE_CAP, DeviceEncoder, Reading, VisionError};
    use crate::vision::{
        Grid, graph,
        image::{self, Limits, Rgb},
        plan,
    };

    fn variable(name: &str) -> String {
        std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run the device encoder"))
    }

    fn number(name: &str) -> usize {
        variable(name)
            .parse()
            .unwrap_or_else(|_| panic!("{name} is not a number"))
    }

    /// `<prefix>.<suffix>`, appended rather than substituted: the driver names a
    /// candidate dump `w64.r0.candidate`, and replacing its extension would drop
    /// the `.candidate` that keeps the two arms apart.
    fn artifact(prefix: &Path, suffix: &str) -> PathBuf {
        let mut name = prefix.as_os_str().to_owned();
        name.push(".");
        name.push(suffix);
        PathBuf::from(name)
    }

    /// The sidecar both arms write: shape, chunk table, grid, timings, card
    /// identity and the measured memory evidence. `patches` is the patch grid
    /// pair and `patch` its pixel size, which is what the parity driver compares.
    fn sidecar(
        grid: Grid,
        row_width: usize,
        timings: &[f64],
        reading: &Reading,
    ) -> serde_json::Value {
        let (name, description) = match reading.card.split_once('|') {
            Some((name, rest)) => (name.to_owned(), rest.to_owned()),
            None => (reading.card.clone(), reading.card.clone()),
        };
        serde_json::json!({
            "tokens": grid.tokens(),
            "row_width": row_width,
            "chunks": [{
                "name": "main",
                "offset": 0,
                "width": row_width,
                "rows": grid.tokens(),
                "row_width": row_width,
            }],
            "grid": {
                "pixels": [grid.width, grid.height],
                "patches": [grid.patches_x(), grid.patches_y()],
                "tokens_x": grid.patches_x() / 2,
                "tokens_y": grid.patches_y() / 2,
                "patch": crate::vision::gguf::PATCH,
                "merge": crate::vision::gguf::MERGE,
                "width": grid.width,
                "height": grid.height,
                "patches_x": grid.patches_x(),
                "patches_y": grid.patches_y(),
            },
            "timing_ms": timings,
            "device": { "name": name, "description": description },
            "vram": {
                "source": "cudaMemGetInfo",
                "free_mib_before": Reading::mib(reading.free_before),
                "free_mib_after": Reading::mib(reading.free_after),
                "free_mib_min": Reading::mib(reading.free_min),
                "total_mib": Reading::mib(reading.total),
                "peak_used_mib": Reading::mib(reading.free_before.saturating_sub(reading.free_min)),
                "peak_sample": "in-flight free memory sampled before the stream sync, minimum of samples",
                "arena_bytes": reading.arena,
            },
        })
    }

    /// One named raw RGB8 fixture through the device encoder.
    ///
    /// ```text
    /// DAFLASH_VISION_SO=/path/to/qwen4_vision.so \
    /// DAFLASH_VISION_MMPROJ=.../mmproj-F16.gguf DAFLASH_VISION_RGB8=.../a.rgb8 \
    /// DAFLASH_VISION_WIDTH=1024 DAFLASH_VISION_HEIGHT=1024 \
    /// DAFLASH_VISION_MIN_TOKENS=4 DAFLASH_VISION_MAX_TOKENS=1024 \
    /// DAFLASH_VISION_OUT=/path/to/out/w1024.r0.candidate \
    /// cargo test --offline --locked --lib vision::device::runner -- --ignored --exact --nocapture
    /// ```
    ///
    /// Writes `<prefix>.f32le` (token-major `f32`, the merger embedding only: the
    /// pinned projector declares no DeepStack layer, and the loader refuses one
    /// that would) and `<prefix>.json` in the parity driver's sidecar schema.
    #[test]
    #[ignore = "needs the built CUDA image, the pinned mmproj and one leased card"]
    fn device_fixture_encodes() {
        let image_path = PathBuf::from(variable("DAFLASH_VISION_SO"));
        let projector = PathBuf::from(variable("DAFLASH_VISION_MMPROJ"));
        let pixels = fs::read(variable("DAFLASH_VISION_RGB8")).expect("read the RGB8 fixture");
        let (width, height) = (
            number("DAFLASH_VISION_WIDTH"),
            number("DAFLASH_VISION_HEIGHT"),
        );
        let limits = Limits {
            min_tokens: number("DAFLASH_VISION_MIN_TOKENS") as u32,
            max_tokens: number("DAFLASH_VISION_MAX_TOKENS") as u32,
        };
        let prepared = image::prepare(
            &Rgb {
                data: &pixels,
                width,
                height,
            },
            limits,
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let expected = plan(&pixels, width, height, limits).unwrap().grid;
        assert_eq!(expected, prepared.grid);
        let mut encoder = DeviceEncoder::open(&image_path, &projector, limits.max_tokens as usize)
            .unwrap_or_else(|error| panic!("{error}"));
        encoder.encode(&prepared).expect("warm-up encode");
        // Three measured encodes, the last dumped, as the oracle arm does.
        let mut timings = Vec::with_capacity(3);
        let mut output = graph::Output { values: Vec::new() };
        for _ in 0..3 {
            let start = Instant::now();
            output = encoder
                .encode(&prepared)
                .unwrap_or_else(|error| panic!("{error}"));
            timings.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        assert_eq!(
            output.values.len(),
            expected.tokens() * encoder.projection_dim
        );
        assert!(output.values.iter().all(|value| value.is_finite()));
        let prefix = PathBuf::from(variable("DAFLASH_VISION_OUT"));
        if let Some(parent) = prefix.parent() {
            fs::create_dir_all(parent).expect("create the output directory");
        }
        let mut bytes = Vec::with_capacity(output.values.len() * 4);
        for value in &output.values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(artifact(&prefix, "f32le"), &bytes).expect("write the embeddings");
        let reading = encoder.reading();
        let manifest = sidecar(expected, encoder.projection_dim, &timings, &reading);
        fs::write(
            artifact(&prefix, "json"),
            serde_json::to_vec_pretty(&manifest).expect("serialize the sidecar"),
        )
        .expect("write the sidecar");
        let mib = Reading::mib;
        println!(
            "device encode {}x{} tokens {} row_width {} encode_ms {:?} arena_mib {:.1} card {} \
             free_before_mib {:.1} free_after_mib {:.1} free_min_mib {:.1} peak_used_mib {:.1}",
            expected.width,
            expected.height,
            expected.tokens(),
            encoder.projection_dim,
            timings,
            mib(reading.arena),
            reading.card,
            mib(reading.free_before),
            mib(reading.free_after),
            mib(reading.free_min),
            mib(reading.free_before.saturating_sub(reading.free_min)),
        );
        let _ = VisionError::QueueFull;
    }

    /// A dotted candidate prefix keeps its own extension: the driver names one
    /// arm `w64.r0.candidate`, so the suffixes are appended, never substituted.
    #[test]
    fn dotted_prefixes_keep_the_candidate_suffix() {
        let prefix = Path::new("run-gpu/w64.r0.candidate");
        assert_eq!(
            artifact(prefix, "f32le"),
            PathBuf::from("run-gpu/w64.r0.candidate.f32le")
        );
        assert_eq!(
            artifact(prefix, "json"),
            PathBuf::from("run-gpu/w64.r0.candidate.json")
        );
        let dotted = Path::new("run.gpu/w224h352.r1.candidate");
        assert_eq!(
            artifact(dotted, "f32le"),
            PathBuf::from("run.gpu/w224h352.r1.candidate.f32le")
        );
    }

    /// The sidecar carries what the parity driver refuses to run without: a chunk
    /// table that tiles the row, a grid whose patch pair and pixel size agree with
    /// the fixture, a token grid, a timing list, a device identity and measured
    /// card memory beside the exact arena.
    #[test]
    fn sidecar_carries_the_driver_evidence() {
        let grid = Grid {
            width: 224,
            height: 352,
        };
        let reading = Reading {
            arena: 1_100_000_000,
            card: "NVIDIA RTX PRO 6000|0000:01:00.0".into(),
            total: 96 * 1024 * 1024 * 1024,
            free_before: 90 * 1024 * 1024 * 1024,
            free_after: 88 * 1024 * 1024 * 1024,
            free_min: 87 * 1024 * 1024 * 1024,
        };
        let manifest = sidecar(grid, 2048, &[12.5, 11.25, 10.0], &reading);
        assert_eq!(manifest["tokens"], 77);
        assert_eq!(manifest["row_width"], 2048);
        let chunks = manifest["chunks"].as_array().expect("chunk list");
        let mut cursor = 0;
        for chunk in chunks {
            assert_eq!(chunk["name"], "main");
            assert_eq!(chunk["offset"], cursor);
            cursor += chunk["width"].as_u64().expect("chunk width");
        }
        assert_eq!(cursor as usize, 2048, "chunks tile the row");
        let grid_json = &manifest["grid"];
        assert_eq!(grid_json["pixels"], serde_json::json!([224, 352]));
        assert_eq!(grid_json["patches"], serde_json::json!([14, 22]));
        let patch = grid_json["patch"].as_u64().expect("patch size");
        assert_eq!(patch, 16);
        let pair = grid_json["patches"].as_array().expect("patch pair");
        assert_eq!(
            pair[0].as_u64().unwrap() * patch,
            224,
            "the patch grid covers the width"
        );
        assert_eq!(pair[1].as_u64().unwrap() * patch, 352);
        let (tx, ty) = (
            grid_json["tokens_x"].as_u64().expect("tokens_x"),
            grid_json["tokens_y"].as_u64().expect("tokens_y"),
        );
        assert_eq!(tx * ty, 77);
        let timings = manifest["timing_ms"].as_array().expect("timing list");
        assert!(!timings.is_empty());
        assert!(
            timings
                .iter()
                .all(|value| value.as_f64().is_some_and(|v| v.is_finite() && v >= 0.0))
        );
        let device = manifest["device"]["name"].as_str().expect("device name");
        assert!(!device.is_empty());
        let vram = &manifest["vram"];
        assert_eq!(vram["source"], "cudaMemGetInfo");
        assert_eq!(vram["arena_bytes"], 1_100_000_000u64);
        assert!(vram["total_mib"].as_f64().expect("total") > 0.0);
        assert!(vram["free_mib_before"].as_f64().expect("before") > 0.0);
        assert!(vram["free_mib_after"].as_f64().expect("after") > 0.0);
        assert!(vram["peak_used_mib"].as_f64().expect("peak") > 0.0);
        assert!(
            vram["peak_sample"]
                .as_str()
                .expect("peak sample label")
                .contains("in-flight")
        );
    }

    /// The image's weight plan on the host: no context, no allocation, only the
    /// exported plan entry points. It checks that the image's slot table is the
    /// pinned geometry, that the arena total is the sum of the padded slot lengths
    /// it actually carves (F16 matrices, f32 vectors), and that the total stays
    /// under this adapter's hard cap at the 1024-token ceiling.
    ///
    /// ```text
    /// DAFLASH_VISION_SO=/path/to/qwen4_vision.so \
    /// cargo test --offline --locked --lib vision::device::runner -- --ignored --exact --nocapture
    /// ```
    #[test]
    #[ignore = "needs the built CUDA image; opens no device and allocates nothing"]
    fn device_plan_matches_pinned_geometry() {
        let image = PathBuf::from(variable("DAFLASH_VISION_SO"));
        let library =
            crate::vision::device::Library::open(&image).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(unsafe { (library.api.abi)() }, 1);
        let projection_dim = crate::vision::gguf::DEVICE_PROJECTION as c_int;
        let columns = (16 * 16 * 3) as u64;
        let merger_in = (1152 * 4) as u64;
        let mut expected: Vec<(String, u64, i32, u64)> = Vec::new();
        let mut push = |name: String, count: u64, kind: i32, width: u64| {
            expected.push((name, count, kind, width));
        };
        push("v.patch_embd.weight".into(), 1152 * columns, 1, columns);
        push("v.patch_embd.weight.1".into(), 1152 * columns, 1, columns);
        push("v.patch_embd.bias".into(), 1152, 0, 0);
        push("v.post_ln.weight".into(), 1152, 0, 0);
        push("v.post_ln.bias".into(), 1152, 0, 0);
        push("mm.0.weight".into(), merger_in * merger_in, 1, merger_in);
        push("mm.0.bias".into(), merger_in, 0, 0);
        push(
            "mm.2.weight".into(),
            projection_dim as u64 * merger_in,
            1,
            merger_in,
        );
        push("mm.2.bias".into(), projection_dim as u64, 0, 0);
        for layer in 0..27 {
            let at = |suffix: &str| format!("v.blk.{layer}.{suffix}");
            for (name, count, kind, width) in [
                (at("ln1.weight"), 1152, 0, 0),
                (at("ln1.bias"), 1152, 0, 0),
                (at("attn_qkv.weight"), 3 * 1152 * 1152, 1, 1152),
                (at("attn_qkv.bias"), 3 * 1152, 0, 0),
                (at("attn_out.weight"), 1152 * 1152, 1, 1152),
                (at("attn_out.bias"), 1152, 0, 0),
                (at("ln2.weight"), 1152, 0, 0),
                (at("ln2.bias"), 1152, 0, 0),
                (at("ffn_up.weight"), 4304 * 1152, 1, 1152),
                (at("ffn_up.bias"), 4304, 0, 0),
                (at("ffn_down.weight"), 1152 * 4304, 1, 4304),
                (at("ffn_down.bias"), 1152, 0, 0),
            ] {
                push(name, count, kind, width);
            }
        }
        let count = unsafe { (library.api.slots)(projection_dim, ptr::null_mut(), 0) };
        assert_eq!(count as usize, expected.len(), "slot count");
        let mut slots = vec![
            super::Slot {
                name: [0; super::NAME],
                count: 0,
                kind: 0,
                columns: 0,
            };
            expected.len()
        ];
        assert_eq!(
            unsafe { (library.api.slots)(projection_dim, slots.as_mut_ptr(), count) },
            count
        );
        let mut padded_weights = 0u64;
        for (slot, (name, elements, kind, width)) in slots.iter().zip(&expected) {
            assert_eq!(&slot.name(), name);
            assert_eq!(slot.count as u64, *elements, "{name} element count");
            assert_eq!(slot.kind, *kind, "{name} kind");
            assert_eq!(slot.columns, *width as i32, "{name} row width");
            // Matrices keep F16, vectors stay f32; every slot is 256-byte aligned.
            let width_bytes = if slot.kind == 1 { 2 } else { 4 };
            padded_weights += (slot.count as u64 * width_bytes).div_ceil(256) * 256;
        }
        assert_eq!(
            unsafe { (library.api.slots)(0, ptr::null_mut(), 0) },
            -1,
            "a zero projection width must be refused"
        );
        let config = super::Config {
            projection_dim,
            max_tokens: 1024,
        };
        let (mut weights, mut workspace, mut total) = (0, 0, 0);
        assert_eq!(
            unsafe { (library.api.plan)(&config, &mut weights, &mut workspace, &mut total,) },
            0
        );
        assert_eq!(
            weights as u64,
            expected.iter().map(|entry| entry.1).sum::<u64>()
        );
        assert!(workspace > 0);
        assert_eq!(
            total as u64,
            padded_weights + workspace as u64,
            "the arena total is the padded slot sum plus the workspace"
        );
        assert!(
            total as u64 <= DEVICE_CAP,
            "the 1024-token arena is {} bytes, over the {DEVICE_CAP}-byte cap",
            total
        );
        println!(
            "arena_bytes {} weights_mib {:.1} workspace_mib {:.1} total_mib {:.1} cap_mib {}",
            total,
            padded_weights as f64 / (1024.0 * 1024.0),
            workspace as f64 / (1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0),
            DEVICE_CAP / (1024 * 1024),
        );
    }
}
