//! DEV-01/DEV-05/KER-01: the process's private owner of routed expert projections.
//!
//! `ExpertBackend::open` loads the caller's aggregate cubin once and keeps one
//! context, one module and six fixed plane slots per accepted device. The
//! accepted set is one cached driver snapshot: each SM120 device is described
//! once, `Inventory::scan` deduplicates identities, only a UUID the caller
//! lists is kept, and that UUID is read again before the first resource
//! exists. Nothing is registered, routed or retried, and cubin content is the
//! caller's check.
//!
//! The backend serves one exact packed variant per advertised dtype: gate/up
//! IQ2_S, IQ3_XXS and IQ4_XS over 2,560 inputs and 640 rows, and down Q2_0,
//! IQ4_NL and Q5_0 over 640 inputs and 2,560 rows. The caller names the dtype
//! and supplies the plane; this module schedules no layer, rank or token, and
//! the expert index is only the caller's key into a slot. That index must be
//! unique per dtype within the backend's lifetime: the same index under
//! another dtype is a different plane, and a repeated (dtype, expert) key is
//! refused.
//!
//! One thread owns the backend: every entry point enters a private context and
//! leaves a null current context behind, and a foreign current context is
//! refused. A projection guards every request before any device state changes,
//! uploads each activation into one reusable maximum-width scratch, poisons
//! each maximum-row output, launches every entry with its variant's actual
//! width, row count and grid, and only then synchronizes and reads back, so a
//! readback never observes a pending launch. The ordered f32 accumulation is
//! one common path for every entry: only the variant's shape, packed row
//! layout and grid differ. Six immutable slots per device are keyed by
//! (dtype, expert): a resident plane is never rewritten and is never evicted,
//! and each slot is one fixed allocation of the largest advertised plane, so a
//! variant copies its exact bytes into the leading span it owns.
//!
//! `moe_ffn` streams the caller's layer-0 planes through that same context for
//! one FFN row: the routed and shared experts, the shared router and the chain
//! that combines them all run on the device, on spans the call allocates and
//! frees itself. It keeps no residency, resolves its entries on its first call
//! and leaves this module's variants, slots and projection path unchanged.
//!
//! `ffn_device` is the layer-0 residency owner for one card. It opens exactly
//! one approved UUID through this backend and borrows that device's driver,
//! context, module and entries, so ordinal discovery, context creation and
//! driver unloading stay this module's. What it owns is the FFN side: one eager
//! scratch set, the chain's entries, exact packed slabs for admitted experts and
//! the memory it reports. It admits against a budget that keeps a fixed 1 GiB of
//! the card free, replays a row from resident slabs or from the caller's
//! streamed bytes, and charges every byte it uploads; the backend's slots, its
//! projection path and its call-owned FFN path are untouched.
//!
//! `PROJECTIONS` is the one statement of every packed projection this image
//! serves, in both directions: each row names the dtype, the shape, the grid and
//! the module entry. The M5 variants address six of those rows by dtype alone
//! (`VARIANTS`), the layer-0 chain resolves the shared gate/up and down rows
//! (`moe_ffn::Entries`), and `ffn_device`'s typed path binds a row per admitted
//! plane. A row is resolved on the device that first needs it, so an image that
//! serves only part of the table is refused for that format instead of failing
//! `open`; `discover` reads the same snapshot without creating a context.
//!
//! A refused request leaves the backend usable; a driver step that fails after
//! staging retires it immediately, while the borrowed input and the readback
//! are still alive, and the primary error carries the retire error when a
//! destroy was not confirmed. `close` and `Drop` share that one idempotent
//! retirement, which unloads `libcuda.so.1` only when every context is gone.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::backends::{
    DriverError, Inventory, InventorySource, Matvec, MemoryDomain, Observation, RouteHandle,
};
use crate::manifest::DType;
use libc::{c_char, c_int, c_uint, c_void, size_t};
use std::{
    ffi::{CStr, CString},
    mem::{self, size_of},
    num::NonZeroU64,
    path::Path,
    ptr,
    sync::atomic::{AtomicU64, Ordering},
};

#[path = "expert_batch.rs"]
mod expert_batch;
#[path = "expert_mmvq.rs"]
pub(super) mod expert_mmvq;
#[path = "expert_prefill.rs"]
pub(super) mod expert_prefill;
pub(super) use expert_batch::GatePlan;
#[path = "expert_layer_output.rs"]
mod expert_layer_output;
#[path = "expert_ranges.rs"]
mod expert_ranges;
#[path = "ffn_arena.rs"]
mod ffn_arena;
#[path = "ffn_device.rs"]
mod ffn_device;
#[path = "hc_device.rs"]
mod hc_device;
#[path = "head.rs"]
pub(crate) mod head;
#[path = "prefill_admission.rs"]
pub(super) mod prefill_admission;
#[path = "router_device.rs"]
mod router_device;
pub(crate) use hc_device::HcDevice;
#[path = "gdn_device.rs"]
mod gdn_device;
#[allow(unused_imports)]
pub(crate) use gdn_device::GdnDevice;
#[path = "moe_ffn.rs"]
mod moe_ffn;
#[path = "qsa_context.rs"]
mod qsa_context;
pub(crate) use qsa_context::MixerContext;
// M8's pinned QSA layer: one approved card, a page-mapped arena published by a
// cursor, and the two selected-attention entries of `qsa_selected_f32.cubin`.
// The eval wires these entry points after this cut, as `cuda::mod` already does
// for this module's own M2-M5 fixture-only paths.
#[allow(dead_code)]
#[path = "qsa_device.rs"]
mod qsa_device;
// The cache module and the fixtures name M5's residency owner through
// `q5_plane`; the fixtures also name the layer-0 planes every FFN call takes.
#[allow(unused_imports)]
pub(super) use ffn_device::{ActivationFormat, BatchRequest, ExpertInput, FfnDevice, FfnMemory};
#[allow(unused_imports)]
pub(super) use moe_ffn::{FfnExpert, FfnOutput, FfnRows};
#[allow(unused_imports)]
pub(crate) use qsa_device::{QsaDevice, QsaKernel, QsaStats};

/// The widest advertised activation and the tallest advertised readback: each
/// device's two scratch spans are allocated at these maxima, and an entry reads
/// only its variant's actual prefix.
const MAX_WIDTH: usize = 2_560;
const MAX_ROWS: usize = 2_560;
/// The largest advertised plane (Q5_0 down: 440 packed bytes over 2,560 rows),
/// which is the fixed allocation every slot takes.
const PLANE_BYTES: usize = 1_126_400;
/// Explicit immutable plane slots per accepted device, one per advertised
/// variant; no eviction, no cache.
const SLOTS: usize = 6;
/// The inventory's own device bound, so a snapshot reads no more rows than a
/// snapshot it could retain.
const MAX_DEVICES: usize = 16;
const LAUNCH_BLOCK: c_uint = 128;
/// The one-block, one-thread geometry the FFN chain's scalar entries declare,
/// so the row order of such a stage is its program order.
const FFN_BLOCK: c_uint = 1;
/// Quiet NaN: no ordered finite accumulation of the checked spans produces it,
/// so a channel still holding it was never stored by the entry.
const POISON: c_uint = 0x7fc0_0000;
/// The card keeps this much of what it reported free at open out of every
/// admission, so a resident slab set cannot consume the whole card.
const HEADROOM: usize = 1 << 30;
const LIBRARY: &CStr = c"libcuda.so.1";
const CUDA_SUCCESS: c_int = 0;
/// `CUDA_ERROR_OUT_OF_MEMORY`: a full card, not a failed device.
const OUT_OF_MEMORY: c_int = 2;
const REQUIRED_SM: (c_int, c_int) = (12, 0);
const CAPABILITY_MAJOR: c_int = 75;
const CAPABILITY_MINOR: c_int = 76;
// `cuLaunchKernel` extra tags: packed buffer pointer, buffer size, end.
const CU_LAUNCH_PARAM_BUFFER_POINTER: usize = 0x01;
const CU_LAUNCH_PARAM_BUFFER_SIZE: usize = 0x02;

const _: () = assert!(PLANE_BYTES == 1_126_400 && MAX_WIDTH == 2_560 && MAX_ROWS == 2_560);

/// One packed expert projection the aggregate `expert_matvec.cubin` serves: the
/// stored dtype, the shape it reads and writes, the grid that fills that shape,
/// and the module entry that implements it with the three-pointer parameter
/// ABI.
///
/// The shape is part of the row and not of the name: Q8_0 is stored in both
/// directions, so it appears twice with its own entry each.
struct Projection {
    dtype: DType,
    /// Input values the entry reads and output rows it writes.
    width: usize,
    rows: usize,
    /// One block of 128 output rows, except the Q5_0 down entry's 640-block
    /// grid of one warp per row.
    grid: c_uint,
    entry: &'static CStr,
}

impl Projection {
    /// The exact packed bytes of one plane, from the caller's dtype geometry.
    fn plane_bytes(&self) -> usize {
        self.dtype
            .row_bytes(self.width as u64)
            .and_then(|bytes| bytes.checked_mul(self.rows))
            .expect("an advertised projection has an exact packed plane")
    }
}

/// Row indices of `PROJECTIONS`, so a table reader names a projection by its
/// place instead of counting entries.
const IQ2_S_GATE_UP: usize = 0;
const IQ3_XXS_GATE_UP: usize = 1;
const IQ4_XS_GATE_UP: usize = 2;
const Q6_K_GATE_UP: usize = 3;
const Q8_0_GATE_UP: usize = 4;
const Q2_0_DOWN: usize = 5;
const IQ4_NL_DOWN: usize = 6;
const Q5_0_DOWN: usize = 7;
const Q8_0_DOWN: usize = 8;
const PROJECTION_SLOTS: usize = 9;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum ExpertProjection {
    #[default]
    Ordered,
    Warp,
    Prepared,
}

// The Q5_0 entry already uses warp cooperation and keeps its legacy ABI.
const WARP_PROJECTIONS: [Option<&CStr>; PROJECTION_SLOTS] = [
    Some(c"daflash_iq2_s_expert_warp_v1"),
    Some(c"daflash_iq3_xxs_expert_warp_v1"),
    Some(c"daflash_iq4_xs_expert_warp_v1"),
    Some(c"daflash_q6_k_expert_warp_v1"),
    Some(c"daflash_q8_0_gate_up_expert_warp_v1"),
    Some(c"daflash_q2_0_expert_warp_v1"),
    Some(c"daflash_iq4_nl_expert_warp_v1"),
    None,
    Some(c"daflash_q8_0_expert_warp_v1"),
];

const PREPARED_PROJECTIONS: [&CStr; PROJECTION_SLOTS] = [
    c"daflash_iq2_s_expert_q8k_v1",
    c"daflash_iq3_xxs_expert_q8k_v1",
    c"daflash_iq4_xs_expert_q8k_v1",
    c"daflash_q6_k_expert_q8k_v1",
    c"daflash_q8_0_gate_up_expert_q8_v1",
    c"daflash_q2_0_expert_q8_v1",
    c"daflash_iq4_nl_expert_q8_v1",
    c"daflash_q5_0_expert_q8_v1",
    c"daflash_q8_0_expert_q8_v1",
];

impl ExpertProjection {
    fn binding(self, row: usize) -> (&'static CStr, c_uint) {
        let spec = &PROJECTIONS[row];
        match (self, WARP_PROJECTIONS[row]) {
            (Self::Warp, Some(entry)) => (entry, spec.rows.div_ceil(4) as c_uint),
            (Self::Prepared, _) => (PREPARED_PROJECTIONS[row], spec.rows.div_ceil(4) as c_uint),
            _ => (spec.entry, spec.grid),
        }
    }
}

/// Every packed projection the image serves, gate/up rows first then down rows.
/// The ordered scalar expansion of each entry is its exact contract; gate/up
/// reads 2,560 inputs over 640 rows, down 640 inputs over 2,560 rows.
static PROJECTIONS: [Projection; PROJECTION_SLOTS] = [
    Projection {
        dtype: DType::IQ2S,
        width: 2_560,
        rows: 640,
        grid: 5,
        entry: c"daflash_iq2_s_expert_v1",
    },
    Projection {
        dtype: DType::IQ3XXS,
        width: 2_560,
        rows: 640,
        grid: 5,
        entry: c"daflash_iq3_xxs_expert_v1",
    },
    Projection {
        dtype: DType::IQ4XS,
        width: 2_560,
        rows: 640,
        grid: 5,
        entry: c"daflash_iq4_xs_expert_v1",
    },
    Projection {
        dtype: DType::Q6K,
        width: 2_560,
        rows: 640,
        grid: 5,
        entry: c"daflash_q6_k_expert_v1",
    },
    // Layer 2's shared gate and up: the only Q8_0 gate/up plane the pack
    // stores, and a distinct entry from the Q8_0 down of the same dtype.
    Projection {
        dtype: DType::Q8_0,
        width: 2_560,
        rows: 640,
        grid: 5,
        entry: c"daflash_q8_0_gate_up_expert_v1",
    },
    Projection {
        dtype: DType::Q2_0,
        width: 640,
        rows: 2_560,
        grid: 20,
        entry: c"daflash_q2_0_expert_v1",
    },
    Projection {
        dtype: DType::IQ4NL,
        width: 640,
        rows: 2_560,
        grid: 20,
        entry: c"daflash_iq4_nl_expert_v1",
    },
    Projection {
        dtype: DType::Q5_0,
        width: 640,
        rows: 2_560,
        grid: 640,
        entry: c"daflash_q5_0_down_plane_v1",
    },
    Projection {
        dtype: DType::Q8_0,
        width: 640,
        rows: 2_560,
        grid: 20,
        entry: c"daflash_q8_0_expert_v1",
    },
];

/// The index of the one projection a stored dtype, input width and row count
/// name. A dtype the image serves in the other direction, or a shape it does
/// not store, is refused here rather than launched under the wrong geometry.
pub(super) fn projection(dtype: DType, width: usize, rows: usize) -> Result<usize, String> {
    PROJECTIONS
        .iter()
        .position(|row| row.dtype == dtype && row.width == width && row.rows == rows)
        .ok_or_else(|| {
            format!("the image has no {dtype:?} projection of {width} inputs and {rows} rows")
        })
}

/// One M5 routed variant: the `PROJECTIONS` row that serves it, addressed by
/// dtype alone, and the contract version the inventory advertises.
struct Variant {
    row: usize,
    contract: u32,
}

impl Variant {
    fn projection(&self) -> &'static Projection {
        &PROJECTIONS[self.row]
    }

    /// The exact variant the inventory advertises and `Inventory::check`
    /// matches.
    fn matvec(&self) -> Matvec {
        let row = self.projection();
        Matvec {
            dtype: row.dtype,
            width: row.width as u64,
            rows: row.rows,
            contract: self.contract,
        }
    }

    fn width(&self) -> usize {
        self.projection().width
    }

    fn rows(&self) -> usize {
        self.projection().rows
    }

    /// The exact packed bytes of one plane, from the caller's dtype geometry.
    fn plane_bytes(&self) -> usize {
        self.projection().plane_bytes()
    }
}

/// The six routed expert variants this backend advertises, in dtype order, each
/// naming its `PROJECTIONS` row. Gate/up variants read 2,560 inputs over 640
/// rows, down variants 640 inputs over 2,560 rows.
static VARIANTS: [Variant; SLOTS] = [
    Variant {
        row: Q5_0_DOWN,
        contract: 1,
    },
    Variant {
        row: IQ3_XXS_GATE_UP,
        contract: 1,
    },
    Variant {
        row: IQ4_NL_DOWN,
        contract: 1,
    },
    Variant {
        row: IQ2_S_GATE_UP,
        contract: 1,
    },
    Variant {
        row: IQ4_XS_GATE_UP,
        contract: 1,
    },
    Variant {
        row: Q2_0_DOWN,
        contract: 1,
    },
];

/// The variants this backend advertises on an eligible device, one per dtype,
/// in `VARIANTS` order.
fn contract() -> Vec<Matvec> {
    VARIANTS.iter().map(Variant::matvec).collect()
}

/// The index of the advertised variant for one caller dtype, which also
/// indexes a device's resolved entries.
fn variant_index(dtype: DType) -> Result<usize, String> {
    VARIANTS
        .iter()
        .position(|candidate| candidate.projection().dtype == dtype)
        .ok_or_else(|| format!("{dtype:?} is not an advertised expert variant"))
}

type CUdevice = c_int;
type CUdeviceptr = u64;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUuuid = [u8; 16];
/// One caller approval: snapshot UUID, the freshly read device handle and the
/// route the snapshot retained for it.
type Accepted = ([u8; 16], CUdevice, RouteHandle);

macro_rules! driver_operations {
    ($($field:ident: $symbol:literal is $signature:ty),+ $(,)?) => {
        /// Driver entry points, resolved by their documented ABI names.
        #[derive(Clone, Copy)]
        struct Driver {
            $($field: $signature),+
        }

        impl Driver {
            /// Loads and initializes the exported operations.
            ///
            /// Safety: `library` is the live handle from `LIBRARY`, and this runs
            /// before any other driver call in this process.
            unsafe fn resolve(library: *mut c_void) -> Result<Self, String> {
                $(let $field: $signature = unsafe { symbol(library, $symbol) }?;)+
                let driver = Self { $($field),+ };
                check(unsafe { (driver.init)(0) }, "driver init")?;
                Ok(driver)
            }
        }
    };
}

driver_operations! {
    init: "cuInit" is unsafe extern "C" fn(c_uint) -> c_int,
    device_get_count: "cuDeviceGetCount" is unsafe extern "C" fn(*mut c_int) -> c_int,
    device_get: "cuDeviceGet" is unsafe extern "C" fn(*mut CUdevice, c_int) -> c_int,
    device_get_uuid: "cuDeviceGetUuid" is unsafe extern "C" fn(*mut CUuuid, CUdevice) -> c_int,
    device_get_attribute:
        "cuDeviceGetAttribute" is unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> c_int,
    ctx_get_current: "cuCtxGetCurrent" is unsafe extern "C" fn(*mut CUcontext) -> c_int,
    ctx_set_current: "cuCtxSetCurrent" is unsafe extern "C" fn(CUcontext) -> c_int,
    ctx_create:
        "cuCtxCreate_v2" is unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> c_int,
    ctx_synchronize: "cuCtxSynchronize" is unsafe extern "C" fn() -> c_int,
    ctx_destroy: "cuCtxDestroy_v2" is unsafe extern "C" fn(CUcontext) -> c_int,
    module_load: "cuModuleLoad" is unsafe extern "C" fn(*mut CUmodule, *const c_char) -> c_int,
    module_get_function:
        "cuModuleGetFunction" is unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> c_int,
    mem_alloc: "cuMemAlloc_v2" is unsafe extern "C" fn(*mut CUdeviceptr, size_t) -> c_int,
    mem_get_info:
        "cuMemGetInfo_v2" is unsafe extern "C" fn(*mut size_t, *mut size_t) -> c_int,
    mem_free: "cuMemFree_v2" is unsafe extern "C" fn(CUdeviceptr) -> c_int,
    mem_set_d32: "cuMemsetD32_v2" is unsafe extern "C" fn(CUdeviceptr, c_uint, size_t) -> c_int,
    memcpy_h_to_d:
        "cuMemcpyHtoD_v2" is unsafe extern "C" fn(CUdeviceptr, *const c_void, size_t) -> c_int,
    memcpy_d_to_h:
        "cuMemcpyDtoH_v2" is unsafe extern "C" fn(*mut c_void, CUdeviceptr, size_t) -> c_int,
    stream_create: "cuStreamCreate" is unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
    stream_sync: "cuStreamSynchronize" is unsafe extern "C" fn(*mut c_void) -> c_int,
    stream_query: "cuStreamQuery" is unsafe extern "C" fn(*mut c_void) -> c_int,
    stream_destroy: "cuStreamDestroy_v2" is unsafe extern "C" fn(*mut c_void) -> c_int,
    event_create: "cuEventCreate" is unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
    event_record: "cuEventRecord" is unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    event_destroy: "cuEventDestroy_v2" is unsafe extern "C" fn(*mut c_void) -> c_int,
    stream_wait_event:
        "cuStreamWaitEvent" is unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int,
    mem_host_alloc: "cuMemHostAlloc" is unsafe extern "C" fn(*mut *mut c_void, size_t, c_uint) -> c_int,
    mem_free_host: "cuMemFreeHost" is unsafe extern "C" fn(*mut c_void) -> c_int,
    memcpy_h_to_d_async:
        "cuMemcpyHtoDAsync_v2" is unsafe extern "C" fn(CUdeviceptr, *const c_void, size_t, *mut c_void) -> c_int,
    memcpy_d_to_h_async:
        "cuMemcpyDtoHAsync_v2" is unsafe extern "C" fn(*mut c_void, CUdeviceptr, size_t, *mut c_void) -> c_int,
    launch_kernel:
        "cuLaunchKernel" is unsafe extern "C" fn(
            CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
            *mut c_void, *mut *mut c_void, *mut *mut c_void,
        ) -> c_int,
}

/// What one accepted device has done since `open`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DeviceStats {
    pub(super) contexts: usize,
    pub(super) modules: usize,
    pub(super) uploads: usize,
    pub(super) submissions: usize,
}

/// One device as the driver described it, read once per `open`.
struct Probe {
    uuid: [u8; 16],
    sm120: bool,
}

/// The bounded snapshot `Inventory` reads; no driver call happens after it.
struct Probes {
    count: Result<usize, DriverError>,
    /// One generation for the whole snapshot, so a reopened or replaced device
    /// never keeps the one an earlier backend saw.
    generation: NonZeroU64,
    rows: Vec<Result<Probe, DriverError>>,
    /// The exact variant set an eligible device advertises, read from
    /// `VARIANTS` once per snapshot.
    contract: Vec<Matvec>,
}

impl InventorySource for Probes {
    fn count(&self) -> Result<usize, DriverError> {
        self.count
    }

    fn describe(&self, ordinal: usize) -> Result<Observation<'_>, DriverError> {
        match self.rows.get(ordinal) {
            Some(Ok(probe)) => Ok(Observation {
                uuid: Some(probe.uuid),
                // The installed driver API this module uses exposes no complete
                // bus address, and an invented one would defeat dedupe.
                pci: None,
                generation: self.generation,
                memory: MemoryDomain::Dedicated,
                matvecs: if probe.sm120 { &self.contract } else { &[] },
            }),
            Some(Err(error)) => Err(*error),
            None => Err(DriverError::Unavailable),
        }
    }
}

/// One device and its private context or eval-owned mixer lease.
struct Device {
    uuid: [u8; 16],
    handle: RouteHandle,
    context: CUcontext,
    mixer: Option<std::rc::Rc<MixerContext>>,
    module: CUmodule,
    /// One resolved entry per advertised variant, in `VARIANTS` order.
    entries: [CUfunction; SLOTS],
    /// One resolved entry per FFN stage, null until an FFN call resolves it, so
    /// `open` admits the advertised variants alone.
    ffn: [CUfunction; moe_ffn::ENTRIES],
    /// One resolved entry per `PROJECTIONS` row, null until a typed admission
    /// or the layer-0 chain first needs that format.
    projections: [CUfunction; PROJECTION_SLOTS],
    projection_mode: ExpertProjection,
    batch: Option<expert_batch::Batch>,
    /// The resident maximum-width activation of one staged submission.
    activation: CUdeviceptr,
    /// The resident maximum-row readback of one staged submission.
    output: CUdeviceptr,
    /// Six allocations, one per resident plane; written once, then read only.
    planes: [CUdeviceptr; SLOTS],
    slots: [Option<(DType, usize)>; SLOTS],
    uploads: usize,
    submissions: usize,
    /// Remove-only: a masked device keeps its counters and takes no work.
    masked: bool,
}

/// One persistent routed expert adapter over the devices the caller approves.
pub(super) struct ExpertBackend {
    driver: Driver,
    /// The loaded `libcuda.so.1` handle; null once it is unloaded or abandoned.
    library: *mut c_void,
    /// The bounded snapshot every request in this backend is checked against.
    inventory: Inventory,
    devices: Vec<Device>,
    /// Submissions the last projection left in flight at its final launch.
    last_in_flight: usize,
    /// A driver step failed after staging; it submits nothing further.
    poisoned: bool,
}

impl ExpertBackend {
    /// Loads `cubin` and opens one context and slot set per approved device.
    ///
    /// `allowed` must name at least one device; a listed UUID the driver does
    /// not report as an SM120 device is an error instead of a silent subset.
    /// `cubin` must be the SM120 `expert_matvec.cubin` image holding every
    /// advertised entry; the caller verifies its digest and leaves
    /// `CUDA_FORCE_PTX_JIT` unset.
    pub(super) fn open(cubin: &Path, allowed: &[[u8; 16]]) -> Result<Self, String> {
        Self::open_in(cubin, allowed, None)
    }

    fn open_in(
        cubin: &Path,
        allowed: &[[u8; 16]],
        shared: Option<&std::rc::Rc<MixerContext>>,
    ) -> Result<Self, String> {
        if allowed.is_empty() {
            return Err("no approved device uuid".to_owned());
        }
        if allowed.len() > MAX_DEVICES {
            return Err(format!(
                "{} approved uuids exceed {MAX_DEVICES} devices",
                allowed.len()
            ));
        }
        let image = CString::new(cubin.as_os_str().as_encoded_bytes())
            .map_err(|_| "cubin path contains a NUL byte".to_owned())?;
        let mixer = if let Some(owner) = shared {
            let [uuid] = allowed else {
                return Err("a mixer context lease requires exactly one expert card".into());
            };
            Some(MixerContext::attach(*uuid, Some(owner))?)
        } else {
            None
        };
        let (driver, library) = if let Some(owner) = &mixer {
            (owner.driver(), ptr::null_mut())
        } else {
            let library = load()?;
            // SAFETY: the private handle keeps all resolved entry points live.
            match unsafe { Driver::resolve(library) } {
                Ok(driver) => (driver, library),
                Err(error) => {
                    // SAFETY: no driver entry point escaped this branch.
                    unsafe { libc::dlclose(library) };
                    return Err(error);
                }
            }
        };
        // From here the handle is this backend's, so every failure below is one
        // retirement: no context, module or allocation outlives `open`.
        let mut backend = Self {
            driver,
            library,
            inventory: Inventory::default(),
            devices: Vec::new(),
            last_in_flight: 0,
            poisoned: false,
        };
        // Safety: the snapshot and the accepted identities read device
        // descriptions only, before any context exists.
        let probes = unsafe { probe(&driver) };
        backend.inventory = Inventory::scan(Some(&probes), None);
        // Safety: every call uses a handle from this driver.
        let accepted = match unsafe { accept(&driver, &backend.inventory, &probes, allowed) } {
            Ok(accepted) => accepted,
            Err(error) => return Err(backend.fail(error)),
        };
        backend.devices.reserve(accepted.len());
        // A current context here belongs to another owner: refuse before the
        // first `cuCtxCreate_v2` instead of adopting it.
        let opened = no_foreign_context(&driver).and_then(|()| {
            accepted.into_iter().try_for_each(|(uuid, device, handle)| {
                // SAFETY: the identity was re-read from this driver; this
                // optional lease was checked for the only accepted UUID.
                unsafe { backend.open_device(uuid, device, handle, &image, mixer.clone()) }
            })
        });
        match opened {
            Ok(()) => Ok(backend),
            Err(error) => Err(backend.fail(error)),
        }
    }

    /// Copies one immutable expert plane into a free slot on `uuid`.
    ///
    /// `plane` is exactly the dtype's packed plane (`row_bytes(width) * rows`),
    /// and the caller's `expert` index must be unique per dtype for this
    /// backend's lifetime, so a repeated key or a seventh plane on one device is
    /// an error rather than a rewrite.
    pub(super) fn upload(
        &mut self,
        uuid: [u8; 16],
        dtype: DType,
        expert: usize,
        plane: &[u8],
    ) -> Result<(), String> {
        self.usable()?;
        let variant = variant_index(dtype)?;
        let bytes = VARIANTS[variant].plane_bytes();
        if plane.len() != bytes {
            return Err(format!(
                "plane {} of {bytes} bytes for {dtype:?} expert {expert}",
                plane.len()
            ));
        }
        let index = self.device_index(uuid)?;
        let (slot, plane_dev) = {
            let device = &self.devices[index];
            if device.masked {
                return Err(format!("device {uuid:02x?} is masked"));
            }
            if device.slots.contains(&Some((dtype, expert))) {
                return Err(format!(
                    "{dtype:?} expert {expert} is already resident on {uuid:02x?}"
                ));
            }
            let Some(slot) = device.slots.iter().position(Option::is_none) else {
                return Err(format!(
                    "all {SLOTS} plane slots on {uuid:02x?} are resident"
                ));
            };
            (slot, device.planes[slot])
        };
        let driver = self.driver;
        // Safety: the slot is one of this device's fixed allocations, the span
        // is exactly checked, and `scoped` keeps the null boundary.
        let copied = unsafe {
            scoped(&driver, self.devices[index].context, || {
                check(
                    (driver.memcpy_h_to_d)(plane_dev, plane.as_ptr().cast(), bytes),
                    "upload plane",
                )
            })
        };
        if let Err(error) = copied {
            return Err(self.fail(error));
        }
        let device = &mut self.devices[index];
        device.slots[slot] = Some((dtype, expert));
        device.uploads += 1;
        Ok(())
    }

    /// Projects one resident expert plane against one activation per device.
    ///
    /// Every request is guarded before any device state changes; results keep
    /// request order and carry the variant's row count of poisoned-then-stored
    /// values each. One activation is staged per device per call, so a repeated
    /// UUID is an error rather than an implicit second submission.
    pub(super) fn project(
        &mut self,
        dtype: DType,
        expert: usize,
        requests: &[([u8; 16], &[f32])],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.usable()?;
        let (variant, plan) = self.plan(dtype, expert, requests)?;
        let rows = VARIANTS[variant].rows();
        let mut outputs: Vec<Vec<f32>> = requests.iter().map(|_| vec![0.0f32; rows]).collect();
        if let Err(error) = self.submit(variant, &plan, requests, &mut outputs) {
            return Err(self.fail(error));
        }
        Ok(outputs)
    }

    /// Runs one layer-0 MoE FFN row on `uuid`, streaming the caller's planes.
    ///
    /// The call owns its device spans for the one call and frees them before it
    /// returns: nothing it streams becomes resident and no advertised variant
    /// changes. `moe_ffn` guards the operand, the planes and the weights before
    /// any device state changes, runs the chain and reads back its rows; a
    /// driver step that fails retires this backend.
    pub(super) fn ffn_layer0(
        &mut self,
        uuid: [u8; 16],
        x: &[f32],
        routed: &[(f32, FfnExpert<'_>)],
        shared: FfnExpert<'_>,
        shared_router: &[u8],
    ) -> Result<FfnOutput, String> {
        moe_ffn::layer0(self, uuid, x, routed, shared, shared_router)
    }

    /// This driver and one device's private context, for a caller that already
    /// guarded its request.
    fn parts(&self, index: usize) -> (Driver, CUcontext) {
        (self.driver, self.devices[index].context)
    }

    /// Removes `uuid` from this backend's usable devices; it cannot return.
    pub(super) fn mask(&mut self, uuid: [u8; 16]) -> Result<(), String> {
        self.usable()?;
        let index = self.device_index(uuid)?;
        let device = &mut self.devices[index];
        if device.masked {
            return Err(format!("device {uuid:02x?} is already masked"));
        }
        // Remove-only: no slot of this device is rebuilt or reused.
        device.masked = true;
        Ok(())
    }

    /// Counters for an accepted device, including after `mask` removed it.
    pub(super) fn stats(&self, uuid: [u8; 16]) -> Option<DeviceStats> {
        let device = self.devices.iter().find(|device| device.uuid == uuid)?;
        Some(DeviceStats {
            contexts: usize::from(!device.context.is_null()),
            modules: usize::from(!device.module.is_null()),
            uploads: device.uploads,
            submissions: device.submissions,
        })
    }

    /// Submissions the last projection left outstanding at its final launch,
    /// before its first wait; it is that call's depth, not live device state.
    pub(super) fn last_in_flight(&self) -> usize {
        self.last_in_flight
    }

    /// Retires every context once and unloads the driver if confirmed.
    ///
    /// Consuming the backend retires it before it returns; `Drop` then finds
    /// nothing left to do.
    pub(super) fn close(mut self) -> Result<(), String> {
        self.retire()
    }

    /// Opens one accepted device and records it before its later steps run.
    ///
    /// Safety: `device` came from this backend's snapshot and its UUID was just
    /// read again, `image` is the caller's checked cubin, and no context is
    /// current on this thread.
    unsafe fn open_device(
        &mut self,
        uuid: [u8; 16],
        device: CUdevice,
        handle: RouteHandle,
        image: &CStr,
        mixer: Option<std::rc::Rc<MixerContext>>,
    ) -> Result<(), String> {
        let private = mixer.is_none();
        let context = if let Some(owner) = &mixer {
            owner.raw()
        } else {
            let mut context = ptr::null_mut();
            // SAFETY: out-slot for a private context on the verified card.
            check(
                unsafe { (self.driver.ctx_create)(&mut context, 0, device) },
                "context create",
            )?;
            if context.is_null() {
                return Err("context create reported success without a context".to_owned());
            }
            context
        };
        // Record ownership before loading the module or allocating scratch.
        // A partial shared admission poisons the graph and cannot be retried
        // on the same lease; only the last owner reclaims context resources.
        self.devices.push(Device {
            uuid,
            handle,
            context,
            mixer,
            module: ptr::null_mut(),
            entries: [ptr::null_mut(); SLOTS],
            ffn: [ptr::null_mut(); moe_ffn::ENTRIES],
            projections: [ptr::null_mut(); PROJECTION_SLOTS],
            projection_mode: ExpertProjection::Ordered,
            batch: None,
            activation: 0,
            output: 0,
            planes: [0; SLOTS],
            slots: [None; SLOTS],
            uploads: 0,
            submissions: 0,
            masked: false,
        });
        let index = self.devices.len() - 1;
        let driver = self.driver;
        // `cuCtxCreate_v2` leaves the new context current; the null boundary is
        // restored before `scoped` re-enters it for the remaining steps.
        if private {
            check(
                unsafe { (driver.ctx_set_current)(ptr::null_mut()) },
                "detach new context",
            )?;
        }
        // SAFETY: the context is live and thread-local. Expert-owned device
        // resources are scoped to its lifetime even when the lease is shared.
        unsafe {
            scoped(&driver, context, || {
                let device = &mut self.devices[index];
                // Safety: the context is current and the path is NUL terminated.
                check(
                    (driver.module_load)(&mut device.module, image.as_ptr()),
                    "module load",
                )?;
                if device.module.is_null() {
                    return Err("module load reported success without a module".to_owned());
                }
                // Every advertised entry is resolved once, so an image missing
                // one is a load failure rather than a later dtype surprise.
                for (entry, variant) in device.entries.iter_mut().zip(&VARIANTS) {
                    let described = variant.projection();
                    // Safety: the module is live and the name is a static C string.
                    check(
                        (driver.module_get_function)(
                            entry,
                            device.module,
                            described.entry.as_ptr(),
                        ),
                        "module entry",
                    )?;
                    if entry.is_null() {
                        return Err(format!(
                            "module has no {} entry",
                            described.entry.to_string_lossy()
                        ));
                    }
                }
                // Safety: allocations owned by the current context; the scratch
                // spans cover the widest and tallest advertised variant.
                device.activation = allocate(&driver, MAX_WIDTH * size_of::<f32>())?;
                device.output = allocate(&driver, MAX_ROWS * size_of::<f32>())?;
                for plane in &mut device.planes {
                    *plane = allocate(&driver, PLANE_BYTES)?;
                }
                Ok(())
            })
        }
    }

    /// Retires each context once and unloads the driver if every destroy was
    /// confirmed; a second call retires nothing.
    fn retire(&mut self) -> Result<(), String> {
        let driver = self.driver;
        let mut failure = Ok(());
        for device in self.devices.drain(..) {
            if self.poisoned
                && let Some(owner) = &device.mixer
            {
                owner.poison();
            }
            if let Some(batch) = device.batch {
                // SAFETY: only this thread owns the context. Free host staging
                // while its owning context is current and after any pending DMA.
                let release =
                    unsafe { scoped(&driver, device.context, || batch.release_host(&driver)) };
                if release.is_err()
                    && let Some(owner) = &device.mixer
                {
                    owner.poison();
                }
                failure = failure.and(release);
            }
            if let Some(owner) = device.mixer {
                // The graph still owns its module, arena, and stream objects.
                // Pinned host storage settled (or was quarantined) above.
                failure = failure.and(MixerContext::release(owner));
                continue;
            }
            // Safety: the context was created on this thread by this driver and
            // is used by no entry point afterwards.
            let status = unsafe { (driver.ctx_destroy)(device.context) };
            if status != CUDA_SUCCESS {
                failure = failure.and(Err(format!("context destroy: CUresult {status}")));
            }
        }
        // The handle is taken once, so a second retirement unloads nothing and
        // an unconfirmed destroy forgets it instead of unloading driver state
        // it could not retire.
        let library = mem::replace(&mut self.library, ptr::null_mut());
        failure?;
        if !library.is_null() {
            // Safety: every context this handle created is gone and no resolved
            // entry point is used after this point.
            unsafe { libc::dlclose(library) };
        }
        Ok(())
    }

    /// Retires a failed backend and returns its error with the retire error.
    fn fail(&mut self, error: String) -> String {
        self.poisoned = true;
        match self.retire() {
            Ok(()) => error,
            Err(destroy) => format!("{error}; {destroy}; driver library stays loaded"),
        }
    }

    fn usable(&self) -> Result<(), String> {
        if self.poisoned {
            Err("the backend is poisoned by an earlier error".to_owned())
        } else if self
            .devices
            .iter()
            .any(|d| d.mixer.as_ref().is_some_and(|c| !c.is_live()))
        {
            Err("experts share a poisoned mixer context".into())
        } else {
            Ok(())
        }
    }

    fn device_index(&self, uuid: [u8; 16]) -> Result<usize, String> {
        self.devices
            .iter()
            .position(|device| device.uuid == uuid)
            .ok_or_else(|| format!("no accepted device {uuid:02x?}"))
    }

    /// Guards every request against this backend's snapshot, the dtype's exact
    /// variant and the resident slots, without changing any device state.
    fn plan(
        &self,
        dtype: DType,
        expert: usize,
        requests: &[([u8; 16], &[f32])],
    ) -> Result<(usize, Vec<(usize, CUdeviceptr)>), String> {
        let variant = variant_index(dtype)?;
        let spec = &VARIANTS[variant];
        if requests.is_empty() {
            return Err("no projection request".to_owned());
        }
        if requests.len() > self.devices.len() {
            return Err(format!(
                "{} requests for {} accepted devices",
                requests.len(),
                self.devices.len()
            ));
        }
        let mut plan = Vec::with_capacity(requests.len());
        for (index, (uuid, input)) in requests.iter().enumerate() {
            if input.len() != spec.width() {
                return Err(format!(
                    "request {index} has {} of {} activation values",
                    input.len(),
                    spec.width()
                ));
            }
            if requests[..index].iter().any(|(other, _)| other == uuid) {
                return Err(format!("request {index} repeats device {uuid:02x?}"));
            }
            let device_index = self.device_index(*uuid)?;
            let device = &self.devices[device_index];
            if device.masked {
                return Err(format!("device {uuid:02x?} is masked"));
            }
            self.inventory
                .check(device.handle, spec.matvec())
                .map_err(|error| format!("device {uuid:02x?} is not eligible: {error:?}"))?;
            let Some(slot) = device
                .slots
                .iter()
                .position(|resident| *resident == Some((dtype, expert)))
            else {
                return Err(format!(
                    "{dtype:?} expert {expert} is not resident on {uuid:02x?}"
                ));
            };
            plan.push((device_index, device.planes[slot]));
        }
        Ok((variant, plan))
    }

    /// Stages, launches and reads back one guarded projection plan.
    fn submit(
        &mut self,
        variant: usize,
        plan: &[(usize, CUdeviceptr)],
        requests: &[([u8; 16], &[f32])],
        outputs: &mut [Vec<f32>],
    ) -> Result<(), String> {
        let driver = self.driver;
        let spec = &VARIANTS[variant];
        self.last_in_flight = 0;
        // Every activation is copied and every output poisoned before either
        // entry runs, so a launch never sees another request's residue.
        for ((index, _), (_, input)) in plan.iter().zip(requests) {
            let device = &self.devices[*index];
            // Safety: the activation and output spans are this device's live
            // allocations and the input span is exactly checked.
            unsafe {
                scoped(&driver, device.context, || {
                    check(
                        (driver.memcpy_h_to_d)(
                            device.activation,
                            input.as_ptr().cast(),
                            spec.width() * size_of::<f32>(),
                        ),
                        "upload activation",
                    )?;
                    check(
                        (driver.mem_set_d32)(device.output, POISON, spec.rows()),
                        "poison output",
                    )
                })
            }?;
        }
        // Every entry is launched before the first wait; a submission is
        // counted when its launch is accepted, and the depth is what this call
        // left outstanding before its first wait.
        for (index, plane) in plan {
            let device = &self.devices[*index];
            let function = device.entries[variant];
            // Safety: the entry belongs to this context's module and the three
            // device spans are its live allocations.
            unsafe {
                scoped(&driver, device.context, || {
                    launch(
                        &driver,
                        function,
                        *plane,
                        device.activation,
                        device.output,
                        spec.projection().grid,
                    )
                })
            }?;
            self.last_in_flight += 1;
            self.devices[*index].submissions += 1;
        }
        // Only a completed launch may be read back, so each wait follows every
        // submission of this call.
        for ((index, _), output) in plan.iter().zip(outputs.iter_mut()) {
            let device = &self.devices[*index];
            // Safety: `output` is the caller's rows-long destination, the device
            // span is identically sized, and the copy is synchronous.
            unsafe {
                scoped(&driver, device.context, || {
                    check((driver.ctx_synchronize)(), "synchronize after launch")?;
                    check(
                        (driver.memcpy_d_to_h)(
                            output.as_mut_ptr().cast(),
                            device.output,
                            spec.rows() * size_of::<f32>(),
                        ),
                        "read back output",
                    )
                })
            }?;
        }
        Ok(())
    }
}

impl Drop for ExpertBackend {
    fn drop(&mut self) {
        // A panic or an omitted `close` takes the same one retirement path; an
        // unconfirmed destroy keeps the library loaded in both cases.
        let _ = self.retire();
    }
}

/// Reads every approved SM120 device's UUID, in driver order, without creating a
/// context.
///
/// The snapshot is the inventory's: eligible SM120 rows only, identities
/// deduplicated by UUID, and the driver library is loaded for this read and
/// unloaded again, so no context, module or allocation exists afterwards.
/// `FfnDevice::open` is still the first owner of device state. An empty list is
/// a driver that reports no eligible card, not a failure.
pub(super) fn discover() -> Result<Vec<[u8; 16]>, String> {
    let library = load()?;
    // Safety: `library` is the live handle and this is its first use.
    let driver = match unsafe { Driver::resolve(library) } {
        Ok(driver) => driver,
        Err(error) => {
            // Safety: nothing resolved from the handle is kept alive.
            unsafe { libc::dlclose(library) };
            return Err(error);
        }
    };
    // Safety: the snapshot reads device descriptions only, before any resource.
    let probes = unsafe { probe(&driver) };
    let inventory = Inventory::scan(Some(&probes), None);
    let mut found = Vec::with_capacity(inventory.routes().len());
    for route in inventory.routes() {
        let (_, ordinal, _) = route.handle.coordinates();
        // The inventory prefers a stable identity ordering; a caller reproduces
        // this list by ordinal, so the reported order is the driver's own.
        let Some(uuid) = probes
            .rows
            .get(ordinal)
            .and_then(|row| row.as_ref().ok())
            .map(|probe| probe.uuid)
        else {
            continue;
        };
        found.push((ordinal, uuid));
    }
    found.sort_unstable_by_key(|(ordinal, _)| *ordinal);
    let uuids: Vec<[u8; 16]> = found.into_iter().map(|(_, uuid)| uuid).collect();
    // No context, module or allocation exists, so the handle owns nothing now.
    // Safety: no resolved entry point is used after this point.
    unsafe { libc::dlclose(library) };
    Ok(uuids)
}

/// Loads the driver library this module resolves its entry points from.
fn load() -> Result<*mut c_void, String> {
    // Safety: the soname resolves to the installed driver, or this is an error.
    let library = unsafe { libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_LOCAL | libc::RTLD_NOW) };
    if library.is_null() {
        return Err("cuda driver library unavailable".to_owned());
    }
    Ok(library)
}

/// One generation per snapshot; a reopened, replaced or re-enumerated device
/// never keeps the generation an earlier backend saw.
static SNAPSHOT: AtomicU64 = AtomicU64::new(0);

fn snapshot_generation() -> NonZeroU64 {
    SNAPSHOT
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |previous| {
            previous.checked_add(1)
        })
        .ok()
        .and_then(|previous| previous.checked_add(1))
        .and_then(NonZeroU64::new)
        .expect("snapshot generations cannot overflow u64")
}

/// Reads the bounded device snapshot once, before any resource exists.
///
/// Safety: `driver` belongs to the library `open` keeps loaded.
unsafe fn probe(driver: &Driver) -> Probes {
    let mut raw: c_int = 0;
    // Safety: the out parameter points at one live integer.
    let count = match unsafe { (driver.device_get_count)(&mut raw) } {
        CUDA_SUCCESS => usize::try_from(raw).map_err(|_| DriverError::Unavailable),
        _ => Err(DriverError::Unavailable),
    };
    let mut rows = Vec::new();
    // Past the inventory's bound no ordinal is worth reading: the inventory
    // rejects that report without describing any of them.
    if let Ok(count) = count
        && count <= MAX_DEVICES
    {
        for ordinal in 0..count {
            // Safety: the ordinal is inside the count this driver reported.
            rows.push(unsafe { observe(driver, ordinal) });
        }
    }
    Probes {
        count,
        generation: snapshot_generation(),
        rows,
        contract: contract(),
    }
}

/// Reads one device's identity and target capability.
///
/// Safety: `driver` belongs to a live library and `ordinal` is inside the
/// count that driver reported.
unsafe fn observe(driver: &Driver, ordinal: usize) -> Result<Probe, DriverError> {
    let ordinal = c_int::try_from(ordinal).map_err(|_| DriverError::Unavailable)?;
    // Safety: the ordinal is inside the count this driver reported.
    let (device, uuid) =
        unsafe { device_handle(driver, ordinal) }.map_err(|_| DriverError::Unavailable)?;
    let (mut major, mut minor) = (0, 0);
    for (value, attribute) in [
        (&mut major, CAPABILITY_MAJOR),
        (&mut minor, CAPABILITY_MINOR),
    ] {
        // Safety: the out parameter points at one live integer.
        check(
            unsafe { (driver.device_get_attribute)(value, attribute, device) },
            "compute capability",
        )
        .map_err(|_| DriverError::Unavailable)?;
    }
    Ok(Probe {
        uuid,
        sm120: (major, minor) == REQUIRED_SM,
    })
}

/// Bounds the snapshot against the live driver and returns the approved devices.
///
/// Each approved UUID is the snapshot's own identity, re-read from the driver
/// immediately before the first resource exists, and its capabilities are
/// checked through `Inventory::check` itself.
///
/// Safety: `driver` belongs to a live library.
unsafe fn accept(
    driver: &Driver,
    inventory: &Inventory,
    probes: &Probes,
    allowed: &[[u8; 16]],
) -> Result<Vec<Accepted>, String> {
    let mut accepted: Vec<Accepted> = Vec::with_capacity(allowed.len());
    for route in inventory.routes() {
        let (_, ordinal, _) = route.handle.coordinates();
        let Some(original) = probes.rows.get(ordinal).and_then(|row| row.as_ref().ok()) else {
            return Err(format!("device {ordinal} has no snapshot identity"));
        };
        let original = original.uuid;
        if !allowed.contains(&original) {
            continue;
        }
        let ordinal = c_int::try_from(ordinal).expect("the inventory bounds the ordinal");
        // The inventory is a snapshot: the UUID that will own resources is the
        // driver's value now, not the remembered one.
        // Safety: the ordinal is snapshot-enumerated and `driver` is live.
        let (device, uuid) = unsafe { device_handle(driver, ordinal) }?;
        if uuid != original {
            return Err(format!("device {ordinal} uuid changed since the snapshot"));
        }
        // A device that advertises only part of the variant set would refuse a
        // later projection, so admission requires every advertised variant.
        for matvec in probes.contract.iter().copied() {
            inventory
                .check(route.handle, matvec)
                .map_err(|error| format!("device {ordinal} is not eligible: {error:?}"))?;
        }
        accepted.push((original, device, route.handle));
    }
    for uuid in allowed {
        if !accepted.iter().any(|(candidate, ..)| candidate == uuid) {
            return Err(format!(
                "approved uuid {uuid:02x?} is not an SM120 device the driver reports"
            ));
        }
    }
    Ok(accepted)
}

/// Reads one device's handle and UUID straight from the driver, before any
/// resource exists; the handle is what `cuCtxCreate_v2` receives.
///
/// Safety: `driver` belongs to a live library and `ordinal` is one this
/// snapshot enumerated.
unsafe fn device_handle(driver: &Driver, ordinal: c_int) -> Result<(CUdevice, [u8; 16]), String> {
    let mut device: CUdevice = 0;
    // Safety: the out parameter points at one live device slot.
    check(
        unsafe { (driver.device_get)(&mut device, ordinal) },
        "device handle",
    )?;
    let mut uuid = [0u8; 16];
    // Safety: `CUuuid` is 16 bytes and the out parameter points at the array.
    check(
        unsafe { (driver.device_get_uuid)(&mut uuid, device) },
        "device uuid",
    )?;
    if uuid == [0; 16] {
        return Err(format!("device {ordinal} has no uuid"));
    }
    Ok((device, uuid))
}

/// Refuses a context another owner left current on this thread.
fn no_foreign_context(driver: &Driver) -> Result<(), String> {
    let mut current: CUcontext = ptr::null_mut();
    // Safety: the out parameter points at one live context slot.
    check(
        unsafe { (driver.ctx_get_current)(&mut current) },
        "current context",
    )?;
    if current.is_null() {
        Ok(())
    } else {
        Err("a foreign CUDA context is current on this thread".to_owned())
    }
}

/// Runs `work` with one accepted context current and restores the null boundary.
///
/// Safety: this thread owns a live context or holds its local lease. Callers
/// on a shared context serialize enqueues through the eval owner.
unsafe fn scoped<T>(
    driver: &Driver,
    context: CUcontext,
    work: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    no_foreign_context(driver)?;
    // Safety: the context is this thread's own and came from this driver, so a
    // successful set makes it current.
    check(
        unsafe { (driver.ctx_set_current)(context) },
        "enter context",
    )?;
    let outcome = work();
    // Safety: this thread issues no call with the context after this one.
    let left = check(
        unsafe { (driver.ctx_set_current)(ptr::null_mut()) },
        "leave context",
    );
    match (outcome, left) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(leave)) => Err(leave),
        (Err(error), Err(leave)) => Err(format!("{error}; {leave}")),
    }
}

/// Submits the entry with the three device spans packed as its parameters.
///
/// Safety: `function` came from this driver's module on the current context,
/// `plane`, `activation` and `output` are that context's live allocations, and
/// `grid` is the geometry of the entry that owns them.
unsafe fn launch(
    driver: &Driver,
    function: CUfunction,
    plane: CUdeviceptr,
    activation: CUdeviceptr,
    output: CUdeviceptr,
    grid: c_uint,
) -> Result<(), String> {
    // Safety: the three spans are the entry's own packed plane, f32 operand and
    // f32 output, and the variant stores that grid and block.
    unsafe {
        launch_pointers(
            driver,
            function,
            &mut [plane, activation, output],
            grid,
            LAUNCH_BLOCK,
        )
    }
}

/// Submits one entry with exactly the device pointers its stage takes.
///
/// Safety: `function` came from this driver's module on the current context,
/// every pointer is that context's live allocation for this entry's stage, and
/// `grid` and `block` are the geometry that entry declares.
unsafe fn launch_pointers(
    driver: &Driver,
    function: CUfunction,
    parameters: &mut [CUdeviceptr],
    grid: c_uint,
    block: c_uint,
) -> Result<(), String> {
    // The pointers are packed contiguously with their natural alignment and the
    // size is declared, so a wrong image cannot make the driver follow a
    // parameter list it was not given.
    let mut parameter_bytes: size_t = mem::size_of_val(parameters);
    let mut extra: [*mut c_void; 5] = [
        ptr::without_provenance_mut(CU_LAUNCH_PARAM_BUFFER_POINTER),
        parameters.as_mut_ptr().cast(),
        ptr::without_provenance_mut(CU_LAUNCH_PARAM_BUFFER_SIZE),
        ptr::addr_of_mut!(parameter_bytes).cast(),
        ptr::null_mut(),
    ];
    // Safety: the entry, its declared geometry, the packed parameter buffer and
    // its declared size match the device contract of the entry that owns these
    // spans.
    check(
        unsafe {
            (driver.launch_kernel)(
                function,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                extra.as_mut_ptr(),
            )
        },
        "kernel launch",
    )
}

/// Why one device step left nothing behind: the card had no room, or the driver
/// failed. Only the first is a condition a caller can answer elsewhere.
pub(super) enum Failure {
    /// The card reported no room for the span or the admission.
    Full(String),
    /// A driver step failed, after it started or as it returned.
    Failed(String),
}

impl Failure {
    /// This failure's own description, whichever kind it is.
    pub(super) fn into_message(self) -> String {
        match self {
            Self::Full(error) | Self::Failed(error) => error,
        }
    }
}

/// One device allocation owned by the current context; a context must be current.
///
/// Safety: a context owned by this thread is current.
unsafe fn allocate(driver: &Driver, bytes: usize) -> Result<CUdeviceptr, String> {
    // Safety: as for `reserve`.
    unsafe { reserve(driver, bytes) }.map_err(Failure::into_message)
}

/// One device allocation, keeping the driver's status so a full card is told
/// apart from a failed one.
///
/// Safety: a context owned by this thread is current.
unsafe fn reserve(driver: &Driver, bytes: usize) -> Result<CUdeviceptr, Failure> {
    let mut address: CUdeviceptr = 0;
    // Safety: the out parameter points at one live address slot.
    let status = unsafe { (driver.mem_alloc)(&mut address, bytes) };
    if exhausted(status) {
        return Err(Failure::Full(format!(
            "allocate {bytes} bytes: CUresult {status}"
        )));
    }
    check(status, "allocate").map_err(Failure::Failed)?;
    if address == 0 {
        return Err(Failure::Failed(
            "allocation reported success without an address".to_owned(),
        ));
    }
    Ok(address)
}

/// Whether one driver status is a full card rather than a failed device: the
/// only status an admission can answer with a smaller residency.
pub(super) fn exhausted(status: c_int) -> bool {
    status == OUT_OF_MEMORY
}

/// The card's free bytes.
///
/// Safety: a context this backend owns is current on this thread.
unsafe fn free_bytes(driver: &Driver) -> Result<usize, String> {
    let (mut free, mut total) = (0usize, 0usize);
    // Safety: the out parameters point at two live size slots.
    check(
        unsafe { (driver.mem_get_info)(&mut free, &mut total) },
        "device memory",
    )?;
    Ok(free)
}

/// Resolves one `PROJECTIONS` row on `device` once and returns its entry and its
/// grid.
///
/// A row the image does not serve is refused here rather than retiring the card:
/// a failed lookup changes no context state, so a caller can fall back for this
/// format while the device keeps serving every other one.
///
/// Safety: the context that loaded `device.module` is current on this thread.
unsafe fn projection_entry(
    driver: &Driver,
    device: &mut Device,
    row: usize,
) -> Result<(CUfunction, c_uint), String> {
    let (entry, grid) = device.projection_mode.binding(row);
    if device.projections[row].is_null() {
        let mut function: CUfunction = ptr::null_mut();
        // Safety: the module is live in the current context and the name is one
        // static C string of this table.
        let status =
            unsafe { (driver.module_get_function)(&mut function, device.module, entry.as_ptr()) };
        if status != CUDA_SUCCESS || function.is_null() {
            return Err(format!(
                "the image has no {} entry: CUresult {status}",
                entry.to_string_lossy()
            ));
        }
        device.projections[row] = function;
    }
    Ok((device.projections[row], grid))
}

/// Rejects a status other than `CUDA_SUCCESS`, keeping the raw numeric code.
fn check(status: c_int, operation: &str) -> Result<(), String> {
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{operation}: CUresult {status}"))
    }
}

/// Safety: `library` is live and `T` is the documented signature of `name`.
unsafe fn symbol<T: Copy>(library: *mut c_void, name: &str) -> Result<T, String> {
    let name = CString::new(name).map_err(|_| "symbol name contains a NUL byte".to_owned())?;
    // Safety: the handle is live and the name is NUL terminated.
    let raw = unsafe { libc::dlsym(library, name.as_ptr()) };
    if raw.is_null() || size_of::<T>() != size_of::<*mut c_void>() {
        return Err(format!(
            "driver symbol {} unavailable",
            name.to_string_lossy()
        ));
    }
    // Safety: the symbol resolved and the sizes match, so the bit pattern of a
    // data pointer is that function pointer on this target.
    Ok(unsafe { mem::transmute_copy(&raw) })
}
