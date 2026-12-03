//! M4/M5: the layer-0 MoE feed-forward chain, reusable over resident or streamed planes.
//!
//! `ExpertBackend::ffn_layer0` replays one traced FFN row: the caller's
//! already-selected routed experts (IQ3_XXS gate/up, Q5_0 down) and the gated
//! shared expert (Q6_K gate/up, Q8_0 down, F32 router). Every stage that
//! combines values runs on the device — SiLU·up, the shared sigmoid and the
//! ordered weighted sums — so no host value feeds a later stage; a copy back is
//! only ever a row the caller receives.
//!
//! The chain is written once here and reused by `ffn_device`, which owns one
//! card, keeps its scratch and admits experts as resident packed slabs. A plane
//! therefore arrives either as the caller's bytes — streamed through one packed
//! span, which is synchronized before it is overwritten — or as one resident
//! span, which is never copied or rewritten. `Call` names the operand, the
//! routed triples in rank order, the shared triple and its router row;
//! `combined` runs them into the one final row, `layer0` also copies each
//! stage's rows back for its verification. Nothing else differs between a
//! resident and a streamed plane.
//!
//! The backend's call owns its own device spans: it allocates them on the
//! device's private context for one call and frees them before it returns. It
//! keeps no residency — the resident slots `upload` owns are untouched — and
//! resolves the FFN entries from the device's module on the first FFN call, so
//! `open` still resolves exactly the advertised variants and the projection
//! path is unchanged.
//!
//! Every packed projection this chain reads is one `q5_plane::PROJECTIONS` row,
//! so its dtype, shape, grid and entry come from the same table a typed
//! residency admission binds. The four fixed binary32 stages (router dot,
//! sigmoid, SiLU·up and weighted add) carry no packed plane and stay this
//! module's own table; `down_row` and `combined_rows` expose the two shapes the
//! typed FFN path reuses: one expert's gate/up, SiLU·up and down, and the
//! ordered weighted sum of rows the caller already holds.
//!
//! A refused request changes no device state: the operand width, each plane's
//! exact packed extent, the routed weights and the rank count are checked before
//! the first allocation. A driver step that fails after it retires the backend
//! through `ExpertBackend::fail`, because the context cannot be reused, and the
//! caller's host rows outlive it.

use super::{
    CUdeviceptr, CUfunction, CUmodule, Device, Driver, ExpertBackend, FFN_BLOCK, LAUNCH_BLOCK,
    allocate, check, launch_pointers, projection, projection_entry, scoped,
};
use crate::manifest::DType;
use libc::{c_uint, c_void, size_t};
use std::{cell::Cell, ffi::CStr, mem::size_of, ptr};

/// The layer-0 FFN's own geometry: 2,560 gate/up inputs and down rows over 640
/// gate/up rows and down inputs, exactly as the pack stores them.
pub(crate) const WIDTH: usize = 2_560;
pub(crate) const HIDDEN: usize = 640;
/// The routed experts one call carries: layer 0's capture selects ten.
pub(crate) const ROUTED_MAX: usize = 10;
/// The routed experts the pack stores at layer 0: the only IDs a residency owner
/// can name.
pub(crate) const EXPERTS: usize = 512;
/// The routed triples' stored dtypes in `Planes` order: an IQ3_XXS gate and up,
/// then the Q5_0 down.
pub(crate) const ROUTED_DTYPES: [DType; 3] = [DType::IQ3XXS, DType::IQ3XXS, DType::Q5_0];
/// The shared triple's, in the same order; its router row is one F32 row.
pub(crate) const SHARED_DTYPES: [DType; 3] = [DType::Q6K, DType::Q6K, DType::Q8_0];
/// Each projection's stored shape, in the same order: gate and up read `WIDTH`
/// and write `HIDDEN`, down the reverse.
const SHAPES: [(usize, usize); 3] = [(WIDTH, HIDDEN), (WIDTH, HIDDEN), (HIDDEN, WIDTH)];
/// One span of 2,560 or 640 binary32 values, and one device scalar.
pub(crate) const WIDTH_BYTES: usize = WIDTH * size_of::<f32>();
const HIDDEN_BYTES: usize = HIDDEN * size_of::<f32>();
const SCALAR_BYTES: usize = size_of::<f32>();

/// One expert's three packed layer-0 planes, as the pack stores them: three
/// borrows, so naming one twice in a call is free.
#[derive(Clone, Copy)]
pub(crate) struct FfnExpert<'a> {
    /// Gate projection: IQ3_XXS routed, Q6_K shared, 2,560 inputs → 640 rows.
    pub(crate) gate: &'a [u8],
    /// Up projection of the same dtype and shape.
    pub(crate) up: &'a [u8],
    /// Down projection: Q5_0 routed, Q8_0 shared, 640 inputs → 2,560 rows.
    pub(crate) down: &'a [u8],
}

/// One expert's device rows, as the caller receives them.
pub(crate) struct FfnRows {
    /// Gate projection output, before SiLU.
    pub(crate) gate: Vec<f32>,
    /// Up projection output, before the SiLU·up multiply.
    pub(crate) up: Vec<f32>,
    /// SiLU(gate)·up, the down projection's input.
    pub(crate) activated: Vec<f32>,
    /// Down projection output, before the expert's weight.
    pub(crate) down: Vec<f32>,
}

/// One call's whole result: every routed expert in rank order, the shared
/// expert, and the row the two contributions sum to.
pub(crate) struct FfnOutput {
    pub(crate) routed: Vec<FfnRows>,
    pub(crate) shared: FfnRows,
    /// The shared router's one binary32 logit.
    pub(crate) shared_logit: f32,
    /// The device's sigmoid of that logit.
    pub(crate) shared_scale: f32,
    /// The rank-ordered routed sum plus the gated shared expert.
    pub(crate) combined: Vec<f32>,
}

/// The FFN entries a device resolves: the four fixed-shape binary32 stages of
/// the chain. Every packed projection comes from `q5_plane::PROJECTIONS`.
pub(super) const ENTRIES: usize = 4;
const ROUTER: usize = 0;
const SILU: usize = 1;
const SIGMOID: usize = 2;
const ADD: usize = 3;

/// One pointer-only entry and the one launch geometry it accepts; an entry
/// reads only the pointers its own stage owns, in this order.
struct Entry {
    name: &'static CStr,
    grid: c_uint,
    block: c_uint,
}

/// The four fixed stages, in `ENTRIES` order. The router dot takes
/// `(plane, input, logit)`, the SiLU entry `(gate, up, output)`, the sigmoid
/// `(logit, scale)` and the accumulate entry `(down, scale, accum)`.
static ENTRIES_TABLE: [Entry; ENTRIES] = [
    // Shared router: one binary32 dot over 2,560 weights, one thread.
    Entry {
        name: c"daflash_f32_shared_router_v1",
        grid: 1,
        block: FFN_BLOCK,
    },
    // SiLU(gate)·up over 640 channels, one thread per channel.
    Entry {
        name: c"daflash_swiglu_640_v1",
        grid: 5,
        block: LAUNCH_BLOCK,
    },
    // The shared router's sigmoid, one thread.
    Entry {
        name: c"daflash_sigmoid_1_v1",
        grid: 1,
        block: FFN_BLOCK,
    },
    // One expert's weighted contribution into the running 2,560-wide sum.
    Entry {
        name: c"daflash_weighted_add_2560_v1",
        grid: 20,
        block: LAUNCH_BLOCK,
    },
];

/// The entries one device answers with: the four packed projections this pack's
/// layer-0 chain reads, with the grids `q5_plane::PROJECTIONS` declares for
/// them, and the four fixed stages above.
pub(super) struct Entries {
    /// Routed gate/up, 2,560 inputs → 640 rows.
    pub(super) routed_gate_up: (CUfunction, c_uint),
    /// Routed down, 640 inputs → 2,560 rows.
    pub(super) routed_down: (CUfunction, c_uint),
    /// Shared gate/up, the same shape as the routed gate/up.
    pub(super) shared_gate_up: (CUfunction, c_uint),
    /// Shared down, the same shape as the routed down.
    pub(super) shared_down: (CUfunction, c_uint),
    /// The fixed stages, in `ENTRIES` order.
    pub(super) stages: [CUfunction; ENTRIES],
}

impl Entries {
    /// The entries one device answers with: the four packed projections the
    /// chain's dtypes and shapes select from `q5_plane::PROJECTIONS`, and the
    /// fixed stages resolved from its own table.
    pub(super) fn resolved(
        routed_gate_up: (CUfunction, c_uint),
        routed_down: (CUfunction, c_uint),
        shared_gate_up: (CUfunction, c_uint),
        shared_down: (CUfunction, c_uint),
        stages: [CUfunction; ENTRIES],
    ) -> Self {
        Self {
            routed_gate_up,
            routed_down,
            shared_gate_up,
            shared_down,
            stages,
        }
    }

    /// The chain's entries on one device: the four `PROJECTIONS` rows it reads,
    /// resolved on that device, and its fixed stages.
    ///
    /// Safety: the context that loaded `device.module` is current on this thread.
    pub(super) unsafe fn of(
        driver: &Driver,
        device: &mut Device,
        rows: [usize; 4],
    ) -> Result<Self, String> {
        let mut packed = [(ptr::null_mut(), 0); 4];
        for (slot, row) in packed.iter_mut().zip(rows) {
            // Safety: the module is live in the current context.
            *slot = unsafe { projection_entry(driver, device, row) }?;
        }
        // Safety: as above, for the fixed binary32 stages.
        let stages = unsafe { resolve(driver, device) }?;
        Ok(Self::resolved(
            packed[0], packed[1], packed[2], packed[3], stages,
        ))
    }
}

/// Where one packed plane comes from: bytes the caller holds, or one span this
/// device already holds and never rewrites.
#[derive(Clone, Copy)]
pub(super) enum Plane<'a> {
    Streamed(&'a [u8]),
    Resident(CUdeviceptr),
}

/// One expert's three planes, in `ROUTED_DTYPES`/`SHARED_DTYPES` order.
#[derive(Clone, Copy)]
pub(super) struct Planes<'a> {
    pub(super) gate: Plane<'a>,
    pub(super) up: Plane<'a>,
    pub(super) down: Plane<'a>,
}

impl<'a> Planes<'a> {
    /// The caller's three borrowed planes, streamed for this expert.
    pub(super) fn streamed(expert: &FfnExpert<'a>) -> Self {
        Self {
            gate: Plane::Streamed(expert.gate),
            up: Plane::Streamed(expert.up),
            down: Plane::Streamed(expert.down),
        }
    }

    /// Refuses a borrowed plane that is not its dtype's exact packed plane; a
    /// resident span was checked when it was admitted.
    pub(super) fn check(&self, rank: usize, dtypes: [DType; 3]) -> Result<(), String> {
        for (index, (part, plane)) in [("gate", self.gate), ("up", self.up), ("down", self.down)]
            .into_iter()
            .enumerate()
        {
            if let Plane::Streamed(bytes) = plane {
                let (width, rows) = SHAPES[index];
                packed(rank, part, bytes, dtypes[index], width, rows)?;
            }
        }
        Ok(())
    }
}

/// One chain call: the operand, the routed experts in rank order, the shared
/// expert and the shared router's row.
pub(super) struct Call<'a> {
    pub(super) x: &'a [f32],
    pub(super) routed: &'a [(f32, Planes<'a>)],
    pub(super) shared: Planes<'a>,
    pub(super) router: Plane<'a>,
}

/// One streamed triple view per routed expert, in the caller's rank order.
pub(super) fn streamed_routed<'a>(routed: &[(f32, FfnExpert<'a>)]) -> Vec<(f32, Planes<'a>)> {
    routed
        .iter()
        .map(|&(weight, expert)| (weight, Planes::streamed(&expert)))
        .collect()
}

/// One call's device spans: allocated once, reused by every expert and stage of
/// a call and — for a residency owner — by every later call as well.
pub(super) struct Workspace {
    /// The one packed span every streamed plane is copied into.
    plane: CUdeviceptr,
    /// The caller's operand, read by every gate/up projection.
    input: CUdeviceptr,
    // One owner for the adjacent gate and up rows. The up pointer is
    // a view and must not be freed independently.
    gate: CUdeviceptr,
    up: CUdeviceptr,
    activated: CUdeviceptr,
    down: CUdeviceptr,
    /// The routed and then the shared weighted sum, in the caller's order.
    accum: CUdeviceptr,
    /// The shared router's one logit.
    logit: CUdeviceptr,
    /// One routed weight, then the device's own shared sigmoid.
    scale: CUdeviceptr,
    /// The launches accepted against this workspace, counted when it succeeds.
    launches: Cell<usize>,
}

impl Workspace {
    /// Allocates these spans on the current context at the given plane width.
    ///
    /// Safety: a context this backend owns is current on this thread. A step
    /// that fails here leaves the earlier spans to that context's destroy.
    pub(super) unsafe fn allocate(driver: &Driver, plane: usize) -> Result<Self, String> {
        // SAFETY: both rows belong to the current context's workspace.
        let gate = unsafe { allocate(driver, 2 * HIDDEN_BYTES) }?;
        let up = gate
            .checked_add(HIDDEN_BYTES as u64)
            .ok_or("gate/up workspace address overflow")?;
        Ok(Self {
            // Safety: every span is this context's allocation of its own size.
            plane: unsafe { allocate(driver, plane)? },
            input: unsafe { allocate(driver, WIDTH_BYTES)? },
            gate,
            up,
            activated: unsafe { allocate(driver, HIDDEN_BYTES)? },
            down: unsafe { allocate(driver, WIDTH_BYTES)? },
            accum: unsafe { allocate(driver, WIDTH_BYTES)? },
            logit: unsafe { allocate(driver, SCALAR_BYTES)? },
            scale: unsafe { allocate(driver, SCALAR_BYTES)? },
            launches: Cell::new(0),
        })
    }

    /// The launches this workspace's owner has accepted so far.
    pub(super) fn launches(&self) -> usize {
        self.launches.get()
    }

    /// Frees every span once.
    ///
    /// Safety: a context this backend owns is current, and every span came from
    /// `allocate` on it. Every span is attempted; a failure is reported after
    /// the rest, and whatever stayed allocated goes with that context.
    pub(super) unsafe fn free(self, driver: &Driver) -> Result<(), String> {
        let mut failure = Ok(());
        for span in [
            self.plane,
            self.input,
            self.gate,
            self.activated,
            self.down,
            self.accum,
            self.logit,
            self.scale,
        ] {
            // Safety: the span is this call's own allocation on the current
            // context and is freed exactly once.
            if let Err(error) = check(unsafe { (driver.mem_free)(span) }, "free span") {
                failure = failure.and(Err(error));
            }
        }
        failure
    }
}

/// The longest one plane stream of a call needs: the widest variant the routed
/// and shared projections store, or the shared router row.
pub(super) fn plane_span() -> Result<usize, String> {
    let mut span = WIDTH_BYTES;
    for dtypes in [ROUTED_DTYPES, SHARED_DTYPES] {
        for (dtype, (width, rows)) in dtypes.into_iter().zip(SHAPES) {
            span = span.max(extent(dtype, width, rows)?);
        }
    }
    Ok(span)
}

/// Runs one layer-0 FFN row on `uuid`, streaming the caller's planes.
pub(super) fn layer0(
    backend: &mut ExpertBackend,
    uuid: [u8; 16],
    x: &[f32],
    routed: &[(f32, FfnExpert<'_>)],
    shared: FfnExpert<'_>,
    shared_router: &[u8],
) -> Result<FfnOutput, String> {
    let routed = streamed_routed(routed);
    let call = Call {
        x,
        routed: &routed,
        shared: Planes::streamed(&shared),
        router: Plane::Streamed(shared_router),
    };
    let plan = plan(backend, uuid, &call)?;
    let (driver, context) = backend.parts(plan.device);
    // Safety: the context is this backend's own and no other owner uses it, so
    // one region resolves this device's entries, allocates the workspace, runs
    // the chain and frees the workspace before it returns.
    let outcome = unsafe {
        scoped(&driver, context, || {
            let entries = match plan.entries(&driver, &mut backend.devices[plan.device]) {
                Ok(entries) => entries,
                // An image that does not serve one of this call's projections is
                // a format refusal: it changes no context state, so the card keeps
                // serving every format it does have.
                Err(error) => return Ok(Chained::Unsupported(error)),
            };
            let workspace = Workspace::allocate(&driver, plan.plane)?;
            let output = run(&driver, &entries, &workspace, &call)?;
            let launches = workspace.launches();
            workspace.free(&driver)?;
            Ok(Chained::Ran(output, launches))
        })
    };
    let (output, launches) = match outcome {
        Ok(Chained::Ran(output, launches)) => (output, launches),
        Ok(Chained::Unsupported(error)) => return Err(error),
        // A failed step hands the caller's rows back on the host and the spans
        // to the retirement of the context that owns them.
        Err(error) => return Err(backend.fail(error)),
    };
    // The chain submitted real launches, so the device's counter includes them.
    backend.devices[plan.device].submissions += launches;
    Ok(output)
}

/// What one chain call left on the device: the rows it produced, or the reason
/// this image cannot serve the call, which leaves the card serving.
enum Chained {
    Ran(FfnOutput, usize),
    Unsupported(String),
}

/// Guards the whole call against the pack's shapes before any device state
/// changes: the operand width, every streamed plane's exact packed extent, the
/// routed weights and the rank count.
pub(super) fn guard(call: &Call<'_>) -> Result<(), String> {
    if call.x.len() != WIDTH {
        return Err(format!(
            "FFN operand has {} of {WIDTH} values",
            call.x.len()
        ));
    }
    if !call.x.iter().all(|value| value.is_finite()) {
        return Err("FFN operand is not finite".to_owned());
    }
    if call.routed.is_empty() || call.routed.len() > ROUTED_MAX {
        return Err(format!(
            "{} routed experts for a layer-0 FFN of at most {ROUTED_MAX}",
            call.routed.len()
        ));
    }
    for (rank, (weight, planes)) in call.routed.iter().enumerate() {
        if !weight.is_finite() {
            return Err(format!("routed weight {rank} is not finite"));
        }
        planes.check(rank, ROUTED_DTYPES)?;
    }
    call.shared.check(0, SHARED_DTYPES)?;
    if let Plane::Streamed(router) = call.router
        && router.len() != WIDTH_BYTES
    {
        return Err(format!(
            "shared router has {} of {WIDTH_BYTES} binary32 bytes",
            router.len()
        ));
    }
    Ok(())
}

/// One guarded call: the device it runs on, the table rows of the packed
/// projections it reads, and the plane span its workspace needs.
struct Plan {
    device: usize,
    /// The `PROJECTIONS` rows of the call's packed projections, in
    /// `Entries::resolved` order.
    rows: [usize; 4],
    /// The longest plane this call streams.
    plane: usize,
}

impl Plan {
    /// Resolves this call's four packed projections and its fixed stages from
    /// the device's module, which is where an image that serves only part of the
    /// table is refused for this call alone.
    ///
    /// Safety: the context that loaded `device.module` is current on this thread.
    unsafe fn entries(&self, driver: &Driver, device: &mut Device) -> Result<Entries, String> {
        // Safety: the module is live in the current context.
        unsafe { Entries::of(driver, device, self.rows) }
    }
}

/// Guards the whole call against the pack's shapes before any device state
/// changes: the call itself, then the device key and the table rows its dtypes
/// and shapes select.
fn plan(backend: &ExpertBackend, uuid: [u8; 16], call: &Call<'_>) -> Result<Plan, String> {
    backend.usable()?;
    guard(call)?;
    let index = backend.device_index(uuid)?;
    if backend.devices[index].masked {
        return Err(format!("device {uuid:02x?} is masked"));
    }
    Ok(Plan {
        device: index,
        rows: layer0_rows()?,
        // One plane span serves every stage, so it is the longest plane this
        // call streams rather than a restated maximum.
        plane: plane_span()?,
    })
}

/// The four `PROJECTIONS` rows the layer-0 chain reads: routed gate/up and down,
/// then shared gate/up and down, in `Entries::resolved` order.
///
/// The rows are selected by this chain's own dtypes and shapes, so a residency
/// owner that binds them admits exactly the planes the chain would stream.
pub(super) fn layer0_rows() -> Result<[usize; 4], String> {
    let chosen = |dtype: DType, shape: usize| projection(dtype, SHAPES[shape].0, SHAPES[shape].1);
    Ok([
        chosen(ROUTED_DTYPES[0], 0)?,
        chosen(ROUTED_DTYPES[2], 2)?,
        chosen(SHARED_DTYPES[0], 0)?,
        chosen(SHARED_DTYPES[2], 2)?,
    ])
}

/// One plane's exact packed extent for a stored dtype and shape.
pub(crate) fn extent(dtype: DType, width: usize, rows: usize) -> Result<usize, String> {
    dtype
        .row_bytes(width as u64)
        .and_then(|bytes| bytes.checked_mul(rows))
        .ok_or_else(|| format!("{dtype:?} stores no packed row of {width} values"))
}

/// Refuses a plane whose span is not exactly its dtype's packed plane.
fn packed(
    rank: usize,
    part: &str,
    plane: &[u8],
    dtype: DType,
    width: usize,
    rows: usize,
) -> Result<(), String> {
    let bytes = extent(dtype, width, rows)?;
    if plane.len() == bytes {
        Ok(())
    } else {
        Err(format!(
            "{part} plane {rank} has {} of {bytes} packed {dtype:?} bytes",
            plane.len()
        ))
    }
}

/// Resolves this device's FFN entries on its first FFN call and reuses them.
///
/// Safety: the context that loaded `device.module` is current on this thread.
unsafe fn resolve(driver: &Driver, device: &mut Device) -> Result<[CUfunction; ENTRIES], String> {
    // Safety: the module is live in the current context.
    unsafe { resolve_stages(driver, device.module, &mut device.ffn) }?;
    Ok(device.ffn)
}

/// Resolves the four fixed stages from one module, leaving the entries already
/// set by an earlier call untouched.
///
/// Safety: `module` is loaded in the context that is current on this thread.
pub(super) unsafe fn resolve_stages(
    driver: &Driver,
    module: CUmodule,
    stages: &mut [CUfunction; ENTRIES],
) -> Result<(), String> {
    for (entry, described) in stages.iter_mut().zip(&ENTRIES_TABLE) {
        if !entry.is_null() {
            continue;
        }
        // Safety: the module is live in the current context and the name is one
        // static C string of this table.
        check(
            unsafe { (driver.module_get_function)(entry, module, described.name.as_ptr()) },
            "module entry",
        )?;
        if entry.is_null() {
            return Err(format!(
                "module has no {} entry",
                described.name.to_string_lossy()
            ));
        }
    }
    Ok(())
}

/// Runs the chain in the caller's order and copies each stage's rows back.
///
/// Safety: `driver` owns the current context, every workspace span and entry is
/// live in it, and every streamed plane outlives the calls.
unsafe fn run(
    driver: &Driver,
    entries: &Entries,
    space: &Workspace,
    call: &Call<'_>,
) -> Result<FfnOutput, String> {
    // Safety: the operand and every streamed plane are the caller's own spans.
    unsafe { seed(driver, space, call.x)? };
    let mut routed = Vec::with_capacity(call.routed.len());
    for (weight, planes) in call.routed {
        // Safety: every span is this workspace's and every streamed plane is its
        // variant's exact packed plane.
        unsafe { routed_expert(driver, entries, space, *weight, planes)? };
        // Safety: the rows below are only read once the launches that write them
        // have completed.
        unsafe { settle(driver)? };
        routed.push(unsafe { rows(driver, space)? });
    }
    // Safety: as for a routed expert, with the shared dtypes' own extents.
    let read_scale = unsafe { shared_expert(driver, entries, space, call, true)? };
    let Some(scale) = read_scale else {
        return Err("the shared chain returned no scale".to_owned());
    };
    // Safety: the last addition into the running sum has completed.
    let shared = unsafe { rows(driver, space)? };
    // Safety: every launch has completed and the span is this workspace's.
    let combined = unsafe { row(driver, space.accum, WIDTH)? };
    Ok(FfnOutput {
        routed,
        shared,
        shared_logit: scale.logit,
        shared_scale: scale.scale,
        combined,
    })
}

/// Runs the whole chain for one `Call` and copies back only the final row.
///
/// Safety: as for `run`, and the entries belong to the context that owns
/// `space`.
pub(super) unsafe fn combined(
    driver: &Driver,
    entries: &Entries,
    space: &Workspace,
    call: &Call<'_>,
) -> Result<Vec<f32>, String> {
    // Safety: the operand and every streamed plane are the caller's own spans.
    unsafe { seed(driver, space, call.x)? };
    for (weight, planes) in call.routed {
        unsafe { routed_expert(driver, entries, space, *weight, planes)? };
    }
    // The logit and the sigmoid stay on the device: only their product enters
    // the sum, so only the sum is copied back.
    let _ = unsafe { shared_expert(driver, entries, space, call, false)? };
    // Safety: the last addition into the running sum has completed.
    unsafe { settle(driver)? };
    unsafe { row(driver, space.accum, WIDTH) }
}

/// Sums rows the caller already holds into one device row: each row scaled by
/// its caller's weight and added into the running sum in the supplied order from
/// +0, with the chain's own weighted-add entry over the workspace's spans.
///
/// This is the chain's final combination for a caller that has the raw down
/// rows — from this device or from the CPU — and the weights it computed,
/// including the shared expert's scale. It adds no routing, no rank selection
/// and no batching over tokens: one row at a time through one scratch span, and
/// a synchronous readback. The ordered scalar expansion is `daflash_weighted_add_2560_v1`'s,
/// one multiply and one add per element in submission order.
///
/// Safety: `rows` is non-empty and every row is exactly one width, and `space`
/// belongs to the context `driver` owns.
pub(super) unsafe fn combined_rows(
    driver: &Driver,
    entries: &Entries,
    space: &Workspace,
    rows: &[(f32, Vec<f32>)],
) -> Result<Vec<f32>, String> {
    // The plane span about to be overwritten is the one this call streams through,
    // so a launch that still reads it completes first.
    // Safety: the current context is this backend's own.
    unsafe { settle(driver)? };
    // Safety: the span is the workspace's accumulation of 2,560 binary32 words.
    unsafe {
        check(
            (driver.mem_set_d32)(space.accum, 0, WIDTH as size_t),
            "seed accumulation",
        )
    }?;
    for (weight, values) in rows {
        if values.len() != WIDTH {
            return Err(format!(
                "a combined row has {} of {WIDTH} values",
                values.len()
            ));
        }
        // Safety: the down span holds one width-long row and the scale span one
        // binary32 word, and the entry reads both in submission order.
        unsafe {
            upload(driver, space.down, values.as_ptr().cast(), WIDTH_BYTES)?;
            upload(
                driver,
                space.scale,
                ptr::from_ref(weight).cast(),
                SCALAR_BYTES,
            )?;
            submit(
                driver,
                &entries.stages,
                ADD,
                space,
                &mut [space.down, space.scale, space.accum],
            )
        }?;
    }
    // Safety: every launch that writes the sum has completed.
    unsafe { settle(driver)? };
    // Safety: the span is the workspace's accumulation and no launch is pending.
    unsafe { row(driver, space.accum, WIDTH) }
}

/// Stages the caller's operand and starts the rank-ordered sum at zero.
///
/// Safety: `space` belongs to the current context and `x` is one operand row.
unsafe fn seed(driver: &Driver, space: &Workspace, x: &[f32]) -> Result<(), String> {
    // Both contributions sum into this one span from +0, in the order they
    // arrive: the routed experts by rank, then the shared expert.
    // Safety: the span is the workspace's accumulation of 2,560 binary32 words.
    unsafe {
        stage_operand(driver, space, x)?;
        check(
            (driver.mem_set_d32)(space.accum, 0, WIDTH as size_t),
            "seed accumulation",
        )
    }
}

/// Stages the caller's operand for the gate and up projections.
///
/// Safety: `space` belongs to the current context and `x` is one operand row.
unsafe fn stage_operand(driver: &Driver, space: &Workspace, x: &[f32]) -> Result<(), String> {
    // Safety: the destination is this workspace's operand span and the copy is
    // exactly one operand row.
    unsafe { upload(driver, space.input, x.as_ptr().cast(), WIDTH_BYTES) }
}

/// Runs one routed expert into the running sum: gate/up, SiLU·up, down and the
/// weighted add, in the caller's rank order.
///
/// Safety: the entries belong to the context that owns `space`, and every plane
/// is either the caller's live span or one resident span of that context.
unsafe fn routed_expert(
    driver: &Driver,
    entries: &Entries,
    space: &Workspace,
    weight: f32,
    planes: &Planes<'_>,
) -> Result<(), String> {
    // Safety: as for `routed_projection`.
    unsafe {
        routed_projection(driver, entries, space, planes)?;
        // The weight is the caller's own scalar: one upload, then the device's
        // multiply-add into the running sum.
        upload(
            driver,
            space.scale,
            ptr::from_ref(&weight).cast(),
            SCALAR_BYTES,
        )?;
        submit(
            driver,
            &entries.stages,
            ADD,
            space,
            &mut [space.down, space.scale, space.accum],
        )
    }
}

/// Runs one routed expert's gate/up, SiLU·up and down on the device, leaving the
/// unweighted down row in the workspace.
///
/// Safety: the entries belong to the context that owns `space`, and every plane
/// is either the caller's live span or one resident span of that context.
unsafe fn routed_projection(
    driver: &Driver,
    entries: &Entries,
    space: &Workspace,
    planes: &Planes<'_>,
) -> Result<(), String> {
    // Gate and up both read the operand; the down projection reads the activated
    // row the device produced, never a host value.
    // Safety: every span is this workspace's and every plane is its variant's
    // exact packed plane.
    unsafe {
        project(
            driver,
            entries.routed_gate_up,
            space,
            planes.gate,
            space.input,
            space.gate,
        )?;
        project(
            driver,
            entries.routed_gate_up,
            space,
            planes.up,
            space.input,
            space.up,
        )?;
        submit(
            driver,
            &entries.stages,
            SILU,
            space,
            &mut [space.gate, space.up, space.activated],
        )?;
        project(
            driver,
            entries.routed_down,
            space,
            planes.down,
            space.activated,
            space.down,
        )
    }
}

/// Runs one expert from its operand and copies back its raw, unweighted down
/// row: gate/up, SiLU·up and down all run on the device against the two packed
/// entries the expert was admitted with, and the one copy back is the row the
/// caller receives.
///
/// Safety: `x` is one operand row, every plane is a live span of the context
/// that owns `space`, and both entries belong to that context's module.
pub(super) unsafe fn down_row(
    driver: &Driver,
    entries: &Entries,
    gate_up: (CUfunction, c_uint),
    down: (CUfunction, c_uint),
    space: &Workspace,
    planes: &Planes<'_>,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    // Safety: the operand copy is exactly one row, each entry reads spans of its
    // own shape, and the readback follows the launch that writes the row.
    unsafe {
        stage_operand(driver, space, x)?;
        project(driver, gate_up, space, planes.gate, space.input, space.gate)?;
        project(driver, gate_up, space, planes.up, space.input, space.up)?;
        submit(
            driver,
            &entries.stages,
            SILU,
            space,
            &mut [space.gate, space.up, space.activated],
        )?;
        project(
            driver,
            down,
            space,
            planes.down,
            space.activated,
            space.down,
        )?;
        settle(driver)?;
        row(driver, space.down, WIDTH)
    }
}

/// Synchronously compose exact prepared packed dots around the host's
/// activation. The host closure supplies the down bytes after both readbacks.
///
/// Safety: entries and spans belong to the current private context; the
/// caller validated the gate encoding and exact extent for the two entries.
pub(super) unsafe fn prepared_down_row(
    driver: &Driver,
    gate_up: (CUfunction, c_uint),
    down: (CUfunction, c_uint),
    space: &Workspace,
    planes: &Planes<'_>,
    gate_input: &[u8],
    down_bytes: usize,
    prepare_down: impl FnOnce(&[f32], &[f32]) -> Result<Vec<u8>, String>,
) -> Result<Vec<f32>, String> {
    if gate_input.len() > WIDTH_BYTES || down_bytes > WIDTH_BYTES {
        return Err("prepared expert input exceeds workspace".into());
    }
    // SAFETY: checked input copies fit the workspace. Both projections
    // settle before reading outputs or overwriting their input span.
    unsafe {
        upload(
            driver,
            space.input,
            gate_input.as_ptr().cast(),
            gate_input.len(),
        )?;
        project(driver, gate_up, space, planes.gate, space.input, space.gate)?;
        project(driver, gate_up, space, planes.up, space.input, space.up)?;
        settle(driver)?;
        // `gate` owns two contiguous rows, and both launches have settled.
        let gate_up = row(driver, space.gate, 2 * HIDDEN)?;
        let (gate, up) = gate_up.split_at(HIDDEN);
        let encoded = prepare_down(gate, up)?;
        if encoded.len() != down_bytes {
            return Err("prepared down input has the wrong extent".into());
        }
        upload(driver, space.input, encoded.as_ptr().cast(), encoded.len())?;
        project(driver, down, space, planes.down, space.input, space.down)?;
        settle(driver)?;
        row(driver, space.down, WIDTH)
    }
}

/// The one shared scale a verifying call reads back.
struct SharedScale {
    logit: f32,
    scale: f32,
}

/// Runs the shared expert and adds its gated contribution to the running sum.
///
/// `read_scale` copies the router logit and the device's sigmoid back for a
/// caller that verifies them; a combined row leaves both on the device.
///
/// Safety: as for `routed_expert`, with the shared dtypes' own extents.
unsafe fn shared_expert(
    driver: &Driver,
    entries: &Entries,
    space: &Workspace,
    call: &Call<'_>,
    read_scale: bool,
) -> Result<Option<SharedScale>, String> {
    // The shared expert is the same four projections with its own dtypes, its
    // own router dot and the device's sigmoid of that logit.
    // Safety: every span is this workspace's and every plane is the shared
    // expert's exact packed plane or router row.
    unsafe {
        project(
            driver,
            entries.shared_gate_up,
            space,
            call.shared.gate,
            space.input,
            space.gate,
        )?;
        project(
            driver,
            entries.shared_gate_up,
            space,
            call.shared.up,
            space.input,
            space.up,
        )?;
        submit(
            driver,
            &entries.stages,
            SILU,
            space,
            &mut [space.gate, space.up, space.activated],
        )?;
        // The router row rides the plane span; its one dot writes the logit the
        // sigmoid reads on the device.
        let router = match call.router {
            // Safety: the plane span is this workspace's own allocation.
            Plane::Streamed(bytes) => {
                stage_plane(driver, space, bytes)?;
                space.plane
            }
            Plane::Resident(span) => span,
        };
        submit(
            driver,
            &entries.stages,
            ROUTER,
            space,
            &mut [router, space.input, space.logit],
        )?;
        settle(driver)?;
        let read = read_scale
            .then(|| scalar(driver, space.logit))
            .transpose()?;
        submit(
            driver,
            &entries.stages,
            SIGMOID,
            space,
            &mut [space.logit, space.scale],
        )?;
        settle(driver)?;
        let scale = read_scale
            .then(|| scalar(driver, space.scale))
            .transpose()?;
        project(
            driver,
            entries.shared_down,
            space,
            call.shared.down,
            space.activated,
            space.down,
        )?;
        // The gated shared expert is the last addition to the same running sum.
        submit(
            driver,
            &entries.stages,
            ADD,
            space,
            &mut [space.down, space.scale, space.accum],
        )?;
        settle(driver)?;
        Ok(read
            .zip(scale)
            .map(|(logit, scale)| SharedScale { logit, scale }))
    }
}

/// Streams one packed plane and launches the projection that reads it.
///
/// Safety: as for `stage_plane`, plus `input` and `output` are workspace spans
/// of the entry's own shape.
unsafe fn project(
    driver: &Driver,
    (function, grid): (CUfunction, c_uint),
    space: &Workspace,
    plane: Plane<'_>,
    input: CUdeviceptr,
    output: CUdeviceptr,
) -> Result<(), String> {
    let source = match plane {
        // A resident plane is already where the entry reads it.
        Plane::Resident(span) => span,
        // Safety: the plane span is this workspace's own allocation.
        Plane::Streamed(bytes) => unsafe {
            stage_plane(driver, space, bytes)?;
            space.plane
        },
    };
    space.launches.set(space.launches.get() + 1);
    // Safety: the entry is this device's and the three spans are live.
    unsafe {
        launch_pointers(
            driver,
            function,
            &mut [source, input, output],
            grid,
            LAUNCH_BLOCK,
        )
    }
}

/// Launches one table entry with the workspace pointers it takes.
///
/// Safety: the entry is live in the current context, every pointer is a
/// workspace span of that entry's stage, and the geometry is the table's own.
unsafe fn submit(
    driver: &Driver,
    stages: &[CUfunction; ENTRIES],
    entry: usize,
    space: &Workspace,
    parameters: &mut [CUdeviceptr],
) -> Result<(), String> {
    let described = &ENTRIES_TABLE[entry];
    space.launches.set(space.launches.get() + 1);
    // Safety: the entry's own spans and the geometry it declares.
    unsafe {
        launch_pointers(
            driver,
            stages[entry],
            parameters,
            described.grid,
            described.block,
        )
    }
}

/// Copies one packed plane into the workspace's plane span.
///
/// Safety: the span is this context's allocation of at least `plane.len()`
/// bytes and no launch that reads its earlier content is still pending.
unsafe fn stage_plane(driver: &Driver, space: &Workspace, plane: &[u8]) -> Result<(), String> {
    // The one plane span is about to be overwritten, so the launch that read the
    // previous plane completes first; its own readback waits for it as well.
    // Safety: the current context is this backend's own.
    unsafe { settle(driver) }?;
    // Safety: the destination is the workspace's plane span and the source is
    // exactly one variant's packed plane.
    unsafe { upload(driver, space.plane, plane.as_ptr().cast(), plane.len()) }
}

/// Waits for every launch this call has submitted so far.
///
/// Safety: the current context is this backend's own.
unsafe fn settle(driver: &Driver) -> Result<(), String> {
    // Safety: one synchronous wait on this thread's own context.
    check(unsafe { (driver.ctx_synchronize)() }, "synchronize")
}

/// Copies one host span into one workspace span.
///
/// Safety: `to` is this context's allocation of at least `bytes` and `from`
/// holds `bytes`.
unsafe fn upload(
    driver: &Driver,
    to: CUdeviceptr,
    from: *const c_void,
    bytes: usize,
) -> Result<(), String> {
    // Safety: the destination span is live and the copy is exactly sized.
    check(
        unsafe { (driver.memcpy_h_to_d)(to, from, bytes) },
        "upload span",
    )
}

/// Copies this expert's four device rows into fresh host rows.
///
/// Safety: every launch that writes those spans has completed and each is this
/// context's allocation of its row's width.
pub(super) unsafe fn rows(driver: &Driver, space: &Workspace) -> Result<FfnRows, String> {
    Ok(FfnRows {
        gate: unsafe { row(driver, space.gate, HIDDEN)? },
        up: unsafe { row(driver, space.up, HIDDEN)? },
        activated: unsafe { row(driver, space.activated, HIDDEN)? },
        down: unsafe { row(driver, space.down, WIDTH)? },
    })
}

/// Copies one workspace span into a fresh row.
///
/// Safety: `span` is this context's allocation of `values` binary32 words and no
/// launch that wrote it is still pending.
unsafe fn row(driver: &Driver, span: CUdeviceptr, values: usize) -> Result<Vec<f32>, String> {
    let mut row = vec![0.0f32; values];
    // Safety: the destination holds exactly the copied span.
    check(
        unsafe { (driver.memcpy_d_to_h)(row.as_mut_ptr().cast(), span, values * size_of::<f32>()) },
        "read back row",
    )?;
    Ok(row)
}

/// Copies one workspace scalar into a host value.
///
/// Safety: `span` is this context's one binary32 word and no launch that wrote
/// it is still pending.
fn scalar(driver: &Driver, span: CUdeviceptr) -> Result<f32, String> {
    let mut value = 0.0f32;
    // Safety: the destination holds exactly one binary32 word.
    check(
        unsafe { (driver.memcpy_d_to_h)(ptr::from_mut(&mut value).cast(), span, SCALAR_BYTES) },
        "read back scalar",
    )?;
    Ok(value)
}
