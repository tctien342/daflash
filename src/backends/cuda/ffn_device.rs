//! M5/M6: one card's FFN residency, over the chain `moe_ffn` writes once.
//!
//! `FfnDevice::open` opens one approved card through `q5_plane::ExpertBackend`
//! and borrows that backend's single accepted device: the driver handle, the
//! private context, the loaded module and the advertised entries are the
//! backend's, ordinal discovery, context creation and driver unloading are its
//! code, and retiring this owner is its retirement. What this module adds is the
//! FFN side of that one card: one set of scratch spans allocated at open, the
//! chain's entries, the admitted experts and the memory it reported.
//! `FfnDevice::discover` is the read-only half of that: the approved SM120 UUIDs
//! in driver order, read from the same snapshot without creating a context.
//!
//! The scratch is allocated eagerly, before the first memory sample, so the free
//! bytes this device reports are what admission can actually spend and a call
//! never allocates on the way to a row.
//!
//! An expert is admitted under one stable key, `layer * 513 + expert`, where
//! expert 512 is that layer's shared expert; the caller binds a key to one
//! immutable packed plane for the session. Admission is one small exact
//! allocation per plane: the two gate/up planes and the down plane occupy three
//! slabs whose sum is `expert_bytes`, and a shared key may carry the layer's
//! F32 router row as a fourth. The formats are the pinned ones — routed gate/up
//! IQ2_S, IQ3_XXS or IQ4_XS with down Q2_0, IQ4_NL or Q5_0, and shared gate/up
//! Q6_K (layer 2: Q8_0) with down Q8_0 — and the `q5_plane::PROJECTIONS` rows
//! that decode them are bound to the entry, so a plane is always read by the
//! kernel of its own dtype and shape. Admitting a key twice, under the same
//! bytes or different ones, is an error instead of an overwrite.
//!
//! Two independent gates keep the card inside its memory: the logical one is the
//! free bytes measured just after `open` less a fixed 1 GiB headroom, so the
//! charged bytes of every resident entry cannot cross it; the physical one reads
//! the card's free bytes immediately before an admission and refuses it unless
//! the charge — every slab rounded up to a whole allocation granule, plus one
//! admission reserve — and that headroom still fit, then samples the card again
//! after the copies and releases the slabs if the headroom was spent anyway. Both
//! answer `Ok(false)` from `admit_expert`: nothing was allocated, nothing was
//! published, and `usable` stays true, so a caller answers that expert on the CPU,
//! or evicts and retries, instead of dropping the card. A format the image does
//! not serve is an `Err` that also leaves the card serving, and only a driver step
//! that fails after staging retires it.
//!
//! A replayed row costs no packed weight transfer: `run_hot` reads the resident
//! slabs, and only the row the caller receives is copied back.
//! `project_expert` is the same for one key: the operand enters as the layer's
//! FFN width, and gate, up, SiLU·up and down all run on the device against
//! resident planes, so a cache hit never replays a projection on the host.
//! `combine` is the chain's last stage on its own: the caller's rows, from this
//! device or from the CPU, scaled by the weights it computed and added in the
//! order it supplied. `run_cold` streams every packed plane from the caller even
//! when the same key is resident, through the same scratch and the same final
//! readback, and touches no residency at all — it only adds the bytes it copied
//! to `weight_upload_bytes`.
//!
//! The chain's arithmetic is `moe_ffn`'s and this module's only geometry: the
//! launch geometry, the projection rows and the ordered accumulation are shared
//! with the verified `ExpertBackend::ffn_layer0` path, so the two cannot drift.
//! The M5 entry points stay as wrappers over the typed ones — layer 0's ids are
//! its own keys, so `admit` is `admit_expert(id, IQ3_XXS, Q5_0, ..)` and
//! `project_resident` is `project_expert(id, ..)` — and the chain reads a
//! resident key as a layer-0 expert only when that entry holds layer 0's own
//! formats. One thread owns this device, and a driver step that fails after it
//! starts staging retires the backend that owns the context; `close` and the
//! backend's `Drop` are the same one idempotent retirement.

use super::moe_ffn::{Call, Entries, FfnExpert, Plane, Planes, Workspace};
use super::{
    CUdeviceptr, Device, Driver, ExpertBackend, Failure, HEADROOM, check, free_bytes, moe_ffn,
    projection, projection_entry, reserve, scoped,
};
use crate::manifest::DType;
use std::{cell::Cell, path::Path};

/// The one shared expert of a layer, as the expert index its key names.
const SHARED_OFFSET: usize = moe_ffn::EXPERTS;
/// One layer's key stride: 512 routed experts and the shared expert.
const KEY_STRIDE: usize = moe_ffn::EXPERTS + 1;
/// The pinned pack's layers (`model::config::LAYER_COUNT`), which bound the key
/// space.
const LAYERS: usize = 48;
/// The keys the pack can name, exclusive: `layer * 513 + expert`.
const KEYS: usize = LAYERS * KEY_STRIDE;
/// The routed formats the pack stores, as `(gate/up, down)` pairs.
const ROUTED_PAIRS: [(DType, DType); 9] = [
    (DType::IQ2S, DType::Q2_0),
    (DType::IQ2S, DType::IQ4NL),
    (DType::IQ2S, DType::Q5_0),
    (DType::IQ3XXS, DType::Q2_0),
    (DType::IQ3XXS, DType::IQ4NL),
    (DType::IQ3XXS, DType::Q5_0),
    (DType::IQ4XS, DType::Q2_0),
    (DType::IQ4XS, DType::IQ4NL),
    (DType::IQ4XS, DType::Q5_0),
];
/// One allocation's reserve granularity: a slab is charged in whole granules
/// because the driver's own bookkeeping is not part of the packed bytes.
const ALLOCATION_GRANULE: usize = 64 << 10;
/// The fixed reserve one admission adds on top of its rounded slabs, so a card at
/// the headroom refuses instead of reaching an allocation that cannot succeed.
const ADMISSION_RESERVE: usize = 2 << 20;
/// The shared formats: Q6_K gate and up with a Q8_0 down, except layer 2's
/// Q8_0 gate and up.
const SHARED_PAIRS: [(DType, DType); 2] = [(DType::Q6K, DType::Q8_0), (DType::Q8_0, DType::Q8_0)];
/// Layer 0's routed formats, in `moe_ffn::ROUTED_DTYPES` order.
const ROUTED: (DType, DType) = (moe_ffn::ROUTED_DTYPES[0], moe_ffn::ROUTED_DTYPES[2]);
/// Layer 0's shared formats, in `moe_ffn::SHARED_DTYPES` order.
const SHARED: (DType, DType) = (moe_ffn::SHARED_DTYPES[0], moe_ffn::SHARED_DTYPES[2]);

/// What kind of expert one stable key names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// One of a layer's 512 routed experts.
    Routed,
    /// The one shared expert of a layer.
    Shared,
}

/// The slot one stable key names, or the reason it names none.
fn slot(key: usize) -> Result<Slot, String> {
    if key >= KEYS {
        return Err(format!("key {key} is outside the pack's {KEYS} FFN keys"));
    }
    if key % KEY_STRIDE == SHARED_OFFSET {
        Ok(Slot::Shared)
    } else {
        Ok(Slot::Routed)
    }
}

/// Refuses a pair that is not one of the pinned formats of `slot`.
fn pinned(slot: Slot, gate_up: DType, down: DType) -> Result<(), String> {
    let (pairs, name): (&[(DType, DType)], &str) = match slot {
        Slot::Routed => (&ROUTED_PAIRS, "routed"),
        Slot::Shared => (&SHARED_PAIRS, "shared"),
    };
    if pairs.contains(&(gate_up, down)) {
        Ok(())
    } else {
        Err(format!(
            "{gate_up:?} gate/up with {down:?} down is not a pinned {name} FFN format"
        ))
    }
}

/// Refuses a pair that is not a pinned format of either slot.
fn pinned_any(gate_up: DType, down: DType) -> Result<(), String> {
    if ROUTED_PAIRS.contains(&(gate_up, down)) || SHARED_PAIRS.contains(&(gate_up, down)) {
        Ok(())
    } else {
        Err(format!(
            "{gate_up:?} gate/up with {down:?} down is not a pinned routed or shared FFN format"
        ))
    }
}

/// One admitted expert: its packed slabs, its optional router row, the
/// projection rows that read them and the bytes it was charged.
#[derive(Clone, Copy)]
struct Resident {
    /// The stable key this expert was admitted under.
    key: usize,
    /// The stored formats it was admitted with.
    gate_up: DType,
    down: DType,
    /// The `q5_plane::PROJECTIONS` row of its gate/up planes and of its down
    /// plane, bound at admission so a later call cannot read a plane with
    /// another format's kernel.
    gate_up_row: usize,
    down_row: usize,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    down_plane: CUdeviceptr,
    /// The layer's F32 router row, when the admission carried one.
    router: Option<CUdeviceptr>,
    /// The exact bytes this entry's slabs hold, router row included.
    bytes: usize,
}

impl Resident {
    /// This expert's three resident planes, in `ROUTED_DTYPES`/`SHARED_DTYPES`
    /// order.
    fn planes(&self) -> Planes<'static> {
        Planes {
            gate: Plane::Resident(self.gate),
            up: Plane::Resident(self.up),
            down: Plane::Resident(self.down_plane),
        }
    }

    /// Every span this entry owns, for one release; an absent router row is a
    /// zero span, which freeing skips.
    fn spans(&self) -> [CUdeviceptr; 4] {
        [
            self.gate,
            self.up,
            self.down_plane,
            self.router.unwrap_or(0),
        ]
    }

    /// Whether this entry holds the layer-0 chain's routed formats. A key
    /// admitted under another format is a different expert to that chain and is
    /// never read as one.
    fn is_l0_routed(&self) -> bool {
        self.gate_up == ROUTED.0 && self.down == ROUTED.1
    }

    /// Whether this entry holds the layer-0 chain's shared formats.
    fn is_l0_shared(&self) -> bool {
        self.gate_up == SHARED.0 && self.down == SHARED.1
    }
}

/// One admitted entry by its stable key.
fn find(resident: &[Resident], key: usize) -> Option<&Resident> {
    resident.iter().find(|entry| entry.key == key)
}

/// What one admission did on the card.
enum Admitted {
    /// The slabs this admission allocated and the free bytes after them.
    Published(Vec<CUdeviceptr>, usize),
    /// The card has no room for this charge, and nothing changed.
    Full(String),
    /// This format cannot run here, and nothing changed.
    Unsupported(String),
}

/// What this card has done since `open`: the free bytes it started from, the
/// budget admission may spend, what the resident slabs hold, the peak it
/// reached, the least free bytes any sample saw and every packed byte it
/// uploaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FfnMemory {
    /// Free bytes after the module and the scratch were allocated, before any
    /// expert was admitted.
    pub(crate) initial_free: usize,
    /// What admission may spend: `initial_free` less the fixed 1 GiB headroom,
    /// or zero when the card has less than that free. It is the logical cap on
    /// the charged bytes of the resident entries; an admission also keeps the
    /// card's own free count above the same headroom, which allocator overhead
    /// the charge does not model can consume first.
    pub(crate) budget: usize,
    /// Bytes the resident slabs hold now.
    pub(crate) live: usize,
    /// The most `live` has reached.
    pub(crate) peak: usize,
    /// The least free bytes any sample reported, or `initial_free` while no
    /// admission has sampled.
    pub(crate) min_free: usize,
    /// Packed bytes in successful admission copies, plus the planned bytes in
    /// each restaged call that passed validation. On a restaging failure the
    /// latter is an upper bound, not a completed-transfer count.
    pub(crate) weight_upload_bytes: u64,
}

/// One FFN residency owner: the card's one-device backend, the chain's entries
/// and scratch, and the experts the caller admitted into it.
pub(crate) struct FfnDevice {
    /// The accepted device this owner borrows: driver, context, module and
    /// entries, retired exactly once by that backend.
    backend: ExpertBackend,
    /// The one device inside `backend` this owner opened.
    device: usize,
    entries: Entries,
    /// The chain's spans, allocated at `open` and reused by every call.
    space: Workspace,
    /// Admitted experts, keyed by the caller's stable key, in admission order.
    resident: Vec<Resident>,
    memory: FfnMemory,
    /// Why the last admission reported no room, kept because `Ok(false)` carries
    /// no message: a caller that tunes a capacity wants the numbers.
    refusal: Option<String>,
}

impl FfnDevice {
    /// Opens one approved card and allocates its entries and scratch.
    ///
    /// `uuid` must be a UUID the driver reports as an SM120 device; the backend
    /// re-reads that identity and refuses an absent or ineligible card instead of
    /// silently substituting another. `cubin` must be the SM120
    /// `expert_matvec.cubin` image holding every advertised entry; the caller
    /// verifies its digest and leaves `CUDA_FORCE_PTX_JIT` unset.
    pub(crate) fn open(cubin: &Path, uuid: [u8; 16]) -> Result<Self, String> {
        if uuid == [0; 16] {
            return Err("no device uuid".to_owned());
        }
        let mut backend = ExpertBackend::open(cubin, &[uuid])?;
        let device = backend.device_index(uuid)?;
        let (driver, context) = backend.parts(device);
        // Safety: the context and module are this backend's own, and a failed
        // step retires that backend with its context.
        let opened = unsafe {
            scoped(&driver, context, || {
                acquire(&driver, &mut backend.devices[device])
            })
        };
        let (entries, space, initial_free) = match opened {
            Ok(opened) => opened,
            Err(error) => return Err(backend.fail(error)),
        };
        Ok(Self {
            backend,
            device,
            entries,
            space,
            resident: Vec::new(),
            refusal: None,
            memory: FfnMemory {
                initial_free,
                budget: initial_free.saturating_sub(HEADROOM),
                live: 0,
                peak: 0,
                min_free: initial_free,
                weight_upload_bytes: 0,
            },
        })
    }

    /// Reads the approved SM120 UUIDs, in driver order, without opening a card.
    ///
    /// The list is the inventory's snapshot: eligible SM120 devices only, one
    /// entry per identity, and no context, module or allocation is created, so
    /// `open` is still the first owner of device state.
    pub(crate) fn discover() -> Result<Vec<[u8; 16]>, String> {
        super::discover()
    }

    /// The exact charge of one admitted expert of the pinned formats, which is
    /// also the size of the slabs `admit_expert` allocates for it.
    ///
    /// What this admission costs: twice the gate/up plane's packed extent plus
    /// the down plane's, both taken from the stored dtypes' own geometry, and
    /// exactly what `memory().live` grows by. It is not padded for allocator
    /// overhead — the admission keeps the card's measured free bytes above the
    /// headroom itself — and it does not include a shared router row, which only
    /// a `admit_shared`-style admission carries.
    pub(crate) fn expert_bytes(gate_up: DType, down: DType) -> Result<usize, String> {
        pinned_any(gate_up, down)?;
        // The image must serve both directions, or no admission of this format
        // could ever run.
        projection(gate_up, moe_ffn::WIDTH, moe_ffn::HIDDEN)?;
        projection(down, moe_ffn::HIDDEN, moe_ffn::WIDTH)?;
        let gate_and_up = gate_up_plane(gate_up)?
            .checked_mul(2)
            .ok_or_else(|| format!("one {gate_up:?}/{down:?} expert overflows a byte total"))?;
        gate_and_up
            .checked_add(down_plane(down)?)
            .ok_or_else(|| format!("one {gate_up:?}/{down:?} expert overflows a byte total"))
    }

    /// The exact charge of one admitted routed triple of layer 0, which is also
    /// the size of the three slabs `admit` allocates for it. It is a property of
    /// the pack's layer-0 geometry, so a cache can budget before it opens a card.
    pub(crate) fn routed_bytes() -> usize {
        Self::expert_bytes(ROUTED.0, ROUTED.1)
            .expect("the pack's layer-0 routed formats are pinned")
    }

    /// The exact charge of layer 0's shared triple and its router row, likewise.
    pub(crate) fn shared_bytes() -> usize {
        Self::expert_bytes(SHARED.0, SHARED.1)
            .expect("the pack's layer-0 shared formats are pinned")
            + moe_ffn::WIDTH_BYTES
    }

    /// This card's memory snapshot, as a copy the caller keeps.
    pub(crate) fn memory(&self) -> FfnMemory {
        self.memory
    }

    /// Why the last `admit_expert` reported `Ok(false)`, or `None` when it
    /// published or nothing was refused since.
    pub(crate) fn last_refusal(&self) -> Option<&str> {
        self.refusal.as_deref()
    }

    /// Whether this card still serves: false once a driver step has retired it.
    ///
    /// A capacity refusal — `Ok(false)` from `admit_expert` — and a format this
    /// image does not serve both leave this true, so a caller can answer that
    /// expert on the CPU, or evict and retry, and keep the card for the rest.
    pub(crate) fn usable(&self) -> bool {
        self.backend.usable().is_ok()
    }

    /// Admits one expert under its stable key.
    ///
    /// `key` is `layer * 513 + expert` with expert 512 naming that layer's shared
    /// expert; `gate_up` and `down` must be one of the pinned pairs for that
    /// slot, and the three planes must be exactly their stored extents. A shared
    /// key may carry the layer's F32 router row, which the layer-0 chain reads; a
    /// routed key carries none. The slabs are allocated and filled inside one
    /// admission: a refusal or a failure releases what it allocated and leaves
    /// this device as it was, so nothing is published partially.
    ///
    /// The three answers are distinct: `Ok(true)` published the entry, `Ok(false)`
    /// found no room on the card and changed nothing — neither the residency nor
    /// the device, so a caller may evict and retry — and `Err` is a rejected
    /// request, a format this image does not serve, or a driver step that failed
    /// and retired the card.
    pub(crate) fn admit_expert(
        &mut self,
        key: usize,
        gate_up: DType,
        down: DType,
        expert: FfnExpert<'_>,
        router: Option<&[u8]>,
    ) -> Result<bool, String> {
        self.backend.usable()?;
        let named = slot(key)?;
        pinned(named, gate_up, down)?;
        if named == Slot::Routed && router.is_some() {
            return Err(format!(
                "key {key} is a routed expert and carries no router row"
            ));
        }
        if find(&self.resident, key).is_some() {
            return Err(format!("key {key} is already resident"));
        }
        // Every plane and the router row are checked before the budget or the
        // card changes.
        Planes::streamed(&expert).check(0, [gate_up, gate_up, down])?;
        if let Some(router) = router
            && router.len() != moe_ffn::WIDTH_BYTES
        {
            return Err(format!(
                "shared router has {} of {} binary32 bytes",
                router.len(),
                moe_ffn::WIDTH_BYTES
            ));
        }
        let charge = Self::expert_bytes(gate_up, down)?
            + if router.is_some() {
                moe_ffn::WIDTH_BYTES
            } else {
                0
            };
        let gate_up_row = projection(gate_up, moe_ffn::WIDTH, moe_ffn::HIDDEN)?;
        let down_row = projection(down, moe_ffn::HIDDEN, moe_ffn::WIDTH)?;
        let mut planes = vec![
            (expert.gate, gate_up_plane(gate_up)?),
            (expert.up, gate_up_plane(gate_up)?),
            (expert.down, down_plane(down)?),
        ];
        if let Some(router) = router {
            planes.push((router, moe_ffn::WIDTH_BYTES));
        }
        // The logical gate: what the resident entries were charged against the
        // budget measured at open. A card that is full here is answerable
        // elsewhere, so it is a refusal rather than an error.
        if !fits(self.memory.budget, self.memory.live, charge) {
            self.refuse(format!(
                "key {key} needs {charge} bytes with {} live of {} budget",
                self.memory.live, self.memory.budget
            ));
            return Ok(false);
        }
        let (driver, context) = self.backend.parts(self.device);
        // Keep the bytes from successful copies even if a later step fails.
        let copied = Cell::new(0u64);
        // Safety: the context is this card's own and no other owner uses it, so
        // one region resolves this format's entries, gates on the card's own free
        // bytes, allocates the slabs, fills them and samples the card again.
        let outcome = unsafe {
            scoped(&driver, context, || {
                admit_region(
                    &driver,
                    &mut self.backend.devices[self.device],
                    key,
                    (gate_up_row, down_row),
                    &planes,
                    &copied,
                )
            })
        };
        // Charge successful copies regardless of whether all slabs were admitted.
        self.memory.weight_upload_bytes += copied.get();
        let (spanned, free) = match outcome {
            Ok(Admitted::Published(spanned, free)) => (spanned, free),
            // Neither refusal allocated anything or changed any device state.
            Ok(Admitted::Full(reason)) => {
                self.refuse(reason);
                return Ok(false);
            }
            Ok(Admitted::Unsupported(error)) => return Err(error),
            Err(error) => return Err(self.backend.fail(error)),
        };
        let (gate, up, down_plane, router_span) = match spanned.as_slice() {
            [gate, up, down] => (*gate, *up, *down, None),
            [gate, up, down, router] => (*gate, *up, *down, Some(*router)),
            other => {
                return Err(self.backend.fail(format!(
                    "{} slabs for a key of {} planes",
                    other.len(),
                    if router.is_some() { 4 } else { 3 }
                )));
            }
        };
        self.resident.push(Resident {
            key,
            gate_up,
            down,
            gate_up_row,
            down_row,
            gate,
            up,
            down_plane,
            router: router_span,
            bytes: charge,
        });
        self.record(charge, free)?;
        self.refusal = None;
        Ok(true)
    }

    /// Releases one admitted expert's slabs and its key.
    ///
    /// Each span is freed once and the charge it held leaves `live`, so the bytes
    /// a later admission may spend are the exact remainder.
    pub(crate) fn evict_expert(&mut self, key: usize) -> Result<(), String> {
        self.backend.usable()?;
        let Some(index) = self.resident.iter().position(|entry| entry.key == key) else {
            return Err(format!("key {key} is not resident"));
        };
        let entry = self.resident[index];
        let (driver, context) = self.backend.parts(self.device);
        // Safety: the entry's spans are this card's own allocations on the current
        // context and are freed once.
        let freed = unsafe { scoped(&driver, context, || free_spans(&driver, &entry.spans())) };
        if let Err(error) = freed {
            return Err(self.backend.fail(error));
        }
        self.resident.remove(index);
        self.memory.live = self.memory.live.saturating_sub(entry.bytes);
        Ok(())
    }

    /// Projects one resident expert against one operand row.
    ///
    /// The operand is the layer's FFN width and the whole expert runs on the
    /// device against its resident planes — gate, up, SiLU·up and down — with the
    /// projection rows bound at admission. Only the raw, unweighted down row is
    /// copied back, once; no packed weight moves.
    pub(crate) fn project_expert(&mut self, key: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        self.backend.usable()?;
        if x.len() != moe_ffn::WIDTH {
            return Err(format!(
                "operand has {} of {} values",
                x.len(),
                moe_ffn::WIDTH
            ));
        }
        if !x.iter().all(|value| value.is_finite()) {
            return Err("operand is not finite".to_owned());
        }
        let Some(entry) = find(&self.resident, key).copied() else {
            return Err(format!("key {key} is not resident"));
        };
        let (driver, context) = self.backend.parts(self.device);
        // Safety: the context, the scratch and every resident plane are this
        // card's own and no other owner uses them.
        let outcome = unsafe {
            scoped(&driver, context, || {
                let device = &mut self.backend.devices[self.device];
                // Safety: the module is live in this context, and both rows were
                // resolved when this entry was admitted.
                let gate_up = projection_entry(&driver, device, entry.gate_up_row)?;
                let down = projection_entry(&driver, device, entry.down_row)?;
                moe_ffn::down_row(
                    &driver,
                    &self.entries,
                    gate_up,
                    down,
                    &self.space,
                    &entry.planes(),
                    x,
                )
            })
        };
        match outcome {
            Ok(row) => Ok(row),
            Err(error) => Err(self.backend.fail(error)),
        }
    }

    /// Sums the caller's rows into one row on the device.
    ///
    /// Each row is scaled by its own weight and added into the running sum in the
    /// order supplied, from +0, with the chain's weighted-add entry over this
    /// card's scratch; the result is read back once at the end. The rows are the
    /// raw down rows the caller holds — from this device or from the CPU — and
    /// the weights are the ones it computed, including the shared expert's scale.
    /// No routing, no rank selection and no batching over tokens happen here.
    pub(crate) fn combine(&mut self, rows: &[(f32, Vec<f32>)]) -> Result<Vec<f32>, String> {
        self.backend.usable()?;
        if rows.is_empty() {
            return Err("no rows to combine".to_owned());
        }
        for (index, (weight, values)) in rows.iter().enumerate() {
            if !weight.is_finite() {
                return Err(format!("row {index} has a weight that is not finite"));
            }
            if values.len() != moe_ffn::WIDTH {
                return Err(format!(
                    "row {index} has {} of {} values",
                    values.len(),
                    moe_ffn::WIDTH
                ));
            }
            if !values.iter().all(|value| value.is_finite()) {
                return Err(format!("row {index} is not finite"));
            }
        }
        let (driver, context) = self.backend.parts(self.device);
        // Safety: the context and the scratch are this card's own and every row
        // was checked above.
        let outcome = unsafe {
            scoped(&driver, context, || {
                moe_ffn::combined_rows(&driver, &self.entries, &self.space, rows)
            })
        };
        match outcome {
            Ok(row) => Ok(row),
            Err(error) => Err(self.backend.fail(error)),
        }
    }

    /// Admits one routed expert of layer 0 under its stable ID.
    ///
    /// Layer 0's ids are its own keys, so this is `admit_expert` with the pack's
    /// routed formats and no router row; a card with no room for the charge is an
    /// error here, which is the answer this layer's callers have always seen.
    pub(crate) fn admit(&mut self, id: usize, expert: FfnExpert<'_>) -> Result<(), String> {
        self.admit_layer0(id, ROUTED.0, ROUTED.1, expert, None)
    }

    /// Admits the one gated shared expert of layer 0 with its router row.
    pub(crate) fn admit_shared(
        &mut self,
        expert: FfnExpert<'_>,
        router: &[u8],
    ) -> Result<(), String> {
        self.admit_layer0(SHARED_OFFSET, SHARED.0, SHARED.1, expert, Some(router))
    }

    /// One layer-0 admission, with this layer's error shape: a card that reports
    /// no room is an error carrying the recorded reason instead of a refusal.
    fn admit_layer0(
        &mut self,
        key: usize,
        gate_up: DType,
        down: DType,
        expert: FfnExpert<'_>,
        router: Option<&[u8]>,
    ) -> Result<(), String> {
        if self.admit_expert(key, gate_up, down, expert, router)? {
            return Ok(());
        }
        Err(self
            .refusal
            .clone()
            .unwrap_or_else(|| format!("key {key} found no room on the card")))
    }

    /// Releases one admitted layer-0 expert's slabs and its ID.
    pub(crate) fn evict(&mut self, id: usize) -> Result<(), String> {
        self.evict_expert(id)
    }

    /// Projects one resident layer-0 routed expert against one operand row.
    pub(crate) fn project_resident(&mut self, id: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        self.project_expert(id, x)
    }

    /// Replays one layer-0 FFN row from resident slabs and copies back the final
    /// row alone.
    ///
    /// Every routed expert `routed` names and the shared expert must be resident
    /// with layer 0's own formats; `routed` carries the caller's weights in its
    /// own rank order.
    pub(crate) fn run_hot(
        &mut self,
        x: &[f32],
        routed: &[(usize, f32)],
    ) -> Result<Vec<f32>, String> {
        self.backend.usable()?;
        let Some(shared) = self.resident.iter().find(|entry| {
            entry.key == SHARED_OFFSET && entry.is_l0_shared() && entry.router.is_some()
        }) else {
            return Err("the shared expert is not resident with its router row".to_owned());
        };
        let shared = *shared;
        let mut planes = Vec::with_capacity(routed.len());
        for (id, weight) in routed {
            let Some(entry) = self
                .resident
                .iter()
                .find(|entry| entry.key == *id && entry.is_l0_routed())
            else {
                return Err(format!("expert {id} is not resident in layer 0's formats"));
            };
            planes.push((*weight, entry.planes()));
        }
        let call = Call {
            x,
            routed: &planes,
            shared: shared.planes(),
            router: Plane::Resident(shared.router.expect("the shared entry has a router")),
        };
        // The operand, the rank count and the weights are checked before any
        // card state changes; every plane here is resident.
        moe_ffn::guard(&call)?;
        let (driver, context) = self.backend.parts(self.device);
        // Safety: the context, entries, scratch and every resident span are this
        // card's own.
        let outcome = unsafe {
            scoped(&driver, context, || {
                moe_ffn::combined(&driver, &self.entries, &self.space, &call)
            })
        };
        match outcome {
            Ok(row) => Ok(row),
            Err(error) => Err(self.backend.fail(error)),
        }
    }

    /// Replays one layer-0 FFN row from the caller's planes, which every stage
    /// streams even where the same key is resident.
    ///
    /// This is the chain's shape for a cache that has not admitted these experts
    /// yet: the same scratch and the same final readback as `run_hot`, no
    /// residency change, and every copied packed byte counted.
    pub(crate) fn run_cold(
        &mut self,
        x: &[f32],
        routed: &[(f32, FfnExpert<'_>)],
        shared: FfnExpert<'_>,
        shared_router: &[u8],
    ) -> Result<Vec<f32>, String> {
        self.backend.usable()?;
        let planes = moe_ffn::streamed_routed(routed);
        let call = Call {
            x,
            routed: &planes,
            shared: Planes::streamed(&shared),
            router: Plane::Streamed(shared_router),
        };
        moe_ffn::guard(&call)?;
        // The tally is every packed byte this call streams in, charged before the
        // first copy so a call that fails after it starts still reports what it
        // attempted: a retired backend keeps its counters.
        self.memory.weight_upload_bytes += streamed_bytes(&call);
        let (driver, context) = self.backend.parts(self.device);
        // Safety: the context, entries and scratch are this card's own and the
        // planes are the caller's spans.
        let outcome = unsafe {
            scoped(&driver, context, || {
                moe_ffn::combined(&driver, &self.entries, &self.space, &call)
            })
        };
        match outcome {
            Ok(row) => Ok(row),
            Err(error) => Err(self.backend.fail(error)),
        }
    }

    /// Retires the card once, through the backend that owns its context.
    ///
    /// Consuming the device retires it before it returns; an omitted `close`
    /// leaves the same retirement to the backend's `Drop`.
    pub(crate) fn close(self) -> Result<(), String> {
        self.backend.close()
    }

    /// Records why one admission reported no room, for a caller that keeps the
    /// `Result<(), String>` shape or tunes a capacity.
    fn refuse(&mut self, reason: String) {
        self.refusal = Some(reason);
    }

    /// Records one admitted slab set and the free bytes reported after it. The
    /// bytes it copied are already in `weight_upload_bytes`, added once the
    /// admission's region finished.
    fn record(&mut self, bytes: usize, free: usize) -> Result<(), String> {
        self.memory.live = self
            .memory
            .live
            .checked_add(bytes)
            .ok_or_else(|| format!("{bytes} bytes overflow the live total"))?;
        self.memory.peak = self.memory.peak.max(self.memory.live);
        self.memory.min_free = self.memory.min_free.min(free);
        Ok(())
    }
}

/// Whether one admission of `slab` bytes still fits a card holding `live` bytes
/// of a `budget`.
fn fits(budget: usize, live: usize, slab: usize) -> bool {
    live.checked_add(slab).is_some_and(|total| total <= budget)
}

/// Every packed byte one call streams: each of its planes once, the shared
/// router row included, and a resident plane not at all.
fn streamed_bytes(call: &Call<'_>) -> u64 {
    let mut bytes = 0usize;
    let mut count = |plane: Plane<'_>| {
        if let Plane::Streamed(packed) = plane {
            bytes = bytes.saturating_add(packed.len());
        }
    };
    for (_, planes) in call.routed {
        count(planes.gate);
        count(planes.up);
        count(planes.down);
    }
    count(call.shared.gate);
    count(call.shared.up);
    count(call.shared.down);
    count(call.router);
    bytes as u64
}

/// One gate or up plane's exact packed extent: the layer's FFN width read into
/// its hidden width.
fn gate_up_plane(dtype: DType) -> Result<usize, String> {
    moe_ffn::extent(dtype, moe_ffn::WIDTH, moe_ffn::HIDDEN)
}

/// One down plane's exact packed extent: the reverse of a gate/up plane.
fn down_plane(dtype: DType) -> Result<usize, String> {
    moe_ffn::extent(dtype, moe_ffn::HIDDEN, moe_ffn::WIDTH)
}

/// Resolves the chain's entries from the backend's device, allocates the scratch
/// and samples the card, on the context that is current.
///
/// Safety: the context that loaded `device.module` is current on this thread, and
/// the scratch spans become that context's allocations.
unsafe fn acquire(
    driver: &Driver,
    device: &mut Device,
) -> Result<(Entries, Workspace, usize), String> {
    // The chain's packed projections are table rows, so their names and grids come
    // from that one table; the combining stages are `moe_ffn`'s own.
    let rows = moe_ffn::layer0_rows()?;
    // Safety: the module is live in the current context.
    let entries = unsafe { Entries::of(driver, device, rows)? };
    // Safety: the scratch spans are this context's allocations.
    let space = unsafe { Workspace::allocate(driver, moe_ffn::plane_span()?)? };
    // Safety: the context is current, so the card reports its own free bytes.
    let initial_free = unsafe { free_bytes(driver)? };
    Ok((entries, space, initial_free))
}

/// One admission on the card: resolve this format's entries, gate on the card's
/// own free bytes, allocate and fill the slabs and sample the card again.
///
/// A format the image does not serve is `Unsupported` and a card without room for
/// the reserved charge is `Full`; both changed nothing. Any other error is a
/// driver step that failed and retires the card.
///
/// Safety: a context this card owns is current on this thread.
unsafe fn admit_region(
    driver: &Driver,
    device: &mut Device,
    key: usize,
    rows: (usize, usize),
    planes: &[(&[u8], usize)],
    copied: &Cell<u64>,
) -> Result<Admitted, String> {
    // Safety: the module is live in the current context, and a failed lookup
    // changes no context state.
    for row in [rows.0, rows.1] {
        if let Err(error) = unsafe { projection_entry(driver, device, row) } {
            return Ok(Admitted::Unsupported(error));
        }
    }
    // The physical gate: the charge is what the pack stores, not what the driver
    // allocates for it, so the card's own count decides whether the fixed
    // headroom still fits. This is what keeps a near-full card from reaching an
    // allocation that would fail.
    let reserved = physical_charge(planes);
    // Safety: the context is current, so the card reports its own free bytes.
    let free = unsafe { free_bytes(driver)? };
    if free < reserved.saturating_add(HEADROOM) {
        return Ok(Admitted::Full(format!(
            "key {key} reserves {reserved} bytes with {free} free and {HEADROOM} of headroom"
        )));
    }
    // Safety: every span is this admission's own allocation on the current
    // context.
    let spans = match unsafe { fill_all(driver, planes, copied) } {
        Ok(spans) => spans,
        // An allocation the card cannot serve is the same answer as a charge it
        // cannot hold: nothing was published, and the card keeps serving.
        Err(Failure::Full(error)) => return Ok(Admitted::Full(error)),
        Err(Failure::Failed(error)) => return Err(error),
    };
    // Safety: as for the first sample.
    let free = unsafe { free_bytes(driver)? };
    // The reserve is a model of the driver's bookkeeping; if the card disagrees,
    // the slabs go back and this admission is a refusal, so the headroom is never
    // spent by an admission that already published.
    if free < HEADROOM {
        free_spans(driver, &spans)?;
        return Ok(Admitted::Full(format!(
            "key {key} left {free} free, under {HEADROOM} of headroom"
        )));
    }
    Ok(Admitted::Published(spans, free))
}

/// What one admission reserves on the card: every slab rounded up to a whole
/// allocation granule, plus the fixed reserve for the driver's own bookkeeping.
fn physical_charge(planes: &[(&[u8], usize)]) -> usize {
    planes.iter().fold(ADMISSION_RESERVE, |total, (_, bytes)| {
        let granule = ALLOCATION_GRANULE;
        let rounded = bytes.saturating_add(granule - 1) / granule * granule;
        total.saturating_add(rounded)
    })
}

/// Allocates and fills this admission's slabs, charging successful copies.
/// A failed admission releases its slabs and still reports what it copied.
///
/// Safety: a context this card owns is current on this thread.
unsafe fn fill_all(
    driver: &Driver,
    planes: &[(&[u8], usize)],
    copied: &Cell<u64>,
) -> Result<Vec<CUdeviceptr>, Failure> {
    let mut spans: Vec<CUdeviceptr> = Vec::with_capacity(planes.len());
    for (plane, bytes) in planes {
        // Safety: the slab and the copy are exactly `bytes` long, and every span
        // is this card's own allocation.
        match unsafe { fill(driver, plane, *bytes) } {
            Ok(span) => {
                spans.push(span);
                copied.set(copied.get() + *bytes as u64);
            }
            Err(failure) => {
                // Whatever went wrong, this admission releases its own slabs
                // before it reports; a failed release is a driver failure.
                free_spans(driver, &spans).map_err(Failure::Failed)?;
                return Err(failure);
            }
        }
    }
    Ok(spans)
}

/// Allocates one slab and copies one packed plane into it; a failed copy
/// releases the slab it allocated.
///
/// Safety: a context this card owns is current on this thread; the caller
/// releases the returned span or leaves it to that context.
unsafe fn fill(driver: &Driver, plane: &[u8], bytes: usize) -> Result<CUdeviceptr, Failure> {
    if plane.len() != bytes {
        return Err(Failure::Failed(format!(
            "plane of {} bytes is not its {bytes}-byte allocation",
            plane.len()
        )));
    }
    // Safety: the span is this context's allocation of exactly `bytes`.
    let span = unsafe { reserve(driver, bytes) }?;
    // Safety: the destination span is live and the copy is exactly sized.
    match check(
        unsafe { (driver.memcpy_h_to_d)(span, plane.as_ptr().cast(), bytes) },
        "upload plane",
    ) {
        Ok(()) => Ok(span),
        Err(error) => {
            // Safety: the span is this call's own allocation, freed once.
            match check(unsafe { (driver.mem_free)(span) }, "free plane") {
                Ok(()) => Err(Failure::Failed(error)),
                Err(leak) => Err(Failure::Failed(format!("{error}; {leak}"))),
            }
        }
    }
}

/// Frees every span, reporting the first failure after the rest.
///
/// Safety: every non-zero span is this context's own allocation and is freed
/// once.
fn free_spans(driver: &Driver, spans: &[CUdeviceptr]) -> Result<(), String> {
    let mut failure = Ok(());
    for span in spans {
        if *span != 0
            && let Err(error) = check(unsafe { (driver.mem_free)(*span) }, "free plane")
        {
            failure = failure.and(Err(error));
        }
    }
    failure
}

#[cfg(test)]
mod tests {
    // The names the cache module and the fixtures take from `q5_plane`, not the
    // module that defines them: this test pins that re-export path.
    use super::super::{FfnDevice, FfnMemory};
    use super::*;

    /// The residency API the cache module calls, as exact signatures: a change
    /// here is a contract change, not a refactor. The signatures are the point,
    /// so the function-pointer types stay written out in full.
    #[test]
    #[allow(clippy::type_complexity)]
    fn the_residency_api_keeps_the_cache_contract() {
        let open: fn(&Path, [u8; 16]) -> Result<FfnDevice, String> = FfnDevice::open;
        let discover: fn() -> Result<Vec<[u8; 16]>, String> = FfnDevice::discover;
        let expert_bytes: fn(DType, DType) -> Result<usize, String> = FfnDevice::expert_bytes;
        let routed_bytes: fn() -> usize = FfnDevice::routed_bytes;
        let shared_bytes: fn() -> usize = FfnDevice::shared_bytes;
        let memory: fn(&FfnDevice) -> FfnMemory = FfnDevice::memory;
        let usable: fn(&FfnDevice) -> bool = FfnDevice::usable;
        let admit_expert: fn(
            &mut FfnDevice,
            usize,
            DType,
            DType,
            FfnExpert<'_>,
            Option<&[u8]>,
        ) -> Result<bool, String> = FfnDevice::admit_expert;
        let last_refusal: fn(&FfnDevice) -> Option<&str> = FfnDevice::last_refusal;
        let project_expert: fn(&mut FfnDevice, usize, &[f32]) -> Result<Vec<f32>, String> =
            FfnDevice::project_expert;
        let evict_expert: fn(&mut FfnDevice, usize) -> Result<(), String> = FfnDevice::evict_expert;
        let combine: fn(&mut FfnDevice, &[(f32, Vec<f32>)]) -> Result<Vec<f32>, String> =
            FfnDevice::combine;
        let admit: fn(&mut FfnDevice, usize, FfnExpert<'_>) -> Result<(), String> =
            FfnDevice::admit;
        let admit_shared: fn(&mut FfnDevice, FfnExpert<'_>, &[u8]) -> Result<(), String> =
            FfnDevice::admit_shared;
        let evict: fn(&mut FfnDevice, usize) -> Result<(), String> = FfnDevice::evict;
        let project: fn(&mut FfnDevice, usize, &[f32]) -> Result<Vec<f32>, String> =
            FfnDevice::project_resident;
        let hot: fn(&mut FfnDevice, &[f32], &[(usize, f32)]) -> Result<Vec<f32>, String> =
            FfnDevice::run_hot;
        let cold: fn(
            &mut FfnDevice,
            &[f32],
            &[(f32, FfnExpert<'_>)],
            FfnExpert<'_>,
            &[u8],
        ) -> Result<Vec<f32>, String> = FfnDevice::run_cold;
        let close: fn(FfnDevice) -> Result<(), String> = FfnDevice::close;
        // Every signature is bound above, so this names them without calling
        // one: no entry point here needs a card to type-check.
        let _ = (
            open,
            discover,
            expert_bytes,
            routed_bytes,
            shared_bytes,
            memory,
            usable,
            admit_expert,
            last_refusal,
            project_expert,
            evict_expert,
            combine,
            admit,
            admit_shared,
            evict,
            project,
            hot,
            cold,
            close,
        );
    }

    /// The memory snapshot's six named fields, as the cache module reads them.
    #[test]
    fn the_memory_snapshot_names_what_admission_spends() {
        let memory = FfnMemory {
            initial_free: 8 << 30,
            budget: 7 << 30,
            live: 2_380_800,
            peak: 4_761_600,
            min_free: 6 << 30,
            weight_upload_bytes: 4_761_600,
        };
        let FfnMemory {
            initial_free,
            budget,
            live,
            peak,
            min_free,
            weight_upload_bytes,
        } = memory;
        assert_eq!(budget, initial_free - HEADROOM);
        assert!(live <= peak && peak <= budget);
        assert!(min_free < initial_free, "a sample saw the slabs take bytes");
        assert_eq!(weight_upload_bytes, 2 * live as u64);
    }

    /// One key per layer slot: 512 routed experts, then the shared one, so layer
    /// 0's routed ids are their own keys and layer 1 starts at 513.
    #[test]
    fn the_key_space_is_every_layer_slot() {
        assert_eq!(KEYS, 48 * 513);
        assert_eq!(slot(0), Ok(Slot::Routed));
        assert_eq!(slot(511), Ok(Slot::Routed));
        assert_eq!(slot(SHARED_OFFSET), Ok(Slot::Shared));
        assert_eq!(slot(KEY_STRIDE), Ok(Slot::Routed));
        assert_eq!(slot(KEY_STRIDE + SHARED_OFFSET), Ok(Slot::Shared));
        // The last key of the last layer is that layer's shared expert.
        assert_eq!(slot(KEYS - 1), Ok(Slot::Shared));
        assert!(slot(KEYS).is_err(), "the key space is bounded");
        assert!(slot(usize::MAX).is_err());
        // A shared key of a later layer is not layer 0's shared expert, and a
        // routed key of a later layer is not layer 0's expert of that number.
        assert_ne!(KEY_STRIDE + 4, 4);
        assert_eq!(slot(KEY_STRIDE + 4), Ok(Slot::Routed));
    }

    /// Only the pinned pairs are admitted, and only in the slot that stores them.
    #[test]
    fn the_pinned_formats_are_the_only_admitted_pairs() {
        for (gate_up, down) in ROUTED_PAIRS {
            assert_eq!(pinned(Slot::Routed, gate_up, down), Ok(()));
            assert!(pinned(Slot::Shared, gate_up, down).is_err());
            assert_eq!(pinned_any(gate_up, down), Ok(()));
        }
        for (gate_up, down) in SHARED_PAIRS {
            assert_eq!(pinned(Slot::Shared, gate_up, down), Ok(()));
            assert!(pinned(Slot::Routed, gate_up, down).is_err());
            assert_eq!(pinned_any(gate_up, down), Ok(()));
        }
        // A routed gate/up with a shared down, a shared gate/up with a routed
        // down, and a dtype the pack never stores in an FFN are all refused.
        for (gate_up, down) in [
            (DType::IQ3XXS, DType::Q8_0),
            (DType::Q6K, DType::Q5_0),
            (DType::Q8_0, DType::Q5_0),
            (DType::F32, DType::F32),
            (DType::Q4K, DType::Q6K),
        ] {
            assert!(pinned_any(gate_up, down).is_err(), "{gate_up:?}/{down:?}");
            assert!(pinned(Slot::Routed, gate_up, down).is_err());
            assert!(pinned(Slot::Shared, gate_up, down).is_err());
        }
    }

    /// The charge is the stored extents of the three slabs an admission
    /// allocates, for every pinned pair, and it grows `live` by exactly itself.
    #[test]
    fn residency_charges_the_stored_planes_exactly() {
        assert_eq!(
            FfnDevice::expert_bytes(DType::IQ3XXS, DType::Q5_0),
            Ok(2_380_800)
        );
        assert_eq!(
            FfnDevice::expert_bytes(DType::IQ3XXS, DType::Q5_0),
            FfnDevice::expert_bytes(ROUTED.0, ROUTED.1),
            "the layer-0 routed charge is the pinned pair's own"
        );
        assert_eq!(
            FfnDevice::routed_bytes(),
            2 * 980 * 640 + 440 * 2_560,
            "an IQ3_XXS gate and up over 2,560 inputs, then a Q5_0 down"
        );
        for (gate_up, down) in ROUTED_PAIRS.into_iter().chain(SHARED_PAIRS) {
            let charge = FfnDevice::expert_bytes(gate_up, down).unwrap();
            let expected = 2 * gate_up_plane(gate_up).unwrap() + down_plane(down).unwrap();
            assert_eq!(charge, expected, "{gate_up:?}/{down:?}");
            // The same charge is what the image's own table states.
            let gate_row = projection(gate_up, moe_ffn::WIDTH, moe_ffn::HIDDEN).unwrap();
            let down_row = projection(down, moe_ffn::HIDDEN, moe_ffn::WIDTH).unwrap();
            assert_eq!(
                charge,
                2 * super::super::PROJECTIONS[gate_row].plane_bytes()
                    + super::super::PROJECTIONS[down_row].plane_bytes()
            );
        }
        // Layer 2's shared gate and up are the only Q8_0 gate/up plane, and the
        // Q8_0 down of the same dtype is a different entry at the other shape.
        assert_eq!(
            FfnDevice::expert_bytes(DType::Q8_0, DType::Q8_0),
            Ok(2 * 2_720 * 640 + 680 * 2_560)
        );
        assert_eq!(
            FfnDevice::shared_bytes(),
            FfnDevice::expert_bytes(DType::Q6K, DType::Q8_0).unwrap() + moe_ffn::WIDTH_BYTES,
            "the layer-0 shared charge includes the router row it stores"
        );
        assert_eq!(
            FfnDevice::shared_bytes(),
            2 * 2_100 * 640 + 680 * 2_560 + moe_ffn::WIDTH_BYTES
        );
        // A pair no slot pins has no charge at all.
        assert!(FfnDevice::expert_bytes(DType::Q6K, DType::Q5_0).is_err());
        assert!(FfnDevice::expert_bytes(DType::F32, DType::Q8_0).is_err());
    }

    /// The rows the layer-0 chain resolves are the rows this table names, so a
    /// chain entry cannot drift to another dtype, shape or grid unnoticed.
    #[test]
    fn the_chain_reads_the_rows_the_table_names() {
        let [routed_gate_up, routed_down, shared_gate_up, shared_down] =
            moe_ffn::layer0_rows().unwrap();
        assert_eq!(
            [routed_gate_up, routed_down, shared_gate_up, shared_down],
            [
                super::super::IQ3_XXS_GATE_UP,
                super::super::Q5_0_DOWN,
                super::super::Q6_K_GATE_UP,
                super::super::Q8_0_DOWN,
            ]
        );
        // Layer 2's Q8_0 gate and up is its own row, at the gate/up shape, and
        // is not the Q8_0 down of the same dtype.
        assert_ne!(super::super::Q8_0_GATE_UP, super::super::Q8_0_DOWN);
        assert_eq!(
            (
                super::super::PROJECTIONS[super::super::Q8_0_GATE_UP].width,
                super::super::PROJECTIONS[super::super::Q8_0_GATE_UP].rows,
            ),
            (moe_ffn::WIDTH, moe_ffn::HIDDEN)
        );
        assert_eq!(
            (
                super::super::PROJECTIONS[super::super::Q8_0_DOWN].width,
                super::super::PROJECTIONS[super::super::Q8_0_DOWN].rows,
            ),
            (moe_ffn::HIDDEN, moe_ffn::WIDTH)
        );
        // Every pinned format resolves to a row of its own shape.
        for (gate_up, down) in ROUTED_PAIRS.into_iter().chain(SHARED_PAIRS) {
            assert!(projection(gate_up, moe_ffn::WIDTH, moe_ffn::HIDDEN).is_ok());
            assert!(projection(down, moe_ffn::HIDDEN, moe_ffn::WIDTH).is_ok());
            // The other direction is a different row, so a plane cannot be read
            // with the wrong shape's geometry. Q8_0 is the one dtype the pack
            // stores in both directions, so it alone has a row there too.
            assert_eq!(
                projection(gate_up, moe_ffn::HIDDEN, moe_ffn::WIDTH).is_ok(),
                gate_up == DType::Q8_0,
                "{gate_up:?} has a down row only when the pack stores it there"
            );
        }
    }

    /// The chain reads a resident key as a layer-0 expert only under layer 0's
    /// formats, and only its own key.
    #[test]
    fn a_resident_key_is_read_as_layer_zero_only_in_its_own_formats() {
        let resident = |key: usize, gate_up: DType, down: DType| Resident {
            key,
            gate_up,
            down,
            gate_up_row: projection(gate_up, moe_ffn::WIDTH, moe_ffn::HIDDEN).unwrap(),
            down_row: projection(down, moe_ffn::HIDDEN, moe_ffn::WIDTH).unwrap(),
            gate: 1,
            up: 2,
            down_plane: 3,
            router: None,
            bytes: FfnDevice::expert_bytes(gate_up, down).unwrap(),
        };
        let routed = resident(4, ROUTED.0, ROUTED.1);
        let shared = resident(SHARED_OFFSET, SHARED.0, SHARED.1);
        let generic = resident(4 + KEY_STRIDE, DType::IQ2S, DType::Q2_0);
        let residents = [routed, shared, generic];
        // The same id in a later layer is a different expert, not layer 0's.
        assert_eq!(find(&residents, 4).map(|entry| entry.key), Some(4));
        assert_eq!(
            find(&residents, 4 + KEY_STRIDE).map(|entry| entry.gate_up),
            Some(DType::IQ2S)
        );
        assert!(find(&residents, 5).is_none());
        assert!(routed.is_l0_routed());
        assert!(!generic.is_l0_routed(), "another format is another expert");
        assert!(shared.is_l0_shared());
        assert!(!routed.is_l0_shared());
        // A shared key admitted without its router row is resident but not
        // readable by the chain, which is what `run_hot` refuses.
        assert!(shared.router.is_none());
        assert_eq!(shared.spans(), [1, 2, 3, 0]);
    }

    /// A full card is the only status an admission answers with a smaller
    /// residency; every other status is a driver failure, and both keep their own
    /// description.
    #[test]
    fn only_a_full_card_is_a_capacity_refusal() {
        assert!(super::super::exhausted(2), "CUDA_ERROR_OUT_OF_MEMORY");
        for status in [0, 1, 3, 100, 999, -1] {
            assert!(!super::super::exhausted(status), "status {status}");
        }
        assert_eq!(Failure::Full("full".to_owned()).into_message(), "full");
        assert_eq!(
            Failure::Failed("failed".to_owned()).into_message(),
            "failed"
        );
    }

    /// The physical gate reserves more than the charge it models: every slab in
    /// whole granules, plus one admission's own reserve.
    #[test]
    fn the_physical_gate_reserves_more_than_the_payload() {
        let gate = gate_up_plane(DType::IQ3XXS).unwrap();
        let down = down_plane(DType::Q5_0).unwrap();
        let routed = [(&[][..], gate), (&[][..], gate), (&[][..], down)];
        // 627,200 rounds to ten 64 KiB granules, 1,126,400 to eighteen.
        assert_eq!(
            physical_charge(&routed),
            2 * 655_360 + 1_179_648 + ADMISSION_RESERVE
        );
        assert!(
            physical_charge(&routed) > FfnDevice::routed_bytes(),
            "the reserve never models less than the payload"
        );
        // One byte still reserves a whole granule and the admission's reserve, so
        // no admission is ever charged less than the driver's own bookkeeping.
        assert_eq!(
            physical_charge(&[(&[][..], 1)]),
            ADMISSION_RESERVE + ALLOCATION_GRANULE
        );
        // The reserve is bounded and additive, not a multiple of the payload.
        assert_eq!(physical_charge(&[]), ADMISSION_RESERVE);
    }

    #[test]
    fn admission_stops_at_the_measured_budget() {
        let free = 3 * HEADROOM;
        let budget = free.saturating_sub(HEADROOM);
        assert_eq!(budget, 2 * HEADROOM);
        // A card with less than the headroom free admits nothing.
        assert!(!fits(0, 0, FfnDevice::routed_bytes()));
        let slab = FfnDevice::routed_bytes();
        let (mut live, mut peak, mut admitted) = (0, 0, 0);
        while fits(budget, live, slab) {
            live += slab;
            peak = peak.max(live);
            admitted += 1;
        }
        assert!(admitted > 0, "a {budget}-byte budget admits no expert");
        assert_eq!(peak, live, "the peak is the high-water live total");
        assert!(live <= budget, "admission crossed its budget");
        assert!(
            live + slab > budget,
            "admission stopped before the budget was spent"
        );
        assert!(
            !fits(usize::MAX, usize::MAX, 1),
            "a live total at the limit cannot wrap"
        );
    }

    #[test]
    fn a_cold_call_counts_each_streamed_plane_once() {
        let gate = vec![0u8; gate_up_plane(DType::IQ3XXS).unwrap()];
        let up = vec![0u8; gate_up_plane(DType::IQ3XXS).unwrap()];
        let down = vec![0u8; down_plane(DType::Q5_0).unwrap()];
        let expert = FfnExpert {
            gate: &gate,
            up: &up,
            down: &down,
        };
        // The shared triple's own extents, so a plane counted twice or once
        // more cannot pass as a different expert's bytes.
        let shared_gate = vec![0u8; gate_up_plane(DType::Q6K).unwrap()];
        let shared_up = vec![0u8; gate_up_plane(DType::Q6K).unwrap()];
        let shared_down = vec![0u8; down_plane(DType::Q8_0).unwrap()];
        let shared = FfnExpert {
            gate: &shared_gate,
            up: &shared_up,
            down: &shared_down,
        };
        let router = vec![0u8; moe_ffn::WIDTH_BYTES];
        let routed = [(0.5f32, expert), (0.5f32, expert)];
        let planes = moe_ffn::streamed_routed(&routed);
        let streamed = Call {
            x: &[0.0f32; moe_ffn::WIDTH],
            routed: &planes,
            shared: Planes::streamed(&shared),
            router: Plane::Streamed(&router),
        };
        assert_eq!(
            streamed_bytes(&streamed),
            2 * FfnDevice::routed_bytes() as u64 + FfnDevice::shared_bytes() as u64,
            "two routed triples and the shared entry, each streamed once"
        );
        // A resident plane moves no packed bytes and is not counted again.
        let resident = [(
            0.5f32,
            Planes {
                gate: Plane::Resident(1),
                up: Plane::Resident(2),
                down: Plane::Resident(3),
            },
        )];
        let hot = Call {
            x: &[0.0f32; moe_ffn::WIDTH],
            routed: &resident,
            shared: Planes {
                gate: Plane::Resident(1),
                up: Plane::Resident(2),
                down: Plane::Resident(3),
            },
            router: Plane::Resident(4),
        };
        assert_eq!(streamed_bytes(&hot), 0);
    }
}
