//! One evaluation's packed GDN layers and two device-resident state banks.
//!
//! All launches for one layer are ordered on the mixer context's default
//! stream. Only the inactive bank is written. Ordered, synchronous prepare
//! calls share one workspace; commit swaps the bank for the whole token. The
//! evaluation may hand this device a shared mixer context: this then owns only
//! its layers, banks and workspace, and a failed step poisons the shared owner
//! before giving up its lease so no sibling device trusts that context.
//!
//! **Prompt prefill.** `begin_prefill` arms an eval-private mode on a fresh
//! session: the same stage math, but one cursor per layer, advanced by that
//! layer's own successful prepare, and a published prefix that is the slowest
//! layer. The scalar frontier and its `commit` stay closed for the rest of the
//! session, and a failed device step retires the context as before, so the mode
//! never returns to the scalar transaction.
//!
//! A dense eval reserves one reusable chunk workspace with `reserve_prefill`
//! before its session begins and then stages each layer's positions through
//! `prefill_chunk`, which gathers the projections over the whole chunk and runs
//! the stateful part per position. Both routes advance the same cursors, so a
//! schedule may split a prompt anywhere; a chunk is one publication, so only its
//! pre-mutation guards are retryable.

use super::qsa_context::MixerContext;
use super::*;
use crate::{model::Attention, pack::QfnPack};
use std::rc::Rc;

#[path = "gdn_prefill.rs"]
mod prefill;

const INPUT: usize = 2560;
const CHANNELS: usize = 10240;
const HEADS: usize = 48;
const WIDTH: usize = 128;
const VALUE: usize = HEADS * WIDTH;
const HISTORY: usize = CHANNELS * 3;
const MATRIX: usize = WIDTH * VALUE;
const BANK: usize = MATRIX + HISTORY;
const ENC: usize = VALUE / 32 * 34; // also holds 2560/256 * 292 (Q8_K)
// Keep both rows aligned to 256 bytes on either side of the status.
const STATUS_PAD: usize = 64;
const PACKET: usize = INPUT + STATUS_PAD;
const _: () = assert!(INPUT % STATUS_PAD == 0);
const SCRATCH: usize = (2 * INPUT + 2 * CHANNELS + 3 * VALUE + 2 * HEADS + STATUS_PAD) * 4 + ENC;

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
            bad: floats(STATUS_PAD as u64),
            y: floats(INPUT as u64),
            qkv: floats(CHANNELS as u64),
            z: floats(VALUE as u64),
            alpha: floats(HEADS as u64),
            beta: floats(HEADS as u64),
            activated: floats(CHANNELS as u64),
            readout: floats(VALUE as u64),
            gated: floats(VALUE as u64),
            encoded: 0,
        };
        result.encoded = base + offset;
        assert_eq!(offset as usize + ENC, SCRATCH);
        result
    }
}

/// The per-position spans the stateful entries read and write.
///
/// The per-token path stages all of them in one scratch; a chunk stages one row
/// per position out of its reservation. Both hand the same set to
/// `stateful_at`, so the launch sequence and its order exist once.
#[derive(Clone, Copy)]
struct Operands {
    qkv: CUdeviceptr,
    z: CUdeviceptr,
    alpha: CUdeviceptr,
    beta: CUdeviceptr,
    activated: CUdeviceptr,
    readout: CUdeviceptr,
    gated: CUdeviceptr,
    status: CUdeviceptr,
}

impl Operands {
    fn scratch(s: Scratch) -> Self {
        Self {
            qkv: s.qkv,
            z: s.z,
            alpha: s.alpha,
            beta: s.beta,
            activated: s.activated,
            readout: s.readout,
            gated: s.gated,
            status: s.bad,
        }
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

/// The eval-private prompt cursors: one independent position per managed layer.
///
/// Prompt prefill chooses the order it stages layers in, so it cannot use the
/// ordered scalar frontier. This mode shares the frontier's stage math and
/// replaces only its bookkeeping: a layer's cursor moves after that layer's own
/// successful prepare, and the prefix every layer has staged is the slowest
/// cursor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Prefill {
    cursors: Vec<usize>,
}

impl Prefill {
    fn new(layers: usize) -> Self {
        Self {
            cursors: vec![0; layers],
        }
    }

    /// The position the layer at `slot` may stage now.
    fn open(&self, slot: usize) -> usize {
        self.cursors.get(slot).copied().unwrap_or(0)
    }

    /// Whether the layer at `slot` may stage `pos`: its own cursor and nothing
    /// else, so no position is staged twice, skipped or rewound.
    fn admits(&self, slot: usize, pos: usize) -> bool {
        self.cursors.get(slot) == Some(&pos)
    }

    /// Records a successful prepare of `pos` by the layer at `slot`; a retry of
    /// a position this side refused never reaches here.
    fn advance(&mut self, slot: usize, pos: usize) {
        self.advance_chunk(slot, pos, 1);
    }

    /// Records a successful chunk of `rows` positions from `first`: the layer
    /// publishes up to and including the last one, and nothing after it.
    fn advance_chunk(&mut self, slot: usize, first: usize, rows: usize) {
        debug_assert!(rows > 0 && self.admits(slot, first));
        self.cursors[slot] = first + rows;
    }

    /// Every managed layer published exactly `pos` and staged nothing after it.
    ///
    /// Exact, not a bound: staging the tokens before `pos` leaves every cursor at
    /// `pos + 1`, so a schedule that skipped or repeated a position is never
    /// reported ready.
    fn reached(&self, pos: usize) -> bool {
        !self.cursors.is_empty() && self.cursors.iter().all(|&cursor| cursor == pos + 1)
    }

    /// The prefix every managed layer staged.
    fn committed(&self) -> usize {
        self.cursors.iter().copied().min().unwrap_or(0)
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
    pub prefill_bytes: usize,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
}

pub(crate) struct GdnDevice {
    /// This evaluation's lease on the context that owns every span below.
    mixer: Option<Rc<MixerContext>>,
    driver: Driver,
    context: CUcontext,
    functions: [CUfunction; SYMBOLS.len()],
    quantized_geometry: (usize, usize), // (rows, threads) of the bound projection cut
    conv_l2: Option<CUfunction>,
    f32_pair: Option<CUfunction>,
    /// The chunk projection cut this image publishes, or `None` for a resident
    /// image that predates it.
    entries: Option<prefill::Entries>,
    layers: Vec<Layer>,
    scratch: Scratch,
    frontier: Frontier,
    /// Armed once by `begin_prefill`; the scalar frontier stays frozen after
    /// that, so the two modes are mutually exclusive.
    prefill: Option<Prefill>,
    /// The reusable prompt-chunk reservation `reserve_prefill` makes.
    chunk: Option<prefill::Reservation>,
    eps: f32,
    stats: GdnStats,
}

impl GdnDevice {
    /// Opens a private mixer context for this card and leases it.
    pub(crate) fn open(
        cubin: &Path,
        uuid: [u8; 16],
        pack: &QfnPack,
        all: bool,
    ) -> Result<Self, String> {
        Self::open_in(cubin, uuid, pack, all, None)
    }

    /// Leases the caller's shared mixer context, or creates one when `shared`
    /// is `None`. Geometry and the layer schedule are checked first, so a
    /// refused pack never touches a context a sibling device is using.
    pub(crate) fn open_in(
        cubin: &Path,
        uuid: [u8; 16],
        pack: &QfnPack,
        all: bool,
        shared: Option<&Rc<MixerContext>>,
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
        let mixer = MixerContext::attach(uuid, shared)?;
        let driver = mixer.driver();
        let mut owner = Self {
            context: mixer.raw(),
            mixer: Some(mixer),
            driver,
            functions: [ptr::null_mut(); SYMBOLS.len()],
            quantized_geometry: (8, 256),
            conv_l2: None,
            f32_pair: None,
            entries: None,
            layers: Vec::with_capacity(indices.len()),
            scratch: Scratch::default(),
            frontier: Frontier::default(),
            prefill: None,
            chunk: None,
            eps: cfg.rms_epsilon as f32,
            stats: GdnStats::default(),
        };
        // SAFETY: attach returned this card's context, either the caller's or
        // one created on this thread, and left it not current. Admission runs
        // with it current and restores that null boundary.
        match unsafe {
            scoped(&driver, owner.context, || {
                owner.admit(&image, pack, &indices)
            })
        } {
            Ok(()) => Ok(owner),
            Err(error) => Err(owner.fail(error)),
        }
    }

    /// SAFETY: self.context is current. A private context is fresh; a shared
    /// one may already hold sibling devices' modules and allocations, which
    /// stay valid until the last lease destroys the context. Every handle
    /// written here is this device's own.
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
            if let Some(([q6k, q8], rows)) = subwarp_entries(d, module)? {
                self.functions[Entry::ProjectK as usize] = q6k;
                self.functions[Entry::Project8 as usize] = q8;
                self.quantized_geometry = (rows, rows * 8);
            }
            let mut conv_l2 = ptr::null_mut();
            let status =
                (d.module_get_function)(&mut conv_l2, module, c"daflash_gdn_conv_l2_v1".as_ptr());
            if status != 500 {
                check(status, "bind fused GDN conv and L2")?;
                if conv_l2.is_null() {
                    return Err("null fused GDN conv and L2".into());
                }
                self.conv_l2 = Some(conv_l2);
            }
            let mut pair = ptr::null_mut();
            let status = (d.module_get_function)(
                &mut pair,
                module,
                c"daflash_gdn_proj_f32_pair_v1".as_ptr(),
            );
            if status != 500 {
                check(status, "bind GDN alpha/beta projection pair")?;
                if pair.is_null() {
                    return Err("null GDN alpha/beta projection pair".into());
                }
                self.f32_pair = Some(pair);
            }
            self.entries = prefill::Entries::bind(d, module)?;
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
        self.live()?;
        if self.prefill.is_some() {
            return Err("GDN prompt prefill is armed; the scalar prepare is closed".into());
        }
        let slot = self
            .layers
            .binary_search_by_key(&index, |l| l.index)
            .map_err(|_| "unbound GPU GDN layer")?;
        self.check_input(x)?;
        if !self.frontier.admits(pos, slot) {
            return Err(format!(
                "GDN layer {index} (slot {slot}) requested at {pos}, committed {}, staged {}",
                self.frontier.pos, self.frontier.staged,
            ));
        }
        let staged = self.frontier.staged;
        let y = self.stage_at(slot, index, pos, staged, x)?;
        self.frontier.staged += 1;
        self.stats.prepared_layers += 1;
        Ok(y)
    }

    /// Arms the eval-private prompt cursors on a fresh session.
    ///
    /// Prompt prefill stages each layer's own positions, so it needs one cursor
    /// per layer instead of the ordered scalar frontier. The modes are mutually
    /// exclusive: this refuses a session that already staged or published a
    /// token and arms at most once, so a caller cannot mix the two publication
    /// schemes. `prepare`/`ready`/`commit` stay closed once it returns `Ok`.
    pub(crate) fn begin_prefill(&mut self) -> Result<(), String> {
        self.live()?;
        if self.prefill.is_some() {
            return Err("GDN prompt prefill is already armed".into());
        }
        if self.frontier.pos != 0 || self.frontier.staged != 0 {
            return Err(format!(
                "GDN prompt prefill requires a fresh session, committed {}, staged {}",
                self.frontier.pos, self.frontier.staged,
            ));
        }
        self.prefill = Some(Prefill::new(self.layers.len()));
        Ok(())
    }

    /// Stages `pos` into layer `index` under the private prompt cursors.
    ///
    /// Only that layer's cursor moves, and only after its stage succeeded, so a
    /// layer may run any number of positions ahead of the schedule's slowest
    /// layer. A refused operand changes nothing on the card or in a cursor, so
    /// the same `pos` is the one a caller may retry; a device failure retires
    /// the context and this method then refuses every later call.
    pub(crate) fn prepare_prefill(
        &mut self,
        pos: usize,
        index: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        self.live()?;
        let prefill = self
            .prefill
            .as_ref()
            .ok_or("GDN prompt prefill is not armed")?;
        let slot = self
            .layers
            .binary_search_by_key(&index, |l| l.index)
            .map_err(|_| "unbound GPU GDN layer")?;
        self.check_input(x)?;
        if !prefill.admits(slot, pos) {
            return Err(format!(
                "GDN layer {index} (slot {slot}) requested at {pos} while {} is its prompt position",
                prefill.open(slot),
            ));
        }
        let y = self.stage_at(slot, index, pos, pos, x)?;
        self.prefill
            .as_mut()
            .expect("an armed prefill stage")
            .advance(slot, pos);
        self.stats.prepared_layers += 1;
        Ok(y)
    }

    /// Whether every managed layer staged the tokens before the exclusive
    /// `pos` under the private prompt cursors.
    pub(crate) fn prefill_ready(&self, pos: usize) -> bool {
        self.live().is_ok()
            && self
                .prefill
                .as_ref()
                .is_some_and(|prefill| prefill.reached(pos))
    }

    /// Adopt the settled prompt bank at the next scalar position. Chunk
    /// settlement already fenced the state writes; parity is keyed by position.
    pub(crate) fn promote_prefill(&mut self, end: usize) -> Result<(), String> {
        if !end
            .checked_sub(1)
            .is_some_and(|last| self.prefill_ready(last))
            || self.frontier.pos != 0
            || self.frontier.staged != 0
        {
            return Err("cannot promote an unsettled GDN prompt".into());
        }
        self.frontier.pos = end;
        self.prefill = None;
        Ok(())
    }

    pub(crate) fn ready(&self, pos: usize) -> bool {
        self.live().is_ok()
            && self.prefill.is_none()
            && self.frontier.complete(pos, self.layers.len())
    }

    pub(crate) fn commit(&mut self, pos: usize) {
        assert!(
            self.prefill.is_none(),
            "GDN commit of token {pos} while prompt prefill is armed"
        );
        assert!(self.ready(pos));
        self.frontier.pos += 1;
        self.frontier.staged = 0;
    }

    /// The exclusive bound every managed layer published: the scalar frontier's
    /// position, or under prompt prefill the prefix the slowest cursor reached.
    pub(crate) fn committed(&self) -> usize {
        match &self.prefill {
            Some(prefill) => prefill.committed(),
            None => self.frontier.pos,
        }
    }
    pub(crate) fn stats(&self) -> GdnStats {
        self.stats
    }

    /// Refuses a session whose context this owner already retired.
    fn live(&self) -> Result<(), String> {
        match &self.mixer {
            Some(mixer) if mixer.is_live() => Ok(()),
            Some(_) => Err("GDN eval shares a poisoned mixer context".into()),
            None => Err("GDN eval device retired".into()),
        }
    }

    /// Refuses an input row this layer cannot consume.
    fn check_input(&self, x: &[f32]) -> Result<(), String> {
        if x.len() != INPUT {
            return Err(format!(
                "expected {INPUT} GDN input values, got {}",
                x.len()
            ));
        }
        if !x.iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU GDN input".into());
        }
        Ok(())
    }

    /// Runs one layer's stage math at `pos` and retires the session on a device
    /// failure, which is why every caller may only advance a cursor afterwards.
    fn stage_at(
        &mut self,
        slot: usize,
        index: usize,
        pos: usize,
        staged: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let layer = self.layers[slot];
        let d = self.driver;
        // SAFETY: the layer and scratch are this context's live, disjoint spans. One call at a time.
        let last = slot + 1 == self.layers.len();
        let result = unsafe {
            scoped(&d, self.context, || {
                let y = self.stage(layer, pos, x)?;
                if last && pos == 0 {
                    self.stats.free_bytes = self.stats.free_bytes.min(free_bytes(&d)?);
                    if self.stats.free_bytes < HEADROOM {
                        return Err("GPU GDN warm session would leave less than 1 GiB free".into());
                    }
                }
                Ok(y)
            })
        };
        match result {
            Ok(y) => Ok(y),
            Err(error) => {
                let error = format!(
                    "{error}; GDN position {pos}, layer {index}, staged {staged}, decoded layers {}, launches {}",
                    self.stats.prepared_layers, self.stats.launches,
                );
                Err(self.fail(error))
            }
        }
    }

    /// SAFETY: current context owns the layer, scratch and function entries;
    /// layer.bank[pos % 2] is initialized and the other bank is private.
    unsafe fn stage(&mut self, layer: Layer, pos: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let s = self.scratch;
        let d = self.driver;
        let out = layer.weights[4];
        let mut packet = vec![0.0f32; PACKET];
        packet[..INPUT].copy_from_slice(x);
        // SAFETY: the input and zeroed status pad are contiguous in scratch;
        // each entry still consumes only its own fixed extent.
        unsafe {
            check(
                (d.memcpy_h_to_d)(s.x, packet.as_ptr().cast(), PACKET * 4),
                "GDN stage input and clear status",
            )?;
            self.stats.h2d_bytes += (PACKET * 4) as u64;
            self.project_inputs(layer)?;
            self.recurrence_at(layer, pos)?;
            self.project_out(out)?;
            self.read_successor(&mut packet)?;
            self.stats.d2h_bytes += (PACKET * 4) as u64;
            packet.copy_within(STATUS_PAD.., 0);
            packet.truncate(INPUT);
            Ok(packet)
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
            ] {
                self.project(entry, w, input, y, width, rows)?;
            }
            if let Some(entry) = self.f32_pair {
                self.launch_raw(
                    entry,
                    2 * HEADS,
                    32,
                    &mut [
                        alpha,
                        beta,
                        s.x,
                        s.alpha,
                        s.beta,
                        INPUT as u64,
                        HEADS as u64,
                    ],
                    "GDN alpha/beta projection pair",
                )?;
            } else {
                self.project(Entry::ProjectF32, alpha, s.x, s.alpha, INPUT, HEADS)?;
                self.project(Entry::ProjectF32, beta, s.x, s.beta, INPUT, HEADS)?;
            }
        }
        Ok(())
    }

    /// The qualification fixture's entry: it seeds the scalar frontier and
    /// replays that position's recurrence.
    ///
    /// SAFETY: as `recurrence_at`.
    #[cfg(test)]
    unsafe fn recurrence(&mut self, layer: Layer) -> Result<(), String> {
        let pos = self.frontier.pos;
        // SAFETY: the fixture provides the current context and live banks.
        unsafe { self.recurrence_at(layer, pos) }
    }

    /// SAFETY: current context with projected scratch and live source/dest banks
    /// for `pos`, the token this call stages.
    unsafe fn recurrence_at(&mut self, layer: Layer, pos: usize) -> Result<(), String> {
        // SAFETY: the per-token path stages every operand in one scratch.
        unsafe { self.stateful_at(layer, pos, Operands::scratch(self.scratch)) }
    }

    /// One position's stateful part: convolution with the successor history, the
    /// qk norm, the delta rule and the closing norm.
    ///
    /// The per-token path stages these operands in one scratch and a chunk
    /// stages one row per position, so the sequence and its order live here.
    ///
    /// SAFETY: current context with `operands` live, and the layer's committed
    /// and private banks for `pos`, the position this call stages.
    unsafe fn stateful_at(
        &mut self,
        layer: Layer,
        pos: usize,
        operands: Operands,
    ) -> Result<(), String> {
        let [_, _, _, _, _, dt, a, conv, norm] = layer.weights;
        let source = layer.bank[pos % 2];
        let dest = layer.bank[1 - pos % 2];
        let eps = u64::from(self.eps.to_bits());
        // SAFETY: all pointers are live, with oldest-first history at the tail of each bank.
        unsafe {
            let history = source + (MATRIX * 4) as u64;
            let next_history = dest + (MATRIX * 4) as u64;
            if let Some(function) = self.conv_l2 {
                self.launch_raw(
                    function,
                    80,
                    128,
                    &mut [
                        operands.qkv,
                        history,
                        conv,
                        next_history,
                        operands.activated,
                        eps,
                        operands.status,
                    ],
                    "GDN conv and L2",
                )?;
            } else {
                self.launch(
                    Entry::Conv,
                    80,
                    128,
                    &mut [
                        operands.qkv,
                        history,
                        conv,
                        next_history,
                        operands.activated,
                        operands.status,
                    ],
                )?;
                self.launch(
                    Entry::L2,
                    32,
                    128,
                    &mut [operands.activated, eps, operands.status],
                )?;
            }
            self.launch(
                Entry::Delta,
                HEADS,
                WIDTH,
                &mut [
                    operands.activated,
                    operands.alpha,
                    operands.beta,
                    dt,
                    a,
                    source,
                    dest,
                    operands.readout,
                    operands.status,
                ],
            )?;
            self.launch(
                Entry::Gate,
                HEADS,
                WIDTH,
                &mut [
                    operands.readout,
                    operands.z,
                    norm,
                    eps,
                    operands.gated,
                    operands.status,
                ],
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
    unsafe fn read_successor(&self, packet: &mut [f32]) -> Result<(), String> {
        assert_eq!(packet.len(), PACKET);
        let s = self.scratch;
        let d = &self.driver;
        // SAFETY: Scratch::new places the status pad directly before output.
        // Both remain in bounds, and the context is settled before readback.
        unsafe {
            check((d.ctx_synchronize)(), "GDN finish layer")?;
            check(
                (d.memcpy_d_to_h)(packet.as_mut_ptr().cast(), s.bad, PACKET * 4),
                "GDN read output and status",
            )?;
        }
        let bad = packet[0].to_bits();
        if bad != 0 {
            return Err(format!("GPU GDN numeric error ({bad:#x})"));
        }
        if !packet[STATUS_PAD..].iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU GDN projection".into());
        }
        Ok(())
    }

    #[cfg(test)]
    unsafe fn settle(&self, y: &mut [f32]) -> Result<(), String> {
        let mut packet = [0.0; PACKET];
        // SAFETY: the test witness queues the same GDN write beforehand.
        unsafe { self.read_successor(&mut packet)? };
        y.copy_from_slice(&packet[STATUS_PAD..]);
        Ok(())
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
        let (rows_per_block, threads) = match entry {
            Entry::ProjectK | Entry::Project8 => self.quantized_geometry,
            _ => (8, 256),
        };
        // SAFETY: projections consume three device pointers followed by two u32s.
        unsafe {
            self.launch(
                entry,
                rows.div_ceil(rows_per_block),
                threads,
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
        // SAFETY: this fixed entry determines the parameter ABI and extent.
        unsafe {
            self.launch_raw(
                self.functions[entry as usize],
                grid,
                block,
                arguments,
                SYMBOLS[entry as usize].to_str().unwrap(),
            )
        }
    }

    /// SAFETY: the function, parameter types, grid and live spans must match.
    unsafe fn launch_raw<const N: usize>(
        &mut self,
        function: CUfunction,
        grid: usize,
        block: usize,
        arguments: &mut [u64; N],
        name: &str,
    ) -> Result<(), String> {
        // SAFETY: a one-dimensional entry, as declared by its own geometry.
        unsafe { self.launch_2d(function, (grid, 1), block, arguments, name) }
    }

    /// SAFETY: the function, parameter types, 2D grid and live spans must match.
    unsafe fn launch_2d<const N: usize>(
        &mut self,
        function: CUfunction,
        grid: (usize, usize),
        block: usize,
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
                    function,
                    grid.0 as u32,
                    grid.1 as u32,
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
            name,
        )?;
        self.stats.launches += 1;
        Ok(())
    }

    /// A healthy close hands the lease back without marking the context.
    pub(crate) fn close(mut self) -> Result<(), String> {
        self.release()
    }

    /// A failed step leaves the shared context's state unknown, so mark it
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

impl Drop for GdnDevice {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// SAFETY: the loaded module is live in the current context and the caller
/// uses the subwarp block geometry only after a complete pair is present.
unsafe fn subwarp_entries(
    d: &Driver,
    module: CUmodule,
) -> Result<Option<([CUfunction; 2], usize)>, String> {
    // Each symbol pair binds its own CTA geometry. v4 retains the v3
    // prefetch windows but covers 16 rows rather than 32.
    const CUTS: [([&CStr; 2], usize); 3] = [
        ([c"daflash_gdn_proj_q6k_v4", c"daflash_gdn_proj_q8_v4"], 16),
        ([c"daflash_gdn_proj_q6k_v3", c"daflash_gdn_proj_q8_v3"], 32),
        ([c"daflash_gdn_proj_q6k_v2", c"daflash_gdn_proj_q8_v2"], 32),
    ];
    for (names, rows) in CUTS {
        let mut entries = [ptr::null_mut(); 2];
        let mut found = 0;
        for (slot, name) in entries.iter_mut().zip(names) {
            // SAFETY: the output slot and the selected symbol name are valid.
            let status = unsafe { (d.module_get_function)(slot, module, name.as_ptr()) };
            if status != 500 {
                // CUDA_ERROR_NOT_FOUND for an image that predates that cut.
                check(status, name.to_str().unwrap())?;
                if slot.is_null() {
                    return Err("null subwarp GDN projection".into());
                }
                found += 1;
            }
        }
        match found {
            0 => continue,
            2 => return Ok(Some((entries, rows))),
            _ => return Err("incomplete GDN subwarp projection pair".into()),
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_advances_one_layer_at_a_time() {
        let mut prefill = Prefill::new(3);
        assert!(!prefill.reached(0));
        assert_eq!(prefill.committed(), 0);
        // The middle layer may run ahead; the others keep their own cursors.
        for pos in 0..2 {
            assert!(prefill.admits(1, pos));
            prefill.advance(1, pos);
            assert!(!prefill.reached(pos));
            assert_eq!(prefill.committed(), 0);
        }
        prefill.advance(0, 0);
        // The last layer still owes token zero, so nothing is published yet.
        assert_eq!(prefill.committed(), 0);
        // Token zero is never reported ready while the middle layer sits past it.
        assert!(!prefill.reached(0));
        prefill.advance(2, 0);
        assert_eq!(prefill.committed(), 1);
        assert!(!prefill.reached(0) && !prefill.reached(1) && !prefill.reached(2));
        assert_eq!(prefill.open(1), 2);
    }

    #[test]
    fn prefill_admits_only_its_own_cursor() {
        let mut prefill = Prefill::new(2);
        // Neither a skipped position nor a position another layer owes.
        assert!(!prefill.admits(0, 1));
        assert!(prefill.admits(0, 0));
        prefill.advance(0, 0);
        // A staged position is not writable again and cannot be rewound.
        assert!(!prefill.admits(0, 0));
        assert!(prefill.admits(0, 1));
        // A slot this prefill does not serve admits nothing.
        assert!(!prefill.admits(2, 0));
        assert!(!Prefill::default().admits(0, 0));
    }

    #[test]
    fn prefill_stays_unreached_until_every_layer_moves() {
        let mut prefill = Prefill::new(1);
        prefill.advance(0, 0);
        assert!(prefill.reached(0) && !prefill.reached(1));
        // An empty prefill is never reached: a session serves some layer.
        assert!(!Prefill::default().reached(0));
        assert_eq!(Prefill::default().committed(), 0);
    }

    #[test]
    fn prefill_publishes_the_slowest_cursor() {
        let mut prefill = Prefill::new(2);
        for pos in 0..3 {
            prefill.advance(0, pos);
        }
        prefill.advance(1, 0);
        assert_eq!(prefill.committed(), 1);
        // The leading layer is past every token the slow one has not reached.
        assert!(!prefill.reached(0));
        prefill.advance(1, 1);
        prefill.advance(1, 2);
        assert_eq!(prefill.committed(), 3);
        assert!(prefill.reached(2));
        assert!(!prefill.reached(1) && !prefill.reached(3));
    }
}

#[cfg(test)]
#[path = "gdn_qualification.rs"]
mod qualification;
