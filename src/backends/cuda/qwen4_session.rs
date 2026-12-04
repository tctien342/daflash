//! MOD-05: the two-card Qwen4 decode session — one owner of the resident split, the two
//! contexts' streams and the state a token touches.
//!
//! [`Qwen4Session::open`] streams and verifies pinned split 1 once ([`Qwen4Upload::load`]),
//! derives the pack's checked geometry and the plan from that same residency
//! (`model::inspect`, then [`Qwen4Plan::check`] at the cut the uploader actually placed), and
//! binds the three images into those two contexts. Every allocation is made here, from the
//! plan's own byte laws: one state bank per card for its layer run, one working set per card,
//! one zeroed status word the state entries raise, and the one pinned host span the
//! hyper-connection row set crosses the split in.
//!
//! Ownership is deliberately narrow. The upload owns the contexts and the resident weights;
//! this session borrows them and is their only operator. Splitting the launch bodies out
//! keeps each file to one question: [`state_launch`] orders one layer's mixer inside
//! `qwen4_state.cu`'s entries, [`tail_launch`] orders the arithmetic one decode step needs
//! around it, and this file decides what runs where, in which order, and what a token may
//! publish. Nothing here is portable, batching or serving: the caller is the eval's own
//! decode loop.
//!
//! A step is all or nothing. A failed launch, a non-zero status word and a non-finite
//! vocabulary row each retire the session — both contexts are poisoned, so a sibling device
//! on the same context sees it too — and the token cursor does not advance, so the next step
//! is refused instead of running on a half-written bank. Only a step whose whole vocabulary
//! row is finite commits its token.

#[path = "qwen4_cuda_state_launch.rs"]
mod state_launch;
#[path = "qwen4_tail.rs"]
mod tail_launch;

use super::CUdeviceptr;
use super::{
    CUcontext, Driver, Failure, MixerContext, check, qwen4_upload::Qwen4Upload, reserve, scoped,
};
use crate::{
    kernels,
    loader::ple_io::{Choice, PleReader},
    manifest::DType,
    model::{self, Qwen4Config},
    qwen4_plan::{Card as CardPlan, Qwen4Plan},
};
use libc::{c_int, c_uint, c_void};
use std::{cell::Cell, ffi::CString, fs::File, mem, path::Path, ptr, rc::Rc, time::Instant};

/// The width of one residual stream, and of every layer projection's input.
pub(crate) const HIDDEN: usize = 2_048;
/// Hyper-connection streams: the residual row set is `STREAMS` copies of `HIDDEN`.
pub(crate) const STREAMS: usize = 4;
/// The whole row set: one grouped norm, one gated mix and one conv history wide.
pub(crate) const WIDE: usize = HIDDEN * STREAMS;
/// The hyper-connection low rank and the injection weights that follow it in one row.
pub(crate) const RANK: usize = 256;
pub(crate) const INJECT: usize = 4;
/// Routed experts, the ranks one token selects, and one expert's width.
pub(crate) const EXPERTS: usize = 256;
pub(crate) const SELECTED: usize = 8;
pub(crate) const EXPERT_WIDTH: usize = 512;
/// One routed group record: the expert id and four activation slots.
pub(crate) const GROUP_WORDS: usize = 5;
/// PLE rows one token gathers from split 2, and the history each channel keeps.
pub(crate) const PLE_HEADS: usize = 16;
pub(crate) const PLE_HISTORY: usize = 9;

/// `CU_MEMHOSTALLOC_PORTABLE`: the one host span is read by both cards' contexts.
const PORTABLE: c_uint = 1;
/// Dense projection geometry, `qwen4_projection.cu`'s declared launch.
const PROJECTION_BLOCK: u32 = 128;
const PROJECTION_ROWS: u32 = 4;
/// Free device bytes a card keeps after this session's own allocations, so a working set
/// that does not fit before any launch is refused rather than failing mid-token.
const WORKING_RESERVE: usize = 256 << 20;
/// One layer's bank is a whole number of 256-byte tensor offsets' worth of alignment.
const BANK_ALIGN: usize = 256;

/// Split 2, the native PLE table: the sibling of the pinned split 1 (`docs/qwen4.md`).
const SPLIT2_BYTES: u64 = 11_520_258_240;
const SPLIT2_SHA256: &str = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4";

/// The images in the order [`Qwen4Session::open`] takes them.
pub(crate) const IMAGES: usize = 3;

/// The entries `qwen4_state.cu` must serve, in the order a layer launches them.
pub(crate) const STATE_ENTRIES: [&std::ffi::CStr; 8] = [
    c"daflash_qwen4_gdn_conv_l2_v1",
    c"daflash_qwen4_gdn_delta_v1",
    c"daflash_qwen4_gdn_norm_gate_v1",
    c"daflash_qwen4_qsa_rms_norm_v1",
    c"daflash_qwen4_qsa_rope_v1",
    c"daflash_qwen4_qsa_append_v1",
    c"daflash_qwen4_qsa_attn_v1",
    c"daflash_qwen4_qsa_gate_v1",
];

/// `STATE_ENTRIES` positions, so a launch names its entry instead of counting one.
#[derive(Clone, Copy)]
pub(crate) enum State {
    GdnConvL2,
    GdnDelta,
    GdnNormGate,
    QsaRmsNorm,
    QsaRope,
    QsaAppend,
    QsaAttn,
    QsaGate,
}

impl State {
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

/// The entries the tail image must serve.
pub(crate) const TAIL_ENTRIES: [&std::ffi::CStr; 15] = [
    c"daflash_qwen4_hc_norm_v1",
    c"daflash_qwen4_hc_seed_v1",
    c"daflash_qwen4_hc_lo_v1",
    c"daflash_qwen4_hc_mix_v1",
    c"daflash_qwen4_hc_scatter_v1",
    c"daflash_qwen4_embed_iq4nl_v1",
    c"daflash_qwen4_router_f32_v1",
    c"daflash_qwen4_router_top8_v1",
    c"daflash_qwen4_route_groups_v1",
    c"daflash_qwen4_shared_gate_v1",
    c"daflash_qwen4_swiglu_512_v1",
    c"daflash_qwen4_moe_fold_v1",
    c"daflash_qwen4_ple_gate_v1",
    c"daflash_qwen4_ple_gated_v1",
    c"daflash_qwen4_ple_conv_v1",
];

/// `TAIL_ENTRIES` positions.
#[derive(Clone, Copy)]
pub(crate) enum Tail {
    HcNorm,
    HcSeed,
    HcLo,
    HcMix,
    HcScatter,
    EmbedIq4nl,
    RouterF32,
    RouterTop8,
    RouteGroups,
    SharedGate,
    Swiglu512,
    MoeFold,
    PleGate,
    PleGated,
    PleConv,
}

impl Tail {
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

/// Every projection this session launches: the dense entry of each stored dtype and the
/// three routed entries (`qwen4_projection.cu`, M1 image `c2e8b36`).
pub(crate) const PROJECTION_ENTRIES: [&std::ffi::CStr; 8] = [
    c"daflash_qwen4_q4_k_mmvq_v1",
    c"daflash_qwen4_q5_k_mmvq_v1",
    c"daflash_qwen4_q6_k_mmvq_v1",
    c"daflash_qwen4_q8_0_mmvq_v1",
    c"daflash_qwen4_bf16_mmvq_v1",
    c"daflash_qwen4_q4_k_routed_v1",
    c"daflash_qwen4_q5_k_routed_v1",
    c"daflash_qwen4_q6_k_routed_v1",
];

/// `PROJECTION_ENTRIES` positions.
#[derive(Clone, Copy)]
pub(crate) enum Projection {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Bf16,
    Q4KRouted,
    Q5KRouted,
    Q6KRouted,
}

impl Projection {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// The dense entry of one stored dtype, or `None` for a dtype no dense entry reads.
    pub(crate) fn dense(dtype: DType) -> Option<Self> {
        Some(match dtype {
            DType::Q4K => Self::Q4K,
            DType::Q5K => Self::Q5K,
            DType::Q6K => Self::Q6K,
            DType::Q8_0 => Self::Q8_0,
            DType::BF16 => Self::Bf16,
            _ => return None,
        })
    }

    /// The routed entry of one stored dtype, or `None` for a dtype no routed entry reads.
    pub(crate) fn routed(dtype: DType) -> Option<Self> {
        Some(match dtype {
            DType::Q4K => Self::Q4KRouted,
            DType::Q5K => Self::Q5KRouted,
            DType::Q6K => Self::Q6KRouted,
            _ => return None,
        })
    }
}

/// Counters the eval prints beside its own timeline; no throughput claim is derived here.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Stats {
    pub(crate) tokens: u64,
    pub(crate) launches: u64,
    pub(crate) state_bytes: u64,
    /// Bytes a token moves through the host handoff span: one card's whole row set out, the
    /// other's in.
    pub(crate) handoff_bytes: u64,
    pub(crate) ple_rows: u64,
    pub(crate) ple_bytes: u64,
}

/// One card's working set: the operands the mixer and the tail entries read and write. They
/// live in one allocation per card, carved in this order; a launch reads only its own.
#[derive(Clone, Copy)]
pub(crate) struct Spans {
    // The mixer, as `qwen4_state.cu` and the state launch order name it.
    pub(crate) qkv_gate: CUdeviceptr,
    pub(crate) beta_alpha: CUdeviceptr,
    pub(crate) activated: CUdeviceptr,
    pub(crate) readout: CUdeviceptr,
    pub(crate) gated: CUdeviceptr,
    pub(crate) norm: CUdeviceptr,
    pub(crate) q_gate: CUdeviceptr,
    pub(crate) q: CUdeviceptr,
    pub(crate) key: CUdeviceptr,
    pub(crate) value: CUdeviceptr,
    pub(crate) context: CUdeviceptr,
    pub(crate) cells: CUdeviceptr,
    // The token's residual row set and one half of its hyper-connection read.
    pub(crate) residual: CUdeviceptr,
    pub(crate) xn: CUdeviceptr,
    pub(crate) down_inject: CUdeviceptr,
    pub(crate) lo: CUdeviceptr,
    pub(crate) gate: CUdeviceptr,
    pub(crate) scatter: CUdeviceptr,
    pub(crate) mixed: CUdeviceptr,
    pub(crate) block_out: CUdeviceptr,
    pub(crate) embedding: CUdeviceptr,
    // The routed block.
    pub(crate) router: CUdeviceptr,
    pub(crate) ids: CUdeviceptr,
    pub(crate) weights: CUdeviceptr,
    pub(crate) groups: CUdeviceptr,
    pub(crate) expert_gate: CUdeviceptr,
    pub(crate) expert_up: CUdeviceptr,
    pub(crate) expert_hidden: CUdeviceptr,
    pub(crate) parts: CUdeviceptr,
    pub(crate) shared: CUdeviceptr,
    pub(crate) shared_scale: CUdeviceptr,
    pub(crate) shared_gate: CUdeviceptr,
    pub(crate) shared_up: CUdeviceptr,
    pub(crate) shared_hidden: CUdeviceptr,
    // The vocabulary row.
    pub(crate) vocab: CUdeviceptr,
    // The PLE block one token writes at layer 1.
    pub(crate) ple_emb: CUdeviceptr,
    pub(crate) ple_key: CUdeviceptr,
    pub(crate) ple_query: CUdeviceptr,
    pub(crate) ple_gate: CUdeviceptr,
    pub(crate) ple_value: CUdeviceptr,
    pub(crate) ple_gated: CUdeviceptr,
    pub(crate) ple_norm: CUdeviceptr,
    pub(crate) ple_history: CUdeviceptr,
    pub(crate) bytes: usize,
}

impl Spans {
    /// The spans of one card, carved from `base` in this struct's field order. Every span is
    /// `f32`, `u32` or `i32` wide, so one four-byte law covers the set.
    fn new(base: CUdeviceptr, config: &Qwen4Config, tokens: usize) -> Self {
        let mut at = 0usize;
        let mut take = |values: usize| {
            let span = base + at as CUdeviceptr;
            at += (values * 4).next_multiple_of(256);
            span
        };
        let (gdn, qsa) = (&config.gdn, &config.qsa);
        let qsa_q = (qsa.head_count * qsa.key_width) as usize;
        let qsa_kv = (qsa.kv_head_count * qsa.key_width) as usize;
        let value_heads = (gdn.inner_size / gdn.state_size.max(1)) as usize;
        Self {
            qkv_gate: take((gdn.conv_width + gdn.inner_size) as usize),
            beta_alpha: take(2 * value_heads),
            activated: take(gdn.conv_width as usize),
            readout: take(gdn.inner_size as usize),
            gated: take(gdn.inner_size as usize),
            norm: take(qsa.key_width as usize),
            q_gate: take(2 * qsa_q),
            q: take(qsa_q),
            key: take(qsa_kv),
            value: take(qsa_kv),
            context: take(qsa_q),
            cells: take(tokens),
            residual: take(WIDE),
            xn: take(WIDE),
            down_inject: take(RANK + INJECT),
            lo: take(RANK),
            gate: take(WIDE),
            scatter: take(STREAMS),
            mixed: take(HIDDEN),
            block_out: take(HIDDEN),
            embedding: take(HIDDEN),
            router: take(EXPERTS),
            ids: take(SELECTED),
            weights: take(SELECTED),
            groups: take(GROUP_WORDS * SELECTED),
            expert_gate: take(EXPERT_WIDTH * SELECTED),
            expert_up: take(EXPERT_WIDTH * SELECTED),
            expert_hidden: take(EXPERT_WIDTH * SELECTED),
            parts: take(HIDDEN * SELECTED),
            shared: take(HIDDEN),
            shared_scale: take(1),
            shared_gate: take(EXPERT_WIDTH),
            shared_up: take(EXPERT_WIDTH),
            shared_hidden: take(EXPERT_WIDTH),
            vocab: take(config.vocab_size as usize),
            ple_emb: take(HIDDEN),
            ple_key: take(WIDE),
            ple_query: take(WIDE),
            ple_gate: take(STREAMS),
            ple_value: take(HIDDEN),
            ple_gated: take(WIDE),
            ple_norm: take(WIDE),
            ple_history: take(WIDE * PLE_HISTORY),
            bytes: at,
        }
    }
}

/// One card: the upload's context, its stream, its images' entries and the state a token
/// reads on this side of the split.
pub(crate) struct Card {
    pub(crate) card: usize,
    pub(crate) plan: CardPlan,
    mixer: Rc<MixerContext>,
    context: CUcontext,
    driver: Driver,
    stream: *mut c_void,
    pub(crate) state: Bindings<8>,
    pub(crate) tail: Bindings<15>,
    pub(crate) projection: Bindings<8>,
    /// The run's whole device state: one allocation, one span per layer, in block order.
    bank: CUdeviceptr,
    /// Where each of this card's layers starts in `bank`, in block order.
    offsets: Vec<Slot>,
    /// The card's working set, one allocation.
    scratch: CUdeviceptr,
    pub(crate) spans: Spans,
    /// The sticky status word every state entry raises: cleared once at open, read at the
    /// card's own synchronous boundary, never cleared again.
    pub(crate) bad: CUdeviceptr,
    launches: Cell<u64>,
    /// Whether this card's stream settled, so its spans may be freed at retirement. A card
    /// that could not drain leaves them to its context's teardown instead.
    drained: Cell<bool>,
    /// The pack's RMS epsilon and RoPE base, which every layer launch carries.
    pub(crate) eps: f32,
    pub(crate) rope_base: f32,
    /// The vocabulary width the head writes.
    pub(crate) vocab: u32,
    /// The layers this card owns, which is its plan's run.
    pub(crate) first: usize,
    pub(crate) end: usize,
}

/// One card's allocations, built inside its context and then published as a [`Card`].
struct Opened {
    stream: *mut c_void,
    state: Bindings<8>,
    tail: Bindings<15>,
    projection: Bindings<8>,
    bank: CUdeviceptr,
    offsets: Vec<Slot>,
    scratch: CUdeviceptr,
    spans: Spans,
    bad: CUdeviceptr,
}

/// One layer's span inside its card's bank.
#[derive(Clone, Copy)]
struct Slot {
    layer: usize,
    at: CUdeviceptr,
    bytes: usize,
}

/// One residency: the loaded split, the plan it was checked against, and the two cards.
pub(crate) struct Qwen4Session {
    // Declaration order is drop order: the cards release their spans and streams while the
    // upload still owns the contexts they live in.
    cards: Vec<Card>,
    upload: Qwen4Upload,
    config: Qwen4Config,
    plan: Qwen4Plan,
    ple: PleReader,
    /// The one host span a token crosses the split in: the complete row set, both ways.
    pinned: *mut c_void,
    pinned_bytes: usize,
    /// The two tokens before the cursor, newest first, for the PLE n-gram rows.
    previous: [u32; 2],
    /// One token's 16 PLE rows as they come off the disk, and as they reach the device. The
    /// device copy is queued from `ple_pinned`, which no step reuses before its stream
    /// settles.
    ple_rows: Vec<u8>,
    ple_values: Vec<f32>,
    ple_pinned: *mut c_void,
    /// The vocabulary row the last committed token produced.
    logits: Vec<f32>,
    /// The token cursor: committed positions, advanced only by a finite logits row.
    pos: u32,
    stats: Stats,
    /// Why the session refused to run again, once it did.
    poisoned: Option<String>,
}

/// The resolved entries of one image, kept beside the module that owns them.
#[derive(Clone, Copy)]
pub(crate) struct Bindings<const N: usize> {
    entries: [CUfunction; N],
}

impl<const N: usize> Bindings<N> {
    /// Resolve every entry the session launches, so an image that does not serve one is
    /// named at open instead of at a token's first layer.
    ///
    /// Safety: the image is loaded in the current context, which outlives these entries.
    unsafe fn bind(
        driver: &Driver,
        image: CUmodule,
        names: &[&std::ffi::CStr; N],
    ) -> Result<Self, String> {
        let mut entries = [ptr::null_mut(); N];
        for (slot, name) in entries.iter_mut().zip(names) {
            let mut function: CUfunction = ptr::null_mut();
            // Safety: the module is live in this context and the name is the image's own.
            check(
                unsafe { (driver.module_get_function)(&mut function, image, name.as_ptr()) },
                &format!("bind {}", name.to_string_lossy()),
            )?;
            if function.is_null() {
                return Err(format!("{} resolved to no entry", name.to_string_lossy()));
            }
            *slot = function;
        }
        Ok(Self { entries })
    }

    /// One entry by its index in the table this binding was made from.
    pub(crate) fn get(&self, index: usize) -> CUfunction {
        self.entries[index]
    }
}

pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;

/// Load one image into the current context.
///
/// Safety: a context this thread owns is current.
unsafe fn image(driver: &Driver, path: &Path, what: &str) -> Result<CUmodule, String> {
    let name = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| format!("{what} image path contains a NUL byte"))?;
    let mut module: CUmodule = ptr::null_mut();
    // Safety: the path is NUL terminated and the context is current.
    check(
        unsafe { (driver.module_load)(&mut module, name.as_ptr()) },
        &format!("load {what} image {}", path.display()),
    )?;
    if module.is_null() {
        return Err(format!("{what} image {} loaded nothing", path.display()));
    }
    Ok(module)
}

/// Submits one entry with the slots its signature declares, on `stream`.
///
/// The slots are packed one `u64` each and handed over as a pointer array: a `f32`, a `u32`
/// and a pointer all read the low word(s) of their slot, which is the encoding the caller
/// that built the slice already used.
///
/// Safety: `function` came from a module in the current context, every slot is that entry's
/// own argument in its own order, and `grid`/`block` are the geometry that entry declares.
pub(crate) unsafe fn submit(
    driver: &Driver,
    stream: *mut c_void,
    function: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    slots: &[u64],
) -> Result<(), String> {
    const MAX: usize = 12;
    if slots.len() > MAX {
        return Err(format!(
            "a launch takes at most {MAX} slots, this one declares {}",
            slots.len()
        ));
    }
    let mut values = [0u64; MAX];
    values[..slots.len()].copy_from_slice(slots);
    let mut parameters = [ptr::null_mut(); MAX];
    for (slot, parameter) in values[..slots.len()].iter_mut().zip(parameters.iter_mut()) {
        *parameter = ptr::from_mut(slot).cast();
    }
    // Safety: the entry, its declared geometry, one live slot per argument and a null
    // extended-parameter list match the entry's own signature.
    check(
        unsafe {
            (driver.launch_kernel)(
                function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                parameters.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        "launch",
    )
}

impl Card {
    /// Bind one card: its stream, its three images' entries, its layer bank, its working set
    /// and its status word, all inside the upload's context for that card.
    fn open(
        upload: &Qwen4Upload,
        plan: &Qwen4Plan,
        planned: &CardPlan,
        images: [&Path; IMAGES],
        config: &Qwen4Config,
    ) -> Result<Self, String> {
        let mixer = upload
            .context(planned.card)
            .ok_or_else(|| format!("split 1 holds no context for card {}", planned.card))?;
        let driver = mixer.driver();
        let context = mixer.raw();
        // Safety: this thread holds the upload's context for this card and no context is
        // current on it, which the open re-establishes and restores.
        let opened = unsafe {
            scoped(&driver, context, || {
                Opened::allocate(&driver, plan, planned, images, config)
            })
        }
        .map_err(|error| format!("card {}: {error}", planned.card))?;
        Ok(Self {
            card: planned.card,
            plan: *planned,
            mixer: Rc::clone(mixer),
            context,
            driver,
            stream: opened.stream,
            state: opened.state,
            tail: opened.tail,
            projection: opened.projection,
            bank: opened.bank,
            offsets: opened.offsets,
            scratch: opened.scratch,
            spans: opened.spans,
            bad: opened.bad,
            launches: Cell::new(0),
            drained: Cell::new(false),
            eps: config.rms_epsilon as f32,
            rope_base: config.qsa.rope_base as f32,
            vocab: config.vocab_size as u32,
            first: planned.first,
            end: planned.end,
        })
    }

    /// This layer's bank span, and the byte count the plan sized for it.
    fn bank(&self, layer: usize) -> Result<(CUdeviceptr, usize), String> {
        self.offsets
            .iter()
            .find(|slot| slot.layer == layer)
            .map(|slot| (slot.at, slot.bytes))
            .ok_or_else(|| format!("card {} does not hold layer {layer}", self.card))
    }

    /// Wait for this card's stream and remember that nothing is queued on it any more, so its
    /// spans may be freed. A failed drain quarantines the card: its spans stay allocated and
    /// its context's own teardown reclaims them.
    pub(crate) fn drain(&self) -> Result<(), String> {
        // Safety: this card's context is this thread's lease and no sibling issues work on
        // this stream; a settle leaves the queue empty.
        unsafe { scoped(&self.driver, self.context, || settle(self)) }?;
        self.drained.set(true);
        Ok(())
    }

    /// Reject a driver status from one copy, naming what the copy was meant to move.
    pub(crate) fn check_copy(&self, status: c_int, what: &str) -> Result<(), String> {
        check(status, what)
    }

    /// One entry of the state image on this card's stream.
    ///
    /// Safety: the caller holds this card's context, every slot is a live span of this card
    /// and the geometry is the entry's own.
    pub(crate) unsafe fn launch_state(
        &self,
        entry: State,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        slots: &[u64],
    ) -> Result<(), String> {
        self.launches.set(self.launches.get() + 1);
        // Safety: this card's module, stream and spans, as the caller established.
        unsafe {
            submit(
                &self.driver,
                self.stream,
                self.state.get(entry.index()),
                grid,
                block,
                slots,
            )
        }
    }

    /// One entry of the tail image on this card's stream.
    ///
    /// Safety: as [`Card::launch_state`].
    pub(crate) unsafe fn launch_tail(
        &self,
        entry: Tail,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        slots: &[u64],
    ) -> Result<(), String> {
        self.launches.set(self.launches.get() + 1);
        // Safety: this card's module, stream and spans, as the caller established.
        unsafe {
            submit(
                &self.driver,
                self.stream,
                self.tail.get(entry.index()),
                grid,
                block,
                slots,
            )
        }
    }

    /// One dense projection of a resident tensor: `[k, m]` packed weights against an F32 row.
    ///
    /// Safety: `x` and `out` are live spans of this card and `name` is a tensor the upload
    /// placed on it.
    pub(crate) unsafe fn project(
        &self,
        upload: &Qwen4Upload,
        name: &str,
        x: CUdeviceptr,
        out: CUdeviceptr,
        k: u32,
        m: u32,
    ) -> Result<(), String> {
        let (weight, entry) = dense(upload, self.card, name, k, m)?;
        let function = self.projection.get(entry.index());
        self.launches.set(self.launches.get() + 1);
        // Safety: the resident plane and this card's spans, with the entry's declared grid.
        unsafe {
            submit(
                &self.driver,
                self.stream,
                function,
                (m.div_ceil(PROJECTION_ROWS), 1, 1),
                (PROJECTION_BLOCK, 1, 1),
                &[weight, x, out, u64::from(k), u64::from(m), 1],
            )
        }
    }

    /// One routed projection of this token's `SELECTED` experts, over the worklist
    /// `route_groups` wrote in (expert id, four slots each).
    ///
    /// `input_per_rank` is 0 for the gate and up rows, which read the token's activation,
    /// and 1 for the down rows, which read each rank's own 512-wide hidden row.
    ///
    /// Safety: as [`Card::project`], and `out` holds `SELECTED` rows of `m` for the read.
    #[allow(clippy::too_many_arguments)] // One entry's operand order, spelled out once.
    pub(crate) unsafe fn project_routed(
        &self,
        upload: &Qwen4Upload,
        name: &str,
        x: CUdeviceptr,
        out: CUdeviceptr,
        k: u32,
        m: u32,
        input_per_rank: u32,
    ) -> Result<(), String> {
        let (weight, entry) = routed(upload, self.card, name, k, m)?;
        let function = self.projection.get(entry.index());
        self.launches.set(self.launches.get() + 1);
        // Safety: the resident plane, this card's spans, its group worklist and the entry's
        // declared grid.
        unsafe {
            submit(
                &self.driver,
                self.stream,
                function,
                (m.div_ceil(PROJECTION_ROWS), SELECTED as u32, 1),
                (PROJECTION_BLOCK, 1, 1),
                &[
                    weight,
                    x,
                    out,
                    self.spans.groups,
                    u64::from(k),
                    u64::from(m),
                    1,
                    u64::from(input_per_rank),
                ],
            )
        }
    }
}

impl Opened {
    /// Allocate and bind one card's stream, entries, bank, working set and status word.
    ///
    /// Safety: this card's context is current on this thread, and stays current until the
    /// caller leaves it.
    unsafe fn allocate(
        driver: &Driver,
        plan: &Qwen4Plan,
        planned: &CardPlan,
        images: [&Path; IMAGES],
        config: &Qwen4Config,
    ) -> Result<Self, String> {
        let mut stream: *mut c_void = ptr::null_mut();
        // Safety: the context is current, so the stream belongs to it.
        check(
            unsafe { (driver.stream_create)(&mut stream, 0) },
            "create the session stream",
        )?;
        if stream.is_null() {
            return Err("the session stream came back null".to_owned());
        }
        // Safety: the images and every span below belong to this context, which stays live
        // for as long as the card holds them.
        let built = unsafe {
            let state_module = image(driver, images[0], "state")?;
            let tail_module = image(driver, images[1], "tail")?;
            let projection_module = image(driver, images[2], "projection")?;
            let state = Bindings::bind(driver, state_module, &STATE_ENTRIES)?;
            let tail = Bindings::bind(driver, tail_module, &TAIL_ENTRIES)?;
            let projection = Bindings::bind(driver, projection_module, &PROJECTION_ENTRIES)?;
            let (bank, offsets) = carve(driver, plan, planned)?;
            let scratch = reserve(driver, Spans::new(0, config, plan.tokens()).bytes)
                .map_err(Failure::into_message)?;
            let spans = Spans::new(scratch, config, plan.tokens());
            let bad = reserve(driver, BANK_ALIGN).map_err(Failure::into_message)?;
            let cells: Vec<u32> = (0..plan.tokens() as u32).collect();
            check(
                (driver.memcpy_h_to_d)(
                    spans.cells,
                    cells.as_ptr().cast(),
                    mem::size_of_val(cells.as_slice()),
                ),
                "write the causal cell prefix",
            )?;
            check(
                (driver.mem_set_d32)(bad, 0, 1),
                "clear the layer status word",
            )?;
            check(
                (driver.mem_set_d32)(spans.ple_history, 0, WIDE * PLE_HISTORY),
                "clear the PLE history",
            )?;
            Self {
                stream,
                state,
                tail,
                projection,
                bank,
                offsets,
                scratch,
                spans,
                bad,
            }
        };
        // Safety: the card's free bytes are readable while its context is current.
        let free = unsafe { super::free_bytes(driver)? };
        if free < WORKING_RESERVE {
            return Err(format!(
                "the working set leaves {free} B free, under the {WORKING_RESERVE} B reserve"
            ));
        }
        Ok(built)
    }
}

/// This card's layer bank: one allocation, one 256-byte-aligned span per layer in block
/// order, sized by the plan.
///
/// Safety: the context is current.
unsafe fn carve(
    driver: &Driver,
    plan: &Qwen4Plan,
    planned: &CardPlan,
) -> Result<(CUdeviceptr, Vec<Slot>), String> {
    let mut offsets = Vec::with_capacity(planned.layers);
    let mut bytes = 0usize;
    for layer in plan
        .layers()
        .iter()
        .filter(|layer| layer.card == planned.card)
    {
        offsets.push(Slot {
            layer: layer.index,
            at: bytes as u64,
            bytes: layer.state_bytes as usize,
        });
        bytes += (layer.state_bytes as usize).next_multiple_of(BANK_ALIGN);
    }
    if bytes == 0 {
        return Err(format!("card {} holds no layer state", planned.card));
    }
    let bank = unsafe { reserve(driver, bytes) }.map_err(Failure::into_message)?;
    Ok((
        bank,
        offsets
            .into_iter()
            .map(|slot| Slot {
                at: bank + slot.at,
                ..slot
            })
            .collect(),
    ))
}

/// One resident tensor's address and dense entry, with the stored shape checked against the
/// projection about to read it.
fn dense(
    upload: &Qwen4Upload,
    card: usize,
    name: &str,
    k: u32,
    m: u32,
) -> Result<(CUdeviceptr, Projection), String> {
    let placed = upload
        .tensor(name)
        .ok_or_else(|| format!("split 1 has no tensor {name}"))?;
    if placed.card != card {
        return Err(format!(
            "{name} is resident on card {}, not {card}",
            placed.card
        ));
    }
    let entry = Projection::dense(placed.dtype).ok_or_else(|| {
        format!(
            "{name} is stored {:?}, which no dense entry reads",
            placed.dtype
        )
    })?;
    let want = [u64::from(k), u64::from(m)];
    let info = upload
        .index()
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| format!("split 1's index has no {name}"))?;
    if info.shape != want {
        return Err(format!(
            "{name} is stored {:?}, this projection reads {want:?}",
            info.shape
        ));
    }
    Ok((placed.device, entry))
}

/// One routed tensor's address and entry, with its per-expert shape checked.
fn routed(
    upload: &Qwen4Upload,
    card: usize,
    name: &str,
    k: u32,
    m: u32,
) -> Result<(CUdeviceptr, Projection), String> {
    let placed = upload
        .tensor(name)
        .ok_or_else(|| format!("split 1 has no tensor {name}"))?;
    if placed.card != card {
        return Err(format!(
            "{name} is resident on card {}, not {card}",
            placed.card
        ));
    }
    let entry = Projection::routed(placed.dtype).ok_or_else(|| {
        format!(
            "{name} is stored {:?}, which no routed entry reads",
            placed.dtype
        )
    })?;
    let want = [u64::from(k), u64::from(m), EXPERTS as u64];
    let info = upload
        .index()
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| format!("split 1's index has no {name}"))?;
    if info.shape != want {
        return Err(format!(
            "{name} is stored {:?}, this projection reads {want:?}",
            info.shape
        ));
    }
    Ok((placed.device, entry))
}

/// The pack the two SM120 images implement, refused before any launch if it moved.
fn geometry(config: &Qwen4Config, plan: &Qwen4Plan, ple: &PleReader) -> Result<(), String> {
    let refuse = |what: &str, found: u64, want: usize| {
        Err(format!(
            "Qwen4 device route: {what} is {found}, the images implement {want}"
        ))
    };
    if config.embedding_width != HIDDEN as u64 {
        return refuse("the embedding width", config.embedding_width, HIDDEN);
    }
    if config.hc_count != STREAMS as u64 {
        return refuse("the hyper-connection count", config.hc_count, STREAMS);
    }
    if config.hc_rank != RANK as u64 {
        return refuse("the hyper-connection rank", config.hc_rank, RANK);
    }
    if config.moe.expert_count != EXPERTS as u64 {
        return refuse("the expert count", config.moe.expert_count, EXPERTS);
    }
    if config.moe.top_k != SELECTED as u64 {
        return refuse("the router's top-k", config.moe.top_k, SELECTED);
    }
    if config.moe.expert_width != EXPERT_WIDTH as u64
        || config.moe.shared_expert_width != EXPERT_WIDTH as u64
    {
        return refuse("the expert width", config.moe.expert_width, EXPERT_WIDTH);
    }
    if config.ple.layer as usize >= plan.cut() {
        return Err(format!(
            "Qwen4 device route: the PLE layer {} is not on card 0, whose run ends at the cut {}",
            config.ple.layer,
            plan.cut()
        ));
    }
    let rows = config
        .ple
        .ngram_size
        .saturating_sub(1)
        .saturating_mul(config.ple.heads_per_ngram);
    if rows != PLE_HEADS as u64 {
        return refuse("the PLE row count", rows, PLE_HEADS);
    }
    if config.ple.conv_kernel != 4 {
        return refuse("the PLE conv kernel", config.ple.conv_kernel, 4);
    }
    let (rows, row_bytes) = plan.ple();
    let want = DType::IQ4NL
        .row_bytes(config.ple.head_width)
        .ok_or("Qwen4 device route: a PLE row is not one IQ4_NL row")?;
    if rows != PLE_HEADS || row_bytes != want {
        return Err(format!(
            "Qwen4 device route: the plan sizes {rows} rows of {row_bytes} B, this step reads \
             {PLE_HEADS} rows of {want} B"
        ));
    }
    if !plan.cards()[0].embedding || !plan.cards()[1].head {
        return Err(
            "Qwen4 device route: the plan does not put the table on card 0 and the head \
                    on card 1"
                .to_owned(),
        );
    }
    // Split 2's own row geometry, and the largest row any head can name: a row past the
    // table would be a read into another tensor's bytes.
    if ple.row_bytes() != row_bytes {
        return Err(format!(
            "Qwen4 device route: split 2 rows are {} B, this step gathers {row_bytes} B",
            ple.row_bytes()
        ));
    }
    let highest = (0..PLE_HEADS)
        .map(|head| config.ple.head_offsets[head] + config.ple.head_vocab_sizes[head])
        .max()
        .unwrap_or(0);
    if highest > ple.row_count() {
        return Err(format!(
            "Qwen4 device route: a PLE row runs to {highest}, split 2 holds {} rows",
            ple.row_count()
        ));
    }
    Ok(())
}

/// The pinned split 2 behind one trusted reader: its descriptor, its length and its digest
/// are this file's, never a runtime option.
fn ple_reader(path: &Path) -> Result<PleReader, String> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let pin = pin(SPLIT2_SHA256)?;
    PleReader::open_trusted(file, SPLIT2_BYTES, pin, Choice::Auto)
        .map_err(|error| format!("{}: {error:?}", path.display()))
}

/// One SHA-256 pin's hex text as bytes.
fn pin(text: &str) -> Result<[u8; 32], String> {
    if text.len() != 64 {
        return Err(format!(
            "a SHA-256 pin is 64 hex digits, this is {}",
            text.len()
        ));
    }
    let mut bytes = [0u8; 32];
    for (byte, pair) in bytes.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
        let pair = std::str::from_utf8(pair).map_err(|_| "a pin is ASCII hex".to_owned())?;
        *byte = u8::from_str_radix(pair, 16).map_err(|_| format!("{pair} is not hex"))?;
    }
    Ok(bytes)
}

impl Qwen4Session {
    /// Stream split 1 onto `cards`, check the pack's geometry, plan the short path at the
    /// cut the residency placed, and bind the three images and their allocations.
    ///
    /// `images` is `[state, tail, projection]`: the cubins compiled from `qwen4_state.cu`,
    /// `qwen4_tail.cu` and `qwen4_projection.cu`. `ple_split` is the pinned split 2 this
    /// session reads a token's 16 rows from; it is opened through the disk reader and never
    /// mapped, prefaulted or warmed.
    pub(crate) fn open(
        pack: &Path,
        ple_split: &Path,
        images: [&Path; IMAGES],
        cards: [[u8; 16]; 2],
        tokens: usize,
    ) -> Result<Self, String> {
        let opened = Instant::now();
        let upload = Qwen4Upload::load(pack, cards)?;
        // One inspection over both splits the session actually holds, so the PLE table's
        // descriptors are checked against the same pack the layers came from.
        let ple = ple_reader(ple_split)?;
        let schema = model::inspect(&[upload.index(), ple.index()])?;
        let model::VariantSchema::Qwen4(schema) = schema else {
            return Err("Qwen4 device route: the pack is not the qwen4exp variant".to_owned());
        };
        let config = schema.config;
        let plan = Qwen4Plan::check(&config, upload.layer_cut(), tokens)?;
        geometry(&config, &plan, &ple)?;
        let mut built = Vec::with_capacity(plan.cards().len());
        for planned in plan.cards() {
            built.push(Card::open(&upload, &plan, planned, images, &config)?);
        }
        let pinned_bytes = plan.hc_bytes() as usize;
        let (pinned, ple_pinned) = {
            let card = &built[0];
            let (mut span, mut rows): (*mut c_void, *mut c_void) =
                (ptr::null_mut(), ptr::null_mut());
            // Safety: card 0's context is not current, and both spans outlive every copy
            // through them. The handoff span is portable because both contexts read it.
            let allocated = unsafe {
                scoped(&card.driver, card.context, || {
                    check(
                        (card.driver.mem_host_alloc)(&mut span, pinned_bytes, PORTABLE),
                        "allocate the hyper-connection handoff span",
                    )?;
                    check(
                        (card.driver.mem_host_alloc)(&mut rows, HIDDEN * 4, 0),
                        "allocate the PLE staging span",
                    )
                })
            };
            allocated.map_err(|error| format!("Qwen4 card 0: {error}"))?;
            if span.is_null() || rows.is_null() {
                return Err("Qwen4 host spans came back null".to_owned());
            }
            (span, rows)
        };
        let eos = config.ple.eos_token_id as u32;
        let (rows, row_bytes) = plan.ple();
        let state_bytes = plan.cards().iter().map(|card| card.state_bytes).sum();
        println!(
            "qwen4_session_open cut={} tokens={} layers={} load_s={:.3} open_s={:.3} \
             state_bytes={state_bytes} span_bytes={pinned_bytes} ple_rows={rows} \
             ple_row_bytes={row_bytes}",
            plan.cut(),
            plan.tokens(),
            plan.layers().len(),
            upload.load_duration().as_secs_f64(),
            opened.elapsed().as_secs_f64(),
        );
        Ok(Self {
            cards: built,
            upload,
            logits: vec![0.0; config.vocab_size as usize],
            ple_rows: vec![0u8; rows * row_bytes],
            ple_values: vec![0.0; HIDDEN],
            ple_pinned,
            config,
            plan,
            ple,
            pinned,
            pinned_bytes,
            previous: [eos; 2],
            pos: 0,
            stats: Stats {
                state_bytes,
                handoff_bytes: 2 * pinned_bytes as u64,
                ..Stats::default()
            },
            poisoned: None,
        })
    }

    pub(crate) fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// The counters the eval prints: launches and tokens since open, and the state the plan
    /// put on the device.
    pub(crate) fn stats(&self) -> Stats {
        Stats {
            tokens: self.stats.tokens,
            launches: self.cards.iter().map(|card| card.launches.get()).sum(),
            ..self.stats
        }
    }

    /// Run one token and return its vocabulary row, or retire the session.
    ///
    /// The cursor advances only after a finite row, so a failed step leaves the next one
    /// refused instead of running on a half-written bank.
    pub(crate) fn step(&mut self, token: u32) -> Result<&[f32], String> {
        if let Some(reason) = &self.poisoned {
            return Err(format!("Qwen4 session is retired: {reason}"));
        }
        if u64::from(token) >= self.config.vocab_size {
            return Err(format!(
                "Qwen4 session: token {token} is past the {} the head writes",
                self.config.vocab_size
            ));
        }
        if self.pos as usize >= self.plan.tokens() {
            return Err(format!(
                "Qwen4 session: the short path holds {} tokens, this step is {}",
                self.plan.tokens(),
                self.pos
            ));
        }
        if let Err(error) = self.forward(token) {
            return Err(self.retire(error));
        }
        self.pos += 1;
        self.previous = [token, self.previous[0]];
        self.stats.tokens += 1;
        Ok(&self.logits)
    }

    /// One token through both cards: the table, the PLE read, card 0's run, the crossing, and
    /// card 1's run with the head.
    fn forward(&mut self, token: u32) -> Result<(), String> {
        self.gather_ple(token)?;
        self.early(token)?;
        self.late()?;
        match self.logits.iter().position(|value| !value.is_finite()) {
            None => Ok(()),
            Some(at) => Err(format!(
                "the vocabulary row is not finite at {at}: {}",
                self.logits[at]
            )),
        }
    }

    /// The token's 16 PLE rows: one coalesced batch of aligned reads, decoded to F32 on the
    /// host because the only IQ4_NL row decoder on the device reads a token table's 2048-wide
    /// rows and a PLE row is 128 wide.
    fn gather_ple(&mut self, token: u32) -> Result<(), String> {
        let ids = crate::qwen4_plan::ple_rows(&self.config.ple, token, self.previous);
        let started = Instant::now();
        let report = self
            .ple
            .read_rows(&ids, &mut self.ple_rows)
            .map_err(|error| format!("PLE rows {ids:?}: {error:?}"))?;
        let row_bytes = self.plan.ple().1;
        for (head, value) in self
            .ple_values
            .chunks_mut(self.config.ple.head_width as usize)
            .enumerate()
        {
            let row = &self.ple_rows[head * row_bytes..(head + 1) * row_bytes];
            kernels::decode_row(DType::IQ4NL, row, value)
                .map_err(|error| format!("PLE head {head}: {error}"))?;
        }
        // The device copy is queued from pinned memory, and the stream settles before this
        // token commits, so neither span is reused while a copy is in flight.
        // Safety: both spans are `HIDDEN` F32 and the session's own.
        unsafe {
            ptr::copy_nonoverlapping(
                self.ple_values.as_ptr(),
                self.ple_pinned.cast::<f32>(),
                HIDDEN,
            )
        };
        self.stats.ple_rows += report.rows as u64;
        self.stats.ple_bytes += report.bytes as u64;
        println!(
            "qwen4_ple pos={} rows={} bytes={} backend={:?} direct={} pages={} wall_us={}",
            self.pos,
            report.rows,
            report.bytes,
            report.backend,
            report.direct_returned,
            report.pages,
            started.elapsed().as_micros(),
        );
        Ok(())
    }

    /// Card 0: the token row, the PLE block at layer 1, its layer run, and the crossing.
    fn early(&self, token: u32) -> Result<(), String> {
        let card = &self.cards[0];
        let values = self.ple_pinned;
        let upload = &self.upload;
        let config = &self.config;
        let plan = &self.plan;
        let pinned = self.pinned;
        let pinned_bytes = self.pinned_bytes;
        let pos = self.pos;
        let ple_layer = config.ple.layer as usize;
        // Safety: card 0's context is this thread's lease, every span is the card's own or
        // the resident split, and the closure leaves the null context boundary.
        unsafe {
            scoped(&card.driver, card.context, || {
                tail_launch::seed(card, upload, token)?;
                for layer in card.first..card.end {
                    if layer == ple_layer {
                        tail_launch::ple(card, upload, layer, values)?;
                    }
                    tail_launch::read(card, upload, tail_launch::Half::Attn, layer)?;
                    let (bank, bytes) = card.bank(layer)?;
                    state_launch::attention(
                        card,
                        upload,
                        layer,
                        plan.layers()[layer].qsa,
                        pos,
                        card.spans.mixed,
                        card.spans.block_out,
                        bank,
                        card.eps,
                        card.rope_base,
                        plan.tokens(),
                        bytes,
                    )?;
                    tail_launch::scatter(card)?;
                    tail_launch::routed(card, upload, layer)?;
                }
                tail_launch::cross_out(card, pinned, pinned_bytes)?;
                settle(card)?;
                status(card)
            })
        }
    }

    /// Card 1: the crossed row set, its layer run, and the head's vocabulary row.
    fn late(&mut self) -> Result<(), String> {
        let card = &self.cards[1];
        let upload = &self.upload;
        let plan = &self.plan;
        let pinned = self.pinned;
        let pinned_bytes = self.pinned_bytes;
        let pos = self.pos;
        let logits = self.logits.as_mut_ptr();
        let logits_bytes = self.logits.len() * 4;
        // Safety: card 1's context is this thread's lease, the host span is the pinned one,
        // and `logits` points at this session's own row.
        unsafe {
            scoped(&card.driver, card.context, || {
                tail_launch::cross_in(card, pinned, pinned_bytes)?;
                for layer in card.first..card.end {
                    tail_launch::read(card, upload, tail_launch::Half::Attn, layer)?;
                    let (bank, bytes) = card.bank(layer)?;
                    state_launch::attention(
                        card,
                        upload,
                        layer,
                        plan.layers()[layer].qsa,
                        pos,
                        card.spans.mixed,
                        card.spans.block_out,
                        bank,
                        card.eps,
                        card.rope_base,
                        plan.tokens(),
                        bytes,
                    )?;
                    tail_launch::scatter(card)?;
                    tail_launch::routed(card, upload, layer)?;
                }
                tail_launch::head(card, upload)?;
                settle(card)?;
                check(
                    (card.driver.memcpy_d_to_h)(logits.cast(), card.spans.vocab, logits_bytes),
                    "read the vocabulary row",
                )?;
                status(card)
            })
        }
    }

    /// Retire the session: poison both contexts and keep the reason.
    fn retire(&mut self, error: String) -> String {
        for card in &self.cards {
            card.mixer.poison();
        }
        let reason = format!("Qwen4 token {} failed: {error}", self.pos);
        self.poisoned = Some(reason.clone());
        reason
    }

    /// Give up the host span, then the cards (which free their own spans), then the residency.
    pub(crate) fn close(mut self) -> Result<(), String> {
        self.free_pinned()
    }

    fn free_pinned(&mut self) -> Result<(), String> {
        if self.pinned.is_null() && self.ple_pinned.is_null() {
            return Ok(());
        }
        // Every copy through either span is queued on a card's stream, so both streams settle
        // first. A card that cannot settle keeps its spans, and the host spans are
        // quarantined with it rather than freed under a pending DMA: the contexts' teardown
        // reclaims what is left.
        for card in &self.cards {
            card.drain()
                .map_err(|error| format!("Qwen4 card {} kept its spans: {error}", card.card))?;
        }
        let (pinned, rows) = (
            mem::replace(&mut self.pinned, ptr::null_mut()),
            mem::replace(&mut self.ple_pinned, ptr::null_mut()),
        );
        let card = &self.cards[0];
        // Safety: both streams settled above and the session never touches either address
        // again. The spans were allocated in card 0's context.
        unsafe {
            scoped(&card.driver, card.context, || {
                let mut freed = Ok(());
                for span in [pinned, rows] {
                    if !span.is_null() {
                        freed =
                            freed.and(check((card.driver.mem_free_host)(span), "free a host span"));
                    }
                }
                freed
            })
        }
    }
}

impl Drop for Qwen4Session {
    fn drop(&mut self) {
        let _ = self.free_pinned();
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        if !self.drained.get() {
            // A card that never drained may still have work reading these spans. Freeing them
            // under a pending launch is the failure this flag exists to prevent; the context's
            // teardown, which the upload performs after the cards are gone, reclaims them.
            return;
        }
        // Safety: this card's context is still live (the upload outlives the cards) and its
        // stream settled, so nothing reads these spans. A failed free leaves them to the
        // context's teardown.
        let _ = unsafe {
            scoped(&self.driver, self.context, || {
                let mut first = Ok(());
                for span in [self.bad, self.scratch, self.bank] {
                    if span != 0 {
                        first = first.and(check((self.driver.mem_free)(span), "free a span"));
                    }
                }
                if !self.stream.is_null() {
                    first = first.and(check(
                        (self.driver.stream_destroy)(self.stream),
                        "destroy the session stream",
                    ));
                }
                first
            })
        };
    }
}

/// Wait for everything queued on the card's stream.
///
/// Safety: the card's context is current.
fn settle(card: &Card) -> Result<(), String> {
    check(
        unsafe { (card.driver.stream_sync)(card.stream) },
        "settle the session stream",
    )
}

/// Read the card's sticky status word at its own synchronous boundary and refuse a layer that
/// raised either bit.
///
/// Safety: the card's context is current and its stream has settled.
fn status(card: &Card) -> Result<(), String> {
    let mut word: u32 = 0;
    check(
        unsafe { (card.driver.memcpy_d_to_h)(ptr::from_mut(&mut word).cast(), card.bad, 4) },
        "read the layer status word",
    )?;
    match word {
        0 => Ok(()),
        _ => Err(format!(
            "card {} raised status {word:#x} (non-finite {}, incomplete {})",
            card.card,
            word & 1,
            (word >> 1) & 1
        )),
    }
}

/// The layer tensor name a target block's suffix has.
pub(crate) fn name(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}")
}

/// An `f32` launch slot's low word, x86-64 little endian.
pub(crate) fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}
