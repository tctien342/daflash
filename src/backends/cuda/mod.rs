//! Eval-owned CUDA sessions. The CPU graph supplies routing, QSA selection,
//! and the token commit frontier; device owners keep their own allocations.

// M2–M5 fixture-only entry points still live in this source but are not
// invoked by the eval session.
mod expert_input;
mod hybrid_options;
#[allow(dead_code)]
mod q5_plane;
#[cfg(test)]
mod qsa_qualification;
mod residency;

pub(crate) use hybrid_options::ExpertOptions;
pub use hybrid_options::HybridOptions;
pub(crate) use hybrid_options::QsaPrefillKernel;
#[cfg(test)]
pub(crate) use q5_plane::Qwen4Session;
pub(crate) use q5_plane::head;

use self::{
    q5_plane::{ExpertProjection, FfnDevice, FfnExpert, expert_prefill},
    residency::{EXPERTS, Miss, Residency},
};
use crate::{loader::TensorView, manifest::DType, pack::QfnPack};
use std::{path::Path, rc::Rc};

pub(crate) use q5_plane::{GdnDevice, HcDevice, MixerContext, QsaDevice, QsaKernel};

pub(crate) fn finish_hc(device: HcDevice) -> Result<(), String> {
    let stats = device.stats();
    println!(
        "gpu_hc mixes={} launches={} weights_bytes={} scratch_bytes={} h2d_bytes={} d2h_bytes={}",
        stats.mixes,
        stats.launches,
        stats.weights_bytes,
        stats.scratch_bytes,
        stats.h2d_bytes,
        stats.d2h_bytes,
    );
    device.close()
}

/// The eval owner's explicit placement. No CPU or serving caller probes here.
pub(crate) fn mixer_cards(with_experts: bool) -> Result<Vec<[u8; 16]>, String> {
    let cards = q5_plane::discover()?;
    let expected = if with_experts { 2 } else { 1 };
    if cards.len() != expected {
        return Err(format!(
            "CUDA mixer eval needs {expected} visible SM120 device(s); set CUDA_VISIBLE_DEVICES"
        ));
    }
    Ok(cards)
}

pub(crate) fn open_gdn_in(
    pack: &QfnPack,
    cubin: &Path,
    all: bool,
    uuid: [u8; 16],
    shared: Option<&Rc<MixerContext>>,
) -> Result<GdnDevice, String> {
    let gdn = GdnDevice::open_in(cubin, uuid, pack, all, shared)?;
    let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
    println!("gpu_gdn layers={} uuid={uuid}", gdn.stats().layers);
    Ok(gdn)
}

pub(crate) fn finish_gdn(device: GdnDevice) -> Result<(), String> {
    let s = device.stats();
    println!(
        "gpu_gdn layers={} committed={} prepared_layers={} launches={} weights_bytes={} state_bytes={} scratch_bytes={} free_bytes={} h2d_bytes={} d2h_bytes={}",
        s.layers,
        device.committed(),
        s.prepared_layers,
        s.launches,
        s.weights_bytes,
        s.state_bytes,
        s.scratch_bytes,
        s.free_bytes,
        s.h2d_bytes,
        s.d2h_bytes,
    );
    device.close()
}

pub(crate) const QSA_LAYER: usize = 3;

#[cfg(test)]
pub(crate) fn open_qsa(
    pack: &QfnPack,
    cubin: &Path,
    tokens: usize,
    kernel: QsaKernel,
    all: bool,
    full: bool,
    uuid: [u8; 16],
) -> Result<QsaDevice, String> {
    open_qsa_in(pack, cubin, tokens, kernel, all, full, uuid, None)
}

pub(crate) fn open_qsa_in(
    pack: &QfnPack,
    cubin: &Path,
    tokens: usize,
    kernel: QsaKernel,
    all: bool,
    full: bool,
    uuid: [u8; 16],
    shared: Option<&Rc<MixerContext>>,
) -> Result<QsaDevice, String> {
    use crate::model::Attention;
    let config = &pack.schema().config;
    let q = &config.qsa;
    let layers: Vec<_> = config
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, kind)| {
            (*kind
                == Attention::Qsa {
                    compression_ratio: 4,
                }
                && (all || i == QSA_LAYER))
                .then_some(i)
        })
        .collect();
    if layers.len() != if all { 12 } else { 1 }
        || (
            q.head_count,
            q.kv_head_count,
            q.key_width,
            q.value_width,
            q.indexer_top_k,
        ) != (24, 2, 256, 256, 2048)
        || tokens == 0
        || tokens as u64 > config.context_length
    {
        return Err("unsupported GPU QSA layers, geometry or token capacity".into());
    }
    let mut qsa = QsaDevice::open_layers_in(cubin, uuid, tokens, kernel, &layers, shared)?;
    if full {
        qsa.bind_full(pack)?;
    }
    let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
    let scope = qsa_scope(&qsa);
    println!("gpu_qsa {scope} uuid={uuid} preset={kernel:?} full={full}");

    Ok(qsa)
}

fn qsa_scope(device: &QsaDevice) -> String {
    match device.layer_count() {
        1 => format!("layer={QSA_LAYER}"),
        n => format!("layers={n}"),
    }
}

pub(crate) fn finish_qsa(device: QsaDevice) -> Result<(), String> {
    let s = device.stats();
    let scope = qsa_scope(&device);
    println!(
        "gpu_qsa {scope} committed={} launches={} kv_h2d_bytes={} h2d_bytes={} d2h_bytes={} kv_capacity_bytes={} scratch_bytes={} full_prepares={} weights_bytes={} index_bytes={}",
        device.committed(),
        s.launches,
        s.kv_h2d_bytes,
        s.h2d_bytes,
        s.d2h_bytes,
        s.kv_capacity_bytes,
        s.scratch_bytes,
        s.full_prepares,
        s.weights_bytes,
        s.index_bytes,
    );
    device.close()
}

const WIDTH: usize = 2560;
const HIDDEN: usize = 640;

/// One immutable, verified set of weights. The session is bound to the pack
/// that supplied the CPU graph; no CUDA pointer aliases an mmap view.
pub struct GpuExperts<'pack> {
    pack: &'pack QfnPack,
    layers: Vec<(ExpertBank, ExpertBank)>,
    cache: Residency,
    prefill_fold: bool,
    host_combine: bool,
    projection: ExpertProjection,
}

struct ExpertBank {
    gate: TensorView,
    up: TensorView,
    down: TensorView,
    gate_bytes: usize,
    down_bytes: usize,
}

impl ExpertBank {
    fn bind(pack: &QfnPack, layer: usize, shared: bool) -> Result<Self, String> {
        let tensor = |kind: &str| {
            let suffix = if shared { "shexp" } else { "exps" };
            let name = format!("blk.{layer}.ffn_{kind}_{suffix}.weight");
            pack.tensor(&name).ok_or_else(|| format!("missing {name}"))
        };
        let (gate, up, down) = (tensor("gate")?, tensor("up")?, tensor("down")?);
        let extent = |view: &TensorView, width: usize, rows: usize| {
            let info = view.info();
            let shape = if shared {
                vec![width as u64, rows as u64]
            } else {
                vec![width as u64, rows as u64, EXPERTS as u64]
            };
            let planes = if shared { 1 } else { EXPERTS };
            info.dtype
                .row_bytes(width as u64)
                .and_then(|n| n.checked_mul(rows))
                .filter(|&n| {
                    info.shape == shape && n.checked_mul(planes) == Some(view.bytes().len())
                })
                .ok_or_else(|| format!("invalid packed extent for {}", info.name))
        };
        let gate_bytes = extent(&gate, WIDTH, HIDDEN)?;
        let down_bytes = extent(&down, HIDDEN, WIDTH)?;
        let (gate_type, down_type) = (gate.info().dtype, down.info().dtype);
        let types_ok = if shared {
            matches!(gate_type, DType::Q6K | DType::Q8_0) && down_type == DType::Q8_0
        } else {
            matches!(gate_type, DType::IQ2S | DType::IQ3XXS | DType::IQ4XS)
                && matches!(down_type, DType::Q2_0 | DType::IQ4NL | DType::Q5_0)
        };
        if !types_ok || up.info().dtype != gate_type || extent(&up, WIDTH, HIDDEN)? != gate_bytes {
            return Err(format!("unsupported CUDA expert types at layer {layer}"));
        }
        FfnDevice::expert_bytes(gate_type, down_type)?;
        Ok(Self {
            gate,
            up,
            down,
            gate_bytes,
            down_bytes,
        })
    }

    fn planes(&self, expert: usize) -> Option<FfnExpert<'_>> {
        let gate = expert.checked_mul(self.gate_bytes)?;
        let down = expert.checked_mul(self.down_bytes)?;
        Some(FfnExpert {
            gate: self
                .gate
                .bytes()
                .get(gate..gate.checked_add(self.gate_bytes)?)?,
            up: self
                .up
                .bytes()
                .get(gate..gate.checked_add(self.gate_bytes)?)?,
            down: self
                .down
                .bytes()
                .get(down..down.checked_add(self.down_bytes)?)?,
        })
    }
}

impl<'pack> GpuExperts<'pack> {
    /// Load CUDA only on explicit opt-in. One failed device does not disable
    /// another; absence of every supported device is an explicit setup error.
    pub fn open(pack: &'pack QfnPack, cubin: &Path) -> Result<Self, String> {
        let uuids = FfnDevice::discover()?;
        Self::open_cards(pack, cubin, &uuids, false)
    }

    pub(crate) fn open_cards(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        require_pair: bool,
    ) -> Result<Self, String> {
        Self::open_cards_in(pack, cubin, uuids, require_pair, None)
    }

    /// The environment-driven eval shares its GPU0 expert context only
    /// for tokenwise execution. Grouped eval keeps its private expert context.
    pub(crate) fn open_cards_in(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        require_pair: bool,
        mixer: Option<&Rc<MixerContext>>,
    ) -> Result<Self, String> {
        let prefill_width = std::env::var_os("DAFLASH_HYBRID_PREFILL")
            .map(|value| {
                value
                    .to_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&width| (2..=FfnDevice::MAX_PREFILL_WIDTH).contains(&width))
                    .ok_or("invalid expert prefill width")
            })
            .transpose()?;
        Self::open_cards_inner(
            pack,
            cubin,
            uuids,
            require_pair,
            ExpertOptions::from_env()?,
            prefill_width,
            mixer.filter(|_| prefill_width.is_none()),
            None,
            std::env::var_os(q5_plane::expert_mmvq::CONFIG).map(std::path::PathBuf::from),
        )
    }

    pub fn open_configured(pack: &'pack QfnPack, options: &HybridOptions) -> Result<Self, String> {
        let cubin = options.experts().ok_or("hybrid requires an expert image")?;
        let policy = options
            .expert_policy()
            .ok_or("missing resolved expert policy")?;
        let uuids = FfnDevice::discover()?;
        Self::open_cards_with_options(pack, cubin, &uuids, false, policy, None, None)
    }

    /// Open one expert residency per card. If a mixer owner is supplied,
    /// card 0 takes a lease for both prefill and decode; card 1 stays private.
    pub(crate) fn open_cards_with_options(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        require_pair: bool,
        policy: ExpertOptions,
        prefill_width: Option<usize>,
        mixer: Option<&Rc<MixerContext>>,
    ) -> Result<Self, String> {
        if let Some(width) = prefill_width
            && (!(2..=FfnDevice::MAX_PREFILL_WIDTH).contains(&width) || !policy.batch)
        {
            return Err(
                "configured expert prefill requires width 2–512 and prepared batch mode".into(),
            );
        }
        let session = Self::open_cards_inner(
            pack,
            cubin,
            uuids,
            require_pair,
            policy,
            prefill_width,
            mixer,
            None,
            None,
        )?;
        if prefill_width.is_some() && !session.cache.prefill_enabled() {
            return Err("configured expert prefill requires grouped expert entries".into());
        }
        Ok(session)
    }

    /// M24 opt-in: the resolved session plus the long prefill's two bounded
    /// windows on every card.
    ///
    /// `rows` is the widest prompt group the caller will hand to
    /// [`Self::project_prefill_long`]; the windows are sized for it here, before
    /// any arena is measured. The whole session refuses if either card cannot open
    /// its pair, because a single-card long layer would silently fall back to the
    /// per-token wave that uploads the same key many times.
    #[allow(dead_code)] // The CPU eval caller is the next slice's one line.
    pub(crate) fn open_cards_long(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        rows: usize,
        policy: ExpertOptions,
    ) -> Result<Self, String> {
        let workers = match std::env::var("DAFLASH_R19_S_PAR_PREP").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => 1,
            Ok("1") => 3,
            _ => return Err("DAFLASH_R19_S_PAR_PREP must be 0 or 1".into()),
        };
        let (device_down, fold) = match std::env::var("DAFLASH_R19_D_DEVICE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => (false, None),
            Ok("down") => (true, None),
            Ok("fold") => (true, Some(rows)),
            _ => return Err("DAFLASH_R19_D_DEVICE must be 0, down or fold".into()),
        };
        Self::open_long(
            pack,
            cubin,
            uuids,
            rows,
            policy,
            None,
            Some(workers),
            (device_down, fold),
        )
    }

    /// Configured layer-major prefill hands the existing expert pair to decode.
    pub(crate) fn open_cards_long_for_decode(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        rows: usize,
        policy: ExpertOptions,
        mixer: &Rc<MixerContext>,
    ) -> Result<Self, String> {
        let mut session = Self::open_long(
            pack,
            cubin,
            uuids,
            rows,
            policy,
            Some(mixer),
            None,
            (false, None),
        )?;
        session.cache.enable_long_decode(policy.batch)?;
        Ok(session)
    }

    fn open_long(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        rows: usize,
        policy: ExpertOptions,
        mixer: Option<&Rc<MixerContext>>,
        eval_prep_workers: Option<usize>,
        device: (bool, Option<usize>),
    ) -> Result<Self, String> {
        // The ordered fold is the caller's and stays wherever the matched
        // reference keeps it, so host combine is admitted like device combine.
        // Prepared projection is the batch ABI's operand, and arena backing is
        // what a whole-key reservation releases again; both are required.
        if policy.projection != ExpertProjection::Prepared || !policy.arena {
            return Err("long expert prefill needs prepared projection and arena backing".into());
        }
        if rows == 0 || rows > expert_prefill::MAX_ROWS {
            return Err(format!(
                "long expert prefill takes 1–{} rows per layer",
                expert_prefill::MAX_ROWS
            ));
        }
        if uuids.len() != expert_prefill::SLOTS {
            return Err("long expert prefill needs exactly two cards".into());
        }
        let caps = expert_prefill::Caps::for_rows(rows);
        // `prefill_width` stays `None`: the long path opens its own two windows
        // instead of the stock 384 MiB workspace, which nothing would read.
        let session = Self::open_cards_inner(
            pack,
            cubin,
            uuids,
            true,
            policy,
            None,
            mixer,
            Some((caps, eval_prep_workers, device)),
            None,
        )?;
        if session.long_prefill_limits().is_none() {
            return Err("long expert prefill needs both cards' windows".into());
        }
        Ok(session)
    }

    fn open_cards_inner(
        pack: &'pack QfnPack,
        cubin: &Path,
        uuids: &[[u8; 16]],
        require_pair: bool,
        policy: ExpertOptions,
        prefill_width: Option<usize>,
        mixer: Option<&Rc<MixerContext>>,
        long: Option<(expert_prefill::Caps, Option<usize>, (bool, Option<usize>))>,
        mmvq: Option<std::path::PathBuf>,
    ) -> Result<Self, String> {
        let ExpertOptions {
            miss,
            projection,
            arena,
            host_combine,
            batch,
            prefill_pressure,
        } = policy;
        if batch {
            eprintln!("gpu_experts batch=prepared");
        }
        eprintln!(
            "gpu_experts projection={projection:?} storage={}",
            if arena { "arena" } else { "slabs" }
        );
        eprintln!(
            "gpu_experts miss={} combine={}",
            miss.name(),
            if host_combine { "host" } else { "device" }
        );
        let layers = (0..pack.schema().config.layers.len())
            .map(|layer| {
                Ok((
                    ExpertBank::bind(pack, layer, false)?,
                    ExpertBank::bind(pack, layer, true)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        if mmvq.is_some() {
            if !(uuids.len() == 2
                && require_pair
                && batch
                && arena
                && miss == Miss::Device
                && projection == ExpertProjection::Prepared
                && prefill_width.is_none()
                && long.is_none())
            {
                return Err(
                    "MMVQ requires the scalar two-card prepared arena/device-miss batch profile"
                        .into(),
                );
            }
            if layers.iter().any(|(r, s)| {
                [r, s].into_iter().any(|bank| {
                    !q5_plane::expert_mmvq::supports(bank.gate.info().dtype, bank.down.info().dtype)
                })
            }) {
                return Err("MMVQ image does not cover every routed and shared layer".into());
            }
        }
        let cards = if let Some((caps, Some(workers), (device_down, fold))) = long {
            // Open both bare contexts before staging acquires any pinned
            // memory. Only the standalone eval uses this transaction.
            let open = |i: usize| {
                FfnDevice::open_in(cubin, uuids[i], projection, None)
                    .map_err(|error| format!("expert card {i} open: {error}"))
            };
            let pair = [open(0)?, open(1)?];
            q5_plane::prefill_admission::admit_pair(
                pair,
                |i, card| {
                    let start = std::time::Instant::now();
                    card.admit_eval_prefill(
                        caps.slots,
                        caps.bytes,
                        workers,
                        device_down,
                        fold.map(|rows| (rows, i == 0)),
                    )?;
                    if device_down {
                        let mode = if fold.is_some() { "fold" } else { "down" };
                        println!("gpu_prefill_device card={i} mode={mode}");
                    }
                    println!("gpu_prefill_down_prep card={i} workers={workers}");
                    let (slots, bytes) = card
                        .long_prefill_limits()
                        .expect("admitted pair of windows");
                    println!("gpu_prefill_long card={i} windows=2 slots={slots} bytes={bytes}");
                    println!(
                        "gpu_expert_arena card={i} reserved_bytes={} setup_ns={} free_after={}",
                        card.memory().budget,
                        start.elapsed().as_nanos(),
                        card.memory().min_free
                    );
                    let uuid: String = uuids[i].iter().map(|b| format!("{b:02x}")).collect();
                    eprintln!(
                        "gpu_experts card={i} uuid={uuid} budget_bytes={}",
                        card.memory().budget
                    );
                    Ok(())
                },
                FfnDevice::rollback_eval_prefill,
            )
            .map_err(|error| error.to_string())?
            .map(Some)
        } else {
            std::array::from_fn(|i| {
                let uuid = *uuids.get(i)?;
                let owner = mixer.filter(|_| i == 0);
                let opened =
                FfnDevice::open_in(cubin, uuid, projection, owner).and_then(|mut card| {
                    // A long session's experts use its own two windows.
                    if batch && long.is_none() {
                        card.enable_batch_mode(prefill_width)?;
                    }
                    if let Some(dir) = &mmvq {
                        card.enable_decode_mmvq(dir)?;
                        println!("gpu_expert_mmvq card={i} enabled=1");
                    }
                    if prefill_width.is_some() {
                        match card.prefill_limits() {
                            Some((slots, staging_bytes)) => eprintln!(
                                "gpu_expert_prefill card={i} mode=grouped slots={slots} staging_bytes={staging_bytes}"
                            ),
                            None => eprintln!("gpu_expert_prefill card={i} mode=serial"),
                        }
                    }
                    if let Some((caps, eval_prep_workers, _)) = long {
                        // Before the arena reads free VRAM: two windows are fixed
                        // session state, not something the cache can absorb.
                        card.enable_long_prefill(caps.slots, caps.bytes, eval_prep_workers)?;
                        if let Some(workers) = eval_prep_workers {
                            println!("gpu_prefill_down_prep card={i} workers={workers}");
                        }
                        let Some((slots, bytes)) = card.long_prefill_limits() else {
                            return Err("expert image has no grouped prefill entries".into());
                        };
                        println!(
                            "gpu_prefill_long card={i} windows=2 slots={slots} bytes={bytes}"
                        );
                    }
                    if arena {
                        let start = std::time::Instant::now();
                        card.reserve_arena()?;
                        println!(
                            "gpu_expert_arena card={i} reserved_bytes={} setup_ns={} free_after={}",
                            card.memory().budget,
                            start.elapsed().as_nanos(),
                            card.memory().min_free
                        );
                    }
                    Ok(card)
                });
                match opened {
                    Ok(card) => {
                        let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
                        eprintln!(
                            "gpu_experts card={i} uuid={uuid} budget_bytes={}",
                            card.memory().budget
                        );
                        if owner.is_some() {
                            eprintln!("gpu_experts context card={i} mode=shared_mixer");
                        }
                        Some(card)
                    }
                    Err(error) => {
                        eprintln!("gpu_experts card={i} unavailable: {error}");
                        None
                    }
                }
            })
        };
        if require_pair && cards.iter().any(Option::is_none) {
            return Err("combined CUDA eval requires both expert caches to open".into());
        }
        if cards.iter().all(Option::is_none) {
            return Err(
                "--gpu-experts requires a usable CUDA SM120 device and expert cubin".into(),
            );
        }
        Ok(Self {
            pack,
            layers,
            cache: Residency::with_prefill_pressure(cards, None, miss, prefill_pressure)
                .with_capacity_placement(),
            prefill_fold: long.is_some_and(|(_, _, (_, fold))| fold.is_some()),
            host_combine,
            projection,
        })
    }

    pub(crate) fn pack(&self) -> &QfnPack {
        self.pack
    }

    /// Keep one slot per original routed rank, then the shared slot. A
    /// refused device row stays empty for the ordinary CPU fallback.
    pub(crate) fn project_layer(
        &mut self,
        layer: usize,
        x: &[f32],
        experts: impl ExactSizeIterator<Item = usize>,
    ) -> Vec<Option<Vec<f32>>> {
        let Some((routed, shared)) = self.layers.get(layer) else {
            return vec![None; experts.len() + 1];
        };
        let input = expert_input::LayerInput::new(
            x,
            routed.gate.info().dtype,
            shared.gate.info().dtype,
            self.projection == ExpertProjection::Prepared,
        );
        let ranks: Vec<_> = experts
            .map(Some)
            .chain(std::iter::once(None))
            .map(|rank| {
                let bank = if rank.is_some() { routed } else { shared };
                Some(residency::RankRequest {
                    expert: rank.unwrap_or(EXPERTS),
                    gate_up: bank.gate.info().dtype,
                    down: bank.down.info().dtype,
                    planes: bank.planes(rank.unwrap_or(0))?,
                    input: input.operand(rank.is_none())?,
                })
            })
            .collect();
        self.cache.project_many(layer, x, ranks.into_iter())
    }

    /// Layer-local prefill, with stable (activation, routed rank/shared) slots.
    pub(crate) fn project_prefill_layer(
        &mut self,
        layer: usize,
        inputs: &[(&[f32], &[usize])],
    ) -> Result<Vec<Vec<Option<Vec<f32>>>>, String> {
        let (routed, shared) = self.layers.get(layer).ok_or("expert prefill layer")?;
        if inputs.len() > FfnDevice::MAX_PREFILL_WIDTH
            || inputs.iter().any(|(x, ranks)| {
                x.len() != WIDTH
                    || ranks.len() >= FfnDevice::BATCH_RANKS
                    || ranks.iter().any(|&rank| rank >= EXPERTS)
            })
        {
            return Err("invalid expert prefill inputs or ranks".into());
        }
        if !self.cache.prefill_enabled() {
            return Ok(inputs
                .iter()
                .map(|(x, ids)| self.project_layer(layer, x, ids.iter().copied()))
                .collect());
        }
        let prepared: Vec<_> = inputs
            .iter()
            .map(|(x, _)| {
                expert_input::LayerInput::new(
                    x,
                    routed.gate.info().dtype,
                    shared.gate.info().dtype,
                    true,
                )
            })
            .collect();
        let mut requests =
            Vec::with_capacity(inputs.iter().map(|(_, ranks)| ranks.len() + 1).sum());
        for ((_, ids), input) in inputs.iter().zip(&prepared) {
            for expert in ids.iter().copied().chain(std::iter::once(EXPERTS)) {
                let is_shared = expert == EXPERTS;
                let bank = if is_shared { shared } else { routed };
                requests.push(
                    input
                        .operand(is_shared)
                        .zip(bank.planes(if is_shared { 0 } else { expert }))
                        .map(|(input, planes)| residency::RankRequest {
                            expert,
                            input,
                            planes,
                            gate_up: bank.gate.info().dtype,
                            down: bank.down.info().dtype,
                        }),
                );
            }
        }
        let mut projected = self
            .cache
            .project_prefill(layer, requests.into_iter())
            .into_iter();
        Ok(inputs
            .iter()
            .map(|(_, ranks)| projected.by_ref().take(ranks.len() + 1).collect())
            .collect())
    }

    /// The long prefill's window on every card, or `None` unless each open card
    /// opened its pair of windows.
    #[allow(dead_code)] // The CPU eval caller is the next slice's one line.
    pub(crate) fn long_prefill_limits(&self) -> Option<(usize, usize)> {
        self.cache.long_prefill_limits()
    }

    /// M24 long prefill: one layer's whole route set, one upload per expert key.
    ///
    /// `inputs` is the layer's entire prompt group — one activation row and its
    /// routed ids in rank order — which is what makes the bucketing possible: the
    /// plan sees every key before it spends an upload on one. The returned slots
    /// are the stock shape (routed ranks, then the layer's shared expert), so the
    /// caller's weighting and CPU fallback stay exactly as they were.
    ///
    /// A refusal or a failed window is whole-layer: `Err`, and no row of the layer
    /// is published. This is deliberately not a partial result — the long path
    /// never leaves a layer half applied for a CPU retry to complete.
    #[allow(dead_code)] // The CPU eval caller is the next slice's one line.
    pub(crate) fn project_prefill_long(
        &mut self,
        layer: usize,
        inputs: &[(&[f32], &[usize])],
    ) -> Result<Vec<Vec<Option<Vec<f32>>>>, String> {
        match self.project_long_output(layer, inputs, None)? {
            expert_prefill::Output::Ranked(rows) => Ok(rows),
            _ => unreachable!("ranked output was requested"),
        }
    }

    pub(crate) fn prefill_folds_on_device(&self) -> bool {
        self.prefill_fold
    }

    pub(crate) fn project_prefill_folded(
        &mut self,
        layer: usize,
        inputs: &[(&[f32], &[usize])],
        weights: &[f32],
    ) -> Result<Vec<Vec<f32>>, String> {
        if !self.prefill_fold {
            return Err("device expert fold was not admitted".into());
        }
        match self.project_long_output(layer, inputs, Some(weights))? {
            expert_prefill::Output::Folded(rows) => Ok(rows),
            _ => unreachable!("folded output was requested"),
        }
    }

    fn project_long_output(
        &mut self,
        layer: usize,
        inputs: &[(&[f32], &[usize])],
        weights: Option<&[f32]>,
    ) -> Result<expert_prefill::Output, String> {
        let (routed, shared) = self.layers.get(layer).ok_or("long prefill layer")?;
        // The windows this session actually opened, not what a caller assumed:
        // the plan fills exactly the staging that exists.
        let Some((slots, bytes)) = self.long_prefill_limits() else {
            return Err("long expert prefill is not open on both cards".into());
        };
        let caps = expert_prefill::Caps { slots, bytes };
        let plan = expert_prefill::Plan::plan(
            layer,
            inputs,
            |expert| {
                // The shared bank holds one expert, at index 0, as the stock
                // route reads it; every other id indexes its own routed plane.
                let bank = if expert == EXPERTS { shared } else { routed };
                let index = if expert == EXPERTS { 0 } else { expert };
                Some((
                    bank.gate.info().dtype,
                    bank.down.info().dtype,
                    bank.planes(index)?,
                ))
            },
            caps,
        )?;
        // One prepared encoding per row, for the bank its slot reads: the routed
        // and shared banks can store different activation formats.
        let prepared: Vec<_> = inputs
            .iter()
            .map(|(x, _)| {
                expert_input::LayerInput::new(
                    x,
                    routed.gate.info().dtype,
                    shared.gate.info().dtype,
                    true,
                )
            })
            .collect();
        let operand = |row: usize, shared: bool| prepared.get(row)?.operand(shared);
        let (rows, stats) = expert_prefill::run_output(&mut self.cache, &plan, operand, weights)?;
        println!(
            "gpu_prefill_long layer={} keys={} unique_bytes={} windows={} subgroups={} requests={} overlapped={}",
            plan.layer,
            stats.keys,
            stats.upload_bytes,
            stats.windows,
            stats.subgroups,
            stats.requests,
            stats.overlapped,
        );
        Ok(rows)
    }

    /// Settle and retire the long workspaces while keeping the arena and keys.
    pub(crate) fn promote_long(&mut self) -> Result<(), String> {
        self.cache.promote_long()
    }

    /// Promotes the session from grouped prompt prefill to tokenwise decode.
    ///
    /// The caller promotes once, at the settled prompt boundary, so every card
    /// releases its wide grouped workspace and opens the stock decode one before
    /// the first scalar token. Resident experts, the arena cap, admission and the
    /// LRU are untouched; a card that cannot promote is retired and its slots
    /// fall back to the portable loop.
    pub(crate) fn promote_experts(&mut self) {
        self.cache.promote_experts();
    }

    pub(crate) fn combine(&mut self, layer: usize, rows: &[(f32, Vec<f32>)]) -> Option<Vec<f32>> {
        if self.host_combine {
            return None;
        }
        self.cache.combine(layer, rows)
    }

    /// Emit counters before the eval context is destroyed; byte peaks refer to
    /// the cache over its initial post-setup device allocation.
    pub fn finish(self) -> Result<(), String> {
        for (index, card) in self.cache.stats().into_iter().enumerate() {
            if let Some(mem) = card.memory {
                println!(
                    "gpu_experts card={index} requests={} hits={} misses={} cold_gpu={} evictions={} gpu_errors={} unavailable={} weight_upload_bytes={} peak_bytes={} budget_bytes={} initial_free_bytes={} min_free_bytes={}",
                    card.requests,
                    card.hits,
                    card.misses,
                    card.cold_gpu,
                    card.evictions,
                    card.gpu_errors,
                    card.unavailable,
                    mem.weight_upload_bytes,
                    mem.peak,
                    mem.budget,
                    mem.initial_free,
                    mem.min_free
                );
            }
        }
        if let Some((grouped, scalar)) = self.cache.pressure_counts() {
            println!("gpu_expert_pressure grouped_cold={grouped} scalar_cold={scalar}");
        }
        self.cache.close()
    }
}
