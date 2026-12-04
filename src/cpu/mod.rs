//! DEV-02 / MOD-02: single-token scalar target prefill and decode.
mod attention;
mod budget;
#[cfg(test)]
mod checkpoint;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod eval_profile;
mod gdn;
mod hc;
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod hc_qualification;
mod image;
mod moe;
pub mod numa;
mod packed;
mod ple;
mod ple_source;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod prefill;
mod qsa;
pub mod slices;

use core::fmt;
use std::sync::Arc;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::gpu_experts::{
    GdnDevice, GpuExperts, HcDevice, HybridOptions, QsaDevice, QsaKernel, QsaPrefillKernel,
    head::HeadDevice,
};
#[cfg(test)]
use crate::manifest::TensorInfo;
use crate::{
    model::{Attention, QfnConfig},
    pack::QfnPack,
};
use attention::{Gdn, Qsa};
pub use budget::{CpuStateBudgetError, next_step_state_bytes};
#[cfg(test)]
pub(crate) use checkpoint::{
    CpuCheckpoint, CpuCheckpointCounters, CpuCheckpointError, CpuCheckpointLayout, CpuGeneration,
    CpuStateSchema, RestoredCpu, checkpoint_cpu_counters, with_checkpoint_copy_hook,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use eval_profile::{Op, measure};
use gdn::GdnState;
use hc::{Mixer, scatter};
use image::Cursor;
pub(crate) use image::ImageRow;
use moe::Moe;
use numa::CpuExecution;
#[cfg(test)]
use packed::TensorSource;
use packed::{Binding, Packed};
use ple::{Ple, PleState, PleUpdate};
#[cfg(test)]
pub(crate) use ple_source::PackedPleRows;
use ple_source::TableSource;
use qsa::{QsaState, QsaUpdate};

/// An error never publishes a partial token: prior position and logical state survive.
#[derive(Debug)]
pub enum CpuError {
    InvalidToken {
        token_id: u32,
        vocab_size: u64,
    },
    ContextFull {
        limit: u64,
    },
    Tensor {
        name: String,
        detail: String,
    },
    Graph(&'static str),
    Allocation,
    NonFinite(&'static str),
    Gdn(&'static str),
    Qsa(&'static str),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    GpuQsa(String),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    GpuGdn(String),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    GpuHc(String),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    GpuRouter(String),
    Layer {
        index: usize,
        source: Box<CpuError>,
    },
}

impl fmt::Display for CpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidToken {
                token_id,
                vocab_size,
            } => write!(
                f,
                "QFN token {token_id} is outside vocabulary of {vocab_size} IDs"
            ),
            Self::ContextFull { limit } => write!(f, "QFN native context limit {limit} reached"),
            Self::Tensor { name, detail } => write!(f, "QFN tensor {name}: {detail}"),
            Self::Graph(detail) => write!(f, "QFN graph: {detail}"),
            Self::Allocation => f.write_str("CPU state or scratch allocation failed"),
            Self::NonFinite(site) => write!(f, "QFN {site} contains a non-finite value"),
            Self::Gdn(detail) => write!(f, "GDN: {detail}"),
            Self::Qsa(detail) => write!(f, "QSA: {detail}"),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::GpuQsa(error) => write!(f, "CUDA QSA: {error}"),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::GpuGdn(error) => write!(f, "CUDA GDN: {error}"),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::GpuHc(error) => write!(f, "CUDA HC: {error}"),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::GpuRouter(error) => write!(f, "CUDA router: {error}"),
            Self::Layer { index, source } => write!(f, "QFN layer {index}: {source}"),
        }
    }
}

impl std::error::Error for CpuError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Layer { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

/// Only explicit eval callers supply a device. Serving has no exec handle.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
enum EvalDevice<'step, 'pack> {
    Experts(&'step mut GpuExperts<'pack>),
    Mixers(&'step mut DeviceMixers<'pack>),
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl<'pack> EvalDevice<'_, 'pack> {
    fn reborrow(&mut self) -> EvalDevice<'_, 'pack> {
        match self {
            Self::Experts(device) => EvalDevice::Experts(device),
            Self::Mixers(devices) => EvalDevice::Mixers(devices),
        }
    }
}

enum TokenMixer {
    Gdn(Gdn),
    Qsa(Qsa),
}

enum LayerState {
    Gdn(GdnState),
    Qsa(QsaState),
}

enum Pending {
    Gdn(GdnState),
    Qsa(QsaUpdate),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    GdnDevice,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    QsaDevice,
}

struct PreparedStep {
    layers: Vec<Pending>,
    ple: PleUpdate,
    logits: Vec<f32>,
    media: Option<Cursor>,
}

impl LayerState {
    fn commit(&mut self, delta: Pending) {
        match (self, delta) {
            (Self::Gdn(state), Pending::Gdn(next)) => *state = next,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            (Self::Gdn(state), Pending::GdnDevice) => debug_assert_eq!(state.logical_f32_len(), 0),
            (Self::Qsa(state), Pending::Qsa(next)) => state.commit(next),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            (Self::Qsa(_), Pending::QsaDevice) => {}
            _ => unreachable!("state and prepared delta are paired by the graph"),
        }
    }
}

struct Layer {
    attention: Mixer,
    mixer: TokenMixer,
    ffn: Mixer,
    moe: Moe,
}

impl Layer {
    fn load(
        source: Binding<'_>,
        cfg: &QfnConfig,
        index: usize,
        kind: Attention,
    ) -> Result<(Self, LayerState), CpuError> {
        let width = cfg.embedding_width as usize;
        let count = cfg.hc_count as usize;
        let rank = cfg.hc_rank as usize;
        let (mixer, state) = match kind {
            Attention::Gdn => {
                let m = Gdn::load(source, index, cfg)?;
                let state = m.state()?;
                (TokenMixer::Gdn(m), LayerState::Gdn(state))
            }
            Attention::Qsa { compression_ratio } => (
                TokenMixer::Qsa(Qsa::load(source, index, cfg, compression_ratio as usize)?),
                LayerState::Qsa(QsaState::default()),
            ),
        };
        let layer = Self {
            attention: Mixer::load(
                source,
                &format!("blk.{index}.hc_attn_"),
                width,
                count,
                rank,
                false,
            )?,
            mixer,
            ffn: Mixer::load(
                source,
                &format!("blk.{index}.hc_ffn_"),
                width,
                count,
                rank,
                false,
            )?,
            moe: Moe::load(
                source,
                index,
                width,
                cfg.moe.expert_width as usize,
                cfg.moe.shared_expert_width as usize,
                cfg.moe.expert_count as usize,
                cfg.moe.top_k as usize,
            )?,
        };
        Ok((layer, state))
    }

    fn prepare(
        &self,
        state: &mut LayerState,
        x: &mut [f32],
        width: usize,
        eps: f32,
        media_axes: Option<[u32; 3]>,
        mut slice: Option<&mut slices::LayerCapture<'_>>,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] mut gpu: Option<(
            usize,
            usize,
            EvalDevice<'_, '_>,
        )>,
    ) -> Result<Pending, CpuError> {
        let (pending, mixed, injection) = self.prepare_expert_input::<false>(
            state,
            x,
            width,
            eps,
            media_axes,
            slice.as_deref_mut(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            gpu.as_mut()
                .map(|(pos, index, gpu)| (*pos, *index, gpu.reborrow())),
        )?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let y = match gpu {
            Some((_, i, EvalDevice::Experts(experts))) => {
                self.moe.run_gpu(&mixed, i, experts, None)
            }
            Some((_, i, EvalDevice::Mixers(devices))) => {
                if let Some(experts) = devices.experts.as_mut() {
                    self.moe.run_gpu(
                        &mixed,
                        i,
                        experts,
                        devices.hc.as_mut().filter(|hc| hc.has_router()),
                    )
                } else {
                    self.moe.run(&mixed)
                }
            }
            None => self.moe.run(&mixed),
        }?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let y = self.moe.run(&mixed)?;
        if let Some(slice) = slice {
            slice.record("moe", &[&mixed, &y])?;
        }
        Self::scatter_expert(x, &y, &injection)?;
        Ok(pending)
    }

    fn prepare_expert_input<const PREFILL: bool>(
        &self,
        state: &mut LayerState,
        x: &mut [f32],
        width: usize,
        eps: f32,
        media_axes: Option<[u32; 3]>,
        mut slice: Option<&mut slices::LayerCapture<'_>>,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] gpu: Option<(
            usize,
            usize,
            EvalDevice<'_, '_>,
        )>,
    ) -> Result<(Pending, Vec<f32>, Vec<f32>), CpuError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let (qsa, gdn, mut hc) = match gpu {
            Some((pos, layer, EvalDevice::Mixers(devices))) => {
                let qsa = devices
                    .qsa
                    .as_mut()
                    .filter(|qsa| qsa.manages(layer))
                    .map(|qsa| (pos, layer, qsa));
                let gdn = devices
                    .gdn
                    .as_mut()
                    .filter(|gdn| gdn.manages(layer))
                    .map(|gdn| (pos, layer, gdn));
                let hc = devices.hc.as_mut().map(|device| (layer, device));
                (qsa, gdn, hc)
            }
            Some((_, _, EvalDevice::Experts(_))) | None => (None, None, None),
        };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let (mixed, injection) = match hc.as_mut() {
            Some((layer, device)) => {
                measure(Op::CudaHc, || device.mix(*layer, false, x)).map_err(CpuError::GpuHc)
            }
            None => measure(Op::HcAttention, || self.attention.mix(x, width, eps)),
        }?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let (mixed, injection) = self.attention.mix(x, width, eps)?;
        if let Some(slice) = slice.as_deref_mut() {
            slice.record("hc-attn", &[x, &mixed, &injection])?;
        }
        let (y, pending) = match (&self.mixer, state) {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            (TokenMixer::Gdn(_), LayerState::Gdn(_)) if gdn.is_some() => {
                let (pos, layer, device) = gdn.expect("matched a device-owned GDN layer");
                let y = measure(Op::CudaGdn, || {
                    if PREFILL {
                        device.prepare_prefill(pos, layer, &mixed)
                    } else {
                        device.prepare(pos, layer, &mixed)
                    }
                })
                .map_err(CpuError::GpuGdn)?;
                (y, Pending::GdnDevice)
            }
            (TokenMixer::Gdn(m), LayerState::Gdn(s)) => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let (y, next) = measure(Op::CpuGdn, || m.prepare(s, &mixed))?;
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                let (y, next) = m.prepare(s, &mixed)?;
                (y, Pending::Gdn(next))
            }
            (TokenMixer::Qsa(m), LayerState::Qsa(s)) if media_axes.is_some() => {
                let (y, next) = m.prepare_media(s, &mixed, media_axes.expect("matched media"))?;
                (y, Pending::Qsa(next))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            (TokenMixer::Qsa(_), LayerState::Qsa(_))
                if qsa.as_ref().is_some_and(|(_, _, device)| device.is_full()) =>
            {
                let (pos, layer, device) = qsa.expect("matched a full QSA layer");
                let y = measure(Op::CudaQsa, || {
                    if PREFILL {
                        device.prepare_prefill(pos, layer, &mixed)
                    } else {
                        device.prepare_full(layer, pos, &mixed)
                    }
                })
                .map_err(CpuError::GpuQsa)?;
                (y, Pending::QsaDevice)
            }
            (TokenMixer::Qsa(m), LayerState::Qsa(s)) => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let (y, next) = measure(Op::CpuQsa, || {
                    m.prepare(s, &mixed, qsa.map(|(_, layer, device)| (layer, device)))
                })?;
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                let (y, next) = m.prepare(s, &mixed)?;
                (y, Pending::Qsa(next))
            }
            _ => unreachable!("bound layer and state are paired by the graph"),
        };
        if let Some(slice) = slice.as_deref_mut() {
            slice.mixer(&mixed, &y, &pending)?;
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        measure(Op::HcScatter, || scatter(x, &y, &injection));
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        scatter(x, &y, &injection);

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let (mixed, injection) = match hc.as_mut() {
            Some((layer, device)) => {
                measure(Op::CudaHc, || device.mix(*layer, true, x)).map_err(CpuError::GpuHc)
            }
            None => measure(Op::HcFfn, || self.ffn.mix(x, width, eps)),
        }?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let (mixed, injection) = self.ffn.mix(x, width, eps)?;
        if let Some(slice) = slice.as_deref_mut() {
            slice.record("hc-ffn", &[x, &mixed, &injection])?;
        }
        Ok((pending, mixed, injection))
    }

    fn scatter_expert(x: &mut [f32], y: &[f32], injection: &[f32]) -> Result<(), CpuError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        measure(Op::HcScatter, || scatter(x, y, injection));
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        scatter(x, y, injection);
        finite(x, "HC residual")
    }
}

// Keep the borrowed handle small; only a caller opting into ownership allocates a config.
enum CpuConfig<'a> {
    Borrowed(&'a QfnConfig),
    Owned(Arc<QfnConfig>),
}

impl CpuConfig<'_> {
    fn as_ref(&self) -> &QfnConfig {
        match self {
            Self::Borrowed(cfg) => cfg,
            Self::Owned(cfg) => cfg,
        }
    }
}

struct BoundGraph {
    embedding: Packed,
    layers: Vec<Layer>,
    ple: Ple,
    head: Mixer,
    output: Packed,
}

struct Frontier {
    // Same length, order and variants as the graph's layers. Bind inserts both
    // together and commit only updates existing entries, never their order or kind.
    layers: Vec<LayerState>,
    ple: PleState,
    pos: u64,
    media: Option<Cursor>,
}

/// Ordered state for one text sequence and one validated pinned QFN pack.
/// Create a fresh instance to start at position zero; there is no rewind or rebasing.
pub struct QfnCpu<'a> {
    cfg: CpuConfig<'a>,
    graph: Arc<BoundGraph>,
    frontier: Frontier,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct DeviceMixers<'pack> {
    experts: Option<GpuExperts<'pack>>,
    qsa: Option<QsaDevice>,
    gdn: Option<GdnDevice>,
    hc: Option<HcDevice>,
    head: Option<HeadDevice>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
enum RouterAdmission<'a> {
    Scalar(&'a std::path::Path),
    Prefill(&'a std::path::Path),
}

/// Development eval with exclusive ownership of the CPU and CUDA token
/// frontiers. Neither half can be detached, checkpointed or rebound.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub struct GpuMixerEval<'pack> {
    cpu: QfnCpu<'pack>,
    devices: DeviceMixers<'pack>,
    dense_prompt: Option<prefill::Schedule>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl<'pack> GpuMixerEval<'pack> {
    pub fn open(
        pack: &'pack QfnPack,
        cubin: &std::path::Path,
        tokens: usize,
        preset: &str,
    ) -> Result<Self, String> {
        Self::open_with_mixers(pack, tokens, Some((cubin, preset)), None)
    }

    pub fn open_with_mixers(
        pack: &'pack QfnPack,
        tokens: usize,
        qsa: Option<(&std::path::Path, &str)>,
        gdn: Option<(&std::path::Path, bool)>,
    ) -> Result<Self, String> {
        Self::open_hybrid(
            pack,
            tokens,
            qsa.map(|(path, preset)| (path, preset, false, false)),
            gdn,
            None,
            None,
            None,
        )
    }

    /// Eval-only placement. Size both stateful mixers before the expert caches
    /// sample their physical headroom. Only the shared host owns commit.
    pub fn open_hybrid(
        pack: &'pack QfnPack,
        tokens: usize,
        qsa: Option<(&std::path::Path, &str, bool, bool)>,
        gdn: Option<(&std::path::Path, bool)>,
        hc: Option<&std::path::Path>,
        experts: Option<&std::path::Path>,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        // No resolved options here, so this constructor keeps the session
        // defaults: auto prompt attention, which only a layer-major admission can
        // reach.
        Self::open_devices(
            pack,
            tokens,
            qsa,
            QsaPrefillKernel::Auto,
            gdn,
            hc,
            experts,
            None,
            None,
            None,
            None,
            execution,
        )
    }

    /// Eval-only head and optional routed-gate placement; serving is unchanged.
    pub fn open_eval_with_head(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        head: &std::path::Path,
        router: Option<&std::path::Path>,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        Self::open_prompt_eval(pack, tokens, options, head, router, None, execution)
    }

    /// Like the full eval constructor, but an explicit dense prompt width
    /// reserves its chunk scratch before the expert arena sizes its cache.
    /// A session admitted this way cannot execute scalar steps.
    pub fn open_prompt_eval(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        head: &std::path::Path,
        router: Option<&std::path::Path>,
        dense_width: Option<usize>,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        Self::open_devices(
            pack,
            tokens,
            options.qsa(),
            options.qsa_prefill_kernel(),
            options.gdn(),
            options.hc(),
            options.experts(),
            Some(head),
            None,
            router.map(RouterAdmission::Scalar),
            dense_width.map(prefill::Schedule::Chunks),
            execution,
        )
    }

    /// Eval-only admission for one whole prompt over bounded mixer tiles.
    #[doc(hidden)]
    pub fn open_layer_prompt_eval(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        head: &std::path::Path,
        router: Option<&std::path::Path>,
        router_prefill: Option<&std::path::Path>,
        tile: usize,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        if !(1..=Self::LAYER_PROMPT_MAX).contains(&tokens) {
            return Err("layer-major eval requires 1–4096 tokens".into());
        }
        let router = match (router, router_prefill) {
            (Some(_), Some(_)) => {
                return Err(
                    "choose only one of DAFLASH_ROUTER_CUBIN and DAFLASH_ROUTER_PREFILL_CUBIN"
                        .into(),
                );
            }
            (Some(path), None) => Some(RouterAdmission::Scalar(path)),
            (None, Some(path)) => {
                if path.as_os_str().is_empty() {
                    return Err("DAFLASH_ROUTER_PREFILL_CUBIN must name a cubin".into());
                }
                Some(RouterAdmission::Prefill(path))
            }
            (None, None) => None,
        };
        Self::open_devices(
            pack,
            tokens,
            options.qsa(),
            options.qsa_prefill_kernel(),
            options.gdn(),
            options.hc(),
            options.experts(),
            Some(head),
            None,
            router,
            Some(prefill::Schedule::LayerMajor {
                tile,
                decode_prompt: None,
            }),
            execution,
        )
    }

    /// Serve the resolved startup graph without mutating the process environment.
    pub fn open_configured(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        Self::open_resolved(pack, tokens, options, None, execution)
    }

    /// Reserve dense prompt workspaces using a resolved serving configuration.
    /// The returned session must complete `prefill_for_decode` before stepping.
    pub fn open_configured_prefill(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        width: usize,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        Self::open_resolved(
            pack,
            tokens,
            options,
            Some(prefill::Schedule::Chunks(width)),
            execution,
        )
    }

    /// Admit one exact layer-major prompt and reserve mixer state for later
    /// decode. `tokens` is total session capacity (prompt plus decode), while
    /// `tile` only bounds mixer workspaces. Call `prefill_for_decode` once
    /// with exactly `prompt_len` IDs and the same tile.
    pub fn open_configured_layer_prefill(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        prompt_len: usize,
        tile: usize,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        prefill::validate_layer_capacity(prompt_len, tokens, pack.schema().config.context_length)?;
        if options.prefill().is_none() {
            return Err(
                "configured layer-major prefill requires a dense-capable serving configuration"
                    .into(),
            );
        }
        let schedule = prefill::Schedule::LayerMajor {
            tile,
            decode_prompt: Some(prompt_len),
        };
        Self::open_resolved(pack, tokens, options, Some(schedule), execution)
    }

    fn open_resolved(
        pack: &'pack QfnPack,
        tokens: usize,
        options: &HybridOptions,
        dense_prompt: Option<prefill::Schedule>,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        let policy = options
            .expert_policy()
            .ok_or("missing resolved expert policy")?;
        Self::open_devices(
            pack,
            tokens,
            options.qsa(),
            options.qsa_prefill_kernel(),
            options.gdn(),
            options.hc(),
            options.experts(),
            options.head(),
            Some(policy),
            None,
            dense_prompt,
            execution,
        )
    }

    fn open_devices(
        pack: &'pack QfnPack,
        tokens: usize,
        qsa: Option<(&std::path::Path, &str, bool, bool)>,
        qsa_prefill: QsaPrefillKernel,
        gdn: Option<(&std::path::Path, bool)>,
        hc: Option<&std::path::Path>,
        experts: Option<&std::path::Path>,
        head: Option<&std::path::Path>,
        expert_policy: Option<crate::gpu_experts::ExpertOptions>,
        router: Option<RouterAdmission<'_>>,
        dense_prompt: Option<prefill::Schedule>,
        execution: Option<Arc<CpuExecution>>,
    ) -> Result<Self, String> {
        let dense_width = dense_prompt.map(prefill::Schedule::tile);
        use crate::gpu_experts::{
            ExpertOptions, MixerContext, mixer_cards, open_gdn_in, open_qsa_in,
        };
        let layer_rows = dense_prompt.and_then(prefill::Schedule::decode_prompt);
        let layer_policy = match dense_prompt {
            Some(prefill::Schedule::LayerMajor { .. }) => Some(match expert_policy {
                Some(policy) => policy,
                None => ExpertOptions::from_env()?,
            }),
            _ => None,
        };
        if let Some(router) = &router
            && (experts.is_none() || hc.is_none())
        {
            let selector = match router {
                RouterAdmission::Scalar(_) => "DAFLASH_ROUTER_CUBIN",
                RouterAdmission::Prefill(_) => "DAFLASH_ROUTER_PREFILL_CUBIN",
            };
            return Err(format!(
                "{selector} requires --gpu-experts and DAFLASH_HC_CUBIN"
            ));
        }
        if let Some(width) = dense_width
            && (!(2..=Self::PREFILL_MAX_CHUNK).contains(&width)
                || tokens == 0
                || !qsa.is_some_and(|(_, _, all, full)| all && full)
                || !gdn.is_some_and(|(_, all)| all)
                || hc.is_none()
                || experts.is_none()
                || head.is_none())
        {
            return Err("dense prefill requires a bounded fresh prompt and all GPU mixers, head and experts".into());
        }
        let mut cpu = match execution {
            Some(execution) => QfnCpu::with_execution(pack, execution),
            None => QfnCpu::new(pack),
        }
        .map_err(|error| error.to_string())?;
        let cards = mixer_cards(experts.is_some())?;
        let first = cards[0];
        // Use one owner for the enabled GPU0 mixers. Configured experts
        // can also lease it after the mixer workspaces have been reserved.
        let mixer_count = [qsa.is_some(), gdn.is_some(), hc.is_some(), head.is_some()]
            .into_iter()
            .filter(|&enabled| enabled)
            .count();
        let shared = (mixer_count > 1)
            .then(|| MixerContext::open(first))
            .transpose()?;
        let owner = shared.as_ref();
        let mut qsa = qsa
            .map(|(path, preset, all, full)| {
                let kernel = match preset {
                    "ordinary" => QsaKernel::Ordinary,
                    "online" => QsaKernel::Online,
                    _ => return Err("DAFLASH_QSA_KERNEL must be ordinary or online".into()),
                };
                open_qsa_in(pack, path, tokens, kernel, all, full, first, owner)
            })
            .transpose()?;
        let mut gdn = gdn
            .map(|(path, all)| open_gdn_in(pack, path, all, first, owner))
            .transpose()?;
        let mut hc = hc
            .map(|path| HcDevice::open_in(pack, path, first, owner))
            .transpose()?;
        // Charge head and router backing before the expert arena reads free VRAM.
        let head = head
            .map(|path| HeadDevice::open_in(pack, path, first, owner))
            .transpose()?;
        if let Some(router) = &router {
            let hc = hc.as_mut().expect("validated HC option");
            match router {
                RouterAdmission::Scalar(path) => hc.admit_router(pack, path, None)?,
                RouterAdmission::Prefill(path) => hc.admit_router(pack, path, Some(tokens))?,
            }
        }
        if shared.is_some() {
            println!(
                "gpu_mixers context_count=1 devices={mixer_count} router={}",
                router.is_some()
            );
        }
        if let Some(width) = dense_width {
            let capacity = width.min(layer_rows.unwrap_or(tokens));
            gdn.as_mut()
                .expect("dense GDN was validated")
                .reserve_prefill(capacity)?;
            qsa.as_mut()
                .expect("dense QSA was validated")
                .reserve_prefill(capacity)?;
            // Only the layer-major prompt takes the page-tiled attention; the
            // token-chunk schedule keeps the per-position path it was qualified
            // with, and an explicit ordinary selector keeps it on both.
            if matches!(dense_prompt, Some(prefill::Schedule::LayerMajor { .. })) {
                let (attention, fallback) = match qsa_prefill {
                    QsaPrefillKernel::Ordinary => ("per-position", "configured"),
                    QsaPrefillKernel::Auto => {
                        let arm = qsa
                            .as_mut()
                            .expect("dense QSA was validated")
                            .arm_tiled_prefill()?;
                        match arm.fallback() {
                            None => ("tiled", "none"),
                            Some(reason) => ("per-position", reason),
                        }
                    }
                };
                println!("gpu_qsa_prefill attention={attention} fallback={fallback}");
            }
            hc.as_mut()
                .expect("dense HC was validated")
                .reserve_prefill(capacity)?;
            println!("gpu_dense_prefill capacity={capacity} chunk={width}");
        }
        let experts_path = experts;
        let experts = experts_path
            .map(|path| match (layer_rows, layer_policy, expert_policy) {
                (Some(rows), Some(policy), _) => GpuExperts::open_cards_long_for_decode(
                    pack,
                    path,
                    &cards,
                    rows,
                    policy,
                    owner.expect("validated GPU0 mixer owner"),
                ),
                (None, Some(policy), _) => {
                    GpuExperts::open_cards_long(pack, path, &cards, tokens, policy)
                }
                (_, None, Some(policy)) => GpuExperts::open_cards_with_options(
                    pack,
                    path,
                    &cards,
                    true,
                    policy,
                    dense_width,
                    owner,
                ),
                (_, None, None) => GpuExperts::open_cards_in(pack, path, &cards, true, owner),
            })
            .transpose()?;
        if let Some(gdn) = &gdn {
            for (index, state) in cpu.frontier.layers.iter_mut().enumerate() {
                if let LayerState::Gdn(state) = state
                    && gdn.manages(index)
                {
                    state.release_for_device();
                }
            }
        }
        Ok(Self {
            cpu,
            devices: DeviceMixers {
                experts,
                qsa,
                gdn,
                hc,
                head,
            },
            dense_prompt,
        })
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, CpuError> {
        if self.dense_prompt.is_some() {
            return Err(CpuError::Graph(
                "dense prefill eval cannot execute scalar steps",
            ));
        }
        self.cpu
            .step_inner(token, None, Some(EvalDevice::Mixers(&mut self.devices)))
    }

    pub fn position(&self) -> u64 {
        self.cpu.position()
    }

    pub fn profile_residual_cpu(&self) {
        eval_profile::enable();
    }

    pub fn finish(self) -> Result<(), String> {
        eval_profile::emit();
        if let Some(experts) = self.devices.experts {
            experts.finish()?;
        }
        if let Some(gdn) = self.devices.gdn {
            crate::gpu_experts::finish_gdn(gdn)?;
        }
        if let Some(qsa) = self.devices.qsa {
            crate::gpu_experts::finish_qsa(qsa)?;
        }
        if let Some(hc) = self.devices.hc {
            crate::gpu_experts::finish_hc(hc)?;
        }
        if let Some(head) = self.devices.head {
            head.close()?;
        }
        Ok(())
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub type GpuQsaEval<'a> = GpuMixerEval<'a>;

impl<'a> QfnCpu<'a> {
    /// Bind the exact graph to this immutable pack without copying packed projections.
    pub fn new(pack: &'a QfnPack) -> Result<Self, CpuError> {
        let schema = pack.schema();
        Self::bind_with_table(
            &schema.config,
            TableSource::Mapped(&schema.native_ple),
            Binding::serial(&|name| pack.tensor(name)),
        )
    }

    /// Bind this sequence to a shared CPU execution handle. The handle owns the
    /// workers; it does not own or publish a sequence frontier.
    pub fn with_execution(
        pack: &'a QfnPack,
        execution: Arc<CpuExecution>,
    ) -> Result<Self, CpuError> {
        let schema = pack.schema();
        Self::bind_with_table(
            &schema.config,
            TableSource::Mapped(&schema.native_ple),
            Binding {
                source: &|name| pack.tensor(name),
                execution: Some(&execution),
                homes: None,
            },
        )
    }

    /// Bind a layout constructed from this pack. The executor must cover
    /// the same node IDs in plan order, even when using fewer cores per node.
    pub fn with_homed_execution(
        weights: &numa::HomedWeights<'a>,
        execution: Arc<CpuExecution>,
    ) -> Result<Self, CpuError> {
        if execution.nodes() != Some(weights.nodes.as_slice()) {
            return Err(CpuError::Graph("CPU pools do not match the weight homes"));
        }
        let pack = weights.pack;
        let schema = pack.schema();
        Self::bind_with_table(
            &schema.config,
            TableSource::Mapped(&schema.native_ple),
            Binding {
                source: &|name| pack.tensor(name),
                execution: Some(&execution),
                homes: Some(&weights.tensors),
            },
        )
    }

    #[cfg(test)]
    fn bind(
        cfg: &'a QfnConfig,
        native_ple: &TensorInfo,
        source: TensorSource<'_>,
    ) -> Result<Self, CpuError> {
        Self::bind_with_table(
            cfg,
            TableSource::Mapped(native_ple),
            Binding::serial(source),
        )
    }

    #[cfg(test)]
    pub(crate) fn bind_with_ple_rows(
        cfg: &'a QfnConfig,
        native_ple: &TensorInfo,
        rows: Arc<dyn PackedPleRows>,
        source: TensorSource<'_>,
    ) -> Result<Self, CpuError> {
        Self::bind_with_table(
            cfg,
            TableSource::Demand(native_ple, rows),
            Binding::serial(source),
        )
    }

    fn bind_with_table(
        cfg: &'a QfnConfig,
        table: TableSource<'_>,
        source: Binding<'_>,
    ) -> Result<Self, CpuError> {
        let width = cfg.embedding_width as usize;
        let count = cfg.hc_count as usize;
        let rank = cfg.hc_rank as usize;
        let vocabulary = cfg.vocab_size as usize;
        if !matches!(cfg.layers.get(cfg.ple.layer as usize), Some(Attention::Gdn)) {
            return Err(CpuError::Graph("PLE layer must be a target GDN layer"));
        }
        if cfg.moe.top_k == 0 || cfg.moe.top_k > cfg.moe.expert_count {
            return Err(CpuError::Graph("invalid routed expert count"));
        }
        let mut layers = Vec::new();
        let mut states = Vec::new();
        layers
            .try_reserve_exact(cfg.layers.len())
            .map_err(|_| CpuError::Allocation)?;
        states
            .try_reserve_exact(cfg.layers.len())
            .map_err(|_| CpuError::Allocation)?;
        for (index, &kind) in cfg.layers.iter().enumerate() {
            let (layer, state) = Layer::load(source, cfg, index, kind)
                .map_err(|source| layer_error(index, source))?;
            layers.push(layer);
            states.push(state);
        }
        let ple = Ple::load(source, table, cfg.ple, width, count)?;
        let ple_state = ple.state()?;
        Ok(Self {
            cfg: CpuConfig::Borrowed(cfg),
            graph: Arc::new(BoundGraph {
                embedding: Packed::bind(source, "token_embd.weight", &[width, vocabulary])?,
                layers,
                ple,
                head: Mixer::load(source, "output_hc_", width, count, rank, true)?,
                output: Packed::bind(source, "output.weight", &[width, vocabulary])?,
            }),
            frontier: Frontier {
                layers: states,
                ple: ple_state,
                pos: 0,
                media: None,
            },
        })
    }

    /// Consume this executor and release its borrow of the pack's configuration.
    ///
    /// Preserves the committed position and moves all state and tensor views without rebinding
    /// or copying their buffers. The first conversion allocates and copies only the configuration;
    /// an already owned configuration is moved as-is. Any live state reservation must stay held:
    /// this conversion neither acquires nor releases a reservation.
    pub fn into_owned(self) -> QfnCpu<'static> {
        QfnCpu {
            cfg: CpuConfig::Owned(match self.cfg {
                CpuConfig::Borrowed(cfg) => Arc::new(*cfg),
                CpuConfig::Owned(cfg) => cfg,
            }),
            graph: self.graph,
            frontier: self.frontier,
        }
    }

    /// Number of successfully consumed token IDs.
    pub fn position(&self) -> u64 {
        self.frontier.pos
    }

    /// Consume one token at the next position and return next-token logits in vocabulary ID order.
    /// Prefill uses exactly the same operation as decode. No synthetic logits are returned on error.
    pub fn step(&mut self, token_id: u32) -> Result<Vec<f32>, CpuError> {
        self.step_inner(
            token_id,
            None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            None,
        )
    }

    /// Consume one token with an explicitly owned eval expert session.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn step_with_gpu_experts(
        &mut self,
        token_id: u32,
        gpu: &mut GpuExperts<'_>,
    ) -> Result<Vec<f32>, CpuError> {
        if !std::ptr::eq(self.cfg.as_ref(), &gpu.pack().schema().config) {
            return Err(CpuError::Graph(
                "GPU experts belong to a different eval pack",
            ));
        }
        self.step_inner(token_id, None, Some(EvalDevice::Experts(gpu)))
    }

    /// Whether this session can enter a text-only wave or device route.
    pub(crate) fn is_text_wave_eligible(&self) -> bool {
        self.frontier.media.is_none()
    }

    /// Consume one projected image row on the CPU. The logical frontier and
    /// rotary cursor advance together only after every layer and head succeed.
    pub(crate) fn step_image(&mut self, row: ImageRow<'_>) -> Result<Vec<f32>, CpuError> {
        #[cfg(test)]
        checkpoint::instrumentation::step_attempt();
        let cfg = self.cfg.as_ref();
        if row.values.len() != cfg.embedding_width as usize {
            return Err(CpuError::Graph("image embedding width does not match QFN"));
        }
        let (axes, next) = Cursor::image(
            self.frontier.media,
            self.frontier.pos,
            &row,
            cfg.context_length,
        )?;
        let token_id = cfg.ple.image_token_id;
        let token_id = if token_id == 0 {
            cfg.ple.eos_token_id
        } else {
            token_id
        };
        if token_id >= cfg.vocab_size {
            return Err(CpuError::Graph("invalid image PLE token ID"));
        }
        let prepared = self.prepare_graph_step_inner(
            token_id as u32,
            Some(row.values),
            Some((axes, next)),
            None,
            #[cfg(test)]
            None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            None,
        )?;
        Ok(self.commit_step(prepared))
    }

    fn step_inner(
        &mut self,
        token_id: u32,
        slice: Option<&mut slices::Capture>,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] mut gpu: Option<
            EvalDevice<'_, '_>,
        >,
    ) -> Result<Vec<f32>, CpuError> {
        #[cfg(test)]
        checkpoint::instrumentation::step_attempt();
        let cfg = self.cfg.as_ref();
        if u64::from(token_id) >= cfg.vocab_size {
            return Err(CpuError::InvalidToken {
                token_id,
                vocab_size: cfg.vocab_size,
            });
        }
        if self.position() >= cfg.context_length {
            return Err(CpuError::ContextFull {
                limit: cfg.context_length,
            });
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let pos = self.position() as usize;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if gpu.is_some() && !self.is_text_wave_eligible() {
            return Err(CpuError::Graph(
                "device step does not support image history",
            ));
        }
        let media = self.frontier.media.map(Cursor::text).transpose()?;
        let prepared = self.prepare_graph_step_inner(
            token_id,
            None,
            media,
            slice,
            #[cfg(test)]
            None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            gpu.as_mut().map(EvalDevice::reborrow),
        )?;
        // Publish only after the entire token, including logits, succeeded.
        // Neither commit can allocate or enqueue.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(EvalDevice::Mixers(devices)) = gpu {
            if let Some(gdn) = devices.gdn.as_ref()
                && !gdn.ready(pos)
            {
                return Err(CpuError::Graph("incomplete staged GDN token"));
            }
            if let Some(qsa) = devices.qsa.as_ref()
                && !qsa.ready(pos)
            {
                return Err(CpuError::Graph("incomplete staged QSA token"));
            }
            if let Some(qsa) = devices.qsa.as_mut() {
                qsa.commit(pos);
            }
            if let Some(gdn) = devices.gdn.as_mut() {
                gdn.commit(pos);
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        return Ok(measure(Op::Commit, || self.commit_step(prepared)));
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Ok(self.commit_step(prepared))
    }

    #[cfg(test)]
    fn prepare_step(&mut self, token_id: u32) -> Result<PreparedStep, CpuError> {
        self.prepare_graph_step(token_id, None)
    }

    #[cfg(test)]
    fn prepare_graph_step(
        &mut self,
        token_id: u32,
        capture: Option<&mut boundary_diff::Capture>,
    ) -> Result<PreparedStep, CpuError> {
        let media = self.frontier.media.map(Cursor::text).transpose()?;
        self.prepare_graph_step_inner(
            token_id,
            None,
            media,
            None,
            capture,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            None,
        )
    }

    fn prepare_graph_step_inner(
        &mut self,
        token_id: u32,
        image: Option<&[f32]>,
        media: Option<([u32; 3], Cursor)>,
        mut slice: Option<&mut slices::Capture>,
        #[cfg(test)] mut capture: Option<&mut boundary_diff::Capture>,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] mut gpu: Option<
            EvalDevice<'_, '_>,
        >,
    ) -> Result<PreparedStep, CpuError> {
        #[cfg(test)]
        checkpoint::instrumentation::step_prepare();
        let cfg = self.cfg.as_ref();
        let width = cfg.embedding_width as usize;
        let eps = cfg.rms_epsilon as f32;
        let text;
        let embedding = if let Some(values) = image {
            finite(values, "image embedding")?;
            values
        } else {
            let read = || self.graph.embedding.read_row(token_id as usize);
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            let read = || measure(Op::Embedding, read);
            text = read()?;
            finite(&text, "token embedding")?;
            &text
        };
        let mut x = zeros(width * cfg.hc_count as usize)?;
        for stream in x.chunks_exact_mut(width) {
            stream.copy_from_slice(embedding);
        }
        #[cfg(test)]
        if let Some(trace) = capture.as_deref_mut() {
            trace.record(boundary_diff::Stage::Embedding, &x);
        }

        let mut deltas = Vec::new();
        deltas
            .try_reserve_exact(self.graph.layers.len())
            .map_err(|_| CpuError::Allocation)?;
        let mut ple_delta = None;
        for (i, (layer, state)) in self
            .graph
            .layers
            .iter()
            .zip(&mut self.frontier.layers)
            .enumerate()
        {
            if i == cfg.ple.layer as usize {
                let before = slice.as_ref().map(|_| x.clone());
                let prepare = || {
                    self.graph
                        .ple
                        .prepare(&self.frontier.ple, token_id, &mut x, width, eps)
                };
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let delta = measure(Op::Ple, prepare);
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                let delta = prepare();
                let delta = delta.map_err(|source| layer_error(i, source))?;
                if let (Some(slice), Some(before)) = (slice.as_deref_mut(), before) {
                    slice.record(
                        self.frontier.pos as usize,
                        "ple",
                        &[&before, &x, delta.slice_row()],
                    )?;
                }
                ple_delta = Some(delta);
                #[cfg(test)]
                if let Some(trace) = capture.as_deref_mut() {
                    trace.after_ple(i, &mut x);
                }
            }
            let before = slice.as_ref().map(|_| x.clone());
            let mut layer_slice = slice
                .as_deref_mut()
                .map(|slice| slice.layer(i, self.frontier.pos as usize));
            deltas.push(
                layer
                    .prepare(
                        state,
                        &mut x,
                        width,
                        eps,
                        media.map(|(axes, _)| axes),
                        layer_slice.as_mut(),
                        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                        gpu.as_mut()
                            .map(|gpu| (self.frontier.pos as usize, i, gpu.reborrow())),
                    )
                    .map_err(|source| layer_error(i, source))?,
            );
            if let (Some(mut slice), Some(before)) = (layer_slice, before) {
                slice.record("layer", &[&before, &x])?;
            }
            #[cfg(test)]
            if let Some(trace) = capture.as_deref_mut() {
                trace.record(boundary_diff::Stage::LayerResidual(i), &x);
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let (mixed, _) = measure(Op::HeadMix, || self.graph.head.mix(&x, width, eps))?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let (mixed, _) = self.graph.head.mix(&x, width, eps)?;
        #[cfg(test)]
        if let Some(trace) = capture.as_deref_mut() {
            trace.record(boundary_diff::Stage::HeadInput, &mixed);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let logits = self.graph.project_head(
            &mixed,
            cfg.vocab_size as usize,
            gpu.and_then(|gpu| match gpu {
                EvalDevice::Mixers(devices) => devices.head.as_mut(),
                EvalDevice::Experts(_) => None,
            }),
        )?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let logits = self.graph.project_head(&mixed)?;
        if let Some(slice) = slice {
            slice.record(self.frontier.pos as usize, "head", &[&x, &logits])?;
        }
        #[cfg(test)]
        if let Some(trace) = capture {
            trace.record(boundary_diff::Stage::Logits, &logits);
        }
        Ok(PreparedStep {
            layers: deltas,
            ple: ple_delta.expect("the PLE layer was validated"),
            logits,
            media: media.map(|(_, cursor)| cursor),
        })
    }

    #[cfg(test)]
    fn swap_test_output(&mut self, replacement: &mut Packed) {
        let graph = Arc::get_mut(&mut self.graph).expect("unshared test graph");
        std::mem::swap(&mut graph.output, replacement);
    }

    fn commit_step(&mut self, prepared: PreparedStep) -> Vec<f32> {
        // All fallible work is complete. QSA appends reserved rows; recurrent and
        // PLE histories now become visible together at the next token frontier.
        for (state, delta) in self.frontier.layers.iter_mut().zip(prepared.layers) {
            state.commit(delta);
        }
        self.frontier.ple.commit(prepared.ple);
        self.frontier.media = prepared.media;
        self.frontier.pos += 1;
        #[cfg(test)]
        checkpoint::instrumentation::step_commit();
        prepared.logits
    }
}

impl BoundGraph {
    fn project_head(
        &self,
        mixed: &[f32],
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] vocab_size: usize,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))] head: Option<&mut HeadDevice>,
    ) -> Result<Vec<f32>, CpuError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let logits = measure(Op::HeadProjection, || {
            if let Some(head) = head {
                let prepared =
                    crate::kernels::prepare_projection_input(crate::manifest::DType::Q6K, mixed)
                        .map_err(|error| self.output.error(error.to_string()))?;
                let Some(crate::kernels::PreparedQ8::Q8K { bytes, .. }) = prepared.q8_blocks()
                else {
                    return Err(CpuError::Graph("Q6_K head requires prepared Q8_K"));
                };
                let mut logits = zeros(vocab_size)?;
                head.project(bytes, &mut logits)
                    .map_err(|error| self.output.error(error))?;
                Ok(logits)
            } else {
                self.output.mv(mixed)
            }
        })?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let logits = self.output.mv(mixed)?;
        finite(&logits, "output logits")?;
        Ok(logits)
    }
}

/// Argmax on a nonempty finite logit vector; ties choose the lowest token ID.
pub fn greedy(logits: &[f32]) -> Option<u32> {
    let mut max = f32::NEG_INFINITY;
    let mut best = None;
    for (i, &logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            return None;
        }
        if logit > max {
            max = logit;
            best = Some(i);
        }
    }
    u32::try_from(best?).ok()
}

fn layer_error(index: usize, source: CpuError) -> CpuError {
    CpuError::Layer {
        index,
        source: Box::new(source),
    }
}

fn zeros(count: usize) -> Result<Vec<f32>, CpuError> {
    let mut x = Vec::new();
    x.try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation)?;
    x.resize(count, 0.0);
    Ok(x)
}

fn finite(x: &[f32], site: &'static str) -> Result<(), CpuError> {
    if x.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(CpuError::NonFinite(site))
    }
}

fn rms(x: &mut [f32], gamma: &[f32], eps: f32) {
    // GGML scalar RMSNorm reduces float products in a wide accumulator,
    // then materializes the mean, reciprocal sqrt and gamma multiplication as f32.
    let sum = x.iter().map(|&v| f64::from(v * v)).sum::<f64>();
    let mean = (sum / x.len() as f64) as f32;
    let r = (mean + eps).sqrt().recip();
    for (v, &w) in x.iter_mut().zip(gamma) {
        *v = (*v * r) * w;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[cfg(test)]
mod boundary_diff;
#[cfg(test)]
mod charged_drain_tests;
#[cfg(test)]
pub(crate) mod charged_session_tests;
#[cfg(test)]
mod f32_diff;
#[cfg(test)]
pub(crate) mod mod04_moe;
#[cfg(test)]
mod owned_tests;
#[cfg(test)]
mod ple_source_tests;
#[cfg(test)]
mod quant_head_diff;
#[cfg(test)]
pub(crate) mod tests;
