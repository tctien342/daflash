//! DEV-02 / MOD-02: single-token scalar target prefill and decode.
mod attention;
mod budget;
#[cfg(test)]
mod checkpoint;
mod gdn;
mod hc;
mod moe;
mod packed;
mod ple;
mod ple_source;
mod qsa;

use core::fmt;
use std::sync::Arc;

use crate::{
    manifest::{DType, TensorInfo},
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
use gdn::GdnState;
use hc::{Mixer, scatter};
use moe::Moe;
use packed::{InputForm, Packed, TensorSource};
use ple::{Ple, PleState, PleUpdate};
#[cfg(test)]
pub(crate) use ple_source::PackedPleRows;
use ple_source::TableSource;
use qsa::{QsaState, QsaUpdate};

/// An error never publishes a partial token: prior position and logical state survive.
#[derive(Debug)]
pub enum CpuError {
    InvalidToken { token_id: u32, vocab_size: u64 },
    ContextFull { limit: u64 },
    Tensor { name: String, detail: String },
    Graph(&'static str),
    Allocation,
    NonFinite(&'static str),
    Gdn(&'static str),
    Qsa(&'static str),
    Layer { index: usize, source: Box<CpuError> },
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
}

struct PreparedStep {
    layers: Vec<Pending>,
    ple: PleUpdate,
    logits: Vec<f32>,
}

impl LayerState {
    fn commit(&mut self, delta: Pending) {
        match (self, delta) {
            (Self::Gdn(state), Pending::Gdn(next)) => *state = next,
            (Self::Qsa(state), Pending::Qsa(next)) => state.commit(next),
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
        source: TensorSource<'_>,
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
    ) -> Result<Pending, CpuError> {
        let (mixed, injection) = self.attention.mix(x, width, eps)?;
        let (y, pending) = match (&self.mixer, state) {
            (TokenMixer::Gdn(m), LayerState::Gdn(s)) => {
                let (y, next) = m.prepare(s, &mixed)?;
                (y, Pending::Gdn(next))
            }
            (TokenMixer::Qsa(m), LayerState::Qsa(s)) => {
                let (y, next) = m.prepare(s, &mixed)?;
                (y, Pending::Qsa(next))
            }
            _ => unreachable!("bound layer and state are paired by the graph"),
        };
        scatter(x, &y, &injection);

        let (mixed, injection) = self.ffn.mix(x, width, eps)?;
        let y = self.moe.run(&mixed)?;
        scatter(x, &y, &injection);
        finite(x, "HC residual")?;
        Ok(pending)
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
}

/// DEV-02 / MOD-02: the pinned G1 output head. `model::tensors` (`GLOBAL`) is the
/// canonical descriptor; the experimental selector re-checks it on the immutable
/// pack so another head, dtype or vocabulary cannot silently run the prepared arm.
const OUTPUT_HEAD: &str = "output.weight";
const G1_HEAD_WIDTH: u64 = 2_560;
const G1_HEAD_VOCAB: u64 = 248_320;
const G1_HEAD_DTYPE: DType = DType::Q6K;

/// Ordered state for one text sequence and one validated pinned QFN pack.
/// Create a fresh instance to start at position zero; there is no rewind or rebasing.
pub struct QfnCpu<'a> {
    cfg: CpuConfig<'a>,
    graph: Arc<BoundGraph>,
    frontier: Frontier,
}

impl<'a> QfnCpu<'a> {
    /// Bind the exact graph to this immutable pack without copying packed projections.
    pub fn new(pack: &'a QfnPack) -> Result<Self, CpuError> {
        let schema = pack.schema();
        Self::bind(&schema.config, &schema.native_ple, &|name| {
            pack.tensor(name)
        })
    }

    /// Bind the same graph with the experimental G1 prepared output head.
    ///
    /// DEV-02 / MOD-02: the immutable descriptor must be the pinned `output.weight`
    /// head — Q6_K, width 2560, vocabulary 248320 — and `Packed::load` re-checks
    /// the stored row width and extent. The step then prepares the real post-HC
    /// activation once per projection and reuses it for the contiguous vocabulary
    /// rows. A mismatch is an error: there is no silent fallback to the raw
    /// projection. Ordinary `eval` and `serve` bind [`QfnCpu::new`] instead.
    pub fn new_with_g1_prepared_head(pack: &'a QfnPack) -> Result<Self, CpuError> {
        let schema = pack.schema();
        let head = pack.tensor(OUTPUT_HEAD).ok_or_else(|| CpuError::Tensor {
            name: OUTPUT_HEAD.into(),
            detail: "missing experimental head tensor".into(),
        })?;
        Self::bind_with_table(
            &schema.config,
            TableSource::Mapped(&schema.native_ple),
            &|name| pack.tensor(name),
            g1_head_form(head.info())?,
        )
    }

    fn bind(
        cfg: &'a QfnConfig,
        native_ple: &TensorInfo,
        source: TensorSource<'_>,
    ) -> Result<Self, CpuError> {
        Self::bind_with_table(
            cfg,
            TableSource::Mapped(native_ple),
            source,
            InputForm::PerRow,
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
            source,
            InputForm::PerRow,
        )
    }

    fn bind_with_table(
        cfg: &'a QfnConfig,
        table: TableSource<'_>,
        source: TensorSource<'_>,
        input: InputForm,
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
                embedding: Packed::load(source, "token_embd.weight", &[width, vocabulary])?,
                layers,
                ple,
                head: Mixer::load(source, "output_hc_", width, count, rank, true)?,
                output: Packed::load(source, OUTPUT_HEAD, &[width, vocabulary])?.with_input(input),
            }),
            frontier: Frontier {
                layers: states,
                ple: ple_state,
                pos: 0,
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
        let prepared = self.prepare_graph_step(
            token_id,
            #[cfg(test)]
            None,
        )?;
        Ok(self.commit_step(prepared))
    }

    #[cfg(test)]
    fn prepare_step(&mut self, token_id: u32) -> Result<PreparedStep, CpuError> {
        self.prepare_graph_step(token_id, None)
    }

    fn prepare_graph_step(
        &mut self,
        token_id: u32,
        #[cfg(test)] mut capture: Option<&mut boundary_diff::Capture>,
    ) -> Result<PreparedStep, CpuError> {
        #[cfg(test)]
        checkpoint::instrumentation::step_prepare();
        let cfg = self.cfg.as_ref();
        let width = cfg.embedding_width as usize;
        let eps = cfg.rms_epsilon as f32;
        let embedding = self.graph.embedding.read_row(token_id as usize)?;
        finite(&embedding, "token embedding")?;
        let mut x = zeros(width * cfg.hc_count as usize)?;
        for stream in x.chunks_exact_mut(width) {
            stream.copy_from_slice(&embedding);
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
                ple_delta = Some(
                    self.graph
                        .ple
                        .prepare(&self.frontier.ple, token_id, &mut x, width, eps)
                        .map_err(|source| layer_error(i, source))?,
                );
                #[cfg(test)]
                if let Some(trace) = capture.as_deref_mut() {
                    trace.after_ple(i, &mut x);
                }
            }
            deltas.push(
                layer
                    .prepare(state, &mut x, width, eps)
                    .map_err(|source| layer_error(i, source))?,
            );
            #[cfg(test)]
            if let Some(trace) = capture.as_deref_mut() {
                trace.record(boundary_diff::Stage::LayerResidual(i), &x);
            }
        }
        let (mixed, _) = self.graph.head.mix(&x, width, eps)?;
        #[cfg(test)]
        if let Some(trace) = capture.as_deref_mut() {
            trace.record(boundary_diff::Stage::HeadInput, &mixed);
        }
        let logits = self.graph.output.mv(&mixed)?;
        finite(&logits, "output logits")?;
        #[cfg(test)]
        if let Some(trace) = capture {
            trace.record(boundary_diff::Stage::Logits, &logits);
        }
        Ok(PreparedStep {
            layers: deltas,
            ple: ple_delta.expect("the PLE layer was validated"),
            logits,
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
        self.frontier.pos += 1;
        #[cfg(test)]
        checkpoint::instrumentation::step_commit();
        prepared.logits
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

/// DEV-02 / MOD-02: accept only the exact pinned G1 output head descriptor and
/// return the prepared-input policy it selects.
fn g1_head_form(info: &TensorInfo) -> Result<InputForm, CpuError> {
    let expected = [G1_HEAD_WIDTH, G1_HEAD_VOCAB];
    if info.name != OUTPUT_HEAD || info.dtype != G1_HEAD_DTYPE || info.shape != expected {
        return Err(CpuError::Tensor {
            name: info.name.clone(),
            detail: format!(
                "experimental G1 head requires {head} {dtype:?} {expected:?}, got {actual:?} {shape:?}",
                head = OUTPUT_HEAD,
                dtype = G1_HEAD_DTYPE,
                expected = expected,
                actual = info.dtype,
                shape = info.shape
            ),
        });
    }
    Ok(InputForm::PreparedOnce)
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

fn silu(x: f32) -> f32 {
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
mod g1_prepared_head_tests;
#[cfg(test)]
mod owned_tests;
#[cfg(test)]
mod ple_source_tests;
#[cfg(test)]
mod quant_head_diff;
#[cfg(test)]
pub(crate) mod tests;
