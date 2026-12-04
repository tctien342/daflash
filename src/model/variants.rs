//! MOD-05: variant selection for the `qwen4exp` architecture and the pinned
//! Qwen4-35B-A3B schema.
//!
//! QFN and Qwen4 report the same `general.architecture`, so the variant comes from the
//! checked GGUF block and expert counts, never from a file name. Key names, derived widths
//! and the required-key checks are ported from llama.cpp `src/models/qwen4exp.cpp`
//! (`load_arch_hparams`, `load_arch_tensors`) at commit
//! 74e7f44650e264c311e777cd894e24f9847dc050; llama.cpp is MIT, and the ggml license text
//! kept in this tree is `src/kernels/GGML-LICENSE`. QFN geometry is reused unchanged:
//! `Attention`, [`config::attention`] and the `QsaConfig`/`GdnConfig`/`MoeConfig`/
//! `PleConfig` types.
//!
//! Descriptors only. Layer 40 is the built-in MTP draft block: it is checked like any
//! other block and stays out of the target schedule, so nothing here builds or runs a
//! draft graph.

use super::config::{self, Attention, GdnConfig, MoeConfig, PleConfig, QsaConfig};
use crate::manifest::{Metadata, Value};

pub(super) const ARCHITECTURE: &str = "qwen4exp";

/// Qwen4-35B-A3B depth: 40 target layers followed by one built-in draft layer, which is
/// the pack's `block_count` of 41.
const QWEN4_TARGET_LAYERS: u64 = 40;
const QWEN4_DRAFT_LAYERS: u64 = 1;
const QWEN4_BLOCK_COUNT: u64 = QWEN4_TARGET_LAYERS + QWEN4_DRAFT_LAYERS;
const QWEN4_EXPERT_COUNT: u64 = 256;

/// A pinned checkpoint inside the `qwen4exp` architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// Qwen3.8-Flash-Next, the 48-layer QFN target that [`super::validate`] checks.
    Qfn,
    /// Qwen4-35B-A3B UD-Q4_K_XL, the primary target.
    Qwen4A3b,
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Qfn => "QFN",
            Self::Qwen4A3b => "Qwen4-35B-A3B",
        }
    }
}

struct Entry {
    variant: Variant,
    block_count: u64,
    expert_count: u64,
}

/// Selection table. A variant enters it with its own pinned geometry and inventory; a
/// block or expert count that is not listed here fails before any descriptor is read. The
/// QFN row repeats two `QfnConfig` counts on purpose: the schema fixture test selects
/// through this table, so a changed pinned count fails instead of diverging silently.
const TABLE: &[Entry] = &[
    Entry {
        variant: Variant::Qfn,
        block_count: config::LAYER_COUNT as u64,
        expert_count: 512,
    },
    Entry {
        variant: Variant::Qwen4A3b,
        block_count: QWEN4_BLOCK_COUNT,
        expert_count: QWEN4_EXPERT_COUNT,
    },
];

/// Split shape of the pinned Qwen4 pack: two files and 912 tensors, of which the first
/// file carries 911 backbone descriptors. The native PLE table ships alone in the second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Splits {
    pub count: u64,
    pub first_split_tensors: u64,
    pub pack_tensors: u64,
}

pub(super) const QWEN4_SPLITS: Splits = Splits {
    count: 2,
    first_split_tensors: 911,
    pack_tensors: 912,
};

/// Read the architecture and the two selection counts.
pub(super) fn select(metadata: &Metadata) -> Result<Variant, String> {
    match metadata.get("general.architecture") {
        None => return Err("missing general.architecture".into()),
        Some(Value::Text(architecture)) if architecture == ARCHITECTURE => {}
        Some(Value::Text(architecture)) => {
            return Err(format!(
                "architecture is '{architecture}', this schema requires '{ARCHITECTURE}'"
            ));
        }
        Some(other) => {
            return Err(format!(
                "general.architecture: expected text, got {}",
                kind(other)
            ));
        }
    }
    let block_count = uint(metadata, "qwen4exp.block_count")?;
    let expert_count = uint(metadata, "qwen4exp.expert_count")?;
    TABLE
        .iter()
        .find(|entry| entry.block_count == block_count && entry.expert_count == expert_count)
        .map(|entry| entry.variant)
        .ok_or_else(|| {
            format!(
                "no pinned {ARCHITECTURE} variant for qwen4exp.block_count = {block_count} with qwen4exp.expert_count = {expert_count}"
            )
        })
}

fn uint(metadata: &Metadata, key: &str) -> Result<u64, String> {
    match metadata.get(key) {
        None => Err(format!("missing {key}")),
        Some(Value::Uint(n)) => Ok(*n),
        Some(other) => Err(format!("{key}: expected uint, got {}", kind(other))),
    }
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::Uint(_) => "uint",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Bool(_) => "bool",
        Value::Text(_) => "text",
        Value::Array(_) => "array",
    }
}

/// Checked Qwen4-35B-A3B geometry. Layer arrays are sized at runtime from the checked
/// depth, so no 40-entry array is a type constant.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    /// The served decoder schedule: one entry per target layer, in block order.
    pub layers: Vec<Attention>,
    /// Attention of each built-in draft block. Its descriptors are checked, and nothing
    /// here executes it.
    pub draft_attention: Attention,
    pub draft_layer_count: u64,
    pub embedding_width: u64,
    pub context_length: u64,
    pub vocab_size: u64,
    pub rms_epsilon: f64,
    pub hc_count: u64,
    pub hc_rank: u64,
    pub qsa: QsaConfig,
    pub gdn: GdnConfig,
    pub moe: MoeConfig,
    pub ple: PleConfig,
}

impl Qwen4Config {
    /// Target and draft blocks together, which is the pack's `block_count`.
    pub fn block_count(&self) -> u64 {
        self.layers.len() as u64 + self.draft_layer_count
    }
}

fn pinned() -> Qwen4Config {
    // QSA placement reuses the QFN rule: every fourth target layer. The built-in draft
    // block is full attention, which llama.cpp derives the same way for blocks past the
    // target depth.
    Qwen4Config {
        layers: (0..QWEN4_TARGET_LAYERS)
            .map(|layer| config::attention(layer as usize))
            .collect(),
        draft_attention: Attention::Qsa {
            compression_ratio: config::FULL_ATTN_INTERVAL as u64,
        },
        draft_layer_count: QWEN4_DRAFT_LAYERS,
        embedding_width: 2_048,
        context_length: 1_048_576,
        vocab_size: 248_320,
        rms_epsilon: 1e-6_f32 as f64,
        hc_count: 4,
        hc_rank: 256,
        qsa: QsaConfig {
            head_count: 16,
            kv_head_count: 2,
            key_width: 256,
            value_width: 256,
            indexer_head_count: 4,
            indexer_key_width: 128,
            indexer_top_k: 2_048,
            rope_dimensions: 64,
            rope_sections: [11, 11, 10, 0],
            rope_base: 10_000_000.0,
        },
        gdn: GdnConfig {
            state_size: 128,
            group_count: 16,
            time_step_rank: 32,
            inner_size: 4_096,
            conv_kernel: 4,
            conv_width: 8_192,
        },
        moe: MoeConfig {
            expert_count: QWEN4_EXPERT_COUNT,
            top_k: 8,
            expert_width: 512,
            shared_expert_width: 512,
        },
        ple: PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            head_width: 128,
            eos_token_id: 248_044,
            image_token_id: 248_056,
            layer_multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_offsets: [
                0,
                10_000_019,
                20_000_098,
                30_000_201,
                40_000_322,
                50_000_461,
                60_000_602,
                70_000_771,
                80_000_960,
                90_001_183,
                100_001_412,
                110_001_659,
                120_001_912,
                130_002_173,
                140_002_444,
                150_002_747,
            ],
            head_vocab_sizes: [
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ],
        },
    }
}

fn each(
    config: &Qwen4Config,
    mut visit: impl FnMut(&str, Value) -> Result<(), String>,
) -> Result<(), String> {
    let Qwen4Config {
        qsa, gdn, moe, ple, ..
    } = config;
    for (key, text) in [
        ("general.architecture", ARCHITECTURE),
        ("general.type", "model"),
    ] {
        visit(key, Value::Text(text.into()))?;
    }
    for (key, n) in [
        ("qwen4exp.block_count", config.block_count()),
        ("qwen4exp.context_length", config.context_length),
        ("qwen4exp.embedding_length", config.embedding_width),
        ("qwen4exp.attention.head_count", qsa.head_count),
        ("qwen4exp.attention.head_count_kv", qsa.kv_head_count),
        ("qwen4exp.attention.key_length", qsa.key_width),
        ("qwen4exp.attention.value_length", qsa.value_width),
        (
            "qwen4exp.attention.indexer.head_count",
            qsa.indexer_head_count,
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            qsa.indexer_key_width,
        ),
        ("qwen4exp.attention.indexer.top_k", qsa.indexer_top_k),
        ("qwen4exp.rope.dimension_count", qsa.rope_dimensions),
        (
            "qwen4exp.full_attention_interval",
            config::FULL_ATTN_INTERVAL as u64,
        ),
        ("qwen4exp.hyper_connection.count", config.hc_count),
        ("qwen4exp.hyper_connection.low_rank", config.hc_rank),
        ("qwen4exp.nextn_predict_layers", config.draft_layer_count),
        ("qwen4exp.ssm.conv_kernel", gdn.conv_kernel),
        ("qwen4exp.ssm.state_size", gdn.state_size),
        ("qwen4exp.ssm.group_count", gdn.group_count),
        ("qwen4exp.ssm.time_step_rank", gdn.time_step_rank),
        ("qwen4exp.ssm.inner_size", gdn.inner_size),
        ("qwen4exp.expert_count", moe.expert_count),
        ("qwen4exp.expert_used_count", moe.top_k),
        ("qwen4exp.expert_feed_forward_length", moe.expert_width),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            moe.shared_expert_width,
        ),
        ("qwen4exp.ple.ngram_size", ple.ngram_size),
        ("qwen4exp.ple.heads_per_ngram", ple.heads_per_ngram),
        ("qwen4exp.ple.conv_kernel", ple.conv_kernel),
        ("qwen4exp.ple.eos_token_id", ple.eos_token_id),
        ("qwen4exp.ple.image_token_id", ple.image_token_id),
        ("qwen4exp.embedding_length_per_layer_input", ple.head_width),
        ("general.file_type", 15),
        ("general.quantization_version", 2),
    ] {
        visit(key, Value::Uint(n))?;
    }
    for (key, n) in [
        ("qwen4exp.rope.freq_base", qsa.rope_base),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            config.rms_epsilon,
        ),
    ] {
        visit(key, Value::Float(n))?;
    }
    let blocks: Vec<Attention> = config
        .layers
        .iter()
        .copied()
        .chain(std::iter::repeat_n(
            config.draft_attention,
            config.draft_layer_count as usize,
        ))
        .collect();
    let compression: Vec<i64> = blocks
        .iter()
        .map(|attention| match attention {
            Attention::Qsa { compression_ratio } => *compression_ratio as i64,
            Attention::Gdn => 0,
        })
        .collect();
    let recurrent: Vec<Value> = blocks
        .iter()
        .map(|attention| Value::Bool(matches!(attention, Attention::Gdn)))
        .collect();
    for (key, array) in [
        (
            "qwen4exp.rope.dimension_sections",
            qsa.rope_sections
                .iter()
                .map(|&n| Value::Int(n as i64))
                .collect(),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            compression.into_iter().map(Value::Int).collect(),
        ),
        ("qwen4exp.ple.layers", vec![Value::Int(ple.layer as i64)]),
    ] {
        visit(key, Value::Array(array))?;
    }
    visit(
        "qwen4exp.attention.recurrent_layers",
        Value::Array(recurrent),
    )?;
    for (key, array) in [
        (
            "qwen4exp.ple.layer_multipliers",
            ple.layer_multipliers.as_slice(),
        ),
        ("qwen4exp.ple.head_offsets", ple.head_offsets.as_slice()),
        (
            "qwen4exp.ple.head_vocab_sizes",
            ple.head_vocab_sizes.as_slice(),
        ),
    ] {
        visit(
            key,
            Value::Array(array.iter().copied().map(Value::Uint).collect()),
        )?;
    }
    Ok(())
}

/// Check the Qwen4 metadata keys a variant pins. Tokenizer keys are not read here: the
/// tokenizer slice owns `tokenizer::validate_qwen4`.
pub(super) fn validate(metadata: &Metadata) -> Result<Qwen4Config, String> {
    let config = pinned();
    each(&config, |key, expected| match metadata.get(key) {
        None => Err(format!("missing Qwen4 metadata key {key}")),
        Some(actual) if *actual == expected => Ok(()),
        Some(_) => Err(format!("Qwen4 metadata {key}: expected {expected:?}")),
    })?;
    Ok(config)
}
