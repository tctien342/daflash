//! Typed geometry checked against the original QFN GGUF metadata.
use crate::manifest::{Metadata, Value};

pub(super) const LAYER_COUNT: usize = 48;
pub(super) const PLE_LAYER: usize = 1;
pub(super) const FULL_ATTN_INTERVAL: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attention {
    Gdn,
    Qsa { compression_ratio: u64 },
}

pub(super) const fn attention(layer: usize) -> Attention {
    if (layer + 1).is_multiple_of(FULL_ATTN_INTERVAL) {
        Attention::Qsa {
            compression_ratio: 4,
        }
    } else {
        Attention::Gdn
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QfnConfig {
    pub layers: [Attention; LAYER_COUNT],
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

#[derive(Debug, Clone, Copy)]
pub struct QsaConfig {
    pub head_count: u64,
    pub kv_head_count: u64,
    pub key_width: u64,
    pub value_width: u64,
    pub indexer_head_count: u64,
    pub indexer_key_width: u64,
    pub indexer_top_k: u64,
    pub rope_dimensions: u64,
    pub rope_sections: [u64; 4],
    pub rope_base: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct GdnConfig {
    pub state_size: u64,
    pub group_count: u64,
    pub time_step_rank: u64,
    pub inner_size: u64,
    pub conv_kernel: u64,
    /// Two key-width projections and the value projection concatenated.
    pub conv_width: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeConfig {
    pub expert_count: u64,
    pub top_k: u64,
    pub expert_width: u64,
    pub shared_expert_width: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct PleConfig {
    pub layer: u64,
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub conv_kernel: u64,
    pub head_width: u64,
    /// Hash history pad token; distinct from the tokenizer's end-of-turn ID.
    pub eos_token_id: u64,
    pub image_token_id: u64,
    pub layer_multipliers: [u64; 3],
    pub head_offsets: [u64; 16],
    pub head_vocab_sizes: [u64; 16],
}

const PINNED: QfnConfig = QfnConfig {
    layers: {
        let mut layers = [Attention::Gdn; LAYER_COUNT];
        let mut i = 0;
        while i < LAYER_COUNT {
            layers[i] = attention(i);
            i += 1;
        }
        layers
    },
    embedding_width: 2_560,
    context_length: 262_144,
    vocab_size: 248_320,
    rms_epsilon: 1e-6_f32 as f64,
    hc_count: 4,
    hc_rank: 320,
    qsa: QsaConfig {
        head_count: 24,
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
        time_step_rank: 48,
        inner_size: 6_144,
        conv_kernel: 4,
        conv_width: 10_240,
    },
    moe: MoeConfig {
        expert_count: 512,
        top_k: 10,
        expert_width: 640,
        shared_expert_width: 640,
    },
    ple: PleConfig {
        layer: PLE_LAYER as u64,
        ngram_size: 3,
        heads_per_ngram: 8,
        conv_kernel: 4,
        head_width: 160,
        eos_token_id: 248_044,
        image_token_id: 248_056,
        layer_multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        head_offsets: [
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        ],
        head_vocab_sizes: [
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ],
    },
};

fn each(mut visit: impl FnMut(&str, Value) -> Result<(), String>) -> Result<(), String> {
    let QfnConfig {
        qsa, gdn, moe, ple, ..
    } = PINNED;
    for (key, text) in [
        ("general.architecture", "qwen4exp"),
        ("general.type", "model"),
    ] {
        visit(key, Value::Text(text.into()))?;
    }
    for (key, n) in [
        ("general.file_type", 30),
        ("general.quantization_version", 2),
        ("qwen4exp.block_count", LAYER_COUNT as u64),
        ("qwen4exp.context_length", PINNED.context_length),
        ("qwen4exp.embedding_length", PINNED.embedding_width),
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
            FULL_ATTN_INTERVAL as u64,
        ),
        ("qwen4exp.hyper_connection.count", PINNED.hc_count),
        ("qwen4exp.hyper_connection.low_rank", PINNED.hc_rank),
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
    ] {
        visit(key, Value::Uint(n))?;
    }
    for (key, n) in [
        ("qwen4exp.rope.freq_base", qsa.rope_base),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            PINNED.rms_epsilon,
        ),
    ] {
        visit(key, Value::Float(n))?;
    }
    let ratios = PINNED.layers.map(|attention| match attention {
        Attention::Qsa { compression_ratio } => compression_ratio,
        Attention::Gdn => 0,
    });
    for (key, array) in [
        ("qwen4exp.attention.compress_ratios", ratios.as_slice()),
        (
            "qwen4exp.rope.dimension_sections",
            qsa.rope_sections.as_slice(),
        ),
        ("qwen4exp.ple.layers", [ple.layer].as_slice()),
    ] {
        visit(
            key,
            Value::Array(array.iter().map(|&n| Value::Int(n as i64)).collect()),
        )?;
    }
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

pub(super) fn validate(metadata: &Metadata) -> Result<QfnConfig, String> {
    each(|key, expected| match metadata.get(key) {
        None => Err(format!("missing QFN metadata key {key}")),
        Some(actual) if *actual == expected => Ok(()),
        Some(_) => Err(format!("QFN metadata {key}: expected {expected:?}")),
    })?;
    // The target derives recurrence from the interval, not an explicit override.
    const RECURRENT_OVERRIDE: &str = "qwen4exp.attention.recurrent_layers";
    if metadata.contains_key(RECURRENT_OVERRIDE) {
        return Err(format!("unexpected QFN metadata key {RECURRENT_OVERRIDE}"));
    }
    Ok(PINNED)
}

#[cfg(test)]
pub(super) fn fixture(metadata: &mut Metadata) {
    each(|key, value| {
        metadata.insert(key.to_owned(), value);
        Ok(())
    })
    .unwrap();
}
