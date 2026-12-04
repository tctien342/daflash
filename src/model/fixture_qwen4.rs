//! Qwen4-35B-A3B UD-Q4_K_XL schema fixture, transcribed from the pinned pack.
//!
//! Read through a cropped-header parse, not derived from the expectations under test.
//! Split 1 `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24,719,106,144 bytes,
//! sha256 `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8`) carries
//! the variant metadata and 911 descriptors; split 2
//! `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11,520,258,240 bytes, sha256
//! `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) carries one.
//! Weight bytes and tokenizer tables are excluded; the tokenizer slice owns those.

use crate::manifest::{Metadata, Value};

fn text(value: &str) -> Value {
    Value::Text(value.to_owned())
}
fn ints(values: &[i32]) -> Value {
    Value::Array(values.iter().map(|&n| Value::Int(n.into())).collect())
}
fn uints(values: &[u64]) -> Value {
    Value::Array(values.iter().copied().map(Value::Uint).collect())
}
fn flags(values: &[bool]) -> Value {
    Value::Array(values.iter().copied().map(Value::Bool).collect())
}

/// Variant metadata keys and the split layout the pack declares.
pub(super) fn metadata() -> Metadata {
    [
        ("general.architecture", text("qwen4exp")),
        ("general.file_type", Value::Uint(15)),
        ("general.quantization_version", Value::Uint(2)),
        ("general.type", text("model")),
        (
            "qwen4exp.attention.compress_ratios",
            ints(&[
                0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4,
                0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 4,
            ]),
        ),
        ("qwen4exp.attention.head_count", Value::Uint(16)),
        ("qwen4exp.attention.head_count_kv", Value::Uint(2)),
        ("qwen4exp.attention.indexer.head_count", Value::Uint(4)),
        ("qwen4exp.attention.indexer.key_length", Value::Uint(128)),
        ("qwen4exp.attention.indexer.top_k", Value::Uint(2048)),
        ("qwen4exp.attention.key_length", Value::Uint(256)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            Value::Float(1e-6_f32 as f64),
        ),
        (
            "qwen4exp.attention.recurrent_layers",
            flags(&[
                true, true, true, false, true, true, true, false, true, true, true, false, true,
                true, true, false, true, true, true, false, true, true, true, false, true, true,
                true, false, true, true, true, false, true, true, true, false, true, true, true,
                false, false,
            ]),
        ),
        ("qwen4exp.attention.value_length", Value::Uint(256)),
        ("qwen4exp.block_count", Value::Uint(41)),
        ("qwen4exp.context_length", Value::Uint(1048576)),
        ("qwen4exp.embedding_length", Value::Uint(2048)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            Value::Uint(128),
        ),
        ("qwen4exp.expert_count", Value::Uint(256)),
        ("qwen4exp.expert_feed_forward_length", Value::Uint(512)),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            Value::Uint(512),
        ),
        ("qwen4exp.expert_used_count", Value::Uint(8)),
        ("qwen4exp.full_attention_interval", Value::Uint(4)),
        ("qwen4exp.hyper_connection.count", Value::Uint(4)),
        ("qwen4exp.hyper_connection.low_rank", Value::Uint(256)),
        ("qwen4exp.nextn_predict_layers", Value::Uint(1)),
        ("qwen4exp.ple.conv_kernel", Value::Uint(4)),
        ("qwen4exp.ple.eos_token_id", Value::Uint(248044)),
        (
            "qwen4exp.ple.head_offsets",
            uints(&[
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            ]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes",
            uints(&[
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ]),
        ),
        ("qwen4exp.ple.heads_per_ngram", Value::Uint(8)),
        ("qwen4exp.ple.image_token_id", Value::Uint(248056)),
        (
            "qwen4exp.ple.layer_multipliers",
            uints(&[23703573157769, 20109073645365, 8052911324071]),
        ),
        ("qwen4exp.ple.layers", ints(&[1])),
        ("qwen4exp.ple.ngram_size", Value::Uint(3)),
        ("qwen4exp.rope.dimension_count", Value::Uint(64)),
        ("qwen4exp.rope.dimension_sections", ints(&[11, 11, 10, 0])),
        ("qwen4exp.rope.freq_base", Value::Float(10000000.0)),
        ("qwen4exp.ssm.conv_kernel", Value::Uint(4)),
        ("qwen4exp.ssm.group_count", Value::Uint(16)),
        ("qwen4exp.ssm.inner_size", Value::Uint(4096)),
        ("qwen4exp.ssm.state_size", Value::Uint(128)),
        ("qwen4exp.ssm.time_step_rank", Value::Uint(32)),
        ("split.count", Value::Uint(2)),
        ("split.no", Value::Uint(0)),
        ("split.tensors.count", Value::Int(912)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect()
}

/// Block layer sets that appear in the split-1 inventory.
const TARGET_GDN: &[u64] = &[
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33,
    34, 36, 37, 38,
];
const TARGET_QSA: &[u64] = &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const TARGET: &[u64] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
];
const ALL_BLOCKS: &[u64] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
];
const DRAFT_BLOCK: &[u64] = &[40];
const PLE_LAYER: &[u64] = &[1];

/// Split-1 descriptors: block suffix or global name, GGML-order shape and GGML type,
/// carried by the listed blocks (`&[]` for a global tensor).
pub(super) const SPLIT1_TENSORS: &[(&str, &[u64], u32, &[u64])] = &[
    ("output_hc_down.weight", &[8192, 256], 8, &[]),
    ("output_hc_norm.weight", &[8192], 0, &[]),
    ("output_hc_up.weight", &[256, 8192], 8, &[]),
    ("output.weight", &[2048, 248320], 14, &[]),
    ("token_embd.weight", &[2048, 248320], 20, &[]),
    ("attn_k.weight", &[2048, 512], 8, TARGET_QSA),
    ("attn_k.weight", &[2048, 512], 13, DRAFT_BLOCK),
    (
        "attn_k_norm.weight",
        &[256],
        0,
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40],
    ),
    ("attn_output.weight", &[4096, 2048], 8, TARGET_QSA),
    ("attn_output.weight", &[4096, 2048], 13, DRAFT_BLOCK),
    ("attn_q.weight", &[2048, 8192], 8, TARGET_QSA),
    ("attn_q.weight", &[2048, 8192], 13, DRAFT_BLOCK),
    (
        "attn_q_norm.weight",
        &[256],
        0,
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40],
    ),
    ("attn_qkv_gate.weight", &[2048, 12288], 8, TARGET_GDN),
    ("attn_v.weight", &[2048, 512], 8, TARGET_QSA),
    ("attn_v.weight", &[2048, 512], 13, DRAFT_BLOCK),
    (
        "ffn_down_exps.weight",
        &[512, 2048, 256],
        13,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 40],
    ),
    (
        "ffn_down_exps.weight",
        &[512, 2048, 256],
        14,
        &[
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
            38, 39,
        ],
    ),
    ("ffn_down_shexp.weight", &[512, 2048], 8, TARGET),
    ("ffn_down_shexp.weight", &[512, 2048], 13, DRAFT_BLOCK),
    (
        "ffn_gate_exps.weight",
        &[2048, 512, 256],
        12,
        &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        ],
    ),
    (
        "ffn_gate_exps.weight",
        &[2048, 512, 256],
        13,
        &[
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
        ],
    ),
    ("ffn_gate_inp.weight", &[2048, 256], 0, ALL_BLOCKS),
    ("ffn_gate_inp_shexp.weight", &[2048], 0, ALL_BLOCKS),
    ("ffn_gate_shexp.weight", &[2048, 512], 8, TARGET),
    ("ffn_gate_shexp.weight", &[2048, 512], 13, DRAFT_BLOCK),
    (
        "ffn_up_exps.weight",
        &[2048, 512, 256],
        12,
        &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        ],
    ),
    (
        "ffn_up_exps.weight",
        &[2048, 512, 256],
        13,
        &[
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
        ],
    ),
    ("ffn_up_shexp.weight", &[2048, 512], 8, TARGET),
    ("ffn_up_shexp.weight", &[2048, 512], 13, DRAFT_BLOCK),
    ("hc_attn_down_inject.weight", &[8192, 260], 8, TARGET),
    ("hc_attn_down_inject.weight", &[8192, 260], 13, DRAFT_BLOCK),
    ("hc_attn_norm.weight", &[8192], 0, ALL_BLOCKS),
    ("hc_attn_up.weight", &[256, 8192], 8, TARGET),
    ("hc_attn_up.weight", &[256, 8192], 13, DRAFT_BLOCK),
    ("hc_ffn_down_inject.weight", &[8192, 260], 8, TARGET),
    ("hc_ffn_down_inject.weight", &[8192, 260], 13, DRAFT_BLOCK),
    ("hc_ffn_norm.weight", &[8192], 0, ALL_BLOCKS),
    ("hc_ffn_up.weight", &[256, 8192], 8, TARGET),
    ("hc_ffn_up.weight", &[256, 8192], 13, DRAFT_BLOCK),
    (
        "indexer.k_norm.weight",
        &[128],
        0,
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40],
    ),
    (
        "indexer.k_proj.weight",
        &[2048, 128],
        30,
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40],
    ),
    (
        "indexer.q_norm.weight",
        &[128],
        0,
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40],
    ),
    (
        "indexer.q_proj.weight",
        &[2048, 512],
        30,
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40],
    ),
    ("nextn.eh_proj.weight", &[4096, 2048], 13, DRAFT_BLOCK),
    ("nextn.enorm.weight", &[2048], 0, DRAFT_BLOCK),
    ("nextn.hc_head_down.weight", &[8192, 256], 13, DRAFT_BLOCK),
    ("nextn.hc_head_norm.weight", &[8192], 0, DRAFT_BLOCK),
    ("nextn.hc_head_up.weight", &[256, 8192], 13, DRAFT_BLOCK),
    ("nextn.hnorm.weight", &[8192], 0, DRAFT_BLOCK),
    ("ple_conv1d.weight", &[4, 8192], 1, PLE_LAYER),
    ("ple_key.weight", &[2048, 8192], 30, PLE_LAYER),
    ("ple_norm_conv.weight", &[8192], 0, PLE_LAYER),
    ("ple_norm_key.weight", &[8192], 0, PLE_LAYER),
    ("ple_norm_query.weight", &[8192], 0, PLE_LAYER),
    ("ple_value.weight", &[2048, 2048], 30, PLE_LAYER),
    ("ssm_a", &[32], 0, TARGET_GDN),
    ("ssm_beta_alpha.weight", &[2048, 64], 8, TARGET_GDN),
    ("ssm_conv1d.weight", &[4, 8192], 0, TARGET_GDN),
    ("ssm_dt.bias", &[32], 0, TARGET_GDN),
    ("ssm_norm.weight", &[128], 0, TARGET_GDN),
    ("ssm_out.weight", &[4096, 2048], 8, TARGET_GDN),
];

/// Split-2 descriptor: the native PLE table as `[head width, padded rows]`.
pub(super) const SPLIT2_TENSORS: &[(&str, &[u64], u32)] =
    &[("per_layer_token_embd.weight", &[128, 160003584], 20)];
