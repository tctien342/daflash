//! Exact descriptors from all four headers at f5d175de2cf7f720d45d6064019a81fcf056e986, and
//! the descriptors a checked Qwen4-35B-A3B geometry requires.
use super::variants::Qwen4Config;
use super::{NATIVE_PLE_NAME, config};

// GGML wire IDs, not an assertion that an execution kernel is available.
const F32: u32 = 0;
const F16: u32 = 1;
const Q5_0: u32 = 6;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
const Q6_K: u32 = 14;
const IQ3_XXS: u32 = 18;
const IQ4_NL: u32 = 20;
const IQ2_S: u32 = 22;
const IQ4_XS: u32 = 23;
const BF16: u32 = 30;
const Q2_0: u32 = 42;

type Descriptor = (&'static str, &'static [u64], u32);

const GLOBAL: &[Descriptor] = &[
    (NATIVE_PLE_NAME, &[160, 320_001_536], IQ4_NL),
    ("token_embd.weight", &[2560, 248320], IQ4_XS),
    ("output.weight", &[2560, 248320], Q6_K),
    ("output_hc_down.weight", &[10240, 320], Q8_0),
    ("output_hc_up.weight", &[320, 10240], Q8_0),
    ("output_hc_norm.weight", &[10240], F32),
];

const COMMON: &[Descriptor] = &[
    ("ffn_gate_inp.weight", &[2560, 512], F32),
    ("ffn_gate_inp_shexp.weight", &[2560], F32),
    ("ffn_down_shexp.weight", &[640, 2560], Q8_0),
    ("hc_attn_down.weight", &[10240, 320], Q8_0),
    ("hc_attn_up.weight", &[320, 10240], Q8_0),
    ("hc_attn_inject.weight", &[10240, 4], F32),
    ("hc_attn_norm.weight", &[10240], F32),
    ("hc_ffn_down.weight", &[10240, 320], Q8_0),
    ("hc_ffn_up.weight", &[320, 10240], Q8_0),
    ("hc_ffn_inject.weight", &[10240, 4], F32),
    ("hc_ffn_norm.weight", &[10240], F32),
];

const GDN: &[Descriptor] = &[
    ("ssm_a", &[48], F32),
    ("ssm_alpha.weight", &[2560, 48], F32),
    ("ssm_beta.weight", &[2560, 48], F32),
    ("ssm_conv1d.weight", &[4, 10240], F32),
    ("ssm_dt.bias", &[48], F32),
    ("ssm_norm.weight", &[128], F32),
    ("ssm_out.weight", &[6144, 2560], Q8_0),
];

const QSA: &[Descriptor] = &[
    ("attn_q.weight", &[2560, 12288], Q6_K),
    ("attn_k.weight", &[2560, 512], Q6_K),
    ("attn_v.weight", &[2560, 512], Q6_K),
    ("attn_output.weight", &[6144, 2560], Q6_K),
    ("attn_k_norm.weight", &[256], F32),
    ("attn_q_norm.weight", &[256], F32),
    ("indexer.k_norm.weight", &[128], F32),
    ("indexer.q_norm.weight", &[128], F32),
    ("indexer.k_proj.weight", &[2560, 128], BF16),
    ("indexer.q_proj.weight", &[2560, 512], BF16),
];

const PLE: &[Descriptor] = &[
    ("ple_key.weight", &[2560, 10240], Q8_0),
    ("ple_value.weight", &[2560, 2560], Q8_0),
    ("ple_conv1d.weight", &[4, 10240], F32),
    ("ple_norm_conv.weight", &[10240], F32),
    ("ple_norm_key.weight", &[10240], F32),
    ("ple_norm_query.weight", &[10240], F32),
];

/// Native PLE table of the pinned Qwen4 pack, which ships alone in split 2: its GGML type
/// and its row count, padded above the last head range. The row width is the checked PLE
/// head width.
pub(super) const QWEN4_NATIVE_PLE_GGML: u32 = IQ4_NL;
pub(super) const QWEN4_NATIVE_PLE_ROWS: u64 = 160_003_584;

pub(crate) fn each(
    mut visit: impl FnMut(&str, &[u64], u32) -> Result<(), String>,
) -> Result<(), String> {
    for &(name, shape, dtype) in GLOBAL {
        visit(name, shape, dtype)?;
    }
    for layer in 0..config::LAYER_COUNT {
        let mut entry =
            |suffix, shape: &[u64], dtype| visit(&format!("blk.{layer}.{suffix}"), shape, dtype);
        for &(suffix, shape, dtype) in COMMON {
            entry(suffix, shape, dtype)?;
        }
        let inner = if layer == 2 { Q8_0 } else { Q6_K };
        entry("ffn_gate_shexp.weight", &[2560, 640], inner)?;
        entry("ffn_up_shexp.weight", &[2560, 640], inner)?;
        let gate_up = match layer {
            4 | 5 | 15..=18 | 27..=35 | 37 | 47 => IQ4_XS,
            8..=10 => IQ2_S,
            _ => IQ3_XXS,
        };
        let down = match layer {
            8 | 10 => Q2_0,
            7 | 9 | 11 | 14 | 21 | 23 | 30 | 32 | 34 | 35 | 42..=44 => IQ4_NL,
            _ => Q5_0,
        };
        entry("ffn_gate_exps.weight", &[2560, 640, 512], gate_up)?;
        entry("ffn_up_exps.weight", &[2560, 640, 512], gate_up)?;
        entry("ffn_down_exps.weight", &[640, 2560, 512], down)?;
        let attention = match config::attention(layer) {
            config::Attention::Qsa { .. } => QSA,
            config::Attention::Gdn => {
                entry("attn_gate.weight", &[2560, 6144], inner)?;
                entry("attn_qkv.weight", &[2560, 10240], inner)?;
                GDN
            }
        };
        for &(suffix, shape, dtype) in attention {
            entry(suffix, shape, dtype)?;
        }
        if layer == config::PLE_LAYER {
            for &(suffix, shape, dtype) in PLE {
                entry(suffix, shape, dtype)?;
            }
        }
    }
    Ok(())
}

/// Routed gate/up type of one Qwen4 block in this UD-Q4_K_XL pack. The built-in draft block
/// is Q5_K throughout.
fn qwen4_gate_up(draft: bool, block: usize) -> u32 {
    if draft || block >= 24 { Q5_K } else { Q4_K }
}

/// Routed down type of one Qwen4 block in this UD-Q4_K_XL pack.
fn qwen4_down(draft: bool, block: usize) -> u32 {
    if draft || block < 16 { Q5_K } else { Q6_K }
}

/// Descriptors the checked Qwen4-35B-A3B geometry requires, in GGML order.
///
/// Shapes and the derived widths follow llama.cpp `src/models/qwen4exp.cpp`
/// (`load_arch_tensors`) at the pin that includes #33626 (MIT); the routed-expert types are
/// this pack's mixture. Draft blocks are listed after the target layers and are only
/// checked: nothing here executes them.
pub(crate) fn each_qwen4(
    config: &Qwen4Config,
    mut visit: impl FnMut(&str, &[u64], u32) -> Result<(), String>,
) -> Result<(), String> {
    let embedding = config.embedding_width;
    let vocab = config.vocab_size;
    let hc_dim = config.hc_count * embedding;
    let hc = config.hc_count;
    let experts = config.moe.expert_count;
    let expert_width = config.moe.expert_width;
    let shared_width = config.moe.shared_expert_width;
    let heads = config.qsa.head_count;
    let kv_width = config.qsa.kv_head_count * config.qsa.key_width;
    let query_width = heads * config.qsa.key_width;
    let indexer_width = config.qsa.indexer_head_count * config.qsa.indexer_key_width;
    let gdn_gate = config.gdn.conv_width + config.gdn.inner_size;

    // There is no output norm: the final hyper-connection mixer carries it.
    visit("token_embd.weight", &[embedding, vocab], IQ4_NL)?;
    visit("output.weight", &[embedding, vocab], Q6_K)?;
    visit("output_hc_down.weight", &[hc_dim, config.hc_rank], Q8_0)?;
    visit("output_hc_up.weight", &[config.hc_rank, hc_dim], Q8_0)?;
    visit("output_hc_norm.weight", &[hc_dim], F32)?;

    let blocks = config.block_count() as usize;
    for block in 0..blocks {
        let draft = block >= config.layers.len();
        // The built-in draft block is Q5_K where a target block carries Q8_0.
        let wide = if draft { Q5_K } else { Q8_0 };
        let mut entry =
            |suffix, shape: &[u64], dtype| visit(&format!("blk.{block}.{suffix}"), shape, dtype);
        entry("hc_attn_norm.weight", &[hc_dim], F32)?;
        entry("hc_attn_up.weight", &[config.hc_rank, hc_dim], wide)?;
        entry(
            "hc_attn_down_inject.weight",
            &[hc_dim, config.hc_rank + hc],
            wide,
        )?;
        entry("hc_ffn_norm.weight", &[hc_dim], F32)?;
        entry("hc_ffn_up.weight", &[config.hc_rank, hc_dim], wide)?;
        entry(
            "hc_ffn_down_inject.weight",
            &[hc_dim, config.hc_rank + hc],
            wide,
        )?;
        entry("ffn_gate_inp.weight", &[embedding, experts], F32)?;
        entry("ffn_gate_inp_shexp.weight", &[embedding], F32)?;
        entry(
            "ffn_gate_exps.weight",
            &[embedding, expert_width, experts],
            qwen4_gate_up(draft, block),
        )?;
        entry(
            "ffn_up_exps.weight",
            &[embedding, expert_width, experts],
            qwen4_gate_up(draft, block),
        )?;
        entry(
            "ffn_down_exps.weight",
            &[expert_width, embedding, experts],
            qwen4_down(draft, block),
        )?;
        entry("ffn_gate_shexp.weight", &[embedding, shared_width], wide)?;
        entry("ffn_up_shexp.weight", &[embedding, shared_width], wide)?;
        entry("ffn_down_shexp.weight", &[shared_width, embedding], wide)?;

        let attention = match config.layers.get(block) {
            Some(&attention) => attention,
            None => config.draft_attention,
        };
        match attention {
            config::Attention::Gdn => {
                entry("attn_qkv_gate.weight", &[embedding, gdn_gate], wide)?;
                entry("ssm_a", &[config.gdn.time_step_rank], F32)?;
                entry(
                    "ssm_beta_alpha.weight",
                    &[embedding, 2 * config.gdn.time_step_rank],
                    wide,
                )?;
                entry(
                    "ssm_conv1d.weight",
                    &[config.gdn.conv_kernel, config.gdn.conv_width],
                    F32,
                )?;
                entry("ssm_dt.bias", &[config.gdn.time_step_rank], F32)?;
                entry("ssm_norm.weight", &[config.gdn.state_size], F32)?;
                entry("ssm_out.weight", &[config.gdn.inner_size, embedding], wide)?;
            }
            config::Attention::Qsa { .. } => {
                entry("attn_q.weight", &[embedding, 2 * query_width], wide)?;
                entry("attn_k.weight", &[embedding, kv_width], wide)?;
                entry("attn_v.weight", &[embedding, kv_width], wide)?;
                entry("attn_output.weight", &[query_width, embedding], wide)?;
                entry("attn_q_norm.weight", &[config.qsa.key_width], F32)?;
                entry("attn_k_norm.weight", &[config.qsa.key_width], F32)?;
                entry("indexer.q_proj.weight", &[embedding, indexer_width], BF16)?;
                entry(
                    "indexer.k_proj.weight",
                    &[embedding, config.qsa.indexer_key_width],
                    BF16,
                )?;
                entry(
                    "indexer.q_norm.weight",
                    &[config.qsa.indexer_key_width],
                    F32,
                )?;
                entry(
                    "indexer.k_norm.weight",
                    &[config.qsa.indexer_key_width],
                    F32,
                )?;
            }
        }
        if block as u64 == config.ple.layer {
            entry("ple_key.weight", &[embedding, hc_dim], BF16)?;
            entry("ple_value.weight", &[embedding, embedding], BF16)?;
            entry("ple_conv1d.weight", &[config.ple.conv_kernel, hc_dim], F16)?;
            entry("ple_norm_conv.weight", &[hc_dim], F32)?;
            entry("ple_norm_key.weight", &[hc_dim], F32)?;
            entry("ple_norm_query.weight", &[hc_dim], F32)?;
        }
        if draft {
            entry("nextn.eh_proj.weight", &[2 * embedding, embedding], Q5_K)?;
            entry("nextn.enorm.weight", &[embedding], F32)?;
            entry("nextn.hnorm.weight", &[hc_dim], F32)?;
            entry("nextn.hc_head_norm.weight", &[hc_dim], F32)?;
            entry("nextn.hc_head_down.weight", &[hc_dim, config.hc_rank], Q5_K)?;
            entry("nextn.hc_head_up.weight", &[config.hc_rank, hc_dim], Q5_K)?;
        }
    }
    Ok(())
}
