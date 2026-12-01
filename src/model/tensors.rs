//! Exact descriptors from all four headers at f5d175de2cf7f720d45d6064019a81fcf056e986.
use super::{NATIVE_PLE_NAME, config};

// GGML wire IDs, not an assertion that an execution kernel is available.
const F32: u32 = 0;
const Q5_0: u32 = 6;
const Q8_0: u32 = 8;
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

pub(super) fn each(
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
