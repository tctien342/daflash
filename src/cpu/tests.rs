//! DEV-02 fixture: real operators and mapped rows at reduced geometry; no pinned asset needed.
use crate::{
    loader::VerifiedShard,
    model::{GdnConfig, MoeConfig, PleConfig, QsaConfig},
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    sync::atomic::{AtomicU64, Ordering},
};

use super::*;

#[test]
fn cpu_greedy_smallest_on_ties_and_rejects_bad_vectors() {
    assert_eq!(greedy(&[-1., -2., -1.]), Some(0));
    assert_eq!(greedy(&[-0., 0.]), Some(0));
    assert_eq!(greedy(&[]), None);
    assert_eq!(greedy(&[1., f32::NAN]), None);
    assert_eq!(greedy(&[f32::INFINITY]), None);
}

#[test]
fn cpu_step_late_error_preserves_all_histories_and_position() {
    // An intentionally invalid output head fails after every family prepared its
    // delta, including PLE and a QSA pool completion (position 1).
    let mut cfg = fixture_config();
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 2,
    };
    let shard = fixture_weights(&cfg);
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    let mut reference = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut retry = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut bad_output = Packed::load(&source, "test_bad_output.weight", &[16, 3]).unwrap();

    let first = retry.step(0).unwrap();
    assert_eq!(first, reference.step(0).unwrap());
    assert!(matches!(retry.step(3), Err(CpuError::InvalidToken { .. })));
    retry.swap_test_output(&mut bad_output);
    assert!(matches!(
        retry.step(1),
        Err(CpuError::NonFinite("output logits"))
    ));
    assert_eq!(retry.position(), 1);
    retry.swap_test_output(&mut bad_output);
    // Retry with a DIFFERENT token so polluted state cannot be masked by replay
    // of the same input. Cross a complete pool and PLE's first dilated tap (t=3).
    for id in [2, 1, 0] {
        let output = retry.step(id).unwrap();
        assert_eq!(output, reference.step(id).unwrap());
        assert_ne!(output, first);
        assert!(greedy(&output).is_some());
    }
    assert!(matches!(
        retry.step(0),
        Err(CpuError::ContextFull { limit: 4 })
    ));
    assert_eq!(retry.position(), 4);
}

#[test]
fn serving_budget_growth_denial_preserves_cpu_state_and_next_logits() {
    use crate::{scheduler::CpuByteBudget, serving::session::reduced::ReducedAdmission};
    use std::sync::Arc;

    let mut cfg = fixture_config();
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 2,
    };
    let shard = Arc::new(fixture_weights(&cfg));
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    let mut reference = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let first = next_step_state_bytes(&cfg, 0).unwrap();
    let second = next_step_state_bytes(&cfg, 1).unwrap();
    assert!(second > first);
    let budget = CpuByteBudget::new(second);
    let mut cpu = ReducedAdmission::reserve(cfg, Arc::clone(&shard), &budget)
        .unwrap()
        .bind()
        .unwrap();
    let peer = budget.try_reserve(second - first).unwrap();
    assert_eq!(cpu.step(0).unwrap(), reference.step(0).unwrap());
    assert!(cpu.step(2).is_err());
    assert_eq!(cpu.position(), 1);
    drop(peer);
    assert_eq!(budget.used_bytes(), first);
    // A fresh decision at the same frontier still matches uninterrupted CPU execution.
    assert_eq!(cpu.step(1).unwrap(), reference.step(1).unwrap());
    assert_eq!(budget.used_bytes(), second);
    drop(cpu);
    assert_eq!(budget.used_bytes(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn pooled_cpu_keeps_logits_and_frontier_bit_identical() {
    let cpus = numa::allowed_cpus().unwrap();
    if cpus.len() < 2 {
        return;
    }
    let execution = Arc::new(CpuExecution::single_node(&cpus[..2]).unwrap());
    let mut cfg = fixture_config();
    cfg.layers[3] = Attention::Qsa {
        compression_ratio: 2,
    };
    let shard = fixture_weights(&cfg);
    let source = |name: &str| shard.tensor(name);
    let native = source("per_layer_token_embd.weight").unwrap();
    let mut serial = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
    let mut pooled = QfnCpu::bind_with_table(
        &cfg,
        TableSource::Mapped(native.info()),
        Binding {
            source: &source,
            execution: Some(&execution),
            homes: None,
        },
    )
    .unwrap();
    for id in [0, 1, 2, 1] {
        let want = serial.step(id).unwrap();
        let got = pooled.step(id).unwrap();
        assert_eq!(want.len(), got.len());
        assert!(
            want.iter()
                .zip(got)
                .all(|(&a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(serial.position(), pooled.position());
    }
    assert_eq!(
        serial.committed_state_bytes(),
        pooled.committed_state_bytes()
    );
}

pub(crate) fn fixture_config() -> QfnConfig {
    QfnConfig {
        layers: [Attention::Gdn; 48],
        embedding_width: 16,
        context_length: 4,
        vocab_size: 3,
        rms_epsilon: 1e-6,
        hc_count: 2,
        hc_rank: 2,
        qsa: QsaConfig {
            head_count: 2,
            kv_head_count: 1,
            key_width: 2,
            value_width: 2,
            indexer_head_count: 2,
            indexer_key_width: 2,
            indexer_top_k: 2,
            rope_dimensions: 2,
            rope_sections: [1, 0, 0, 0],
            rope_base: 100.,
        },
        gdn: GdnConfig {
            state_size: 2,
            group_count: 1,
            time_step_rank: 2,
            inner_size: 4,
            conv_kernel: 2,
            conv_width: 8,
        },
        moe: MoeConfig {
            expert_count: 3,
            top_k: 2,
            expert_width: 2,
            shared_expert_width: 2,
        },
        ple: PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 2,
            head_width: 1,
            eos_token_id: 1,
            image_token_id: 2,
            layer_multipliers: [5, 9, 17],
            head_offsets: std::array::from_fn(|i| 3 * i as u64),
            head_vocab_sizes: [3; 16],
        },
    }
}

pub(crate) fn fixture_weights(cfg: &QfnConfig) -> VerifiedShard {
    let mut tensors = Vec::new();
    let mut add = |name: String, dims: &[u64]| tensors.push((name, dims.to_vec()));
    for (name, dims) in [
        ("token_embd.weight", &[16, 3][..]),
        ("output.weight", &[16, 3]),
        ("test_bad_output.weight", &[16, 3]),
        ("per_layer_token_embd.weight", &[1, 48]),
        ("output_hc_norm.weight", &[32]),
        ("output_hc_down.weight", &[32, 2]),
        ("output_hc_up.weight", &[2, 32]),
    ] {
        add(name.into(), dims);
    }
    for (layer, kind) in cfg.layers.iter().enumerate() {
        let mut add = |name, dims: &[u64]| add(format!("blk.{layer}.{name}"), dims);
        for (name, dims) in [
            ("hc_attn_norm.weight", &[32][..]),
            ("hc_attn_down.weight", &[32, 2]),
            ("hc_attn_up.weight", &[2, 32]),
            ("hc_attn_inject.weight", &[32, 2]),
            ("hc_ffn_norm.weight", &[32]),
            ("hc_ffn_down.weight", &[32, 2]),
            ("hc_ffn_up.weight", &[2, 32]),
            ("hc_ffn_inject.weight", &[32, 2]),
            ("ffn_gate_inp.weight", &[16, 3]),
            ("ffn_gate_exps.weight", &[16, 2, 3]),
            ("ffn_up_exps.weight", &[16, 2, 3]),
            ("ffn_down_exps.weight", &[2, 16, 3]),
            ("ffn_gate_inp_shexp.weight", &[16]),
            ("ffn_gate_shexp.weight", &[16, 2]),
            ("ffn_up_shexp.weight", &[16, 2]),
            ("ffn_down_shexp.weight", &[2, 16]),
        ] {
            add(name, dims);
        }
        if matches!(kind, Attention::Gdn) {
            for (name, dims) in [
                ("attn_qkv.weight", &[16, 8][..]),
                ("attn_gate.weight", &[16, 4]),
                ("ssm_alpha.weight", &[16, 2]),
                ("ssm_beta.weight", &[16, 2]),
                ("ssm_a", &[2]),
                ("ssm_dt.bias", &[2]),
                ("ssm_conv1d.weight", &[2, 8]),
                ("ssm_norm.weight", &[2]),
                ("ssm_out.weight", &[4, 16]),
            ] {
                add(name, dims);
            }
        } else {
            for (name, dims) in [
                ("attn_q.weight", &[16, 8][..]),
                ("attn_k.weight", &[16, 2]),
                ("attn_v.weight", &[16, 2]),
                ("attn_output.weight", &[4, 16]),
                ("attn_q_norm.weight", &[2]),
                ("attn_k_norm.weight", &[2]),
                ("indexer.q_proj.weight", &[16, 4]),
                ("indexer.k_proj.weight", &[16, 2]),
                ("indexer.q_norm.weight", &[2]),
                ("indexer.k_norm.weight", &[2]),
            ] {
                add(name, dims);
            }
        }
        if layer == cfg.ple.layer as usize {
            for (name, dims) in [
                ("ple_key.weight", &[16, 32][..]),
                ("ple_value.weight", &[16, 16]),
                ("ple_norm_key.weight", &[32]),
                ("ple_norm_query.weight", &[32]),
                ("ple_norm_conv.weight", &[32]),
                ("ple_conv1d.weight", &[2, 32]),
            ] {
                add(name, dims);
            }
        }
    }
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend((tensors.len() as u64).to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    let mut bytes = Vec::new();
    for (j, (name, dims)) in tensors.into_iter().enumerate() {
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        header.extend((name.len() as u64).to_le_bytes());
        header.extend(name.as_bytes());
        header.extend((dims.len() as u32).to_le_bytes());
        for &dim in &dims {
            header.extend(dim.to_le_bytes());
        }
        header.extend(0_u32.to_le_bytes()); // GGML F32
        header.extend((bytes.len() as u64).to_le_bytes());
        for i in 0..dims.iter().product::<u64>() as usize {
            let v = if name == "test_bad_output.weight" {
                f32::NAN
            } else if name.ends_with("ssm_a") {
                -0.4 - i as f32 * 0.1
            } else if name.contains("norm") {
                1.0 + i as f32 * 0.002
            } else {
                (((i * 23 + j * 7) % 41) as i32 - 20) as f32 * 0.004
            };
            bytes.extend(v.to_le_bytes());
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(bytes);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "daflash-cpu-fixture-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, &header).unwrap();
    let opened = VerifiedShard::open(&path, header.len() as u64, Sha256::digest(&header).into());
    fs::remove_file(path).unwrap();
    opened.unwrap()
}
