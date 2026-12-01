//! DEV-02 / MOD-02: private synthetic QFN graph capture for the upstream differential.

use std::{env, fs::OpenOptions, io::Write, path::PathBuf};

use sha2::{Digest, Sha256};

use crate::{
    loader::VerifiedShard,
    manifest::DType,
    model::{GdnConfig, MoeConfig, PleConfig, QsaConfig},
};

use super::{Attention, QfnConfig, QfnCpu};

// Geometry of tools/qfn-reference/tests/qfn-f32/make_gguf.py, not the production schema.
pub(super) fn reduced_config() -> QfnConfig {
    let head_vocab_sizes = std::array::from_fn(|i| 17 + 2 * i as u64);
    QfnConfig {
        layers: std::array::from_fn(|i| {
            if (i + 1) % 4 == 0 {
                Attention::Qsa {
                    compression_ratio: 4,
                }
            } else {
                Attention::Gdn
            }
        }),
        embedding_width: 32,
        context_length: 64,
        vocab_size: 64,
        rms_epsilon: 1e-6_f32 as f64,
        hc_count: 4,
        hc_rank: 4,
        qsa: QsaConfig {
            head_count: 4,
            kv_head_count: 2,
            key_width: 16,
            value_width: 16,
            indexer_head_count: 2,
            indexer_key_width: 16,
            indexer_top_k: 4,
            rope_dimensions: 8,
            rope_sections: [2, 1, 1, 0],
            rope_base: 10_000_000.0,
        },
        gdn: GdnConfig {
            state_size: 16,
            group_count: 2,
            time_step_rank: 4,
            inner_size: 64,
            conv_kernel: 4,
            conv_width: 128,
        },
        moe: MoeConfig {
            expert_count: 4,
            top_k: 2,
            expert_width: 16,
            shared_expert_width: 16,
        },
        ple: PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            head_width: 2,
            eos_token_id: 5,
            image_token_id: 63,
            layer_multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_offsets: std::array::from_fn(|i| head_vocab_sizes[..i].iter().sum()),
            head_vocab_sizes,
        },
    }
}

#[test]
#[ignore = "run via tools/qfn-reference/tests/qfn-f32/run.py with synthetic fixtures"]
fn capture_reduced_qfn_f32() {
    let env_path = |name| PathBuf::from(env::var_os(name).expect(name));
    let path = env_path("QFN_F32_GGUF");
    let len = path.metadata().unwrap().len();
    assert!(len < 8 * 1024 * 1024, "expected the reduced synthetic GGUF");
    let digest = Sha256::digest(std::fs::read(&path).unwrap());
    let shard = VerifiedShard::open(&path, len, digest.into()).unwrap();
    assert!(shard.index().tensors.iter().all(|t| t.dtype == DType::F32));
    let source = |name: &str| shard.tensor(name);
    let native_ple = source("per_layer_token_embd.weight").unwrap();
    let config = reduced_config();
    let mut graph = QfnCpu::bind(&config, native_ple.info(), &source).unwrap();
    let tokens = env::var("QFN_F32_TOKENS").unwrap();
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(env_path("QFN_F32_LOGITS"))
        .unwrap();
    for (pos, id) in tokens.split(',').enumerate() {
        let logits = graph
            .step(id.parse().unwrap())
            .unwrap_or_else(|e| panic!("position {pos}, token {id}: {e}"));
        assert_eq!(graph.position(), pos as u64 + 1);
        assert_eq!(logits.len() as u64, config.vocab_size);
        for value in logits {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
    }
}
