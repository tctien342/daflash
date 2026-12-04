//! One arithmetic/cap test over a compact fixture: the plan's byte laws and the two bounds
//! that keep a run inside the short path. The pinned pack's own numbers are `model::inspect`'s
//! and the device session's; this file deliberately restates neither.

use super::plan::{MAX_TOKENS, Qwen4Plan};
use crate::model::{Attention, GdnConfig, MoeConfig, PleConfig, QsaConfig, Qwen4Config};

/// Eight target layers, one QSA layer per four, small widths: enough to exercise the laws.
fn fixture() -> Qwen4Config {
    Qwen4Config {
        layers: (0..8)
            .map(|layer| {
                if (layer + 1) % 4 == 0 {
                    Attention::Qsa {
                        compression_ratio: 4,
                    }
                } else {
                    Attention::Gdn
                }
            })
            .collect(),
        draft_attention: Attention::Qsa {
            compression_ratio: 4,
        },
        draft_layer_count: 1,
        embedding_width: 16,
        context_length: 1_024,
        vocab_size: 100,
        rms_epsilon: 1e-6_f32 as f64,
        hc_count: 2,
        hc_rank: 8,
        qsa: QsaConfig {
            head_count: 2,
            kv_head_count: 1,
            key_width: 4,
            value_width: 4,
            indexer_head_count: 1,
            indexer_key_width: 2,
            indexer_top_k: 8,
            rope_dimensions: 2,
            rope_sections: [1, 1, 0, 0],
            rope_base: 10_000.0,
        },
        gdn: GdnConfig {
            state_size: 4,
            group_count: 2,
            time_step_rank: 2,
            inner_size: 8,
            conv_kernel: 4,
            conv_width: 16,
        },
        moe: MoeConfig {
            expert_count: 4,
            top_k: 2,
            expert_width: 8,
            shared_expert_width: 8,
        },
        ple: PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            head_width: 32,
            eos_token_id: 0,
            image_token_id: 0,
            layer_multipliers: [0; 3],
            head_offsets: [0; 16],
            head_vocab_sizes: [0; 16],
        },
    }
}

#[test]
fn bytes_follow_the_geometry_and_the_bounds_hold() {
    // 8 tokens: one QSA pool cell per token, 16 B each; a recurrent layer is the double
    // 4x2x4 bank (256 B) plus the double 16x3 conv history (384 B).
    let plan = Qwen4Plan::check(&fixture(), 4, 8).expect("the compact route");
    assert_eq!(plan.tokens(), 8);
    assert_eq!(plan.cut(), 4);
    for layer in plan.layers() {
        assert_eq!(layer.card, usize::from(layer.index >= 4));
        let (bytes, cell) = if layer.qsa { (128, 16) } else { (640, 0) };
        assert_eq!((layer.state_bytes, layer.kv_bytes), (bytes, cell));
    }
    let [first, second] = plan.cards();
    assert_eq!((first.first, first.end, first.state_bytes), (0, 4, 2_048));
    assert_eq!((second.first, second.end, second.state_bytes), (4, 8, 2_048));
    assert_eq!(first.kv_bytes + second.kv_bytes, 2 * 16 * 8);
    assert_eq!(plan.hc_bytes(), 2 * 16 * 4);
    assert_eq!(plan.logits_bytes(), 400);
    assert_eq!(plan.ple(), (4, 18));

    // The token bound is the short path, the pack's context and the indexer's budget.
    assert!(Qwen4Plan::check(&fixture(), 4, 0).is_err());
    assert!(Qwen4Plan::check(&fixture(), 4, MAX_TOKENS + 1).is_err());
    assert!(Qwen4Plan::check(&fixture(), 4, 9).is_err(), "9 > top_k 8");
    assert!(Qwen4Plan::check(&fixture(), 0, 8).is_err());
    assert!(Qwen4Plan::check(&fixture(), 8, 8).is_err());
}
