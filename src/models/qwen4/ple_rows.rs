//! MOD-05: the PLE n-gram rows one token gathers from split 2.
//!
//! Sixteen rows, 2 n-gram orders x 8 heads, each 128 IQ4_NL values. The row of head `i` is
//! `(token * m0 ^ newest * m1 [^ oldest * m2]) % head_vocab[i] + head_offsets[i]`, with every
//! 64-bit product wrapping and the XOR taken on the full width before the head's own modulo.
//!
//! **The history is padded, not cut.** `newest` is the token before this one. When that token
//! is the pinned EOS, the older neighbour takes the EOS value as well; when it is not, the
//! older neighbour is whatever came before it, including the EOS. A current token that is
//! itself EOS cuts nothing: only the *newest history* token is inspected. This is the same
//! arithmetic `src/cpu/ple.rs`'s `rows` performs, which is the CPU graph's reference, and the
//! fixture below pins that reference's independently derived values.

use crate::model::PleConfig;

/// The rows one token gathers, in head order: heads `0..heads_per_ngram` are the bigram
/// order, the rest are the trigram order.
pub(crate) fn rows(config: &PleConfig, token: u32, previous: [u32; 2]) -> [u32; PLE_HEADS] {
    let eos = config.eos_token_id;
    let newest = u64::from(previous[0]);
    let oldest = if newest == eos {
        eos
    } else {
        u64::from(previous[1])
    };
    let bigram = u64::from(token).wrapping_mul(config.layer_multipliers[0])
        ^ newest.wrapping_mul(config.layer_multipliers[1]);
    let trigram = bigram ^ oldest.wrapping_mul(config.layer_multipliers[2]);
    std::array::from_fn(|head| {
        let mixed = if (head as u64) < config.heads_per_ngram {
            bigram
        } else {
            trigram
        };
        (mixed % config.head_vocab_sizes[head] + config.head_offsets[head]) as u32
    })
}

/// Rows one token gathers: the plan's bound, restated here so a caller cannot ask for another.
pub(crate) const PLE_HEADS: usize = 16;

#[cfg(test)]
mod tests {
    use super::*;

    /// The QFN geometry `src/cpu/ple.rs` pins, so the values below are that module's
    /// independent integer oracle restated rather than recomputed from this function.
    fn qfn() -> PleConfig {
        PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            head_width: 160,
            eos_token_id: 248044,
            image_token_id: 248056,
            layer_multipliers: [23703573157769, 20109073645365, 8052911324071],
            head_offsets: [
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            head_vocab_sizes: [
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        }
    }

    #[test]
    fn rows_keep_the_pinned_history_padding_and_the_wrapping_product() {
        let config = qfn();
        let eos = config.eos_token_id as u32;
        // `src/cpu/ple.rs`'s oracle for the same inputs, restated: the first token after an
        // EOS pair pads both neighbours, so both orders hash the EOS.
        assert_eq!(
            rows(&config, 123, [eos; 2]),
            [
                19991442, 35773710, 47404574, 63876269, 93312783, 117256139, 133919058, 144199064,
                168416363, 188577563, 218298233, 240000618, 242956453, 267138661, 295472052,
                319181751
            ]
        );
        // A current EOS cuts nothing: its own window uses the EOS neighbour as it is.
        assert_eq!(rows(&config, eos, [345, 123])[8], 165036836);
        // An EOS in the newest slot pads the older neighbour with itself.
        assert_eq!(rows(&config, 321, [eos, 345])[8], 167924222);
        assert_eq!(rows(&config, 321, [eos, 345]), rows(&config, 321, [eos; 2]));
        // `u64::MAX * 2` wraps before the XOR, and the modulo sees the wrapped value.
        let mut wide = config;
        wide.layer_multipliers = [u64::MAX, 2, 3];
        assert_eq!(
            rows(&wide, 2, [1, 1])[0],
            ((u64::MAX - 3) % 20000003) as u32
        );
    }

    #[test]
    fn rows_stay_inside_the_pinned_qwen4_heads() {
        let config = PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            head_width: 128,
            eos_token_id: 248044,
            image_token_id: 248056,
            layer_multipliers: [23703573157769, 20109073645365, 8052911324071],
            head_offsets: [
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            ],
            head_vocab_sizes: [
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ],
        };
        for token in [0u32, 1, 1234, 248_045, 248_319] {
            let rows = rows(&config, token, [248_046, 7]);
            for (head, row) in rows.iter().enumerate() {
                let at = u64::from(*row);
                assert!(
                    at >= config.head_offsets[head]
                        && at - config.head_offsets[head] < config.head_vocab_sizes[head],
                    "head {head} of token {token} left its vocabulary: {at}"
                );
            }
            // The two n-gram orders differ, which is what the second eight heads are for.
            assert_ne!(rows[0], rows[8], "token {token}");
        }
    }
}
