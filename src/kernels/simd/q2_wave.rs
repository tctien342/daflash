//! Q2_0 miss-wave operand: transpose Q8_0 once, not in each packed row.

use super::expert::half_f16c;
use std::{arch::x86_64::*, collections::TryReserveError};

const WEIGHT_BYTES: usize = 18;
const Q8_PAIR_BYTES: usize = 68;

#[derive(Debug)]
pub(in crate::kernels) struct Operand(Vec<Block>);

#[derive(Debug)]
#[repr(C, align(32))]
struct Block {
    q0: [u8; 32],
    q1: [u8; 32],
    bias: [i32; 2],
    scales: [f32; 2],
}

impl Operand {
    pub(super) fn workspace_bytes(q8_len: usize) -> usize {
        (q8_len / Q8_PAIR_BYTES).saturating_mul(std::mem::size_of::<Block>())
    }

    /// # Safety
    /// The registry checked common AVX2 and F16C; the input is the encoder's
    /// complete paired Q8_0 blocks for one validated Q2_0 row.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn prepare(q8: &[u8]) -> Result<Self, TryReserveError> {
        debug_assert!(q8.len().is_multiple_of(Q8_PAIR_BYTES));
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(q8.len() / Q8_PAIR_BYTES)?;
        let perm = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        ));
        for x in q8.chunks_exact(Q8_PAIR_BYTES) {
            let mut q0 = [0; 32];
            let mut q1 = [0; 32];
            // SAFETY: the offsets are within the two complete Q8_0 blocks,
            // and the stores each cover exactly one output array.
            let scales = unsafe {
                for (offset, dst) in [(2, &mut q0), (36, &mut q1)] {
                    let q = _mm256_loadu_si256(x.as_ptr().add(offset).cast());
                    _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_shuffle_epi8(q, perm));
                }
                [half_f16c(&x[..2]), half_f16c(&x[34..36])]
            };
            let bias = [&q0, &q1].map(|q| q.iter().map(|&v| i32::from(v as i8)).sum());
            blocks.push(Block {
                q0,
                q1,
                bias,
                scales,
            });
        }
        Ok(Self(blocks))
    }

    /// # Safety
    /// AVX2/F16C remain available. `weights` is the checked Q2_0 row
    /// matching this operand, exactly 18 bytes per prepared pair.
    #[target_feature(enable = "avx2,f16c")]
    pub(in crate::kernels) unsafe fn dot_row(&self, weights: &[u8]) -> f32 {
        debug_assert_eq!(weights.len() / WEIGHT_BYTES, self.0.len());
        let mut sum = 0.;
        let mut weights = weights.chunks_exact(2 * WEIGHT_BYTES);
        let mut x = self.0.chunks_exact(2);
        // SAFETY: each call receives a full weight block and its prepared
        // operand, and this leaf names both required features.
        unsafe {
            for (w, x) in weights.by_ref().zip(x.by_ref()) {
                let (a, b) = products(&w[..WEIGHT_BYTES], &x[0]);
                let (c, d) = products(&w[WEIGHT_BYTES..], &x[1]);
                sum += a;
                sum += b;
                sum += c;
                sum += d;
            }
            if let [x] = x.remainder() {
                let (a, b) = products(weights.remainder(), x);
                sum += a;
                sum += b;
            }
        }
        sum
    }
}

/// Q2_0 stores four lane codes in each byte. Shift a permuted copy of that
/// byte for each lane within the four, then use the corresponding Q8_0
/// transpose. Integer reduction makes this permutation exact.
///
/// SAFETY: AVX2/F16C, one full weight block, one matching operand block.
#[inline(always)]
unsafe fn products(w: &[u8], x: &Block) -> (f32, f32) {
    // SAFETY: a complete block has its 16 code bytes at offset two; all
    // activation and bias accesses below stay inside `x`.
    unsafe {
        let packed = _mm256_broadcastsi128_si256(_mm_loadu_si128(w.as_ptr().add(2).cast()));
        let low = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
        let high = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3));
        let shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let mask = _mm256_set1_epi8(3);
        let dot = |w, q: &[u8; 32]| {
            let codes = _mm256_and_si256(_mm256_srlv_epi32(w, shift), mask);
            let pairs = _mm256_maddubs_epi16(codes, _mm256_loadu_si256(q.as_ptr().cast()));
            _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
        };
        let pairs = _mm256_hadd_epi32(dot(low, &x.q0), dot(high, &x.q1));
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(pairs),
            _mm256_extracti128_si256::<1>(pairs),
        );
        let ints = _mm_sub_epi32(
            _mm_hadd_epi32(halves, halves),
            _mm_setr_epi32(x.bias[0], x.bias[1], x.bias[0], x.bias[1]),
        );
        // Keep the two original rounded multiplications and return each
        // half separately. The caller adds them in V5 half/block order.
        let act = _mm_setr_ps(x.scales[0], x.scales[1], 0., 0.);
        let scale = _mm_set1_ps(half_f16c(w));
        let prod = _mm_mul_ps(_mm_mul_ps(scale, act), _mm_cvtepi32_ps(ints));
        (
            _mm_cvtss_f32(prod),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(prod, prod)),
        )
    }
}
