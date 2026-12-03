//! AVX2 Q6_K × Q8_K row dot for the prepared projection route (KER-04).
//!
//! One leaf, [`q6_k`]. The caller supplies one whole packed Q6_K row from the
//! original pack plus the already prepared Q8_K activation blocks of the same
//! width, both possibly unaligned. The leaf allocates nothing, keeps no state
//! and writes no memory; it returns that row's `f32` dot.
//!
//! # Caller contract
//!
//! - The dispatcher selected this leaf from the stored dtype (`Q6K`) and from
//!   the runtime feature masks, and checked the row extent: `weights.len()` is
//!   a whole number of 210-byte Q6_K blocks and `input.len()` is that count of
//!   292-byte Q8_K blocks. The leaf rechecks both extents and panics, rather
//!   than returning a partial dot, if a caller breaks that contract.
//! - The executing CPU and OS expose `avx2` and `fma`, and MXCSR still selects
//!   round-to-nearest-even without flush-to-zero, as the pinned x86 kernel
//!   assumes. The `i32`-to-`f32` conversion and the fused block update below
//!   read those two settings.
//! - The Q8_K bytes came from `prepare_projection_input(DType::Q6K, ..)` or the
//!   identical pinned converter. Another encoder is a different contract.
//!
//! # Arithmetic
//!
//! This is the pinned `ggml_vec_dot_q6_K_q8_K` AVX2 lattice, not a
//! re-association of the row: unpack each 32-lane plane to its `0..=63` code
//! bytes, pair-sum codes against the signed Q8_K quants with `vpmaddubsw`,
//! multiply those pairs by the plane's two signed group scales with
//! `vpmaddwd` (so each of the eight `i32` lanes again covers four lanes of one
//! plane), remove the `-32` code offset once per block as
//! `32 * (paired 16-lane activation sums * their group scales)`, take one fused
//! `d`-scale update into the eight `f32` lanes, and reduce them with the
//! kernel's `hsum_float_8` tree.
//!
//! Every integer step is exact here: a code is at most 63 and a quant at most
//! 128 in magnitude, so a `vpmaddubsw` pair sum is at most 16128 and cannot
//! saturate, a scaled pair at most 2^22, a block lane below `2^28` before and
//! `2^25` after the correction, all inside `i32`. The integer lanes therefore
//! equal the scalar lane partials exactly, and only the per-block fused
//! multiply-add and the final tree are floating point, in the scalar path's own
//! order. A finite result is bit-equal to `PreparedInput::dot_row` on the same
//! bytes.
//!
//! # Verification
//!
//! `cargo test --offline --locked --lib kernels::simd::q6_k` checks the lane
//! parity on packed patterns, signed extrema, zero blocks and unaligned rows.
//! `DAFLASH_Q6K_CASES=<archive>/dev02-opcoverage cargo test --offline --locked --lib
//! kernels::simd::q6_k -- --ignored` adds the four recorded reference QSA cases
//! and the alternating singleton-CPU microbenchmark.

use crate::manifest::DType;

/// Bytes of one packed Q6_K block, taken from the manifest's wire table.
const Q6_K_BYTES: usize = DType::Q6K.block().1;
/// Q8_K: f32 block scale, 256 signed quants, sixteen signed 16-lane sums.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const Q8_K_BYTES: usize = 4 + 256 + 2 * (256 / 16);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Q6_K_BYTES, Q8_K_BYTES};
    use crate::kernels::{half, le_u32};
    use std::arch::x86_64::*;

    /// The sixteen signed group scales start at byte 192.
    const Q6_K_SCALES: usize = 192;
    /// The binary16 block scale occupies the last two bytes of the block.
    const Q6_K_SCALE: usize = 208;
    /// The signed sums start after the block scale and the 256 quants.
    const Q8_K_SUMS: usize = 4 + 256;

    /// Byte shuffle selectors for the two group scales of one plane: bytes
    /// `2 * is` and `2 * is + 1`, each repeated over an eight-byte half, so the
    /// `vpmaddwd` operand broadcasts one scale over each sixteen activation
    /// lanes. Plane `is = 4 * half + plane` uses the scale pair at
    /// `8 * half + 2 * plane`.
    static SCALE_SHUFFLE: [[u8; 16]; 8] = {
        let mut table = [[0; 16]; 8];
        let mut is = 0;
        while is < 8 {
            let mut lane = 0;
            while lane < 8 {
                table[is][lane] = (2 * is) as u8;
                table[is][lane + 8] = (2 * is + 1) as u8;
                lane += 1;
            }
            is += 1;
        }
        table
    };

    /// Dot one packed Q6_K row with one prepared Q8_K activation.
    ///
    /// # Safety
    ///
    /// The caller guarantees the contract in the module documentation: exact
    /// block extents, `avx2` and `fma` on this CPU and OS, default MXCSR
    /// rounding, and Q8_K bytes from the pinned converter.
    ///
    /// Declared `pub(crate)` so the re-export above can be the `pub(super)`
    /// leaf this module offers; the enclosing module stays private.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn q6_k(weights: &[u8], input: &[u8]) -> f32 {
        let (weight_bytes, input_bytes) = (weights.len(), input.len());
        let expected = weight_bytes / Q6_K_BYTES * Q8_K_BYTES;
        assert!(
            weight_bytes.is_multiple_of(Q6_K_BYTES) && input_bytes == expected,
            "Q6_K leaf needs {expected} Q8_K bytes for {weight_bytes} weight bytes, got {input_bytes}"
        );

        let mut acc = _mm256_setzero_ps();
        let m15 = _mm256_set1_epi8(15);
        for (w, x) in weights
            .chunks_exact(Q6_K_BYTES)
            .zip(input.chunks_exact(Q8_K_BYTES))
        {
            let d = f32::from_bits(le_u32(x)) * half(&w[Q6_K_SCALE..]);
            // Every load below stays inside the current whole block: offsets are
            // fixed literals or a 0..2 half index times 32-byte strides.
            let sums = unsafe { _mm256_loadu_si256(x.as_ptr().add(Q8_K_SUMS).cast()) };
            let scales = unsafe { _mm_loadu_si128(w.as_ptr().add(Q6_K_SCALES).cast()) };
            // The 0..=63 codes keep the -32 offset out of every integer lane:
            // one shift of the paired signed sums removes it for all eight.
            let correction = _mm256_madd_epi16(sums, _mm256_cvtepi8_epi16(scales));
            let mut lanes = _mm256_setzero_si256();

            // Two independent 128-lane halves, four 32-lane quant planes each.
            for (half_index, masks) in SCALE_SHUFFLE.chunks_exact(4).enumerate() {
                let nibbles = unsafe { w.as_ptr().add(64 * half_index) };
                let q4bits = [unsafe { _mm256_loadu_si256(nibbles.cast()) }, unsafe {
                    _mm256_loadu_si256(nibbles.add(32).cast())
                }];
                let q4high =
                    unsafe { _mm256_loadu_si256(w.as_ptr().add(128 + 32 * half_index).cast()) };
                // Each `qh` byte carries plane p's high pair in bits 2p. The
                // masked fields stay inside their own byte, so these 16-bit
                // shifts act as per-byte shifts and no code crosses a lane.
                let planes = [
                    _mm256_or_si256(
                        _mm256_and_si256(q4bits[0], m15),
                        _mm256_slli_epi16(_mm256_and_si256(q4high, _mm256_set1_epi8(3)), 4),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(q4bits[1], m15),
                        _mm256_slli_epi16(_mm256_and_si256(q4high, _mm256_set1_epi8(12)), 2),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(q4bits[0], 4), m15),
                        _mm256_and_si256(q4high, _mm256_set1_epi8(48)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(q4bits[1], 4), m15),
                        _mm256_srli_epi16(_mm256_and_si256(q4high, _mm256_set1_epi8(-64)), 2),
                    ),
                ];

                let quants = unsafe { x.as_ptr().add(4 + 128 * half_index) };
                for (plane, (&codes, mask)) in planes.iter().zip(masks).enumerate() {
                    let q8 = unsafe { _mm256_loadu_si256(quants.add(32 * plane).cast()) };
                    // Unsigned codes times signed quants, pair-summed: exact,
                    // because |pair| <= 2 * 63 * 128 cannot saturate i16.
                    let pairs = _mm256_maddubs_epi16(codes, q8);
                    let group = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, unsafe {
                        _mm_loadu_si128(mask.as_ptr().cast())
                    }));
                    lanes = _mm256_add_epi32(lanes, _mm256_madd_epi16(group, pairs));
                }
            }

            lanes = _mm256_sub_epi32(lanes, _mm256_slli_epi32(correction, 5));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(lanes), acc);
        }
        // Safety: only registers are read and stored; no memory is addressed.
        unsafe { hsum_float_8(acc) }
    }

    /// The pinned kernel's eight-lane reduction: 256-to-128 add, `movehl`,
    /// `movehdup`, then a scalar add of the last two lanes.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn hsum_float_8(x: __m256) -> f32 {
        let mut half = _mm256_extractf128_ps(x, 1);
        half = _mm_add_ps(half, _mm256_castps256_ps128(x));
        half = _mm_add_ps(half, _mm_movehl_ps(half, half));
        half = _mm_add_ss(half, _mm_movehdup_ps(half));
        _mm_cvtss_f32(half)
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use x86::q6_k;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
