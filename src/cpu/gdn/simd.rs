//! AVX2 delta-rule leaf for one GDN value head (M6 lane A).
//!
//! **Contract.** [`delta_head_avx2`] runs the delta rule of [`super::delta_step`] on ONE value
//! head whose `width x width` matrix is contiguous in a scratch buffer, `state[i * width + j]`.
//! The caller extracts the head from the canonical `(i, head, j)` layout, passes that head's
//! `q`/`k` row (already selected by `h % key_heads`), its `v` row and its two activated scalars,
//! and writes the returned `readout` row back. No state, allocation or geometry decision lives
//! here; the caller validates the lengths, the AVX2 requirement, and keeps the scalar
//! [`super::delta_step`] as the fallback and the oracle.
//!
//! **Order preserved.** Per head, exactly the scalar order: the whole matrix is scaled by `decay`
//! first, then each output column `j` contracts `Sᵀk`, forms `(v - Sᵀk) * beta`, applies the rank-1
//! update `S[i][j] += k[i] * delta`, and only then reads out `Sᵀq * scale` against that updated
//! matrix.
//!
//! **Bitwise identity, not tolerance.** The vector lanes are eight independent output columns `j`,
//! never the contracted axis: column `j` touches only column `j`, so the scalar reference's
//! per-column arithmetic is untouched by the layout change. Within a lane the contracted index `i`
//! still runs in ascending order, and every elementary operation is the same single-rounded `f32`
//! multiply or add: `_mm256_mul_ps` then `_mm256_add_ps` are never contracted into an FMA (the leaf
//! enables `avx2` only and uses no fused intrinsic), so each lane reproduces the scalar's rounding
//! exactly rather than approximately, including subnormals and signed zeros. NaN payloads
//! are not a graph contract; the caller refuses a non-finite successor or output.
//!
//! **Tails and alignment.** Whole vectors cover the leading `width / 8 * 8` columns and the
//! remaining columns are finished by the scalar sequence above, unchanged. Every access is an
//! unaligned load or store, so the head scratch needs no alignment beyond `f32`.

use core::arch::x86_64::*;

/// `f32` lanes of one AVX2 vector: the independent output columns of one step.
const LANES: usize = 8;

/// Run the delta rule for one value head on a contiguous `width x width` matrix.
///
/// `width` is inferred from `q.len()`; `state` is `width * width` in `(i, j)` order and is updated
/// in place, `readout` receives `width` values `Sᵀq * scale`, `decay`/`beta` are this head's
/// activated scalars and `scale` is `1 / sqrt(width)`.
///
/// # Safety
/// AVX2 must be available on the current CPU (the caller checks it, e.g. with
/// `is_x86_feature_detected!`). `q`, `k`, `v` and `readout` must each hold exactly `width` values
/// with `width` non-zero, and `state` must hold exactly `width * width` values; the caller
/// validates these lengths before the call, per the module contract. Buffers may be unaligned and
/// must not alias.
// The operand list is the caller's, one slice per projection output plus its scalars; bundling
// them into a struct would exist only to shorten this signature and allocate nothing.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn delta_head_avx2(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    readout: &mut [f32],
) {
    let width = q.len();
    debug_assert!(width != 0, "delta_head_avx2: width must be non-zero");
    debug_assert_eq!(k.len(), width);
    debug_assert_eq!(v.len(), width);
    debug_assert_eq!(readout.len(), width);
    debug_assert_eq!(state.len(), width * width);

    let decay_v = _mm256_set1_ps(decay);
    let beta_v = _mm256_set1_ps(beta);
    let scale_v = _mm256_set1_ps(scale);
    let blocks = width / LANES;

    for block in 0..blocks {
        let col = block * LANES;
        // Safety: `col + LANES <= width`, so every row offset `row * width + col` still leaves a
        // full vector inside `state`, and `col` leaves one inside `v` and `readout`.
        let delta = unsafe {
            // Decay the whole column block first, folding the scaled cells straight into the
            // contraction `Sᵀk` for this block; each cell keeps the scalar's single rounding.
            let mut contraction = _mm256_setzero_ps();
            for (row, &key) in k.iter().enumerate() {
                let cell = row * width + col;
                let scaled = _mm256_mul_ps(load(state, cell), decay_v);
                store(state, cell, scaled);
                contraction =
                    _mm256_add_ps(contraction, _mm256_mul_ps(scaled, _mm256_set1_ps(key)));
            }
            _mm256_mul_ps(_mm256_sub_ps(load(v, col), contraction), beta_v)
        };

        // Safety: same offsets as above; the loads now read the decayed cells this call stored.
        unsafe {
            let mut dot = _mm256_setzero_ps();
            for (row, (&key, &query)) in k.iter().zip(q.iter()).enumerate() {
                let cell = row * width + col;
                let updated =
                    _mm256_add_ps(load(state, cell), _mm256_mul_ps(_mm256_set1_ps(key), delta));
                store(state, cell, updated);
                dot = _mm256_add_ps(dot, _mm256_mul_ps(updated, _mm256_set1_ps(query)));
            }
            store(readout, col, _mm256_mul_ps(dot, scale_v));
        }
    }

    // Remaining output columns: the scalar sequence, unchanged, in the same order.
    for j in blocks * LANES..width {
        for row in 0..width {
            state[row * width + j] *= decay;
        }
        let mut contraction = 0.0f32;
        for row in 0..width {
            contraction += state[row * width + j] * k[row];
        }
        let delta = (v[j] - contraction) * beta;
        for row in 0..width {
            state[row * width + j] += k[row] * delta;
        }
        let mut dot = 0.0f32;
        for row in 0..width {
            dot += state[row * width + j] * q[row];
        }
        readout[j] = dot * scale;
    }
}

/// Load the eight values starting at `index`.
///
/// # Safety
/// `index + LANES` must not exceed `values.len()`; AVX2 must be available. Unaligned is fine.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(values: &[f32], index: usize) -> __m256 {
    // Safety: the caller keeps the eight values inside the slice.
    unsafe { _mm256_loadu_ps(values.as_ptr().add(index)) }
}

/// Store eight values starting at `index`.
///
/// # Safety
/// `index + LANES` must not exceed `values.len()`; AVX2 must be available. Unaligned is fine.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store(values: &mut [f32], index: usize, vector: __m256) {
    // Safety: the caller keeps the eight values inside the slice.
    unsafe { _mm256_storeu_ps(values.as_mut_ptr().add(index), vector) }
}

#[cfg(test)]
mod tests {
    use super::super::{DeltaInputs, Geometry, delta_step};
    use super::delta_head_avx2;

    /// Widths around the vector length, the pinned 128, and both sides of every block boundary.
    const WIDTHS: [usize; 18] = [
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 63, 96, 128, 129,
    ];

    /// Operand classes: ordinary values, exact zeros and signed zeros, subnormals, large
    /// magnitudes, mixed signs, and a few positions that are already infinite or NaN.
    const CLASSES: [Data; 6] = [
        Data::Ordinary,
        Data::Zeros,
        Data::Subnormal,
        Data::Large,
        Data::MixedSigns,
        Data::NonFinite,
    ];

    #[derive(Clone, Copy)]
    enum Data {
        Ordinary,
        Zeros,
        Subnormal,
        Large,
        MixedSigns,
        NonFinite,
    }

    fn stream(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
    }

    fn operands(data: Data, width: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32, f32) {
        let mut next = stream(seed);
        let mut q: Vec<f32> = (0..width).map(|_| next()).collect();
        let mut k: Vec<f32> = (0..width).map(|_| next()).collect();
        let mut v: Vec<f32> = (0..width).map(|_| next()).collect();
        let (mut decay, mut beta) = (0.87f32, 0.31f32);
        match data {
            Data::Ordinary => {}
            Data::Zeros => {
                for (index, value) in q.iter_mut().enumerate() {
                    // Alternate +0.0 and -0.0 so the sign of a zero product is observable.
                    *value = if index % 2 == 0 { 0.0 } else { -0.0 };
                }
                k.iter_mut().for_each(|value| *value = 0.0);
                v.iter_mut().for_each(|value| *value = -0.0);
                decay = 0.0;
                beta = 1.0;
            }
            Data::Subnormal => {
                for value in q.iter_mut().chain(k.iter_mut()).chain(v.iter_mut()) {
                    *value = -*value * f32::MIN_POSITIVE;
                }
                decay = 0.5;
                beta = 0.5;
            }
            Data::Large => {
                for value in q.iter_mut().chain(k.iter_mut()).chain(v.iter_mut()) {
                    *value *= 1.0e18;
                }
                decay = 0.999_999;
                beta = 0.999_999;
            }
            Data::MixedSigns => {
                for (index, value) in q.iter_mut().enumerate() {
                    *value = if index % 3 == 0 {
                        -*value * 1.0e6
                    } else {
                        *value
                    };
                }
                for (index, value) in k.iter_mut().enumerate() {
                    *value = if index % 2 == 0 {
                        *value * 1.0e-6
                    } else {
                        -*value
                    };
                }
                decay = 1.0;
                beta = -0.5;
            }
            Data::NonFinite => {
                q[width - 1] = f32::INFINITY;
                k[0] = f32::NEG_INFINITY;
                v[width / 2] = f32::NAN;
                decay = 1.0;
            }
        }
        (q, k, v, decay, beta)
    }

    fn history(width: usize, seed: u64) -> Vec<f32> {
        let mut next = stream(seed);
        (0..width * width)
            .map(|_| next() * 4.0)
            .collect::<Vec<f32>>()
    }

    /// One value head reading key head zero: the geometry a single head step runs on.
    fn geometry(width: usize) -> Geometry {
        Geometry {
            width,
            key_heads: 1,
            value_heads: 1,
            kernel: 1,
        }
    }

    /// The scalar reference head step, exactly as `delta_step` runs it.
    fn scalar(width: usize, state: &mut [f32], operands: &DeltaInputs<'_>, readout: &mut [f32]) {
        delta_step(state, operands, &geometry(width), readout);
    }

    /// Compare bits except for NaN payloads, which the graph never publishes.
    fn assert_bit_identical(left: &[f32], right: &[f32], what: &str) {
        assert_eq!(left.len(), right.len(), "{what}: length");
        for (index, (left, right)) in left.iter().zip(right).enumerate() {
            if left.is_nan() && right.is_nan() {
                continue;
            }
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "{what}: value {index} differs: {left:e} vs {right:e}"
            );
        }
    }

    /// The leaf reproduces the scalar head step bit for bit at every width, data class, and at a
    /// deliberately unaligned scratch offset.
    #[test]
    fn the_delta_head_leaf_matches_the_scalar_delta_step_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for data in CLASSES {
            for width in WIDTHS {
                for offset in [0, 1] {
                    let (q, k, v, decay, beta) = operands(data, width, 0x51ed + width as u64);
                    let history = history(width, 0xa5 + width as u64);
                    let scale = 1.0 / (width as f32).sqrt();

                    let mut want_state = history.clone();
                    let mut want = vec![0.0f32; width];
                    scalar(
                        width,
                        &mut want_state,
                        &DeltaInputs {
                            q: &q,
                            k: &k,
                            v: &v,
                            decay: &[decay],
                            beta: &[beta],
                        },
                        &mut want,
                    );

                    // Offset by one element so the scratch base is not 32-byte aligned.
                    let mut scratch = vec![0.0f32; offset + width * width];
                    scratch[offset..].copy_from_slice(&history);
                    let mut got = vec![0.0f32; width];
                    // Safety: AVX2 was detected above and every slice is sized to `width` or
                    // `width * width` by construction; the offset slice is exactly that long.
                    unsafe {
                        delta_head_avx2(
                            &mut scratch[offset..],
                            &q,
                            &k,
                            &v,
                            decay,
                            beta,
                            scale,
                            &mut got,
                        );
                    }

                    assert_bit_identical(&scratch[offset..], &want_state, "state");
                    assert_bit_identical(&got, &want, "readout");
                }
            }
        }
    }

    /// The cold-start case: a zero history at the first token still matches the scalar's state
    /// and readout bit for bit at every width.
    #[test]
    fn an_empty_history_matches_the_scalar_on_the_first_token() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for width in WIDTHS {
            let (q, k, v, decay, beta) = operands(Data::Ordinary, width, 0x7e12 + width as u64);
            let scale = 1.0 / (width as f32).sqrt();
            let mut want_state = vec![0.0f32; width * width];
            let mut want = vec![0.0f32; width];
            scalar(
                width,
                &mut want_state,
                &DeltaInputs {
                    q: &q,
                    k: &k,
                    v: &v,
                    decay: &[decay],
                    beta: &[beta],
                },
                &mut want,
            );

            let mut got_state = vec![0.0f32; width * width];
            let mut got = vec![0.0f32; width];
            // Safety: AVX2 was detected and the slices are sized to the head's width.
            unsafe {
                delta_head_avx2(&mut got_state, &q, &k, &v, decay, beta, scale, &mut got);
            }
            assert_bit_identical(&got_state, &want_state, "state");
            assert_bit_identical(&got, &want, "readout");
        }
    }

    /// The caller pattern the CPU owner integrates: cut each value head out of the canonical
    /// `(i, head, j)` matrix, including the `h % key_heads` q/k selection, and get the scalar's
    /// whole-layer state and readout back bit for bit.
    #[test]
    fn the_head_scratch_cut_matches_the_scalar_over_several_heads() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for width in [8, 17, 128] {
            for (key_heads, value_heads) in [(1, 1), (2, 3), (4, 6), (3, 3)] {
                let geometry = Geometry {
                    width,
                    key_heads,
                    value_heads,
                    kernel: 1,
                };
                let mut next = stream(0x3c0 + width as u64 + value_heads as u64);
                let q: Vec<f32> = (0..key_heads * width).map(|_| next()).collect();
                let k: Vec<f32> = (0..key_heads * width).map(|_| next()).collect();
                let v: Vec<f32> = (0..value_heads * width).map(|_| next()).collect();
                let decay: Vec<f32> = (0..value_heads)
                    .map(|head| 0.6 + 0.01 * head as f32)
                    .collect();
                let beta: Vec<f32> = (0..value_heads)
                    .map(|head| 0.2 + 0.05 * head as f32)
                    .collect();
                let history: Vec<f32> = (0..width * width * value_heads)
                    .map(|_| next() * 3.0)
                    .collect();
                let stride = width * value_heads;
                let scale = 1.0 / (width as f32).sqrt();

                let mut want_state = history.clone();
                let mut want = vec![0.0f32; value_heads * width];
                delta_step(
                    &mut want_state,
                    &DeltaInputs {
                        q: &q,
                        k: &k,
                        v: &v,
                        decay: &decay,
                        beta: &beta,
                    },
                    &geometry,
                    &mut want,
                );

                let mut got_state = history.clone();
                let mut got = vec![0.0f32; value_heads * width];
                let mut scratch = vec![0.0f32; width * width];
                for head in 0..value_heads {
                    let source = head % key_heads;
                    let base = head * width;
                    for i in 0..width {
                        let row = base + i * stride;
                        scratch[i * width..(i + 1) * width]
                            .copy_from_slice(&got_state[row..row + width]);
                    }
                    let q_row = &q[source * width..(source + 1) * width];
                    let k_row = &k[source * width..(source + 1) * width];
                    let v_row = &v[head * width..(head + 1) * width];
                    // Safety: AVX2 was detected; `q_row` is one head wide, so the scratch and
                    // readout row are `width` and `width * width` long as the leaf requires.
                    unsafe {
                        delta_head_avx2(
                            &mut scratch,
                            q_row,
                            k_row,
                            v_row,
                            decay[head],
                            beta[head],
                            scale,
                            &mut got[base..base + width],
                        );
                    }
                    for i in 0..width {
                        let row = base + i * stride;
                        got_state[row..row + width]
                            .copy_from_slice(&scratch[i * width..(i + 1) * width]);
                    }
                }

                assert_bit_identical(&got_state, &want_state, "state");
                assert_bit_identical(&got, &want, "readout");
            }
        }
    }

    /// Control: the fixture and the bitwise comparison both notice a one-ulp-class change in an
    /// operand, so the identities above are not passing on data that cannot distinguish anything.
    #[test]
    fn a_perturbed_decay_is_observable() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let width = 128;
        let (q, k, v, decay, beta) = operands(Data::Ordinary, width, 0xbeef);
        let history = history(width, 0xfeed);
        let scale = 1.0 / (width as f32).sqrt();

        let mut want_state = history.clone();
        let mut want = vec![0.0f32; width];
        scalar(
            width,
            &mut want_state,
            &DeltaInputs {
                q: &q,
                k: &k,
                v: &v,
                decay: &[decay],
                beta: &[beta],
            },
            &mut want,
        );

        let mut got_state = history.clone();
        let mut got = vec![0.0f32; width];
        // Safety: AVX2 was detected and every slice is one head wide.
        unsafe {
            delta_head_avx2(
                &mut got_state,
                &q,
                &k,
                &v,
                decay + 1.0e-7,
                beta,
                scale,
                &mut got,
            );
        }

        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_ne!(
            bits(&got_state),
            bits(&want_state),
            "a shifted decay left the state bit-identical, so the fixture cannot distinguish"
        );
    }
}
