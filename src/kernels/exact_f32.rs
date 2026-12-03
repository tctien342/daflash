//! Exact F32 projections from paired high-word rows (KER-04).
//!
//! Each packed u32 contains the high word of two F32 weights in one column.
//! Input values, lane FMAs and reduction order are unchanged for both rows.

use std::ops::Range;

pub(crate) struct ExactF32Rows {
    pairs: Vec<u32>,
    width: usize,
    project: unsafe fn(&[u32], &[f32], &mut [f32]),
}

impl ExactF32Rows {
    pub(crate) fn checked(source: &[u8], width: usize) -> Option<Self> {
        let project = super::simd::select_f32_high_words()?;
        if width == 0 || !width.is_multiple_of(32) || source.is_empty() {
            return None;
        }
        let stride = width.checked_mul(4)?;
        if !source.len().is_multiple_of(stride.checked_mul(2)?) {
            return None;
        }
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(source.len() / 8).ok()?;
        for rows in source.chunks_exact(2 * stride) {
            let (a, b) = rows.split_at(stride);
            for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                let a = super::le_u32(a);
                let b = super::le_u32(b);
                if (a | b) & 0xffff != 0 {
                    return None;
                }
                pairs.push(a | (b >> 16));
            }
        }
        Some(Self {
            pairs,
            width,
            project,
        })
    }

    pub(crate) fn project(&self, rows: Range<usize>, input: &[f32], out: &mut [f32]) {
        assert_eq!(input.len(), self.width);
        assert_eq!(out.len(), rows.len());
        assert!(rows.start <= rows.end && rows.end <= self.pairs.len() / self.width * 2);
        assert!(rows.start.is_multiple_of(2) && rows.end.is_multiple_of(2));
        let packed = &self.pairs[rows.start / 2 * self.width..rows.end / 2 * self.width];
        // SAFETY: checked selects ISA, proves whole pairs and width alignment;
        // the range and lengths above cover whole pairs with a matched input.
        unsafe { (self.project)(packed, input, out) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::DType;

    #[test]
    fn preserves_f32_accumulation_and_rejects_last_word_loss() {
        if super::super::simd::select_f32_high_words().is_none() {
            return;
        }
        for width in [32, 64, 2560] {
            let mut bytes: Vec<_> = (0..4 * width)
                .flat_map(|i| {
                    let sign = if i % 7 < 2 { 0x8000_0000 } else { 0 };
                    let bits: u32 =
                        sign | ((116 + (i % 13) as u32) << 23) | (((i * 37 % 128) as u32) << 16);
                    bits.to_le_bytes()
                })
                .collect();
            let input: Vec<_> = (0..width)
                .map(|i| ((i * 17 % 93) as f32 - 40.) / 13.)
                .collect();
            let compact = ExactF32Rows::checked(&bytes, width).unwrap();
            let reference = super::super::prepare_projection_input(DType::F32, &input).unwrap();
            let mut output = [0.; 2];
            compact.project(2..4, &input, &mut output);
            for (row, got) in bytes.chunks_exact(width * 4).skip(2).zip(output) {
                assert_eq!(got.to_bits(), reference.dot_row(row).unwrap().to_bits());
                assert_eq!(
                    got.to_bits(),
                    reference.dot_row_scalar(row).unwrap().to_bits()
                );
            }
            assert!(ExactF32Rows::checked(&bytes[..3 * width * 4], width).is_none());
            let last = bytes.len() - 4;
            bytes[last] = 1;
            assert!(ExactF32Rows::checked(&bytes, width).is_none());
        }
    }
}
