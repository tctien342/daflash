//! IEEE half-precision conversion matching the GGML wire and CPU paths.

/// Decode one little-endian F16 bit pattern exactly. Every half is representable
/// in `f32`, so this is lossless and needs no rounding.
pub(crate) fn to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10 & 31);
    let fraction = u32::from(bits & 1023);
    let magnitude = match (exponent, fraction) {
        (0, 0) => 0,
        (0, _) => {
            let shift = fraction.leading_zeros() - 21;
            ((113 - shift) << 23) | (((fraction << shift) & 1023) << 13)
        }
        (31, _) => 0x7f80_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Round to the nearest F16 bit pattern, ties to even, as `ggml_fp32_to_fp16`.
/// The pinned graph quantizes the patch-convolution input and both GELUs this way.
pub(crate) fn to_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x7f_ffff;
    if exponent == 0xff {
        // Infinities keep their quiet payload; NaNs stay NaNs.
        return sign | 0x7c00 | if fraction != 0 { 0x200 } else { 0 };
    }
    let unbiased = exponent - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let mantissa = fraction | 0x80_0000;
        let shift = 14 - unbiased;
        let half = mantissa >> shift;
        let rest = mantissa & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if rest > halfway || (rest == halfway && half & 1 == 1) {
            half + 1
        } else {
            half
        };
        return sign | rounded as u16;
    }
    let mut half = (unbiased as u32) << 10 | fraction >> 13;
    let rest = fraction & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::DType;

    #[test]
    fn every_pattern_agrees_with_the_portable_row_kernel() {
        let mut decoded = [0f32; 1];
        for bits in 0..=u16::MAX {
            let packed = bits.to_le_bytes();
            crate::kernels::decode_row(DType::F16, &packed, &mut decoded).unwrap();
            if (bits >> 10 & 31) != 31 {
                assert_eq!(decoded[0].to_bits(), to_f32(bits).to_bits(), "{bits:#06x}");
            } else {
                assert!(decoded[0].is_nan() == to_f32(bits).is_nan());
                assert!(decoded[0].is_infinite() == to_f32(bits).is_infinite());
            }
        }
    }

    #[test]
    fn rounding_is_nearest_even_and_saturates() {
        assert_eq!(to_bits(1.0), 0x3c00);
        assert_eq!(to_bits(-2.0), 0xc000);
        assert_eq!(to_bits(0.0), 0);
        // 1 + 2^-11 is exactly halfway between 1 and the next half: ties to even.
        assert_eq!(to_bits(1.0 + 2f32.powi(-11)), 0x3c00);
        // 1 + 3*2^-11 is halfway between mantissa 1 and 2, so it rounds up.
        assert_eq!(to_bits(1.0 + 2f32.powi(-11) * 3.0), 0x3c02);
        assert_eq!(
            to_f32(to_bits(1.0 + 2f32.powi(-11) * 3.0)),
            1.0 + 2.0 * 2f32.powi(-10)
        );
        assert_eq!(to_bits(65_520.0), 0x7c00);
        assert_eq!(to_bits(-65_520.0), 0xfc00);
        // Below half of the smallest subnormal the value rounds to zero.
        assert_eq!(to_bits(2.9e-8), 0);
        assert_eq!(to_bits(3.1e-8), 1);
        // smallest subnormal half and the subnormal/normal boundary
        assert_eq!(to_f32(to_bits(5.960_464_5e-8)), 5.960_464_5e-8);
        assert_eq!(to_bits(2f32.powi(-14)), 0x0400);
    }
}
