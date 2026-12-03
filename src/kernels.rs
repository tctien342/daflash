//! Portable scalar decode and dot for packed GGML rows (KER-01, KER-04).

mod activation;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod exact_f32;
mod ggml_tables;
pub(crate) mod q5_linked;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod simd;

pub(crate) use activation::PreparedQ8;
pub use activation::{ActivationError, PreparedInput, prepare_projection_input};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use simd::avx2_available;

use crate::manifest::DType;
use ggml_tables::{IQ2S_GRID, IQ3XXS_GRID};
use std::{error::Error, fmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelError {
    InvalidWidth { dtype: DType, width: usize },
    PackedLength { expected: usize, actual: usize },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidWidth { dtype, width } => {
                write!(f, "invalid scalar row width {width} for {dtype:?}")
            }
            Self::PackedLength { expected, actual } => {
                write!(f, "expected {expected} packed row bytes, got {actual}")
            }
        }
    }
}

impl Error for KernelError {}

/// Decode one complete GGML row into `out` (whose length is the row width).
/// The input can be unaligned; errors leave `out` unchanged.
pub fn decode_row(dtype: DType, packed: &[u8], out: &mut [f32]) -> Result<(), KernelError> {
    let mut lane = 0;
    visit_row(dtype, packed, out.len(), |weight| {
        out[lane] = weight;
        lane += 1;
    })
}

/// Dot one complete GGML row with `input`, accumulating in row order in `f32`.
/// The input is not quantized and the decoded weights are not materialized.
pub fn dot_row(dtype: DType, packed: &[u8], input: &[f32]) -> Result<f32, KernelError> {
    let (mut lane, mut sum) = (0, 0.0);
    visit_row(dtype, packed, input.len(), |weight| {
        sum += weight * input[lane];
        lane += 1;
    })?;
    Ok(sum)
}

fn visit_row(
    dtype: DType,
    packed: &[u8],
    width: usize,
    mut emit: impl FnMut(f32),
) -> Result<(), KernelError> {
    check_row(dtype, packed, width)?;
    for block in packed.chunks_exact(dtype.block().1) {
        visit_block(dtype, block, &mut emit);
    }
    Ok(())
}

/// Require `packed` to hold exactly one complete row of `width` lanes.
fn check_row(dtype: DType, packed: &[u8], width: usize) -> Result<(), KernelError> {
    let expected = dtype
        .row_bytes(width as u64)
        .ok_or(KernelError::InvalidWidth { dtype, width })?;
    if packed.len() != expected {
        return Err(KernelError::PackedLength {
            expected,
            actual: packed.len(),
        });
    }
    Ok(())
}

// Wire layouts and scale formulas follow the GGML C reference; see the module contract.
fn visit_block(dtype: DType, b: &[u8], emit: &mut impl FnMut(f32)) {
    match dtype {
        DType::F32 => emit(f32::from_bits(le_u32(b))),
        DType::F16 => emit(half(b)),
        DType::BF16 => emit(f32::from_bits(
            u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
        )),
        DType::Q2_0 => {
            let d = half(b);
            for &q in &b[2..] {
                for shift in [0, 2, 4, 6] {
                    let code = (q >> shift) & 3;
                    emit(f32::from(i16::from(code) - 1) * d);
                }
            }
        }
        DType::Q5_0 => {
            let d = half(b);
            let high = le_u32(&b[2..]);
            for plane in 0..2 {
                for (lane, &q) in b[6..].iter().enumerate() {
                    let hi = (((high >> (plane * 16 + lane)) & 1) as u8) << 4;
                    emit(f32::from(i16::from(nibble(q, plane) | hi) - 16) * d);
                }
            }
        }
        DType::Q8_0 => {
            let d = half(b);
            for &q in &b[2..] {
                emit(d * f32::from(q as i8));
            }
        }
        DType::Q4K => visit_q45k(b, &b[16..], None, emit),
        DType::Q5K => visit_q45k(b, &b[48..], Some(&b[16..48]), emit),
        DType::Q6K => {
            let d = half(&b[208..]);
            // Two independent 128-lane groups, each with four 32-lane quant planes.
            for group in 0..2 {
                for plane in 0..4 {
                    for lane in 0..32 {
                        let lo = b[64 * group + 32 * (plane % 2) + lane];
                        let hi = b[128 + 32 * group + lane];
                        let q = nibble(lo, plane / 2) | (((hi >> (2 * plane)) & 3) << 4);
                        let scale = b[192 + 8 * group + 2 * plane + lane / 16] as i8;
                        emit((d * f32::from(scale)) * f32::from(i16::from(q) - 32));
                    }
                }
            }
        }
        DType::IQ2S => visit_iq2s(b, emit),
        DType::IQ3XXS => visit_iq3xxs(b, emit),
        DType::IQ4NL => visit_iq4(half(b), &b[2..], emit),
        DType::IQ4XS => {
            let d = half(b);
            let hi = u16::from_le_bytes([b[2], b[3]]);
            for (group, quants) in b[8..].chunks_exact(16).enumerate() {
                let lo = nibble(b[4 + group / 2], group % 2);
                let scale = i16::from(lo) | (((hi >> (2 * group)) & 3) << 4) as i16;
                visit_iq4(d * f32::from(scale - 32), quants, emit);
            }
        }
    }
}

fn visit_q45k(b: &[u8], quants: &[u8], high: Option<&[u8]>, emit: &mut impl FnMut(f32)) {
    let d = half(b);
    let dmin = half(&b[2..]);
    let sc = &b[4..16];
    for group in 0..8 {
        // Groups 4..7 share bytes for the scale/minimum low nibbles. Each high
        // pair occupies bits 6..7 of the corresponding group 0..3 scale/min byte.
        let (scale, min) = if group < 4 {
            (sc[group] & 63, sc[group + 4] & 63)
        } else {
            (
                (sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4),
                (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4),
            )
        };
        let d = d * f32::from(scale);
        let m = dmin * f32::from(min);
        let start = 32 * (group / 2);
        for (lane, &q) in quants[start..start + 32].iter().enumerate() {
            let lo = nibble(q, group % 2);
            let hi = high.map_or(0, |h| ((h[lane] >> group) & 1) << 4);
            emit(d * f32::from(lo | hi) - m);
        }
    }
}

fn visit_iq2s(b: &[u8], emit: &mut impl FnMut(f32)) {
    let d = half(b);
    // The 64 qs bytes contain 32 grid indexes followed by 32 sign masks.
    // Eight qh bytes supply two high index bits per group of eight lanes.
    for group in 0..8 {
        let hi = b[66 + group];
        let scales = b[74 + group];
        for sub in 0..4 {
            let slot = group * 4 + sub;
            let index = usize::from(b[2 + slot]) | (usize::from((hi >> (2 * sub)) & 3) << 8);
            let sign = b[34 + slot];
            let scale = d * (0.5 + f32::from(nibble(scales, sub / 2))) * 0.25;
            for (lane, q) in IQ2S_GRID[index].to_le_bytes().into_iter().enumerate() {
                emit(apply_sign(scale * f32::from(q), sign, lane));
            }
        }
    }
}

fn visit_iq3xxs(b: &[u8], emit: &mut impl FnMut(f32)) {
    let d = half(b);
    // The 64 grid index bytes precede eight words of four 7-bit sign masks
    // and a 4-bit scale. The sign mask's eighth bit restores even parity.
    for group in 0..8 {
        let aux = le_u32(&b[66 + 4 * group..]);
        let scale = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for sub in 0..4 {
            let signs7 = ((aux >> (7 * sub)) & 127) as u8;
            let sign = signs7 | (((signs7.count_ones() & 1) as u8) << 7);
            let start = 2 + 8 * group + 2 * sub;
            for (plane, &index) in b[start..start + 2].iter().enumerate() {
                for (lane, q) in IQ3XXS_GRID[usize::from(index)]
                    .to_le_bytes()
                    .into_iter()
                    .enumerate()
                {
                    emit(apply_sign(scale * f32::from(q), sign, plane * 4 + lane));
                }
            }
        }
    }
}

fn apply_sign(weight: f32, signs: u8, lane: usize) -> f32 {
    if (signs >> lane) & 1 == 0 {
        weight
    } else {
        -weight
    }
}

fn visit_iq4(d: f32, quants: &[u8], emit: &mut impl FnMut(f32)) {
    const CODEBOOK: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    for plane in 0..2 {
        for &q in quants {
            emit(d * f32::from(CODEBOOK[usize::from(nibble(q, plane))]));
        }
    }
}

fn nibble(byte: u8, plane: usize) -> u8 {
    (byte >> (4 * plane)) & 15
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn half(b: &[u8]) -> f32 {
    let bits = u32::from(u16::from_le_bytes([b[0], b[1]]));
    let sign = (bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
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

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn row_goldens_match_ggml_reference() {
        // SHA-256 of all decoded little-endian f32 bytes and the f32 dot bits.
        // Obtained from the pinned C dequantizers, not from the Rust decoder.
        check(
            DType::BF16,
            &[],
            "1ece90abef23310d09ec66aa8e0239c7e48afec15681103cb1eedbd874932360",
            0xbe42e7a0,
        );
        check(
            DType::IQ4NL,
            &[0],
            "fa755e393aab5f6d41d1080b48bb306aff37e5fe86c0d776285b38dc9fa7b8cd",
            0xc285d800,
        );
        check(
            DType::Q2_0,
            &[0],
            "f303f81241df82853acdca70421add64e14522eff57a8895c97c60cf2976d5cb",
            0x408d0000,
        );
        check(
            DType::Q5_0,
            &[0],
            "89a99932bf7d44f9bd93e9e44e97a111db39309d06cfd04cfc2a74067142f417",
            0x41e14000,
        );
        check(
            DType::IQ2S,
            &[0],
            "658aacfd46bbd18dd61c90e58c480af17e652e3100f25448ff97b88b0fb7c9ae",
            0xc2698200,
        );
        check(
            DType::IQ3XXS,
            &[0],
            "d78fb4a19a0865811664da968d18af076f7ff9bb19c0471fdc98c5f01a15a57f",
            0xc0c50000,
        );
        check(
            DType::F32,
            &[],
            "3dba36a8c95a0144de55f19363894b8d1b232dad9aa48a7b667ed1c4f40d1d66",
            0x3f7c0000,
        );
        check(
            DType::F16,
            &[],
            "df4e1cf4a8d2fac0be32cd653848bd7749e426a35132b2e0ad142b63ff4523a4",
            0x3dc85ff8,
        );
        check(
            DType::Q8_0,
            &[0],
            "33fa613e49c3ffa7e69e4c367da02ab68c43d9357c8d5c68ab75670b2bd0862b",
            0x43b60c00,
        );
        check(
            DType::Q4K,
            &[0, 2],
            "a89a85644f79787b8a5cfbed432f02ece4d8a52d31ca8948a0417edd1d330714",
            0x43e8b3c0,
        );
        check(
            DType::Q5K,
            &[0, 2],
            "aeec9d16401089e6f3ae444f3a14043f14dbd8836ecb964e47df202b2d59437a",
            0x44b06170,
        );
        check(
            DType::Q6K,
            &[208],
            "b7bd12cd910e6fe34e783a629b440f97eb326dbe2591f918d1e5a1cde54b23f8",
            0x45f9fee0,
        );
        check(
            DType::IQ4XS,
            &[0],
            "fac224f786330f9392f2b9217ce8d95d59e1189fa44df284977b937431a14424",
            0xc597d260,
        );
    }

    fn check(dtype: DType, scale_offsets: &[usize], expected: &str, dot_bits: u32) {
        let (lanes, bytes) = dtype.block();
        let width = 2 * lanes;
        // Starting at byte one also tests that no pointer alignment is required.
        let mut unaligned = vec![0u8; 1 + 2 * bytes];
        let packed = &mut unaligned[1..];
        match dtype {
            DType::F32 => packed.copy_from_slice(&[0, 0, 224, 191, 0, 0, 196, 64]),
            DType::F16 => packed.copy_from_slice(&[1, 0, 67, 186]),
            DType::BF16 => packed.copy_from_slice(&[67, 62, 67, 186]),
            _ => {
                for (block, data) in packed.chunks_exact_mut(bytes).enumerate() {
                    for (j, value) in data.iter_mut().enumerate() {
                        *value = (j * 73 + (j / 3) * 17 + 19 + block * 107) as u8;
                    }
                    let scales = [[0x3400u16, 0x2000], [0xb000, 0x2800]];
                    for (i, &offset) in scale_offsets.iter().enumerate() {
                        data[offset..offset + 2].copy_from_slice(&scales[block][i].to_le_bytes());
                    }
                }
            }
        }

        let mut out = vec![f32::NAN; width];
        decode_row(dtype, packed, &mut out).unwrap();
        let mut digest = Sha256::new();
        for value in out {
            digest.update(value.to_le_bytes());
        }
        assert_eq!(format!("{:x}", digest.finalize()), expected, "{dtype:?}");

        let input: Vec<_> = (0..width)
            .map(|i| (((i * 7 + 3) % 23) as i32 - 11) as f32 * 0.125)
            .collect();
        assert_eq!(
            dot_row(dtype, packed, &input).unwrap().to_bits(),
            dot_bits,
            "{dtype:?}"
        );
    }

    #[test]
    fn rejects_partial_rows_before_writing_output() {
        let dtype = DType::Q8_0;
        let mut out = [7.0; 32];
        for actual in [0, 33, 35, 68] {
            let packed = vec![0; actual];
            let error = KernelError::PackedLength {
                expected: 34,
                actual,
            };
            assert_eq!(decode_row(dtype, &packed, &mut out), Err(error));
            assert_eq!(out, [7.0; 32]);
            assert_eq!(dot_row(dtype, &packed, &out), Err(error));
        }
        for width in [0, 31] {
            let error = KernelError::InvalidWidth { dtype, width };
            assert_eq!(decode_row(dtype, &[0; 34], &mut out[..width]), Err(error));
            assert_eq!(out, [7.0; 32]);
            assert_eq!(dot_row(dtype, &[0; 34], &out[..width]), Err(error));
        }
    }
}
