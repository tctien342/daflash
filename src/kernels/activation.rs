//! Opt-in activation preparation for the pinned GGML Broadwell vec_dot traits.

use super::{KernelError, dot_row, half, le_u32, visit_row};
use crate::manifest::DType;
use std::{error::Error, fmt};

const Q8_0_LANES: usize = 32;
const Q8_0_BYTES: usize = 2 + Q8_0_LANES;
const Q8_K_LANES: usize = 256;
const Q8_K_SUM_GROUP: usize = 16;
const Q8_K_BYTES: usize = 4 + Q8_K_LANES + 2 * (Q8_K_LANES / Q8_K_SUM_GROUP);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationError {
    UnsupportedWeightDtype { dtype: DType },
    InvalidWidth { dtype: DType, width: usize },
    NonFiniteInput { lane: usize },
    ScaleOverflow { block: usize },
    Workspace { bytes: usize },
}

impl fmt::Display for ActivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedWeightDtype { dtype } => {
                write!(f, "no prepared projection input for {dtype:?}")
            }
            Self::InvalidWidth { dtype, width } => {
                write!(f, "invalid projection input width {width} for {dtype:?}")
            }
            Self::NonFiniteInput { lane } => {
                write!(f, "non-finite projection input at lane {lane}")
            }
            Self::ScaleOverflow { block } => {
                write!(
                    f,
                    "projection activation conversion overflows at block {block}"
                )
            }
            Self::Workspace { bytes } => write!(f, "can't reserve {bytes} activation bytes"),
        }
    }
}

impl Error for ActivationError {}

/// One validated input to reuse with every packed weight row of a projection.
/// F32 borrows the input. The other representations own compact, little-endian
/// activation blocks; the original f32 input is not used by the prepared dot.
#[derive(Debug)]
pub struct PreparedInput<'a> {
    dtype: DType,
    width: usize,
    values: Values<'a>,
}

#[derive(Debug)]
enum Values<'a> {
    F32(&'a [f32]),
    Bf16(Vec<u8>),
    Q8_0(Vec<u8>),
    Q8K(Vec<u8>),
}

/// Prepare once using the CPU vec_dot type for the stored weight dtype, with
/// Broadwell Q8_0 rounding on every host. This is not the default row dot.
/// Rejects empty/misaligned widths, non-finite activations and conversions
/// whose scale, reciprocal or reconstructed activation is not finite.
pub fn prepare_projection_input(
    dtype: DType,
    input: &[f32],
) -> Result<PreparedInput<'_>, ActivationError> {
    use DType::*;
    let width = input.len();
    let invalid = ActivationError::InvalidWidth { dtype, width };
    dtype
        .row_bytes(u64::try_from(width).map_err(|_| invalid)?)
        .ok_or(invalid)?;
    if let Some(lane) = input.iter().position(|x| !x.is_finite()) {
        return Err(ActivationError::NonFiniteInput { lane });
    }
    let values = match dtype {
        F32 => Values::F32(input),
        BF16 => Values::Bf16(encode_blocks(dtype, input, 1, 2, encode_bf16)?),
        Q2_0 | Q5_0 | Q8_0 | IQ4NL => Values::Q8_0(encode_blocks(
            dtype,
            input,
            Q8_0_LANES,
            Q8_0_BYTES,
            encode_q8_0,
        )?),
        Q6K | IQ2S | IQ3XXS | IQ4XS => Values::Q8K(encode_blocks(
            dtype,
            input,
            Q8_K_LANES,
            Q8_K_BYTES,
            encode_q8_k,
        )?),
        F16 | Q4K | Q5K => return Err(ActivationError::UnsupportedWeightDtype { dtype }),
    };
    Ok(PreparedInput {
        dtype,
        width,
        values,
    })
}

impl PreparedInput<'_> {
    /// Dot a complete row of the weight dtype passed to preparation. Row
    /// length is checked; the caller supplies the matching dtype's bytes.
    /// Expands prepared values during the dot, with no allocation or
    /// requantization. Row-order f32 accumulation is not GGML SIMD arithmetic.
    pub fn dot_row(&self, packed: &[u8]) -> Result<f32, KernelError> {
        match &self.values {
            Values::F32(input) => dot_row(self.dtype, packed, input),
            Values::Bf16(bytes) => self.dot(
                packed,
                bytes
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)),
            ),
            Values::Q8_0(bytes) => self.dot(
                packed,
                bytes
                    .chunks_exact(Q8_0_BYTES)
                    .flat_map(|b| dequant_quants(half(b), &b[2..])),
            ),
            Values::Q8K(bytes) => self.dot(
                packed,
                bytes
                    .chunks_exact(Q8_K_BYTES)
                    .flat_map(|b| dequant_quants(f32::from_bits(le_u32(b)), &b[4..4 + Q8_K_LANES])),
            ),
        }
    }

    fn dot(&self, packed: &[u8], mut input: impl Iterator<Item = f32>) -> Result<f32, KernelError> {
        let mut sum = 0.0;
        visit_row(self.dtype, packed, self.width, |weight| {
            sum += weight * input.next().expect("validated prepared width");
        })?;
        Ok(sum)
    }
}

fn dequant_quants(scale: f32, quants: &[u8]) -> impl Iterator<Item = f32> + '_ {
    quants.iter().map(move |&q| scale * f32::from(q as i8))
}

fn encode_blocks(
    dtype: DType,
    input: &[f32],
    lanes: usize,
    bytes: usize,
    encode: fn(&[f32], &mut [u8]) -> Option<()>,
) -> Result<Vec<u8>, ActivationError> {
    let width = input.len();
    if !width.is_multiple_of(lanes) {
        return Err(ActivationError::InvalidWidth { dtype, width });
    }
    let bytes_needed = (width / lanes)
        .checked_mul(bytes)
        .ok_or(ActivationError::InvalidWidth { dtype, width })?;
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(bytes_needed)
        .map_err(|_| ActivationError::Workspace {
            bytes: bytes_needed,
        })?;
    packed.resize(bytes_needed, 0);
    for (block, (x, b)) in input
        .chunks_exact(lanes)
        .zip(packed.chunks_exact_mut(bytes))
        .enumerate()
    {
        encode(x, b).ok_or(ActivationError::ScaleOverflow { block })?;
    }
    Ok(packed)
}

fn encode_bf16(input: &[f32], packed: &mut [u8]) -> Option<()> {
    let bits = round_shift(input[0].to_bits(), 16) as u16;
    if bits & 0x7f80 == 0x7f80 {
        return None;
    }
    packed.copy_from_slice(&bits.to_le_bytes());
    Some(())
}

fn encode_q8_0(input: &[f32], packed: &mut [u8]) -> Option<()> {
    let max = input.iter().map(|x| x.abs()).fold(0.0, f32::max);
    // Pinned x86 AVX/AVX2 path, not arm's 1/(max/127) or scalar ref's roundf.
    let d = positive_fp16(max / 127.0)?;
    let id = if max == 0.0 { 0.0 } else { 127.0 / max };
    if !id.is_finite() {
        return None;
    }
    packed[..2].copy_from_slice(&d.to_le_bytes());
    for (&x, q) in input.iter().zip(&mut packed[2..]) {
        *q = (x * id).round_ties_even() as i8 as u8;
    }
    Some(())
}

fn encode_q8_k(input: &[f32], packed: &mut [u8]) -> Option<()> {
    // Both pinned CPU paths delegate to quantize_row_q8_K_ref. Strict
    // comparison preserves the sign of the first maximum-magnitude lane.
    let max = input
        .iter()
        .copied()
        .fold(0.0f32, |max, x| if x.abs() > max.abs() { x } else { max });
    if max == 0.0 {
        // Reference skips bsums here; our zero-initialized block defines them as zero.
        return Some(());
    }
    let id = -127.0 / max;
    let d = 1.0 / id;
    if !id.is_finite() || !(d * 127.0).is_finite() {
        return None;
    }
    let (scale, rest) = packed.split_at_mut(4);
    let (quants, sums) = rest.split_at_mut(Q8_K_LANES);
    scale.copy_from_slice(&d.to_le_bytes());
    for ((x, qs), sum) in input
        .chunks_exact(Q8_K_SUM_GROUP)
        .zip(quants.chunks_exact_mut(Q8_K_SUM_GROUP))
        .zip(sums.chunks_exact_mut(2))
    {
        let mut total = 0i16;
        for (&x, q) in x.iter().zip(qs) {
            // In this range the reference's nearest_int is RNE. Its upper
            // clamp is 127, and the finite product rounds no lower than -127.
            let v = (id * x).round_ties_even().min(127.0) as i8;
            *q = v as u8;
            total += i16::from(v);
        }
        sum.copy_from_slice(&total.to_le_bytes());
    }
    Some(())
}

/// Round a nonnegative f32 scale to binary16, including subnormals.
fn positive_fp16(value: f32) -> Option<u16> {
    if value >= 65520.0 {
        // Midpoint from largest finite binary16 to the next exponent.
        return None;
    }
    let bits = value.to_bits();
    let exp = bits >> 23;
    let rounded = match exp {
        ..102 => 0,
        102..113 => round_shift((bits & 0x007f_ffff) | 0x0080_0000, 126 - exp),
        _ => round_shift(bits - (112 << 23), 13),
    };
    Some(rounded as u16)
}

fn round_shift(bits: u32, shift: u32) -> u32 {
    let bias = (1 << (shift - 1)) - 1;
    (bits + bias + ((bits >> shift) & 1)) >> shift
}

// Local test wiring for the opt-in Q6_K candidate; not part of dispatch.
#[cfg(test)]
#[path = "q6k_projection.rs"]
mod q6k_projection;

#[cfg(test)]
mod tests;
