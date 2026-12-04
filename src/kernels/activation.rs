//! Opt-in activation preparation for the pinned GGML Broadwell vec_dot traits.

use super::{KernelError, check_row, half, le_u32, nibble, visit_row};
use crate::manifest::DType;
use std::{borrow::Cow, error::Error, fmt};

const F32_LANES: usize = 8;
const F32_ACCUMULATORS: usize = 4;
const F32_STEP: usize = F32_ACCUMULATORS * F32_LANES;
const Q8_0_LANES: usize = 32;
const Q8_0_BYTES: usize = 2 + Q8_0_LANES;
const Q8_K_LANES: usize = 256;
const Q8_K_SUM_GROUP: usize = 16;
const Q8_K_BYTES: usize = 4 + Q8_K_LANES + 2 * (Q8_K_LANES / Q8_K_SUM_GROUP);
const Q6_K_BYTES: usize = 210;
const Q6_K_SCALES: usize = 192;
const Q6_K_SCALE: usize = 208;
const Q4_K_BYTES: usize = 144;
const Q5_K_BYTES: usize = 176;
/// Where the 12 packed scale/minimum bytes of a Q4_K or Q5_K block start.
const Q45K_SCALES: usize = 4;
/// Where the quant bytes of a Q4_K block and the Q5_K high-bit plane start.
const Q45K_QUANTS: usize = 16;
/// Where the 32 Q5_K high-bit bytes end and the 128 quant bytes begin.
const Q5_K_QUANTS: usize = 48;
/// Eight 32-lane groups per block, each with its own scale and minimum.
const Q45K_GROUPS: usize = 8;
const Q45K_LANES: usize = 32;
/// Lane partials of the pinned x86 Q6_K kernel: one AVX2 `__m256i` of i32 sums.
const Q6_K_PARTIALS: usize = 8;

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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    leaf: Option<super::simd::Leaf>,
}

#[derive(Debug)]
enum Values<'a> {
    F32(Cow<'a, [f32]>),
    Bf16(Vec<u8>),
    Q8_0(Vec<u8>),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Q2Wave {
        bytes: Vec<u8>,
        operand: super::simd::Q2Wave,
    },
    Q8K(Vec<u8>),
}

/// A borrowed view of the exact little-endian blocks used by the prepared dot.
pub(crate) enum PreparedQ8<'a> {
    /// 34 bytes per 32 lanes: an f16 scale and 32 signed quants.
    Q8_0 { width: usize, bytes: &'a [u8] },
    /// 292 bytes per 256 lanes: an f32 scale, 256 signed quants, and 16 i16 sums.
    Q8K { width: usize, bytes: &'a [u8] },
}

/// Prepare once using the CPU vec_dot type for the stored weight dtype, with
/// Broadwell Q8_0 rounding on every host. This is not the default row dot.
/// Rejects empty/misaligned widths, non-finite activations and conversions
/// whose scale, reciprocal or reconstructed activation is not finite.
pub fn prepare_projection_input(
    dtype: DType,
    input: &[f32],
) -> Result<PreparedInput<'_>, ActivationError> {
    prepare_input(dtype, input, false)
}

fn prepare_input(
    dtype: DType,
    input: &[f32],
    routed: bool,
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let expert_leaf = routed.then(|| super::simd::select_expert(dtype)).flatten();
    let q8_k = encode_q8_k;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let q8_k = if expert_leaf.is_some() {
        encode_q8_k_expert
    } else {
        q8_k
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = routed;
    let values = match dtype {
        F32 => Values::F32(Cow::Borrowed(input)),
        BF16 => Values::Bf16(encode_blocks(dtype, input, 1, 2, encode_bf16)?),
        Q2_0 | Q5_0 | Q8_0 | IQ4NL => Values::Q8_0(encode_blocks(
            dtype,
            input,
            Q8_0_LANES,
            Q8_0_BYTES,
            encode_q8_0,
        )?),
        Q4K | Q5K | Q6K | IQ2S | IQ3XXS | IQ4XS => {
            Values::Q8K(encode_blocks(dtype, input, Q8_K_LANES, Q8_K_BYTES, q8_k)?)
        }
        F16 => return Err(ActivationError::UnsupportedWeightDtype { dtype }),
    };
    Ok(PreparedInput {
        dtype,
        width,
        values,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        leaf: expert_leaf.or_else(|| super::simd::select(dtype)),
    })
}

impl PreparedInput<'_> {
    /// Prepare the same activation bytes and opt into the routed dot on a
    /// supported CPU. Non-routed projections retain the ordinary leaf.
    pub(crate) fn for_routed_expert(
        dtype: DType,
        input: &[f32],
    ) -> Result<PreparedInput<'_>, ActivationError> {
        prepare_input(dtype, input, true)
    }

    /// Reuse one transposed Q2_0 activation for all tiles of this miss.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn for_routed_wave(
        dtype: DType,
        input: &[f32],
    ) -> Result<PreparedInput<'_>, ActivationError> {
        let mut prepared = Self::for_routed_expert(dtype, input)?;
        if dtype == DType::Q2_0
            && let Values::Q8_0(bytes) = &mut prepared.values
            && let Some(operand) = super::simd::prepare_q2_wave(bytes)?
        {
            prepared.values = Values::Q2Wave {
                bytes: std::mem::take(bytes),
                operand,
            };
            prepared.leaf = None;
        }
        Ok(prepared)
    }

    /// Borrow the checked Q8 operand without copying or re-encoding it.
    /// The caller still selects the dot by the weight dtype used to prepare it.
    /// F32 and BF16 operands are not Q8 encodings.
    pub(crate) fn q8_blocks(&self) -> Option<PreparedQ8<'_>> {
        let width = self.width;
        match &self.values {
            Values::Q8_0(bytes) => Some(PreparedQ8::Q8_0 { width, bytes }),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Values::Q2Wave { bytes, .. } => Some(PreparedQ8::Q8_0 { width, bytes }),
            Values::Q8K(bytes) => Some(PreparedQ8::Q8K { width, bytes }),
            Values::F32(_) | Values::Bf16(_) => None,
        }
    }

    /// Borrow the bytes the production encoder supplied to a packed leaf.
    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn prepared_bytes(&self) -> Option<&[u8]> {
        match &self.values {
            Values::Bf16(bytes) | Values::Q8_0(bytes) | Values::Q8K(bytes) => Some(bytes),
            Values::Q2Wave { bytes, .. } => Some(bytes),
            Values::F32(_) => None,
        }
    }

    /// Let an owned row job retain this input. Quantized blocks move without a copy.
    pub(crate) fn into_owned(self) -> PreparedInput<'static> {
        let values = match self.values {
            Values::F32(input) => Values::F32(Cow::Owned(input.into_owned())),
            Values::Bf16(bytes) => Values::Bf16(bytes),
            Values::Q8_0(bytes) => Values::Q8_0(bytes),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Values::Q2Wave { bytes, operand } => Values::Q2Wave { bytes, operand },
            Values::Q8K(bytes) => Values::Q8K(bytes),
        };
        PreparedInput {
            dtype: self.dtype,
            width: self.width,
            values,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            leaf: self.leaf,
        }
    }

    /// Dot a complete row of the weight dtype passed to preparation. Row
    /// length is checked; the caller supplies the matching dtype's bytes.
    /// Expands prepared values during the dot, with no allocation or
    /// requantization. F32, Q8_0 and Q6_K use pinned Broadwell lane ordering.
    pub fn dot_row(&self, packed: &[u8]) -> Result<f32, KernelError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(leaf) = self.leaf {
            check_row(self.dtype, packed, self.width)?;
            #[cfg(test)]
            SIMD_ENTRIES.with(|entries| entries.set(entries.get() + 1));
            use super::simd::Leaf;
            // Safety: the registry checked the leaf's ISA, select() binds it to
            // the dtype, check_row proves the complete weight extent, and the
            // private encoder provided the matching input blocks for that width.
            return Ok(unsafe {
                match (leaf, &self.values) {
                    (Leaf::Float(dot), Values::F32(input)) => dot(packed, input),
                    (
                        Leaf::Packed(dot),
                        Values::Bf16(bytes) | Values::Q8_0(bytes) | Values::Q8K(bytes),
                    ) => dot(packed, bytes),
                    _ => unreachable!("prepared projection leaf and input kind differ"),
                }
            });
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Values::Q2Wave { operand, .. } = &self.values {
            check_row(self.dtype, packed, self.width)?;
            #[cfg(test)]
            SIMD_ENTRIES.with(|entries| entries.set(entries.get() + 1));
            // SAFETY: only selected when common AVX2 and F16C are available,
            // and check_row established the matching packed row extent.
            return Ok(unsafe { operand.dot_row(packed) });
        }
        self.dot_row_scalar(packed)
    }

    // Keep the portable implementation available as an independent test oracle.
    pub(super) fn dot_row_scalar(&self, packed: &[u8]) -> Result<f32, KernelError> {
        match &self.values {
            Values::F32(input) => f32_lane_dot(input, packed, self.width),
            Values::Bf16(bytes) => self.dot(
                packed,
                bytes
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)),
            ),
            Values::Q8_0(bytes) if self.dtype == DType::Q8_0 => {
                q8_0_lane_dot(bytes, packed, self.width)
            }
            Values::Q8_0(bytes) => self.dot(
                packed,
                bytes
                    .chunks_exact(Q8_0_BYTES)
                    .flat_map(|b| dequant_quants(half(b), &b[2..])),
            ),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Values::Q2Wave { bytes, .. } => self.dot(
                packed,
                bytes
                    .chunks_exact(Q8_0_BYTES)
                    .flat_map(|b| dequant_quants(half(b), &b[2..])),
            ),
            Values::Q8K(bytes) if self.dtype == DType::Q6K => {
                check_row(self.dtype, packed, self.width)?;
                Ok(dot_q6k_q8k(packed, bytes))
            }
            Values::Q8K(bytes) if self.dtype == DType::Q4K => {
                check_row(self.dtype, packed, self.width)?;
                Ok(dot_q4k_q8k(packed, bytes))
            }
            Values::Q8K(bytes) if self.dtype == DType::Q5K => {
                check_row(self.dtype, packed, self.width)?;
                Ok(dot_q5k_q8k(packed, bytes))
            }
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
std::thread_local! {
    static SIMD_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(super) fn simd_entries() -> usize {
    SIMD_ENTRIES.with(std::cell::Cell::get)
}

fn dequant_quants(scale: f32, quants: &[u8]) -> impl Iterator<Item = f32> + '_ {
    quants.iter().map(move |&q| scale * f32::from(q as i8))
}

/// Pinned Broadwell `ggml_vec_dot_f32` for an F32 weight row: four 8-lane fma
/// accumulators over a 32-lane step in row order, the macro's tree reduction
/// (`x0+x2`, `x1+x3`, low+high 128-bit halves, two `hadd`), then the scalar
/// remainder in row order with each product rounded before it is added. Every
/// projection of this model has a width that is a multiple of the 32-lane step.
/// The pinned `-O3 -ffp-contract=fast` build may fuse the product of the last
/// one to three leftover lanes; the source loop does not, and such rows cannot
/// be reproduced bit for bit here.
fn f32_lane_dot(prepared: &[f32], packed: &[u8], width: usize) -> Result<f32, KernelError> {
    let expected = DType::F32
        .row_bytes(width as u64)
        .ok_or(KernelError::InvalidWidth {
            dtype: DType::F32,
            width,
        })?;
    if packed.len() != expected {
        return Err(KernelError::PackedLength {
            expected,
            actual: packed.len(),
        });
    }
    let body = width - width % F32_STEP;
    let mut acc = [[0.0f32; F32_LANES]; F32_ACCUMULATORS];
    for (values, weights) in prepared[..body]
        .chunks_exact(F32_STEP)
        .zip(packed[..body * 4].chunks_exact(F32_STEP * 4))
    {
        let groups = values
            .chunks_exact(F32_LANES)
            .zip(weights.chunks_exact(F32_LANES * 4));
        for (lane, (value, weight)) in acc.iter_mut().zip(groups) {
            let weight = weight.chunks_exact(4);
            for (sum, (&x, w)) in lane.iter_mut().zip(value.iter().zip(weight)) {
                *sum = f32::from_bits(le_u32(w)).mul_add(x, *sum);
            }
        }
    }
    let lane_sum = |lane: usize| (acc[0][lane] + acc[2][lane]) + (acc[1][lane] + acc[3][lane]);
    let folded = |lane: usize| lane_sum(lane) + lane_sum(lane + F32_LANES / 2);
    let mut sum = (folded(0) + folded(1)) + (folded(2) + folded(3));
    for (&x, w) in prepared[body..]
        .iter()
        .zip(packed[body * 4..].chunks_exact(4))
    {
        sum += f32::from_bits(le_u32(w)) * x;
    }
    Ok(sum)
}

/// Pinned Broadwell `ggml_vec_dot_q8_0_q8_0` for a Q8_0 weight row: the fp16
/// scale product, one exact four-lane integer sum per group, a fused
/// multiply-add into the group's f32 lane in block order, then `hsum_float_8`.
/// Prepared quants are within `-127..=127`, so the sign and saturating pair
/// tricks of the pinned integer path cannot alter an exact i32 product.
fn q8_0_lane_dot(prepared: &[u8], packed: &[u8], width: usize) -> Result<f32, KernelError> {
    let expected = DType::Q8_0
        .row_bytes(width as u64)
        .ok_or(KernelError::InvalidWidth {
            dtype: DType::Q8_0,
            width,
        })?;
    if packed.len() != expected {
        return Err(KernelError::PackedLength {
            expected,
            actual: packed.len(),
        });
    }
    let mut acc = [0.0f32; 8];
    for (weight, activation) in packed
        .chunks_exact(Q8_0_BYTES)
        .zip(prepared.chunks_exact(Q8_0_BYTES))
    {
        let d = half(weight) * half(activation);
        for (group, lane) in acc.iter_mut().enumerate() {
            let start = 2 + 4 * group;
            let mut sum = 0i32;
            for offset in start..start + 4 {
                sum += i32::from(weight[offset] as i8) * i32::from(activation[offset] as i8);
            }
            *lane = d.mul_add(sum as f32, *lane);
        }
    }
    Ok(((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7])))
}

/// One Q6_K lane code: the low nibble plane and the high bit pair.
fn q6k_code(w: &[u8], half: usize, plane: usize, lane: usize) -> u8 {
    let low = (w[64 * half + 32 * (plane % 2) + lane] >> (4 * (plane / 2))) & 0x0f;
    let high = (w[128 + 32 * half + lane] >> (2 * plane)) & 3;
    low | (high << 4)
}

/// Q6_K dot in the pinned x86 Broadwell lane order (KER-04).
///
/// `ggml_vec_dot_q6_K_q8_K` at the pin keeps eight i32 lane partials per block:
/// each covers four lanes of one 32-lane plane, scaled by the group scale of its
/// half-plane. The -32 code offset is not folded into those lanes; upstream
/// subtracts `32 * (bsum[2m] * scale[2m] + bsum[2m+1] * scale[2m+1])` from lane
/// `m` as one shift of the paired 16-lane group sums, so the correction and the
/// lane that carries it are deliberately different lanes. Each block then takes
/// one fused scale multiply-add, and the eight lanes are summed in the kernel's
/// `hsum_float_8` tree. Reproducing that structure reproduces the reference f32
/// result, not merely its integer block sum.
fn dot_q6k_q8k(packed: &[u8], prepared: &[u8]) -> f32 {
    let mut acc = [0.0f32; Q6_K_PARTIALS];
    for (w, x) in packed
        .chunks_exact(Q6_K_BYTES)
        .zip(prepared.chunks_exact(Q8_K_BYTES))
    {
        let d = f32::from_bits(le_u32(x)) * half(&w[Q6_K_SCALE..]);
        let quants = &x[4..4 + Q8_K_LANES];
        let sums = &x[4 + Q8_K_LANES..];
        let scale = |group: usize| i32::from(w[Q6_K_SCALES + group] as i8);
        let mut partials = [0i32; Q6_K_PARTIALS];
        for half in 0..2 {
            for plane in 0..4 {
                let start = Q8_K_LANES / 2 * half + 32 * plane;
                for (m, partial) in partials.iter_mut().enumerate() {
                    let mut dot = 0i32;
                    for lane in 4 * m..4 * m + 4 {
                        dot += i32::from(q6k_code(w, half, plane, lane))
                            * i32::from(quants[start + lane] as i8);
                    }
                    *partial += scale(8 * half + 2 * plane + m / 4) * dot;
                }
            }
        }
        for (m, partial) in partials.iter_mut().enumerate() {
            let paired = 2 * m;
            *partial -= 32
                * (q8k_group_sum(sums, paired) * scale(paired)
                    + q8k_group_sum(sums, paired + 1) * scale(paired + 1));
        }
        for (a, partial) in acc.iter_mut().zip(partials) {
            *a = d.mul_add(partial as f32, *a);
        }
    }
    hsum_float_8(&acc)
}

/// One stored 16-lane group sum of a Q8_K block, as the pinned minimum
/// correction reads it.
fn q8k_group_sum(sums: &[u8], group: usize) -> i32 {
    i32::from(i16::from_le_bytes([sums[2 * group], sums[2 * group + 1]]))
}

/// The pinned `hsum_float_8` tree over eight lane accumulators.
fn hsum_float_8(acc: &[f32; Q45K_GROUPS]) -> f32 {
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
}

/// The eight scales and eight minimums a Q4_K or Q5_K block keeps in its 12
/// packed bytes. Groups 4..7 hold their low nibble beside group 0..3 and their
/// two top bits in bits 6..7 of the group 0..3 byte, which is the layout the
/// pinned `kmask` unpack and [`super::visit_q45k`] both read.
fn q45k_scale_min(sc: &[u8]) -> ([i32; Q45K_GROUPS], [i32; Q45K_GROUPS]) {
    let mut scales = [0i32; Q45K_GROUPS];
    let mut mins = [0i32; Q45K_GROUPS];
    for group in 0..Q45K_GROUPS {
        let (scale, min) = if group < 4 {
            (sc[group] & 63, sc[group + 4] & 63)
        } else {
            (
                (sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4),
                (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4),
            )
        };
        scales[group] = i32::from(scale);
        mins[group] = i32::from(min);
    }
    (scales, mins)
}

/// The code of lane `lane` in 32-lane group `group`. Q4_K keeps four bits per
/// lane; Q5_K adds one high bit per group from the block's 32 shared bytes.
fn q45k_code(quants: &[u8], high: Option<&[u8]>, group: usize, lane: usize) -> i32 {
    let low = nibble(quants[Q45K_LANES * (group / 2) + lane], group % 2);
    i32::from(high.map_or(low, |h| low | (((h[lane] >> group) & 1) << 4)))
}

/// The pinned eight i32 lane partials of one Q4_K/Q5_K block: lane `m` covers
/// four consecutive lanes of every group, and each group's product sum carries
/// that group's own scale. Every term is an exact integer, so the pinned
/// `maddubs`/`madd` pairing and this lane order agree on the block total.
fn q45k_partials(
    q8: &[u8],
    scales: &[i32; Q45K_GROUPS],
    quants: &[u8],
    high: Option<&[u8]>,
) -> [i32; Q45K_GROUPS] {
    let mut partials = [0i32; Q45K_GROUPS];
    for (group, &scale) in scales.iter().enumerate() {
        for (m, partial) in partials.iter_mut().enumerate() {
            let mut dot = 0i32;
            for lane in 4 * m..4 * m + 4 {
                dot += q45k_code(quants, high, group, lane)
                    * i32::from(q8[Q45K_LANES * group + lane] as i8);
            }
            *partial += scale * dot;
        }
    }
    partials
}

/// Q4_K dot in the pinned x86 Broadwell lane order (MOD-05).
///
/// `ggml_vec_dot_q4_K_q8_K` at the pin keeps eight i32 lane partials per block,
/// one fused block-scale multiply-add per block, and the minimum term in four
/// separate f32 lanes: lane `m` takes the stored activation block sums of the
/// four 16-lane groups that share minimum pair `m/2`, each weighted by its own
/// minimum, as `madd_epi16` pairs them. That correction is one negated fused
/// multiply-add per block and is added after the lane tree, so it has neither
/// the lane count nor the rounding of the code term.
fn dot_q4k_q8k(packed: &[u8], prepared: &[u8]) -> f32 {
    let mut acc = [0.0f32; Q45K_GROUPS];
    let mut acc_m = [0.0f32; Q45K_GROUPS / 2];
    for (w, x) in packed
        .chunks_exact(Q4_K_BYTES)
        .zip(prepared.chunks_exact(Q8_K_BYTES))
    {
        let y = f32::from_bits(le_u32(x));
        let d = y * half(w);
        let dmin = -y * half(&w[2..]);
        let (scales, mins) = q45k_scale_min(&w[Q45K_SCALES..Q45K_SCALES + 12]);
        let q8 = &x[4..4 + Q8_K_LANES];
        let partials = q45k_partials(q8, &scales, &w[Q45K_QUANTS..], None);
        for (a, partial) in acc.iter_mut().zip(partials) {
            *a = d.mul_add(partial as f32, *a);
        }
        let sums = &x[4 + Q8_K_LANES..];
        for (m, lane) in acc_m.iter_mut().enumerate() {
            let mut min = 0i32;
            for group in 4 * m..4 * m + 4 {
                min += q8k_group_sum(sums, group) * mins[group / 2];
            }
            *lane = dmin.mul_add(min as f32, *lane);
        }
    }
    hsum_float_8(&acc) + ((acc_m[0] + acc_m[2]) + (acc_m[1] + acc_m[3]))
}

/// Q5_K dot in the pinned x86 Broadwell lane order (MOD-05).
///
/// `ggml_vec_dot_q5_K_q8_K` at the pin shares the Q4_K lane partials over its
/// 32-lane high-bit planes, but keeps the minimum correction in one scalar f32:
/// the same exact integer block total over all sixteen stored group sums, one
/// negated fused multiply-add per block, added after the lane tree.
fn dot_q5k_q8k(packed: &[u8], prepared: &[u8]) -> f32 {
    let mut acc = [0.0f32; Q45K_GROUPS];
    let mut summs = 0.0f32;
    for (w, x) in packed
        .chunks_exact(Q5_K_BYTES)
        .zip(prepared.chunks_exact(Q8_K_BYTES))
    {
        let y = f32::from_bits(le_u32(x));
        let d = y * half(w);
        let dmin = -y * half(&w[2..]);
        let (scales, mins) = q45k_scale_min(&w[Q45K_SCALES..Q45K_SCALES + 12]);
        let (high, quants) = w[Q45K_QUANTS..].split_at(Q5_K_QUANTS - Q45K_QUANTS);
        let partials = q45k_partials(&x[4..4 + Q8_K_LANES], &scales, quants, Some(high));
        for (a, partial) in acc.iter_mut().zip(partials) {
            *a = d.mul_add(partial as f32, *a);
        }
        let sums = &x[4 + Q8_K_LANES..];
        let mut min = 0i32;
        for group in 0..Q8_K_SUM_GROUP {
            min += q8k_group_sum(sums, group) * mins[group / 2];
        }
        summs = dmin.mul_add(min as f32, summs);
    }
    hsum_float_8(&acc) + summs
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
    encode_q8_k_with(input, packed, |id, x, qs| {
        let mut sum = 0i16;
        for (&x, q) in x.iter().zip(qs) {
            // The pinned nearest_int is RNE in this range.
            let v = (id * x).round_ties_even().min(127.0) as i8;
            *q = v as u8;
            sum += i16::from(v);
        }
        sum
    })
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn encode_q8_k_expert(input: &[f32], packed: &mut [u8]) -> Option<()> {
    encode_q8_k_with(input, packed, |id, x, qs| {
        // Safety: selected only with an AVX2 expert leaf, and the shared
        // encoder validated the reciprocal and supplies complete 16-lane groups.
        unsafe { super::simd::encode_q8_k_group(id, x, qs) }
    })
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn routed_q8_k_preserves_every_prepared_byte() {
    let compare = |x: &[f32]| {
        let reference = prepare_projection_input(DType::IQ3XXS, x);
        let chosen = PreparedInput::for_routed_expert(DType::IQ3XXS, x);
        match (reference, chosen) {
            (Ok(a), Ok(b)) => assert_eq!(a.prepared_bytes(), b.prepared_bytes()),
            (Err(a), Err(b)) => assert_eq!(a, b),
            other => panic!("different activation admission: {other:?}"),
        }
    };
    compare(&[0.0; Q8_K_LANES]);
    compare(&[f32::from_bits(1); Q8_K_LANES]);
    compare(&[f32::MAX; Q8_K_LANES]);
    compare(&[f32::NAN; Q8_K_LANES]);
    // With maximum +127 or -127 the scaled half-integers are exact ties.
    for sign in [1.0, -1.0] {
        let mut input = [0.0; Q8_K_LANES];
        for (i, x) in input.iter_mut().enumerate() {
            *x = ((i * 47 % 251) as f32 - 125.0) + 0.5;
        }
        input[15] = 127.0 * sign;
        input[16] = -127.0 * sign;
        compare(&input);
    }
    let varied: Vec<f32> = (0..10 * Q8_K_LANES)
        .map(|i| (i as f32 * 0.153).sin() * (0.125 + (i % 103) as f32))
        .collect();
    compare(&varied);
}

fn encode_q8_k_with(
    input: &[f32],
    packed: &mut [u8],
    group: impl Fn(f32, &[f32], &mut [u8]) -> i16,
) -> Option<()> {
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
        sum.copy_from_slice(&group(id, x, qs).to_le_bytes());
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
