//! Opt-in scalar projection for contiguous Q6_K rows (KER-01, KER-04, DEV-02).

use super::{
    ActivationError, PreparedInput, Q8_K_BYTES, Q8_K_LANES, Q8_K_SUM_GROUP, Values, half,
    prepare_projection_input,
};
use crate::manifest::DType;
use std::{error::Error, fmt};

const Q6_K_BYTES: usize = DType::Q6K.block().1;

#[derive(Debug)]
pub(super) struct Q6KProjection<'a> {
    tensor: &'a str,
    packed: &'a [u8],
    width: usize,
    rows: usize,
    row_bytes: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ProjectionError<'a> {
    tensor: &'a str,
    kind: Failure,
}

#[derive(Debug, PartialEq, Eq)]
enum Failure {
    WeightDtype(DType),
    Width(usize),
    Rows(usize),
    ExtentOverflow { row_bytes: usize, rows: usize },
    PackedLength { expected: usize, actual: usize },
    InputDtype(DType),
    InputWidth { expected: usize, actual: usize },
    Activation(ActivationError),
    OutputWorkspace { rows: usize },
    NonFiniteWeightScale { row: usize, block: usize },
    NonFiniteDot { row: usize, block: usize },
}

impl fmt::Display for ProjectionError<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Q6_K projection {:?}: ", self.tensor)?;
        match &self.kind {
            Failure::WeightDtype(dtype) => write!(f, "expected Q6_K weights, got {dtype:?}"),
            Failure::Width(width) => write!(f, "invalid packed row width {width}"),
            Failure::Rows(rows) => write!(f, "invalid row count {rows}"),
            Failure::ExtentOverflow { row_bytes, rows } => {
                write!(
                    f,
                    "packed extent overflows ({rows} rows of {row_bytes} bytes)"
                )
            }
            Failure::PackedLength { expected, actual } => {
                write!(f, "expected {expected} packed matrix bytes, got {actual}")
            }
            Failure::InputDtype(dtype) => write!(f, "input was prepared for {dtype:?}, not Q6_K"),
            Failure::InputWidth { expected, actual } => {
                write!(f, "expected input width {expected}, got {actual}")
            }
            Failure::Activation(source) => source.fmt(f),
            Failure::OutputWorkspace { rows } => write!(f, "can't reserve output for {rows} rows"),
            Failure::NonFiniteWeightScale { row, block } => {
                write!(f, "non-finite weight scale at row {row}, block {block}")
            }
            Failure::NonFiniteDot { row, block } => {
                write!(f, "non-finite dot at row {row}, block {block}")
            }
        }
    }
}

impl Error for ProjectionError<'_> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.kind {
            Failure::Activation(source) => Some(source),
            _ => None,
        }
    }
}

impl<'a> Q6KProjection<'a> {
    /// The caller supplies a tensor's actual dtype, dimensions and packed extent.
    /// Rows need not be aligned, but cannot contain padding.
    pub(super) fn new(
        tensor: &'a str,
        dtype: DType,
        width: usize,
        rows: usize,
        packed: &'a [u8],
    ) -> Result<Self, ProjectionError<'a>> {
        let error = |kind| ProjectionError { tensor, kind };
        if dtype != DType::Q6K {
            return Err(error(Failure::WeightDtype(dtype)));
        }
        let row_bytes = u64::try_from(width)
            .ok()
            .and_then(|width| dtype.row_bytes(width))
            .ok_or_else(|| error(Failure::Width(width)))?;
        if rows == 0 {
            return Err(error(Failure::Rows(rows)));
        }
        let expected = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| error(Failure::ExtentOverflow { row_bytes, rows }))?;
        if packed.len() != expected {
            return Err(error(Failure::PackedLength {
                expected,
                actual: packed.len(),
            }));
        }
        Ok(Self {
            tensor,
            packed,
            width,
            rows,
            row_bytes,
        })
    }

    /// Use the existing Q8_K converter, adding tensor context to its errors.
    pub(super) fn prepare<'input>(
        &self,
        input: &'input [f32],
    ) -> Result<PreparedInput<'input>, ProjectionError<'a>> {
        self.check_input_width(input.len())?;
        prepare_projection_input(DType::Q6K, input)
            .map_err(|source| self.error(Failure::Activation(source)))
    }

    /// Evaluate all rows against one prepared activation. There is one output
    /// allocation, no per-row workspace, and no partial output on error.
    pub(super) fn project(
        &self,
        input: &PreparedInput<'_>,
    ) -> Result<Vec<f32>, ProjectionError<'a>> {
        // Require preparation for these weights, not merely the same vec_dot type.
        let (DType::Q6K, Values::Q8K(prepared)) = (input.dtype, &input.values) else {
            return Err(self.error(Failure::InputDtype(input.dtype)));
        };
        self.check_input_width(input.width)?;
        // The private PreparedInput constructor guarantees one full Q8_K block
        // per 256 input lanes, including the signed sums for each group.
        let mut output = Vec::new();
        output
            .try_reserve_exact(self.rows)
            .map_err(|_| self.error(Failure::OutputWorkspace { rows: self.rows }))?;
        for (row, weights) in self.packed.chunks_exact(self.row_bytes).enumerate() {
            let mut sum = 0.0;
            for (block, (w, x)) in weights
                .chunks_exact(Q6_K_BYTES)
                .zip(prepared.chunks_exact(Q8_K_BYTES))
                .enumerate()
            {
                let d6 = half(&w[208..]);
                if !d6.is_finite() {
                    return Err(self.error(Failure::NonFiniteWeightScale { row, block }));
                }
                let d8 = f32::from_le_bytes(x[..4].try_into().unwrap());
                sum += (d6 * d8) * block_integer_dot(w, x) as f32;
                if !sum.is_finite() {
                    return Err(self.error(Failure::NonFiniteDot { row, block }));
                }
            }
            output.push(sum);
        }
        Ok(output)
    }

    fn check_input_width(&self, actual: usize) -> Result<(), ProjectionError<'a>> {
        if self.width != actual {
            return Err(self.error(Failure::InputWidth {
                expected: self.width,
                actual,
            }));
        }
        Ok(())
    }

    fn error(&self, kind: Failure) -> ProjectionError<'a> {
        ProjectionError {
            tensor: self.tensor,
            kind,
        }
    }
}

// GGML Q6_K: 128 bytes of low nibbles, 64 of high pairs, then 16 signed
// group scales and a binary16 block scale. Each 128-lane half has four
// 32-lane planes. Q8_K stores a signed i16 sum for each 16-lane group.
fn block_integer_dot(w: &[u8], x: &[u8]) -> i32 {
    let quants = &x[4..4 + Q8_K_LANES];
    let sums = &x[4 + Q8_K_LANES..];
    let mut block_sum = 0i32;
    for (group, xq) in quants.chunks_exact(Q8_K_SUM_GROUP).enumerate() {
        let half = group / 8;
        let plane = (group % 8) / 2;
        let offset = Q8_K_SUM_GROUP * (group % 2);
        let low_start = 64 * half + 32 * (plane % 2) + offset;
        let high_start = 128 + 32 * half + offset;
        let mut group_dot = 0i32;
        for (lane, &q8) in xq.iter().enumerate() {
            let low = (w[low_start + lane] >> (4 * (plane / 2))) & 0x0f;
            let high = (w[high_start + lane] >> (2 * plane)) & 3;
            group_dot += i32::from(low | (high << 4)) * i32::from(q8 as i8);
        }
        let q8_sum = i32::from(i16::from_le_bytes([sums[2 * group], sums[2 * group + 1]]));
        // Convert unsigned 0..63 codes to signed -32..31 using the stored sum.
        // The centered block subtotal is bounded by 256 * 32 * 128 * 128.
        block_sum += (group_dot - 32 * q8_sum) * i32::from(w[192 + group] as i8);
    }
    block_sum
}

#[cfg(test)]
#[path = "q6k_projection/tests.rs"]
mod tests;
