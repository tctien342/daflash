//! Packed, row-major views over a validated QfnPack (GGML dimension zero is contiguous).
use crate::{kernels, loader::TensorView};

use super::{CpuError, zeros};

pub(super) type TensorSource<'a> = &'a dyn Fn(&str) -> Option<TensorView>;

/// How one packed projection forms the activation it dots with each stored row.
///
/// `PerRow` repeats the raw row kernel on the activation and is what every bound
/// projection uses unless a caller selects otherwise. `PreparedOnce` prepares
/// that activation once for the whole projection and reuses it for the contiguous
/// rows. A dtype without a prepared representation fails the projection instead
/// of falling back to `PerRow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InputForm {
    PerRow,
    PreparedOnce,
}

pub(super) struct Packed {
    view: TensorView,
    width: usize,
    stride: usize,
    rows: usize,
    planes: usize,
    input: InputForm,
}

impl Packed {
    pub(super) fn load(
        get: TensorSource<'_>,
        name: &str,
        shape: &[usize],
    ) -> Result<Self, CpuError> {
        let err = |detail: String| CpuError::Tensor {
            name: name.into(),
            detail,
        };
        let view = get(name).ok_or_else(|| err("missing validated tensor".into()))?;
        let info = view.info();
        if !info
            .shape
            .iter()
            .copied()
            .eq(shape.iter().map(|&x| x as u64))
        {
            return Err(err(format!(
                "expected shape {shape:?}, got {:?}",
                info.shape
            )));
        }
        let width = shape[0];
        let rows = shape.get(1).copied().unwrap_or(1);
        let planes = shape.get(2).copied().unwrap_or(1);
        let stride = info
            .dtype
            .row_bytes(width as u64)
            .ok_or_else(|| err(format!("invalid {:?} row width {width}", info.dtype)))?;
        if stride.checked_mul(rows).and_then(|n| n.checked_mul(planes)) != Some(view.bytes().len())
        {
            return Err(err("packed length does not match shape and dtype".into()));
        }
        Ok(Self {
            view,
            width,
            stride,
            rows,
            planes,
            input: InputForm::PerRow,
        })
    }

    /// Select how this projection forms its activation. The stored rows, their
    /// checked width and extent, and the output length are unchanged.
    pub(super) fn with_input(mut self, input: InputForm) -> Self {
        self.input = input;
        self
    }

    fn error(&self, detail: impl Into<String>) -> CpuError {
        CpuError::Tensor {
            name: self.view.info().name.clone(),
            detail: detail.into(),
        }
    }

    fn bytes_at(&self, row: usize, plane: usize) -> Result<&[u8], CpuError> {
        if row >= self.rows || plane >= self.planes {
            return Err(self.error(format!("row {row}, plane {plane} out of bounds")));
        }
        let start = (plane * self.rows + row) * self.stride;
        Ok(&self.view.bytes()[start..start + self.stride])
    }

    pub(super) fn read_row_into(&self, row: usize, output: &mut [f32]) -> Result<(), CpuError> {
        if output.len() != self.width {
            return Err(self.error("row width mismatch"));
        }
        kernels::decode_row(self.view.info().dtype, self.bytes_at(row, 0)?, output)
            .map_err(|e| self.error(e.to_string()))
    }

    pub(super) fn read_row(&self, row: usize) -> Result<Vec<f32>, CpuError> {
        let mut values = zeros(self.width)?;
        self.read_row_into(row, &mut values)?;
        Ok(values)
    }

    // Small norms, biases and conv filters are read once; large projections stay packed.
    pub(super) fn decode(&self) -> Result<Vec<f32>, CpuError> {
        let mut values = zeros(self.rows * self.width)?;
        for (r, row) in values.chunks_exact_mut(self.width).enumerate() {
            self.read_row_into(r, row)?;
        }
        super::finite(&values, "small weight tensor")?;
        Ok(values)
    }

    pub(super) fn mv(&self, input: &[f32]) -> Result<Vec<f32>, CpuError> {
        self.mv_plane(0, input)
    }

    pub(super) fn mv_plane(&self, plane: usize, input: &[f32]) -> Result<Vec<f32>, CpuError> {
        if input.len() != self.width {
            return Err(self.error("projection input width mismatch"));
        }
        let dtype = self.view.info().dtype;
        let mut result = zeros(self.rows)?;
        match self.input {
            InputForm::PerRow => {
                for (r, out) in result.iter_mut().enumerate() {
                    *out = kernels::dot_row(dtype, self.bytes_at(r, plane)?, input)
                        .map_err(|e| self.error(e.to_string()))?;
                }
            }
            InputForm::PreparedOnce => {
                // One prepared activation for the whole projection, reused by
                // every contiguous row; row length is checked by the dot.
                let prepared = kernels::prepare_projection_input(dtype, input)
                    .map_err(|e| self.error(e.to_string()))?;
                for (r, out) in result.iter_mut().enumerate() {
                    *out = prepared
                        .dot_row(self.bytes_at(r, plane)?)
                        .map_err(|e| self.error(e.to_string()))?;
                }
            }
        }
        Ok(result)
    }
}
