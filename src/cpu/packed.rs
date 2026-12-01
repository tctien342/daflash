//! Packed, row-major views over a validated QfnPack (GGML dimension zero is contiguous).
use crate::{kernels, loader::TensorView};

use std::sync::Arc;

use super::{CpuError, numa::CpuExecution, zeros};

pub(super) type TensorSource<'a> = &'a dyn Fn(&str) -> Option<TensorView>;

#[derive(Clone, Copy)]
pub(super) struct Binding<'a> {
    pub(super) source: TensorSource<'a>,
    pub(super) execution: Option<&'a Arc<CpuExecution>>,
}

impl<'a> Binding<'a> {
    pub(super) fn serial(source: TensorSource<'a>) -> Self {
        Self {
            source,
            execution: None,
        }
    }
}

pub(super) struct Packed {
    view: TensorView,
    width: usize,
    stride: usize,
    rows: usize,
    planes: usize,
    execution: Option<Arc<CpuExecution>>,
}

impl Packed {
    #[cfg(test)]
    pub(super) fn load(
        get: TensorSource<'_>,
        name: &str,
        shape: &[usize],
    ) -> Result<Self, CpuError> {
        Self::bind(Binding::serial(get), name, shape)
    }

    pub(super) fn bind(bind: Binding<'_>, name: &str, shape: &[usize]) -> Result<Self, CpuError> {
        let err = |detail: String| CpuError::Tensor {
            name: name.into(),
            detail,
        };
        let view = (bind.source)(name).ok_or_else(|| err("missing validated tensor".into()))?;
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
            execution: bind.execution.cloned(),
        })
    }

    pub(super) fn error(&self, detail: impl Into<String>) -> CpuError {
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

    /// Borrow one plane of this bound tensor without decoding or reordering.
    pub(super) fn q5_down_plane(
        &self,
        plane: usize,
    ) -> Option<kernels::q5_linked::PackedQ5Plane<'_>> {
        if plane >= self.planes {
            return None;
        }
        let plane_len = self.rows.checked_mul(self.stride)?;
        let start = plane.checked_mul(plane_len)?;
        let bytes = self
            .view
            .bytes()
            .get(start..start.checked_add(plane_len)?)?;
        kernels::q5_linked::PackedQ5Plane::checked(
            self.view.info().dtype,
            self.width,
            self.rows,
            self.stride,
            bytes,
        )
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

    /// Dot one plane with the pinned GGML CPU activation for the stored dtype,
    /// prepared once here and reused by every row. A dtype without a prepared
    /// form (F16, Q4_K, Q5_K) keeps the plain row dot.
    pub(super) fn mv_plane(&self, plane: usize, input: &[f32]) -> Result<Vec<f32>, CpuError> {
        if input.len() != self.width {
            return Err(self.error("projection input width mismatch"));
        }
        let dtype = self.view.info().dtype;
        let prepared = match kernels::prepare_projection_input(dtype, input) {
            Ok(prepared) => Some(prepared),
            Err(kernels::ActivationError::UnsupportedWeightDtype { .. }) => None,
            Err(e) => return Err(self.error(e.to_string())),
        };
        if let Some(execution) = &self.execution {
            let tasks = execution.row_tasks(self.rows, self.stride);
            if !tasks.is_empty() {
                // Own everything that crosses the worker queue. Prepared quantized
                // blocks move into the shared owner without another conversion.
                let activation = Arc::new(match prepared {
                    Some(prepared) => RowActivation::Prepared(prepared.into_owned()),
                    None => RowActivation::Raw(input.to_vec()),
                });
                let jobs = tasks
                    .into_iter()
                    .map(|(worker, rows)| {
                        let weights = self.serial_view();
                        let activation = Arc::clone(&activation);
                        (worker, move || {
                            weights.dot_range(plane, rows, activation.borrowed())
                        })
                    })
                    .collect();
                let chunks = execution.run_indexed(jobs).map_err(|e| self.error(e))?;
                let mut result = Vec::new();
                result
                    .try_reserve_exact(self.rows)
                    .map_err(|_| CpuError::Allocation)?;
                for chunk in chunks {
                    result.extend(chunk?);
                }
                return Ok(result);
            }
        }
        let input = match prepared.as_ref() {
            Some(prepared) => RowInput::Prepared(prepared),
            None => RowInput::Raw(input),
        };
        self.dot_range(plane, 0..self.rows, input)
    }

    // A job retains the tensor mapping, not the pool dispatching it.
    pub(super) fn serial_view(&self) -> Self {
        Self {
            view: self.view.clone(),
            width: self.width,
            stride: self.stride,
            rows: self.rows,
            planes: self.planes,
            execution: None,
        }
    }

    fn dot_range(
        &self,
        plane: usize,
        rows: std::ops::Range<usize>,
        input: RowInput<'_>,
    ) -> Result<Vec<f32>, CpuError> {
        let mut result = zeros(rows.len())?;
        let dtype = self.view.info().dtype;
        for (r, out) in rows.zip(&mut result) {
            let row = self.bytes_at(r, plane)?;
            *out = match input {
                RowInput::Prepared(prepared) => prepared.dot_row(row),
                RowInput::Raw(input) => kernels::dot_row(dtype, row, input),
            }
            .map_err(|e| self.error(e.to_string()))?;
        }
        Ok(result)
    }
}

enum RowActivation {
    Prepared(kernels::PreparedInput<'static>),
    Raw(Vec<f32>),
}

#[derive(Clone, Copy)]
enum RowInput<'a> {
    Prepared(&'a kernels::PreparedInput<'a>),
    Raw(&'a [f32]),
}

impl RowActivation {
    fn borrowed(&self) -> RowInput<'_> {
        match self {
            Self::Prepared(input) => RowInput::Prepared(input),
            Self::Raw(input) => RowInput::Raw(input),
        }
    }
}

#[cfg(test)]
mod tests;
