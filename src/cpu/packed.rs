//! Packed, row-major views over a validated QfnPack (GGML dimension zero is contiguous).
use crate::{kernels, loader::TensorView};

use std::{collections::BTreeMap, sync::Arc};

use super::{
    CpuError,
    numa::{CpuExecution, homed::TensorHomes},
    zeros,
};

pub(super) type TensorSource<'a> = &'a dyn Fn(&str) -> Option<TensorView>;

#[derive(Clone, Copy)]
pub(super) struct Binding<'a> {
    pub(super) source: TensorSource<'a>,
    pub(super) execution: Option<&'a Arc<CpuExecution>>,
    pub(super) homes: Option<&'a BTreeMap<String, Arc<TensorHomes>>>,
}

impl<'a> Binding<'a> {
    pub(super) fn serial(source: TensorSource<'a>) -> Self {
        Self {
            source,
            execution: None,
            homes: None,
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
    homes: Option<Arc<TensorHomes>>,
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
            homes: bind.homes.and_then(|homes| homes.get(name).cloned()),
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
        Ok(match self.homes.as_deref() {
            Some(TensorHomes::Dense(homes)) => {
                let home = &homes[homes.partition_point(|home| home.rows.end <= row)];
                let start = (row - home.rows.start) * self.stride;
                home.slice.bytes(start..start + self.stride)
            }
            _ => {
                let start = row * self.stride;
                &self.plane_bytes(plane)[start..start + self.stride]
            }
        })
    }

    /// Borrow one plane of this bound tensor without decoding or reordering.
    pub(super) fn q5_down_plane(
        &self,
        plane: usize,
    ) -> Option<kernels::q5_linked::PackedQ5Plane<'_>> {
        if plane >= self.planes {
            return None;
        }
        let bytes = self.plane_bytes(plane);
        kernels::q5_linked::PackedQ5Plane::checked(
            self.view.info().dtype,
            self.width,
            self.rows,
            self.stride,
            bytes,
        )
    }

    fn plane_bytes(&self, plane: usize) -> &[u8] {
        let plane_len = self.rows * self.stride;
        if let Some(TensorHomes::Experts(planes)) = self.homes.as_deref() {
            return planes[plane].bytes(0..plane_len);
        }
        let start = plane * plane_len;
        &self.view.bytes()[start..start + plane_len]
    }

    pub(super) fn expert_home(&self, plane: usize) -> Option<usize> {
        match self.homes.as_deref()? {
            TensorHomes::Experts(planes) => planes.get(plane).map(|p| p.pool),
            TensorHomes::Dense(_) => None,
        }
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
            let tasks = match self.homes.as_deref() {
                Some(TensorHomes::Dense(homes)) => homes
                    .iter()
                    .flat_map(|home| {
                        execution.node_row_tasks(home.slice.pool, home.rows.clone(), self.stride)
                    })
                    .collect(),
                _ => execution.row_tasks(self.rows, self.stride),
            };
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
            homes: self.homes.clone(),
        }
    }

    fn dot_range(
        &self,
        plane: usize,
        rows: std::ops::Range<usize>,
        input: RowInput<'_>,
    ) -> Result<Vec<f32>, CpuError> {
        if plane >= self.planes || rows.end > self.rows {
            return Err(self.error(format!("plane {plane}, rows {rows:?} out of bounds")));
        }
        let mut result = zeros(rows.len())?;
        let dtype = self.view.info().dtype;
        // Each dispatched dense range and each expert plane is contiguous.
        let weights = match self.homes.as_deref() {
            Some(TensorHomes::Dense(homes)) => {
                let home = homes
                    .get(homes.partition_point(|home| home.rows.end <= rows.start))
                    .filter(|home| rows.end <= home.rows.end)
                    .ok_or_else(|| self.error("dense work crosses a home boundary"))?;
                home.slice.bytes(
                    (rows.start - home.rows.start) * self.stride
                        ..(rows.end - home.rows.start) * self.stride,
                )
            }
            _ => &self.plane_bytes(plane)[rows.start * self.stride..rows.end * self.stride],
        };
        for (row, out) in weights.chunks_exact(self.stride).zip(&mut result) {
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
