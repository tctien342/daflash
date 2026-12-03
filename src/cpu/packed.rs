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

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn mv(&self, input: &[f32]) -> Result<Vec<f32>, CpuError> {
        self.mv_plane(0, input)
    }

    /// Dot one plane with the pinned GGML CPU activation for the stored dtype,
    /// prepared once here and reused by every row. A dtype without a prepared
    /// form (F16, Q4_K, Q5_K) keeps the plain row dot.
    pub(super) fn mv_plane(&self, plane: usize, input: &[f32]) -> Result<Vec<f32>, CpuError> {
        let [result] = Self::project_planes([self], plane, input, false)?;
        Ok(result)
    }

    /// Routed-only dot selection and, for a caller-owned homed plane, row
    /// tasks on the home pool. A worker's `serial_view` still does not submit.
    pub(super) fn mv_expert_plane(
        &self,
        plane: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, CpuError> {
        let [result] = Self::project_planes([self], plane, input, true)?;
        Ok(result)
    }

    /// Share a prepared input and one row batch only when the two planes use
    /// the same row layout and execution placement. Their storage stays separate.
    pub(super) fn mv_expert_gate_up(
        &self,
        up: &Self,
        plane: usize,
        input: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), CpuError> {
        let same_execution = match (&self.execution, &up.execution) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        let same_home = match (self.homes.as_deref(), up.homes.as_deref()) {
            (None, None) => true,
            (Some(TensorHomes::Experts(a)), Some(TensorHomes::Experts(b))) => {
                matches!((a.get(plane), b.get(plane)), (Some(a), Some(b)) if a.pool == b.pool)
            }
            _ => false,
        };
        if same_execution
            && same_home
            && self.width == up.width
            && self.rows == up.rows
            && self.view.info().dtype == up.view.info().dtype
            && plane < self.planes
            && plane < up.planes
        {
            let [gate, up] = Self::project_planes([self, up], plane, input, true)?;
            Ok((gate, up))
        } else {
            Ok((
                self.mv_expert_plane(plane, input)?,
                up.mv_expert_plane(plane, input)?,
            ))
        }
    }

    /// All supplied projections have the row layout and placement of the first.
    fn project_planes<const N: usize>(
        projections: [&Self; N],
        plane: usize,
        input: &[f32],
        routed: bool,
    ) -> Result<[Vec<f32>; N], CpuError> {
        let first = projections[0];
        let prepared = first.prepare_projection(input, routed, false)?;
        if let Some(execution) = &first.execution {
            let tasks = match first.homes.as_deref() {
                Some(TensorHomes::Dense(homes)) => homes
                    .iter()
                    .flat_map(|home| {
                        execution.node_row_tasks(home.slice.pool, home.rows.clone(), first.stride)
                    })
                    .collect(),
                Some(TensorHomes::Experts(planes)) if routed => {
                    let home = planes
                        .get(plane)
                        .ok_or_else(|| first.error(format!("plane {plane} out of bounds")))?;
                    execution
                        .node_row_tasks(home.pool, 0..first.rows, first.stride)
                        .collect()
                }
                _ => execution.row_tasks(first.rows, first.stride),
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
                        let weights = projections.map(Self::serial_view);
                        let activation = Arc::clone(&activation);
                        (worker, move || {
                            Self::dot_planes(weights.each_ref(), plane, rows, activation.borrowed())
                        })
                    })
                    .collect();
                let chunks = execution.run_indexed(jobs).map_err(|e| first.error(e))?;
                let mut result = std::array::from_fn(|_| Vec::new());
                for rows in &mut result {
                    rows.try_reserve_exact(first.rows)
                        .map_err(|_| CpuError::Allocation)?;
                }
                for chunk in chunks {
                    for (rows, chunk) in result.iter_mut().zip(chunk?) {
                        rows.extend(chunk);
                    }
                }
                return Ok(result);
            }
        }
        let input = match prepared.as_ref() {
            Some(prepared) => RowInput::Prepared(prepared),
            None => RowInput::Raw(input),
        };
        Self::dot_planes(projections, plane, 0..first.rows, input)
    }

    fn dot_planes<const N: usize>(
        projections: [&Self; N],
        plane: usize,
        rows: std::ops::Range<usize>,
        input: RowInput<'_>,
    ) -> Result<[Vec<f32>; N], CpuError> {
        let mut result = std::array::from_fn(|_| Vec::new());
        for (out, weights) in result.iter_mut().zip(projections) {
            *out = weights.dot_range(plane, rows.clone(), input)?;
        }
        Ok(result)
    }

    fn prepare_projection<'a>(
        &self,
        input: &'a [f32],
        routed: bool,
        wave: bool,
    ) -> Result<Option<kernels::PreparedInput<'a>>, CpuError> {
        if input.len() != self.width {
            return Err(self.error("projection input width mismatch"));
        }
        let dtype = self.view.info().dtype;
        let routed_prepare = kernels::PreparedInput::for_routed_expert;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let routed_prepare = if wave {
            kernels::PreparedInput::for_routed_wave
        } else {
            routed_prepare
        };
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = wave;
        let preparation = if routed {
            routed_prepare(dtype, input)
        } else {
            kernels::prepare_projection_input(dtype, input)
        };
        match preparation {
            Ok(prepared) => Ok(Some(prepared)),
            Err(kernels::ActivationError::UnsupportedWeightDtype { .. }) => Ok(None),
            Err(e) => Err(self.error(e.to_string())),
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn prepare_wave(
        &self,
        input: &[f32],
        routed: bool,
    ) -> Result<RowActivation, CpuError> {
        Ok(match self.prepare_projection(input, routed, true)? {
            Some(p) => RowActivation::Prepared(p.into_owned()),
            None => RowActivation::Raw(input.to_vec()),
        })
    }

    /// A wave groups only planes accessible by the same existing pool.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn wave_plane(&self, plane: usize, pool: usize) -> Result<bool, CpuError> {
        if plane >= self.planes {
            return Err(self.error(format!("plane {plane} out of bounds")));
        }
        Ok(match self.homes.as_deref() {
            None => true,
            Some(TensorHomes::Experts(planes)) => planes.get(plane).is_some_and(|p| p.pool == pool),
            Some(TensorHomes::Dense(_)) => false,
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn same_activation(&self, other: &Self) -> bool {
        self.width == other.width && self.view.info().dtype == other.view.info().dtype
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn project_wave_rows(
        &self,
        plane: usize,
        rows: std::ops::Range<usize>,
        input: &RowActivation,
    ) -> Result<Vec<f32>, CpuError> {
        self.dot_range(plane, rows, input.borrowed())
    }

    /// The pinned hybrid routed gate is the only user of exact high-word
    /// storage. Homed projections keep their existing backing and placement.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn compact_router(&self) -> Option<Arc<kernels::exact_f32::ExactF32Rows>> {
        if self.width != 2560
            || self.rows != 512
            || self.planes != 1
            || self.homes.is_some()
            || self.view.info().dtype != crate::manifest::DType::F32
        {
            return None;
        }
        kernels::exact_f32::ExactF32Rows::checked(self.view.bytes(), self.width).map(Arc::new)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn mv_compact_router(
        &self,
        input: &[f32],
        packed: &Arc<kernels::exact_f32::ExactF32Rows>,
    ) -> Result<Vec<f32>, CpuError> {
        use crate::manifest::DType;
        if input.len() != self.width {
            return Err(self.error("projection input width mismatch"));
        }
        kernels::prepare_projection_input(DType::F32, input)
            .map_err(|error| self.error(error.to_string()))?;
        if let Some(execution) = &self.execution {
            let tasks = execution.row_tasks(self.rows / 2, self.stride);
            if !tasks.is_empty() {
                let input: Arc<[f32]> = Arc::from(input);
                let jobs = tasks
                    .into_iter()
                    .map(|(worker, pairs)| {
                        let range = 2 * pairs.start..2 * pairs.end;
                        let input = Arc::clone(&input);
                        let packed = Arc::clone(packed);
                        (worker, move || {
                            let mut result = zeros(range.len())?;
                            packed.project(range, &input, &mut result);
                            Ok::<_, CpuError>(result)
                        })
                    })
                    .collect();
                let chunks = execution
                    .run_indexed(jobs)
                    .map_err(|error| self.error(error))?;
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
        let mut result = zeros(self.rows)?;
        packed.project(0..self.rows, input, &mut result);
        Ok(result)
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

pub(super) enum RowActivation {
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
