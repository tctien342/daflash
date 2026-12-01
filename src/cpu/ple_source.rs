//! LOD-02/04, CAC-01: only the native PLE table needs a fallible packed row source.

use crate::manifest::TensorInfo;

use super::{
    CpuError,
    packed::{Packed, TensorSource},
};

pub(super) enum TableSource<'a> {
    Mapped(&'a TensorInfo),
    #[cfg(test)]
    Demand(&'a TensorInfo, std::sync::Arc<dyn PackedPleRows>),
}

pub(super) enum PleTable {
    Mapped(Packed),
    #[cfg(test)]
    Demand(DemandTable),
}

impl PleTable {
    pub(super) fn load(
        source: TensorSource<'_>,
        table: TableSource<'_>,
        head_width: usize,
    ) -> Result<Self, CpuError> {
        match table {
            TableSource::Mapped(t) => Ok(Self::Mapped(Packed::load(
                source,
                &t.name,
                &[head_width, t.shape[1] as usize],
            )?)),
            #[cfg(test)]
            TableSource::Demand(t, rows) => {
                Ok(Self::Demand(DemandTable::new(t, head_width, rows)?))
            }
        }
    }

    pub(super) fn read_row_into(&self, row: usize, out: &mut [f32]) -> Result<(), CpuError> {
        match self {
            Self::Mapped(t) => t.read_row_into(row, out),
            #[cfg(test)]
            Self::Demand(t) => t.read_row_into(row, out),
        }
    }
}

/// A bound generation supplies one exact row. Keep its lease through the callback
/// and never let the bytes or a staging allocation escape into the CPU graph.
#[cfg(test)]
pub(crate) trait PackedPleRows: Send + Sync {
    fn with_row(
        &self,
        row: usize,
        decode: &mut dyn FnMut(&[u8]) -> Result<(), CpuError>,
    ) -> Result<(), CpuError>;
}

#[cfg(test)]
pub(super) struct DemandTable {
    name: String,
    width: usize,
    row_count: usize,
    rows: std::sync::Arc<dyn PackedPleRows>,
}

#[cfg(test)]
impl DemandTable {
    fn new(
        t: &TensorInfo,
        width: usize,
        rows: std::sync::Arc<dyn PackedPleRows>,
    ) -> Result<Self, CpuError> {
        use crate::{manifest::DType, model::NATIVE_PLE_NAME};
        let error = || CpuError::Tensor {
            name: t.name.clone(),
            detail: "invalid demand PLE shape, dtype or packed range".into(),
        };
        let &[stored_width, rows_u64] = t.shape.as_slice() else {
            return Err(error());
        };
        let row_count = usize::try_from(rows_u64).map_err(|_| error())?;
        let stride = t.dtype.row_bytes(stored_width).ok_or_else(error)?;
        if t.name != NATIVE_PLE_NAME
            || t.dtype != DType::IQ4NL
            || stored_width != width as u64
            || row_count == 0
            || t.range.end.checked_sub(t.range.start) != stride.checked_mul(row_count)
            || stride.checked_mul(row_count).is_none()
        {
            return Err(error());
        }
        Ok(Self {
            name: t.name.clone(),
            width,
            row_count,
            rows,
        })
    }

    fn read_row_into(&self, row: usize, out: &mut [f32]) -> Result<(), CpuError> {
        let error = |detail: String| CpuError::Tensor {
            name: self.name.clone(),
            detail,
        };
        if out.len() != self.width || row >= self.row_count {
            return Err(error(format!("row {row} or output width out of bounds")));
        }
        // decode_row validates the exact packed length before it writes a lane.
        let mut out = Some(out);
        self.rows.with_row(row, &mut |bytes| {
            let out = out
                .take()
                .ok_or_else(|| error("repeated PLE lease delivery".into()))?;
            crate::kernels::decode_row(crate::manifest::DType::IQ4NL, bytes, out)
                .map_err(|e| error(e.to_string()))
        })?;
        if out.is_some() {
            return Err(error("missing PLE lease delivery".into()));
        }
        Ok(())
    }
}
