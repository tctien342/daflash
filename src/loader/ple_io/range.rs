//! LOD-02: checked absolute spans and adjacent packed rows.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    offset: u64,
    len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeError {
    Empty,
    Overflow,
    OutOfBounds,
    Geometry,
}

impl Span {
    pub(super) fn new(offset: u64, len: usize) -> Result<Self, RangeError> {
        if len == 0 {
            return Err(RangeError::Empty);
        }
        offset
            .checked_add(u64::try_from(len).map_err(|_| RangeError::Overflow)?)
            .ok_or(RangeError::Overflow)?;
        Ok(Self { offset, len })
    }

    pub(super) fn offset(self) -> u64 {
        self.offset
    }

    pub(super) fn len(self) -> usize {
        self.len
    }

    pub(super) fn end(self) -> u64 {
        // The constructor already checked the conversion and sum.
        self.offset + self.len as u64
    }
}

/// Geometry for one tensor; authorization remains the generation owner's job.
pub(super) struct PackedRows {
    tensor: Span,
    row_bytes: usize,
    rows: u64,
}

impl PackedRows {
    pub(super) fn new(
        tensor: Span,
        row_bytes: usize,
        rows: u64,
        file_len: u64,
    ) -> Result<Self, RangeError> {
        if tensor.end() > file_len {
            return Err(RangeError::OutOfBounds);
        }
        if row_bytes == 0
            || usize::try_from(rows)
                .ok()
                .and_then(|n| row_bytes.checked_mul(n))
                != Some(tensor.len())
        {
            return Err(RangeError::Geometry);
        }
        Ok(Self {
            tensor,
            row_bytes,
            rows,
        })
    }

    pub(super) fn offset(&self) -> u64 {
        self.tensor.offset()
    }

    pub(super) fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub(super) fn row_count(&self) -> u64 {
        self.rows
    }

    pub(super) fn rows(&self, first: u64, count: u64) -> Result<Span, RangeError> {
        if count == 0 {
            return Err(RangeError::Empty);
        }
        let end = first.checked_add(count).ok_or(RangeError::Overflow)?;
        if end > self.rows {
            return Err(RangeError::OutOfBounds);
        }
        // These conversions/products fit by construction: both indices are <= self.rows.
        Span::new(
            self.tensor.offset() + (first as usize * self.row_bytes) as u64,
            count as usize * self.row_bytes,
        )
    }

    /// Greedily extend a run with its next adjacent run, never spanning a gap or another tensor.
    /// A caller can repeat this for an ordered stream, with no allocation or hidden reordering.
    pub(super) fn coalesce(
        &self,
        left: (u64, u64),
        right: (u64, u64),
        cap: usize,
    ) -> Result<Option<Span>, RangeError> {
        let left = self.rows(left.0, left.1)?;
        let right = self.rows(right.0, right.1)?;
        if left.end() != right.offset() {
            return Ok(None);
        }
        let len = left
            .len()
            .checked_add(right.len())
            .ok_or(RangeError::Overflow)?;
        if len > cap {
            return Ok(None);
        }
        Span::new(left.offset(), len).map(Some)
    }
}
