//! One logical allowance for all simultaneously live PLE data buffers.
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    ptr::NonNull,
    slice,
    sync::{Arc, Mutex},
};

/// Share this handle across slots and generation rollover. Only the cache mints tickets.
#[derive(Clone)]
pub struct Budget(Arc<Mutex<BudgetSnapshot>>);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetSnapshot {
    pub cap: usize,
    pub used: usize,
    pub staging: usize,
    pub peak: usize,
    pub peak_staging: usize,
}

impl Budget {
    pub fn new(cap: usize) -> Self {
        Self(Arc::new(Mutex::new(BudgetSnapshot {
            cap,
            ..BudgetSnapshot::default()
        })))
    }

    pub fn snapshot(&self) -> BudgetSnapshot {
        *self.0.lock().unwrap()
    }

    pub(super) fn reserve(&self, shape: Buffers, headroom: usize) -> Result<Reservation, usize> {
        let mut s = self.0.lock().unwrap();
        let available = (s.cap - s.used).saturating_sub(headroom);
        if shape.total > available {
            return Err(available);
        }
        s.used += shape.total;
        s.staging += shape.workspace.size();
        s.peak = s.peak.max(s.used);
        s.peak_staging = s.peak_staging.max(s.staging);
        Ok(Reservation {
            shape,
            destination: Ticket::new(self.clone(), shape.destination.size(), false),
            workspace: Ticket::new(self.clone(), shape.workspace.size(), true),
            coverage: Ticket::new(self.clone(), shape.coverage.size(), false),
        })
    }
}

struct Ticket {
    budget: Budget,
    bytes: usize,
    stage: bool,
}

impl Ticket {
    fn new(budget: Budget, bytes: usize, stage: bool) -> Self {
        Self {
            budget,
            bytes,
            stage,
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut s = self.budget.0.lock().unwrap();
        s.used -= self.bytes;
        if self.stage {
            s.staging -= self.bytes;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Buffers {
    dst_len: usize,
    work_len: usize,
    mask_len: usize,
    destination: Layout,
    workspace: Layout,
    coverage: Layout,
    pub(super) total: usize,
}

impl Buffers {
    pub(super) fn new(len: usize, p: super::FillPlan, speculative: bool) -> Option<Self> {
        let mask_len = if speculative { len.div_ceil(8) } else { 0 };
        let padded = |len, align| {
            Layout::from_size_align(len, align)
                .ok()
                .map(|l| l.pad_to_align())
        };
        let destination = padded(len, p.destination_alignment)?;
        let workspace = padded(p.workspace_len, p.workspace_alignment)?;
        let coverage = padded(mask_len, 1)?;
        Some(Self {
            dst_len: len,
            work_len: p.workspace_len,
            mask_len,
            total: destination
                .size()
                .checked_add(workspace.size())?
                .checked_add(coverage.size())?,
            destination,
            workspace,
            coverage,
        })
    }
}

pub(super) struct Reservation {
    shape: Buffers,
    destination: Ticket,
    workspace: Ticket,
    coverage: Ticket,
}

impl Reservation {
    pub(super) fn allocate(self) -> Option<(Buffer, Buffer, Buffer)> {
        let s = self.shape;
        Some((
            Buffer::new(s.dst_len, s.destination, self.destination)?,
            Buffer::new(s.work_len, s.workspace, self.workspace)?,
            Buffer::new(s.mask_len, s.coverage, self.coverage)?,
        ))
    }
}

pub(super) struct Buffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
    // Drop refund only after deallocating the corresponding buffer.
    _ticket: Ticket,
}

// SAFETY: Buffer exclusively owns its allocation. Mutable slices require &mut self;
// immutable slices do not outlive &self. The allocator can free on any thread.
unsafe impl Send for Buffer {}
// SAFETY: Shared access only exposes a read-only borrow of initialized bytes.
unsafe impl Sync for Buffer {}

impl Buffer {
    fn new(len: usize, layout: Layout, ticket: Ticket) -> Option<Self> {
        let ptr = if layout.size() == 0 {
            // Empty slices never dereference this non-null, correctly aligned sentinel.
            NonNull::new(std::ptr::without_provenance_mut(layout.align()))?
        } else {
            // SAFETY: The nonzero padded layout was checked, and all its bytes were charged.
            NonNull::new(unsafe { alloc_zeroed(layout) })?
        };
        Some(Self {
            ptr,
            len,
            layout,
            _ticket: ticket,
        })
    }

    pub(super) fn bytes(&self) -> &[u8] {
        // SAFETY: len is at most the allocation's initialized size. For len 0, no dereference.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: Same extent as bytes(), and the exclusive borrow prevents aliasing.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: This is the original, still-owned allocation and exact layout.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}
