//! Page-aligned anonymous slabs, locked into RAM, reused block by block.
//!
//! The ceiling is on locked bytes: a slab is mapped and locked only when the
//! remaining budget already covers it, so the ceiling is never exceeded. A
//! failed mapping or lock keeps no capacity and publishes nothing. Slabs are
//! never unmapped before the store drops, so recycled cells are reused.
//!
//! Slab and cell sizes are multiples of the 4 KiB page, and this module is
//! built only for the Linux x86-64 host, so mapped bytes are the locked bytes.
use super::{BLOCK_BYTES, Error};
use std::{ptr::NonNull, slice};

/// Preferred slab size. A slab that ends a budget may be smaller, so the cell
/// count of a store is `ram_budget / BLOCK_BYTES`.
const SLAB_BYTES: u64 = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cell {
    slab: u32,
    index: u32,
}

struct Slab {
    base: NonNull<u8>,
    bytes: usize,
}

pub(super) struct Arena {
    budget: u64,
    locked: u64,
    slabs: Vec<Slab>,
    free: Vec<Cell>,
}

impl Arena {
    pub(super) fn new(budget: u64) -> Self {
        Self {
            budget,
            locked: 0,
            slabs: Vec::new(),
            free: Vec::new(),
        }
    }

    pub(super) fn locked(&self) -> u64 {
        self.locked
    }

    /// A cell no live block uses. It still holds an earlier block's bytes until
    /// the caller fills it.
    pub(super) fn acquire(&mut self) -> Result<Cell, Error> {
        if let Some(cell) = self.free.pop() {
            return Ok(cell);
        }
        let available = self.budget.saturating_sub(self.locked);
        let bytes = available.min(SLAB_BYTES) / BLOCK_BYTES as u64 * BLOCK_BYTES as u64;
        if bytes == 0 {
            return Err(Error::Capacity {
                needed: BLOCK_BYTES as u64,
                available,
            });
        }
        let bytes = bytes as usize;
        let base = map_locked(bytes)?;
        let slab = self.slabs.len() as u32;
        self.slabs.push(Slab { base, bytes });
        self.locked += bytes as u64;
        let cells = (bytes / BLOCK_BYTES) as u32;
        for index in (1..cells).rev() {
            self.free.push(Cell { slab, index });
        }
        Ok(Cell { slab, index: 0 })
    }

    pub(super) fn recycle(&mut self, cell: Cell) {
        self.free.push(cell);
    }

    pub(super) fn block(&self, cell: Cell) -> &[u8] {
        // SAFETY: The cell addresses one block inside a live mapping, and the
        // shared borrow cannot overlap a writer of that block.
        unsafe { slice::from_raw_parts(self.block_ptr(cell), BLOCK_BYTES) }
    }

    pub(super) fn block_mut(&mut self, cell: Cell) -> &mut [u8] {
        // SAFETY: `acquire` hands out a cell no other live block uses, and the
        // exclusive borrow keeps the fill and its publication ordered.
        unsafe { slice::from_raw_parts_mut(self.block_ptr(cell).cast_mut(), BLOCK_BYTES) }
    }

    fn block_ptr(&self, cell: Cell) -> *const u8 {
        let slab = &self.slabs[cell.slab as usize];
        debug_assert!(cell.index as usize * BLOCK_BYTES + BLOCK_BYTES <= slab.bytes);
        // SAFETY: `cell.slab` indexes `slabs` and `cell.index` addresses one
        // whole block inside that slab's length.
        unsafe { slab.base.as_ptr().add(cell.index as usize * BLOCK_BYTES) }
    }
}

fn map_locked(bytes: usize) -> Result<NonNull<u8>, Error> {
    let unmap = |ptr: *mut libc::c_void| {
        // SAFETY: `ptr` and `bytes` are the mapping made below, still unused.
        unsafe { libc::munmap(ptr, bytes) };
        Error::Locked {
            bytes: bytes as u64,
        }
    };
    // SAFETY: An anonymous private mapping needs no descriptor and stays valid
    // until the matching `munmap`.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(Error::Locked {
            bytes: bytes as u64,
        });
    }
    let Some(base) = NonNull::new(ptr.cast::<u8>()) else {
        // A zero address is a mapped region without a usable block pointer.
        return Err(unmap(ptr));
    };
    // SAFETY: `base` addresses exactly `bytes` writable, page-aligned bytes.
    if unsafe { libc::mlock(base.as_ptr().cast(), bytes) } != 0 {
        return Err(unmap(ptr));
    }
    Ok(base)
}

impl Drop for Arena {
    fn drop(&mut self) {
        for slab in &self.slabs {
            // SAFETY: Each entry is a distinct live mapping of its own length;
            // unmapping it also drops the lock taken by `mlock`.
            unsafe { libc::munmap(slab.base.as_ptr().cast(), slab.bytes) };
        }
    }
}
