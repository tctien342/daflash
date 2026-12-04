//! Bounded layer output storage for the eval-only ordered expert fold.
//!
//! Each card owns its local down rows. Card zero also owns the import span,
//! fold metadata, final rows and a portable pinned relay. No device pointer
//! crosses contexts. The relay is synchronous and only used after both cards'
//! last down readers/writers settle. The pair retains all storage if a relay
//! or fold fails after starting; no partial result reaches the CPU graph.

use super::expert_batch::entry;
use super::moe_ffn::WIDTH;
use super::{CUdeviceptr, CUfunction, CUmodule, Driver, allocate, check};
use std::{ffi::c_void, mem::size_of, ptr};

pub(super) const ROW_BYTES: usize = WIDTH * size_of::<f32>();

pub(super) struct LayerOutput {
    local: CUdeviceptr,
    max_slots: usize,
    max_rows: usize,
    fold: Option<Fold>,
}

struct Fold {
    entry: CUfunction,
    imported: CUdeviceptr,
    refs: CUdeviceptr,
    weights: CUdeviceptr,
    result: CUdeviceptr,
    relay: *mut c_void,
}

impl LayerOutput {
    pub(super) fn new(max_rows: usize, max_slots: usize) -> Self {
        Self {
            local: 0,
            max_slots,
            max_rows,
            fold: None,
        }
    }

    /// SAFETY: the owning context is current; this storage is unpublished.
    pub(super) unsafe fn allocate(
        &mut self,
        d: &Driver,
        module: CUmodule,
        combine: bool,
    ) -> Result<(), String> {
        let bytes = self
            .max_slots
            .checked_mul(ROW_BYTES)
            .ok_or("expert layer extent overflow")?;
        // SAFETY: all device addresses belong to the selected context. They
        // retire with it, including a partially allocated workspace.
        unsafe {
            self.local = allocate(d, bytes)?;
            if combine {
                self.fold = Some(Fold {
                    entry: entry(d, module, c"daflash_expert_rank_fold_prefill_v1")?
                        .ok_or("expert image is missing ordered rank fold")?,
                    imported: allocate(d, bytes)?,
                    refs: allocate(d, self.max_slots * size_of::<i32>())?,
                    weights: allocate(d, self.max_slots * size_of::<f32>())?,
                    result: allocate(d, self.max_rows * ROW_BYTES)?,
                    relay: ptr::null_mut(),
                });
                let fold = self.fold.as_mut().unwrap();
                // CU_MEMHOSTALLOC_PORTABLE: synchronous DMA from either card.
                // Publish its out-pointer in the owner before context leave.
                check(
                    (d.mem_host_alloc)(&mut fold.relay, bytes, 1),
                    "allocate expert portable layer relay",
                )?;
                if fold.relay.is_null() {
                    return Err("null expert layer relay".into());
                }
            }
        }
        Ok(())
    }

    pub(super) fn span(&self, first: usize, slots: usize) -> Result<CUdeviceptr, String> {
        if self.local == 0
            || first
                .checked_add(slots)
                .is_none_or(|end| end > self.max_slots)
        {
            return Err("expert down exceeds compact layer output".into());
        }
        Ok(self.local + (first * ROW_BYTES) as u64)
    }

    pub(super) fn relay(&self, slots: usize) -> Result<*mut c_void, String> {
        let fold = self
            .fold
            .as_ref()
            .ok_or("no expert layer relay on this card")?;
        if slots > self.max_slots || fold.relay.is_null() {
            return Err("expert layer relay exceeds capacity".into());
        }
        Ok(fold.relay)
    }

    /// SAFETY: an unpublished workspace or one whose synchronous relay and
    /// every reader/writer completed. Call with the owning context current.
    pub(super) unsafe fn release_host(&mut self, d: &Driver) -> Result<(), String> {
        if let Some(fold) = self.fold.as_mut()
            && !fold.relay.is_null()
        {
            // SAFETY: no cross-card or same-card DMA may still touch this span.
            check(
                unsafe { (d.mem_free_host)(fold.relay) },
                "free expert layer relay",
            )?;
            fold.relay = ptr::null_mut();
        }
        Ok(())
    }

    /// SAFETY: card one is current and settled. `relay` is the disjoint
    /// portable pinned span of at least `slots * ROW_BYTES` owned by card zero.
    pub(super) unsafe fn export(
        &self,
        d: &Driver,
        slots: usize,
        relay: *mut c_void,
    ) -> Result<(), String> {
        let src = self.span(0, slots)?;
        if slots == 0 {
            return Ok(());
        }
        // SAFETY: the caller holds the relay through this synchronous download.
        check(
            unsafe { (d.memcpy_d_to_h)(relay, src, slots * ROW_BYTES) },
            "expert layer relay download",
        )
    }

    /// SAFETY: card zero is current and settled. `peer` rows were exported
    /// synchronously to our portable relay, and each signed ref is checked
    /// against the actually produced local or peer extent before launch.
    pub(super) unsafe fn combine(
        &self,
        d: &Driver,
        counts: [usize; 2],
        refs: &[i32],
        weights: &[f32],
        rows: usize,
        ranks: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let [local, peer] = counts;
        let fold = self
            .fold
            .as_ref()
            .ok_or("no expert layer fold on this card")?;
        if rows == 0
            || rows > self.max_rows
            || ranks == 0
            || rows.checked_mul(ranks) != Some(refs.len())
            || refs.len() != weights.len()
            || refs.len() > self.max_slots
            || counts.iter().any(|&n| n > self.max_slots)
            || refs.iter().any(|&r| {
                if r < 0 {
                    (!r) as usize >= peer
                } else {
                    r as usize >= local
                }
            })
            || weights.iter().any(|w| !w.is_finite())
        {
            return Err("invalid expert fold metadata".into());
        }
        let mut output = vec![0.0f32; rows * WIDTH];
        let [mut a, mut b, mut idx, mut weight, mut dest] = [
            self.local,
            fold.imported,
            fold.refs,
            fold.weights,
            fold.result,
        ];
        let (mut ny, mut nr) = (rows as u32, ranks as u32);
        let mut args = [
            ptr::from_mut(&mut a).cast(),
            ptr::from_mut(&mut b).cast(),
            ptr::from_mut(&mut idx).cast(),
            ptr::from_mut(&mut weight).cast(),
            ptr::from_mut(&mut dest).cast(),
            ptr::from_mut(&mut ny).cast(),
            ptr::from_mut(&mut nr).cast(),
        ];
        // SAFETY: fixed extents were checked; default stream orders inputs,
        // fold and final readback. No peer device pointer appears in args.
        unsafe {
            if peer != 0 {
                check(
                    (d.memcpy_h_to_d)(b, fold.relay, peer * ROW_BYTES),
                    "expert layer relay upload",
                )?;
            }
            check(
                (d.memcpy_h_to_d)(idx, refs.as_ptr().cast(), size_of_val(refs)),
                "expert fold rank refs",
            )?;
            check(
                (d.memcpy_h_to_d)(weight, weights.as_ptr().cast(), size_of_val(weights)),
                "expert fold coefficients",
            )?;
            check(
                (d.launch_kernel)(
                    fold.entry,
                    10,
                    ny,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "expert ordered layer fold",
            )?;
            check(
                (d.memcpy_d_to_h)(output.as_mut_ptr().cast(), dest, rows * ROW_BYTES),
                "expert combined layer readback",
            )?;
        }
        if output.iter().any(|v| !v.is_finite()) {
            return Err("expert fold returned nonfinite output".into());
        }
        Ok(output.chunks_exact(WIDTH).map(<[f32]>::to_vec).collect())
    }
}
