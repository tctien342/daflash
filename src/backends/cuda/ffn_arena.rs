//! Fixed CUDA expert backing for one synchronous eval context.
use super::{
    CUdeviceptr, Driver, Failure, HEADROOM, check,
    expert_ranges::{EXTENT as ALIGN, FreeRanges},
    free_bytes, reserve,
};
const DRIVER_MARGIN: usize = 2 << 20;

#[derive(Clone, Copy)]
pub(super) struct Range {
    offset: usize,
    bytes: usize,
}

pub(super) struct Arena {
    // The CUDA context owns the allocation. Individual expert views never
    // go to cuMemFree, including on eviction or a failed copy.
    root: CUdeviceptr,
    capacity: usize,
    ranges: FreeRanges,
}

impl Arena {
    /// SAFETY: the current private context owns the backing for its entire
    /// lifetime, and all fixed allocations (mixers and FFN scratch) are done.
    pub(super) unsafe fn open(
        driver: &Driver,
        before: usize,
        warm_margin: usize,
    ) -> Result<(Self, usize), String> {
        let reserve_bytes = (HEADROOM + DRIVER_MARGIN).saturating_add(warm_margin);
        let bytes = before.saturating_sub(reserve_bytes) / ALIGN * ALIGN;
        if bytes == 0 {
            return Err("no room for expert arena after the device reserve".into());
        }
        // SAFETY: this single allocation is owned by the current context.
        let root = unsafe { reserve(driver, bytes) }.map_err(Failure::into_message)?;
        let after = unsafe { free_bytes(driver) }?;
        if after < HEADROOM {
            // Caller retires the private context, including the root.
            return Err(format!(
                "expert arena left {after} bytes free, under {HEADROOM}"
            ));
        }
        Ok((
            Self {
                root,
                capacity: bytes,
                ranges: FreeRanges::new(bytes),
            },
            after,
        ))
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn has_room(&self, lengths: [usize; 3], empty: bool) -> bool {
        planes_end(lengths).is_some_and(|n| {
            if empty {
                n <= self.capacity
            } else {
                self.ranges.has_room(n)
            }
        })
    }

    /// Whether `lengths` would fit once `released` is free — the answer this
    /// arena would give after the caller released that range. Read-only, so a
    /// caller can decide before any resident triple leaves the device.
    ///
    /// A run that is free already counts without the release, so a card whose
    /// only shortage is the byte budget keeps the run it had.
    pub(super) fn has_room_after_release(&self, released: Range, lengths: [usize; 3]) -> bool {
        planes_end(lengths).is_some_and(|n| {
            self.ranges
                .has_room_after_release(released.offset, released.bytes, n)
                || self.ranges.has_room(n)
        })
    }

    /// SAFETY: this arena is owned by the current context. The synchronous
    /// copies finish before a new expert can be indexed or this range reused.
    pub(super) unsafe fn upload(
        &mut self,
        driver: &Driver,
        planes: &[(&[u8], usize)],
        copied: &std::cell::Cell<u64>,
    ) -> Result<Option<(Vec<CUdeviceptr>, Range)>, String> {
        self.stage(planes, copied, |ptr, src| {
            // SAFETY: this is a live disjoint view of the current context's root.
            check(
                unsafe { (driver.memcpy_h_to_d)(ptr, src.as_ptr().cast(), src.len()) },
                "upload expert arena plane",
            )
        })
    }

    /// Reserve an unpublished range for a batch to fill before its next reader.
    pub(super) fn reserve_weight_views(
        &mut self,
        planes: &[(&[u8], usize)],
    ) -> Result<Option<(Vec<CUdeviceptr>, Range)>, String> {
        self.stage(planes, &std::cell::Cell::new(0), |_, _| Ok(()))
    }

    fn stage(
        &mut self,
        planes: &[(&[u8], usize)],
        copied: &std::cell::Cell<u64>,
        mut copy: impl FnMut(CUdeviceptr, &[u8]) -> Result<(), String>,
    ) -> Result<Option<(Vec<CUdeviceptr>, Range)>, String> {
        let (offsets, bytes) = layout(planes)?;
        let Some(offset) = self.ranges.take(bytes) else {
            return Ok(None);
        };
        let range = Range { offset, bytes };
        let mut views = Vec::with_capacity(planes.len());
        for (&sub, &(src, len)) in offsets.iter().zip(planes) {
            // Host extents are checked by layout; absolute addresses stay in
            // the one root allocation for the admitted range.
            let Some(ptr) = self.root.checked_add((offset + sub) as u64) else {
                return Err(self.rollback(range, "expert arena address overflow".into()));
            };
            if let Err(error) = copy(ptr, src) {
                // Caller retires the context on any copy error. The range
                // was never visible to a projection.
                return Err(self.rollback(range, error));
            }
            copied.set(copied.get() + len as u64);
            views.push(ptr);
        }
        Ok(Some((views, range)))
    }

    fn rollback(&mut self, range: Range, error: String) -> String {
        match self.release(range) {
            Ok(()) => error,
            Err(cleanup) => format!("{error}; arena rollback: {cleanup}"),
        }
    }

    /// The last reader completed before the projection returned to eval.
    pub(super) fn release(&mut self, range: Range) -> Result<(), String> {
        self.ranges.release(range.offset, range.bytes)
    }
}

/// The aligned end of the three plane extents laid end to end, or `None` when
/// one of them is empty or the total overflows.
fn planes_end(lengths: [usize; 3]) -> Option<usize> {
    lengths.into_iter().try_fold(0usize, |end, bytes| {
        if bytes == 0 {
            None
        } else {
            aligned_end(end, bytes)
        }
    })
}

fn aligned_end(start: usize, bytes: usize) -> Option<usize> {
    start
        .checked_add(bytes)?
        .checked_add(ALIGN - 1)
        .map(|n| n / ALIGN * ALIGN)
}

fn layout(planes: &[(&[u8], usize)]) -> Result<(Vec<usize>, usize), String> {
    let mut offsets = Vec::with_capacity(planes.len());
    let mut end = 0usize;
    for &(src, bytes) in planes {
        if src.len() != bytes || bytes == 0 {
            return Err("invalid packed plane extent for expert arena".into());
        }
        offsets.push(end);
        end = aligned_end(end, bytes).ok_or("expert arena layout overflow")?;
    }
    if end == 0 {
        return Err("empty expert arena layout".into());
    }
    Ok((offsets, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_are_aligned_and_do_not_alias() {
        let a = [0; 255];
        let b = [0; 257];
        let c = [0; 10];
        assert_eq!(
            layout(&[(&a, 255), (&b, 257), (&c, 10)]).unwrap(),
            (vec![0, 256, 768], 1024)
        );
        assert!(layout(&[(&a, 256)]).is_err());
        assert!(layout(&[]).is_err());
    }

    #[test]
    fn empty_capacity_still_charges_each_planes_alignment() {
        let mut arena = Arena {
            root: 4096,
            capacity: 768,
            ranges: FreeRanges::new(768),
        };
        assert!(!arena.has_room([1, 1, 257], true));
        assert!(arena.has_room([1, 1, 256], true));
        assert_eq!(arena.ranges.take(256), Some(0));
        assert!(!arena.has_room([1, 1, 256], false));
    }

    #[test]
    fn a_released_range_decides_whether_the_next_triple_fits() {
        let mut arena = Arena {
            root: 4096,
            capacity: 4 * ALIGN,
            ranges: FreeRanges::new(4 * ALIGN),
        };
        // Two 255-byte planes need one extent each and down needs two: four.
        let lengths = [255, 255, 511];
        assert_eq!(planes_end(lengths), Some(4 * ALIGN));
        let victim = arena.ranges.take(4 * ALIGN).unwrap();
        assert!(!arena.has_room(lengths, false), "the arena is full");
        assert!(
            arena.has_room_after_release(
                Range {
                    offset: victim,
                    bytes: 4 * ALIGN
                },
                lengths
            ),
            "the only run is the victim's own"
        );
        assert!(
            !arena.has_room_after_release(
                Range {
                    offset: victim,
                    bytes: 4 * ALIGN
                },
                [1, 1, 3 * ALIGN]
            ),
            "a triple wider than the release is not room"
        );
        assert!(
            !arena.has_room_after_release(
                Range {
                    offset: 0,
                    bytes: ALIGN
                },
                lengths
            ),
            "releasing a third of the occupancy is not enough"
        );
    }

    #[test]
    fn a_budget_only_release_keeps_the_run_that_was_already_free() {
        let mut arena = Arena {
            root: 4096,
            capacity: 8 * ALIGN,
            ranges: FreeRanges::new(8 * ALIGN),
        };
        // Take 0..4, so the only free run is 4..8.
        for _ in 0..4 {
            arena.ranges.take(ALIGN).unwrap();
        }
        let buried = Range {
            offset: 2 * ALIGN,
            bytes: ALIGN,
        };
        // Three one-extent planes need three extents; the buried victim's own
        // extent joins nothing there, so only the free run can serve it.
        let three = [1, 1, 1];
        assert_eq!(planes_end(three), Some(3 * ALIGN));
        assert!(arena.has_room(three, false));
        assert!(
            arena.has_room_after_release(buried, three),
            "a wide enough run was already free beside the release"
        );
        assert!(
            !arena.has_room_after_release(buried, [1, 1, 3 * ALIGN]),
            "a request wider than the free run is not room either way"
        );
    }

    #[test]
    fn wave_reservations_remain_disjoint_until_released() {
        let mut arena = Arena {
            root: 4096,
            capacity: 1536,
            ranges: FreeRanges::new(1536),
        };
        let a = [0; 7];
        let planes = [(&a[..], 7); 3];
        let (first, first_range) = arena.reserve_weight_views(&planes).unwrap().unwrap();
        let (second, _) = arena.reserve_weight_views(&planes).unwrap().unwrap();
        assert_eq!(first, [4096, 4352, 4608]);
        assert_eq!(second, [4864, 5120, 5376]);
        assert!(arena.reserve_weight_views(&planes).unwrap().is_none());
        arena.release(first_range).unwrap();
        assert_eq!(
            arena.reserve_weight_views(&planes).unwrap().unwrap().0,
            first
        );
    }

    #[test]
    fn second_copy_failure_keeps_only_successful_bytes_and_releases_range() {
        let mut arena = Arena {
            root: 4096,
            capacity: 512,
            ranges: FreeRanges::new(512),
        };
        let planes: &[(&[u8], usize)] = &[(&[0; 31], 31), (&[1; 19], 19)];
        let copied = std::cell::Cell::new(0);
        assert!(
            arena
                .stage(planes, &copied, |ptr, _| {
                    if ptr == 4096 {
                        Ok(())
                    } else {
                        Err("failed copy".into())
                    }
                })
                .is_err()
        );
        assert_eq!(copied.get(), 31);
        let (ptrs, range) = arena
            .stage(planes, &copied, |_, _| Ok(()))
            .unwrap()
            .unwrap();
        assert_eq!(ptrs, [4096, 4352]);
        assert_eq!(copied.get(), 81);
        assert!(
            arena
                .stage(planes, &copied, |_, _| unreachable!())
                .unwrap()
                .is_none()
        );
        arena.release(range).unwrap();
        assert!(arena.release(range).is_err());
        assert_eq!(arena.ranges.take(512), Some(0));
    }
}
