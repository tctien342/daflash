//! Free extents of one device allocation, placed in offset order.
//!
//! One `FreeRanges` describes an arena a single device allocation backs, in
//! 256-byte extents: the driver's own allocation granularity, so an offset
//! `take` returns is aligned for any packed expert span stored there. The set
//! holds no pointers, device state or interior mutability — only the free
//! extents — so placement and coalescing are checkable on the host, and the
//! sole owner is whichever thread owns the allocation.

/// One allocatable unit. A byte request rounds up to a whole number of these,
/// and every offset `take` returns is a multiple of it.
pub(crate) const EXTENT: usize = 256;

/// The free extents of one device allocation.
#[derive(Debug)]
pub(crate) struct FreeRanges {
    /// Nonempty extents in strict offset order: inside the arena, and never
    /// overlapping or touching, so two adjacent runs are always one run.
    free: Vec<(usize, usize)>,
    /// Extents the allocation holds; a sub-extent tail is not part of the arena.
    extents: usize,
}

impl FreeRanges {
    /// Describes an arena backed by `bytes` of device memory. A tail shorter
    /// than one extent is outside the arena: no offset inside it is returned,
    /// because no allocation could be aligned and released there.
    pub(crate) fn new(bytes: usize) -> Self {
        let extents = bytes / EXTENT;
        let free = if extents == 0 {
            Vec::new()
        } else {
            vec![(0, extents)]
        };
        Self { free, extents }
    }

    pub(super) fn has_room(&self, bytes: usize) -> bool {
        let need = bytes.div_ceil(EXTENT);
        need != 0 && self.free.iter().any(|&(_, len)| len >= need)
    }

    /// Whether a `need_bytes` request would fit once `offset..offset + bytes`
    /// is free again.
    ///
    /// Read-only: it simulates the release a caller has not performed yet, and
    /// counts only the one run that range forms with its free neighbours, so
    /// space that stays fragmented still answers false exactly as `take` would.
    /// A range that is free already, overlaps free space or leaves the arena
    /// was not taken, so nothing is simulated for it.
    pub(super) fn has_room_after_release(
        &self,
        offset: usize,
        bytes: usize,
        need_bytes: usize,
    ) -> bool {
        let need = need_bytes.div_ceil(EXTENT);
        if need == 0 || bytes == 0 || !offset.is_multiple_of(EXTENT) {
            return false;
        }
        let start = offset / EXTENT;
        let Some(end) = start
            .checked_add(bytes.div_ceil(EXTENT))
            .filter(|end| *end <= self.extents)
        else {
            return false;
        };
        if self
            .free
            .iter()
            .any(|&(first, len)| first < end && start < first + len)
        {
            return false;
        }
        // Runs are ordered and never touch, so at most one ends at `start` and
        // at most one begins at `end`.
        let first = self
            .free
            .iter()
            .rev()
            .find(|&&(at, len)| at + len == start)
            .map_or(start, |&(at, _)| at);
        let last = self
            .free
            .iter()
            .find(|&&(at, _)| at == end)
            .map_or(end, |&(at, len)| at + len);
        last - first >= need
    }

    /// Takes the lowest free run long enough for `bytes`, first fit, and
    /// returns its byte offset.
    ///
    /// `None` means no run of whole extents is long enough, including a request
    /// of zero bytes: nothing was taken, and a caller that asks for nothing
    /// does not hold an offset it could later release.
    pub(crate) fn take(&mut self, bytes: usize) -> Option<usize> {
        let need = bytes.div_ceil(EXTENT);
        if need == 0 {
            return None;
        }
        let index = self.free.iter().position(|(_, len)| *len >= need)?;
        let (start, len) = self.free[index];
        if len == need {
            self.free.remove(index);
        } else {
            self.free[index] = (start + need, len - need);
        }
        // `start + len` fits the extents of a real allocation, so this cannot
        // leave the arena.
        Some(start * EXTENT)
    }

    /// Returns one taken range and merges it with a free neighbour at either
    /// end.
    ///
    /// `bytes` rounds up exactly as `take` rounded it, so the pair a caller
    /// received is the pair that frees it. A range that is unaligned, empty,
    /// outside the arena or overlapping memory that is already free is refused
    /// without changing the set: the last case is a stale or doubled release.
    /// A range that was never taken but is not free either cannot be told apart
    /// from a taken one, so matching a release to its take is the caller's duty.
    pub(crate) fn release(&mut self, offset: usize, bytes: usize) -> Result<(), String> {
        if !offset.is_multiple_of(EXTENT) {
            return Err(format!(
                "release offset {offset} is not a multiple of {EXTENT}"
            ));
        }
        if bytes == 0 {
            return Err(format!("release of nothing at {offset}"));
        }
        let start = offset / EXTENT;
        let len = bytes.div_ceil(EXTENT);
        let end = start
            .checked_add(len)
            .filter(|end| *end <= self.extents)
            .ok_or_else(|| {
                format!(
                    "release of {bytes} bytes at {offset} leaves the {} byte arena",
                    self.extents * EXTENT
                )
            })?;
        let at = self.free.partition_point(|(first, _)| *first < start);
        if let Some((first, size)) = at.checked_sub(1).and_then(|index| self.free.get(index))
            && first + size > start
        {
            return Err(format!(
                "release at {offset} overlaps the free extents {first}..{}",
                first + size
            ));
        }
        if let Some((first, _)) = self.free.get(at)
            && end > *first
        {
            return Err(format!(
                "release at {offset} overlaps the free extents {first}.."
            ));
        }
        // Both neighbours are non-adjacent by the invariant, so a merge is an
        // exact end match.
        let left = at
            .checked_sub(1)
            .filter(|index| self.free[*index].0 + self.free[*index].1 == start);
        let right = self
            .free
            .get(at)
            .is_some_and(|(first, _)| *first == end)
            .then_some(at);
        match (left, right) {
            (Some(left), Some(right)) => {
                let joined = self.free[right].0 + self.free[right].1 - self.free[left].0;
                self.free[left].1 = joined;
                self.free.remove(right);
            }
            (Some(left), None) => self.free[left].1 = end - self.free[left].0,
            (None, Some(right)) => {
                let joined = self.free[right].0 + self.free[right].1 - start;
                self.free[right] = (start, joined);
            }
            (None, None) => self.free.insert(at, (start, len)),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every invariant `take` and `release` rely on: nonempty, in strict offset
    /// order, inside the arena, never touching.
    fn consistent(arena: &FreeRanges) -> bool {
        let mut previous_end = None;
        arena.free.iter().all(|(start, len)| {
            let sound = *len > 0
                && start + len <= arena.extents
                && previous_end.is_none_or(|end| *start > end);
            previous_end = Some(start + len);
            sound
        })
    }

    #[test]
    fn new_exposes_the_whole_arena_as_one_run() {
        let mut arena = FreeRanges::new(4 * EXTENT);
        assert_eq!(arena.free, [(0, 4)]);
        assert_eq!(arena.take(4 * EXTENT), Some(0));
        assert!(arena.free.is_empty());
        assert_eq!(arena.take(1), None, "an exhausted arena has no run");
        arena.release(0, 4 * EXTENT).unwrap();
        assert_eq!(
            arena.free,
            [(0, 4)],
            "releasing everything restores one run"
        );
        assert!(consistent(&arena));
    }

    #[test]
    fn a_sub_extent_tail_is_outside_the_arena() {
        let mut arena = FreeRanges::new(3 * EXTENT + EXTENT - 1);
        assert_eq!(arena.free, [(0, 3)]);
        assert_eq!(arena.take(3 * EXTENT), Some(0));
        assert_eq!(arena.take(1), None, "the tail is not an extent");
        assert!(
            arena.release(3 * EXTENT, 1).is_err(),
            "nor is it releasable"
        );
        assert!(consistent(&arena));
    }

    #[test]
    fn a_request_rounds_up_to_whole_extents() {
        let mut arena = FreeRanges::new(2 * EXTENT);
        assert_eq!(arena.take(1), Some(0));
        assert_eq!(
            arena.take(EXTENT - 1),
            Some(EXTENT),
            "one extent covers 255 bytes"
        );
        assert_eq!(arena.take(1), None, "both extents are taken");
        assert_eq!(arena.free, []);
        arena.release(0, 1).unwrap();
        assert_eq!(
            arena.free,
            [(0, 1)],
            "one byte frees the extent it rounded to"
        );
        assert!(consistent(&arena));
    }

    #[test]
    fn first_fit_reuses_the_lowest_free_offset() {
        let mut arena = FreeRanges::new(6 * EXTENT);
        assert_eq!(arena.take(2 * EXTENT), Some(0));
        assert_eq!(arena.take(2 * EXTENT), Some(2 * EXTENT));
        assert_eq!(arena.take(2 * EXTENT), Some(4 * EXTENT));
        arena.release(0, 2 * EXTENT).unwrap();
        assert_eq!(
            arena.take(2 * EXTENT),
            Some(0),
            "the freed low run is placed before the tail"
        );
        assert_eq!(arena.free, []);
        assert!(consistent(&arena));
    }

    #[test]
    fn release_merges_both_neighbours() {
        let mut arena = FreeRanges::new(4 * EXTENT);
        for step in 0..4 {
            assert_eq!(arena.take(EXTENT), Some(step * EXTENT));
        }
        arena.release(EXTENT, EXTENT).unwrap();
        arena.release(3 * EXTENT, EXTENT).unwrap();
        assert_eq!(arena.free, [(1, 1), (3, 1)]);
        arena.release(0, EXTENT).unwrap();
        assert_eq!(arena.free, [(0, 2), (3, 1)], "the low run grew");
        arena.release(2 * EXTENT, EXTENT).unwrap();
        assert_eq!(arena.free, [(0, 4)], "the middle release joins both sides");
        assert_eq!(arena.take(4 * EXTENT), Some(0));
        assert!(consistent(&arena));
    }

    #[test]
    fn a_release_fits_only_the_run_it_joins() {
        let mut arena = FreeRanges::new(4 * EXTENT);
        for step in 0..4 {
            assert_eq!(arena.take(EXTENT), Some(step * EXTENT));
        }
        // The victim at extent 2 sits between free 0..2 and taken 3..4.
        arena.release(0, 2 * EXTENT).unwrap();
        assert_eq!(arena.free, [(0, 2)]);
        assert!(
            arena.has_room_after_release(2 * EXTENT, EXTENT, 3 * EXTENT),
            "the victim joins the low run into three extents"
        );
        assert!(
            !arena.has_room_after_release(2 * EXTENT, EXTENT, 4 * EXTENT),
            "extent 3 is still taken, so the joined run is three"
        );
        assert!(
            !arena.has_room_after_release(3 * EXTENT, EXTENT, 2 * EXTENT),
            "a release beside taken space yields only its own extent"
        );
        assert_eq!(arena.free, [(0, 2)], "the queries changed nothing");
        assert!(consistent(&arena));
    }

    #[test]
    fn an_untaken_range_simulates_nothing() {
        let mut arena = FreeRanges::new(2 * EXTENT);
        assert_eq!(arena.take(2 * EXTENT), Some(0));
        arena.release(0, 2 * EXTENT).unwrap();
        for (offset, bytes) in [(1, EXTENT), (EXTENT / 2, EXTENT), (0, 0), (0, usize::MAX)] {
            assert!(
                !arena.has_room_after_release(offset, bytes, EXTENT),
                "{offset}..{bytes} is not a taken range"
            );
        }
        assert!(
            !arena.has_room_after_release(0, 2 * EXTENT, 0),
            "a release that is not a request asks for nothing"
        );
        assert_eq!(arena.free, [(0, 2)], "the queries changed nothing");
        assert!(consistent(&arena));
    }

    #[test]
    fn fragmented_free_space_cannot_serve_one_run() {
        let mut arena = FreeRanges::new(4 * EXTENT);
        for step in 0..3 {
            assert_eq!(arena.take(EXTENT), Some(step * EXTENT));
        }
        arena.release(0, 2 * EXTENT).unwrap();
        assert_eq!(arena.free, [(0, 2), (3, 1)]);
        assert_eq!(
            arena.take(3 * EXTENT),
            None,
            "three free extents in two runs are not one run"
        );
        assert_eq!(arena.free, [(0, 2), (3, 1)], "a refusal changes nothing");
        assert!(consistent(&arena));
    }

    #[test]
    fn a_stale_release_is_refused_without_touching_the_set() {
        let mut arena = FreeRanges::new(2 * EXTENT);
        assert_eq!(arena.take(2 * EXTENT), Some(0));
        arena.release(0, 2 * EXTENT).unwrap();
        assert!(arena.release(0, 2 * EXTENT).is_err(), "released twice");
        assert!(arena.release(0, EXTENT).is_err(), "inside a free run");
        assert_eq!(arena.free, [(0, 2)]);
        assert!(consistent(&arena));
    }

    #[test]
    fn releases_outside_the_arena_or_empty_are_refused() {
        let mut arena = FreeRanges::new(2 * EXTENT);
        for (offset, bytes) in [
            (1, EXTENT),
            (EXTENT / 2, EXTENT),
            (0, 0),
            (2 * EXTENT, EXTENT),
            (3 * EXTENT, EXTENT),
            (usize::MAX - EXTENT + 1, EXTENT),
            (0, usize::MAX),
        ] {
            assert!(
                arena.release(offset, bytes).is_err(),
                "{offset}..{bytes} is not a taken range"
            );
            assert_eq!(arena.free, [(0, 2)], "a refusal changes nothing");
            assert!(consistent(&arena));
        }
    }

    #[test]
    fn take_and_release_leave_the_set_ordered_and_disjoint() {
        let mut arena = FreeRanges::new(8 * EXTENT);
        let offsets: Vec<_> = (0..8).map(|_| arena.take(EXTENT).unwrap()).collect();
        assert_eq!(
            offsets,
            (0..8).map(|step| step * EXTENT).collect::<Vec<_>>()
        );
        // Release inward from both ends, so every step has a free neighbour or
        // creates the run the next step joins.
        arena.release(EXTENT, 3 * EXTENT).unwrap();
        arena.release(5 * EXTENT, 2 * EXTENT).unwrap();
        assert_eq!(arena.free, [(1, 3), (5, 2)]);
        assert!(consistent(&arena));
        arena.release(4 * EXTENT, EXTENT).unwrap();
        assert_eq!(arena.free, [(1, 6)], "the two runs became one");
        assert!(consistent(&arena));
        arena.release(0, EXTENT).unwrap();
        arena.release(7 * EXTENT, EXTENT).unwrap();
        assert_eq!(arena.free, [(0, 8)]);
        assert!(consistent(&arena));
        assert_eq!(arena.take(8 * EXTENT), Some(0));
    }

    #[test]
    fn zero_capacity_takes_nothing() {
        let mut arena = FreeRanges::new(0);
        assert!(arena.free.is_empty());
        assert_eq!(arena.take(1), None);
        assert_eq!(arena.take(0), None, "nothing is not an allocation");
        assert!(arena.release(0, EXTENT).is_err());
        assert!(consistent(&arena));
    }
}
