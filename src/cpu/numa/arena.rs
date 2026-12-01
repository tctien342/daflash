//! A private, immutable, node-local byte arena: one bound anonymous mapping.
//!
//! `docs/cpu-numa.md` §3 wants snapshot-mode ranges to be `mbind(MPOL_BIND)`-bound to
//! their home node before any byte is copied into them. This module is that range and
//! nothing else: map once, install the policy before the first touch, copy the caller's
//! segments, drop write access, then prove with a read-only page query that every byte
//! really sits on the requested node.
//!
//! Ownership is one mapping and one owner. The arena is unmapped exactly once, when it
//! drops, and its bytes never change after construction, so it is safe to share behind an
//! `Arc` with the pools. Construction fails closed: a refused `mbind`, a refused
//! protection change or any page that is not resident on the arena's node returns an error
//! and no arena, so a caller never reads bytes whose placement is unproven.
//!
//! Nothing here migrates, advises or evicts. `mbind` runs with flags `0` (policy only, no
//! `MPOL_MF_MOVE`/`MPOL_MF_STRICT`) before the first touch, and the residency check is the
//! query form of `move_pages`. The caller owns the byte and node budget: the arena is
//! exactly the length it was given, rounded up to whole pages, and one arena is one node.
#![allow(dead_code)] // callers bind this API in their own slice

use core::fmt;

use super::placement::{self, HomeSpan, PlacementError, Residency};

/// `MPOL_BIND`: allocate only on the nodes in the mask (strict home).
const MPOL_BIND: libc::c_int = 2;
/// Words in the node bit mask; Linux `MAX_NUMNODES` is 1024.
const NODE_MASK_WORDS: usize = 16;
/// Pages per `move_pages` batch, so verifying a large arena allocates bounded scratch
/// instead of one pointer per page of the whole mapping.
const VERIFY_PAGES: usize = 4096;

/// Bytes of one home node, copied in and then read-only.
pub(crate) struct Arena {
    /// Start of the mapping; `mmap` returns it page aligned and it is released once.
    base: *mut u8,
    /// Mapped length: the caller's budget rounded up to whole pages.
    len: usize,
    /// Linux node every page must be resident on.
    node: u32,
}

/// Why an arena could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ArenaError {
    /// The platform has no node-bound anonymous mapping.
    Unsupported,
    /// The byte budget is empty or too large to round up to whole pages.
    Length { len: usize },
    /// No such Linux node ID can be expressed in the policy mask.
    NodeOutOfRange { node: u32 },
    /// A segment ends past the arena.
    SegmentOutOfBounds {
        index: usize,
        end: usize,
        len: usize,
    },
    /// A segment starts inside the previous one, or the segments are not in order.
    SegmentsOverlap {
        index: usize,
        start: usize,
        previous_end: usize,
    },
    /// `mmap` failed.
    Map { errno: i32 },
    /// `mbind` refused the policy. Fail closed: this is not evidence about residency.
    Bind { errno: i32 },
    /// `mprotect` refused to drop write access.
    Protect { errno: i32 },
    /// The residency query itself failed or was refused.
    Query(PlacementError),
    /// Some page is not resident on the arena's node, so the bytes are not homed.
    NotResident {
        node: u32,
        bytes: u64,
        report: Residency,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("node-local arenas need a Linux mapping"),
            Self::Length { len } => {
                write!(f, "{len} bytes is not a usable page-rounded arena budget")
            }
            Self::NodeOutOfRange { node } => write!(f, "node {node} is out of range for mbind"),
            Self::SegmentOutOfBounds { index, end, len } => write!(
                f,
                "segment {index} ends at byte {end} but the arena holds {len}"
            ),
            Self::SegmentsOverlap {
                index,
                start,
                previous_end,
            } => write!(
                f,
                "segment {index} starts at {start}, inside the segment that ends at {previous_end}"
            ),
            Self::Map { errno } => write!(f, "arena mapping failed: errno {errno}"),
            Self::Bind { errno } => write!(f, "memory policy was refused: errno {errno}"),
            Self::Protect { errno } => write!(f, "read-only protection was refused: errno {errno}"),
            Self::Query(err) => write!(f, "residency query failed: {err}"),
            Self::NotResident {
                node,
                bytes,
                report,
            } => write!(
                f,
                "arena of {bytes} bytes is not resident on node {node}: {} of {} sampled bytes \
                 homed, {} misplaced, {} absent, {} failed, {} shared",
                report.homed_bytes,
                report.bytes,
                report.misplaced_bytes,
                report.absent_bytes,
                report.error_bytes,
                report.shared_bytes
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

impl From<PlacementError> for ArenaError {
    fn from(err: PlacementError) -> Self {
        Self::Query(err)
    }
}

// SAFETY: an `Arena` uniquely owns one private anonymous mapping, released exactly once in
// `Drop`, which is read-only from before construction returns. Moving it to another thread
// or sharing `&Arena` therefore only ever reaches immutable plain bytes: no interior
// mutability, no aliased writes, and the memory policy is installed on the mapping rather
// than on a thread.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    /// Copy `segments` into one new read-only mapping bound to `node`.
    ///
    /// Each segment is `(offset, bytes)`; offsets are disjoint, in increasing order, and
    /// lie inside `len`. Bytes not covered by a segment stay zero, including the padding
    /// up to the next whole page, and every page is first-touched once so the whole arena
    /// is allocated on `node` before the copy. The caller has already decided that `len`
    /// bytes fit this node's budget.
    pub(crate) fn copy(
        node: u32,
        len: usize,
        segments: &[(usize, &[u8])],
    ) -> Result<Self, ArenaError> {
        let (len, page) = checked_len(node, len, segments)?;
        let mut arena = Self::mapped(node, len)?;
        // `arena` owns the mapping from here, so every `?` below unmaps it on failure.
        arena.bind()?;
        // SAFETY: just created by `mmap` with write access, and not yet protected.
        unsafe { arena.fill(page, segments) };
        arena.protect()?;
        arena.verify()?;
        Ok(arena)
    }

    /// The whole arena, every page of which is on [`Self::node`].
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: `base` is the start of the live mapping of exactly `len` bytes owned by
        // `self`, which outlives the borrow, and the range is readable and immutable.
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }

    /// The Linux node every byte of this arena is resident on.
    pub(crate) fn node(&self) -> u32 {
        self.node
    }

    /// The byte length the caller budgeted, rounded up to whole pages.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Confirm with the kernel that every page is where `mbind` asked for it.
    ///
    /// The query covers every page in bounded batches and allocates one batch of scratch,
    /// whatever the arena size. A refused query, a page on another node, an absent page or
    /// a failed status all return an error: a partly homed arena is not a homed arena.
    pub(crate) fn verify(&self) -> Result<Residency, ArenaError> {
        let page = placement::page_size()?;
        let chunk = page.saturating_mul(VERIFY_PAGES).max(page);
        let mut total = Residency::default();
        let mut start = 0;
        while start < self.len {
            let end = (start + chunk).min(self.len);
            let slice = &self.bytes()[start..end];
            let span = [HomeSpan {
                node: self.node,
                len: slice.len(),
            }];
            total.absorb(&placement::verify(slice, &span, 0)?);
            start = end;
        }
        if !fully_placed(self.node, self.len, &total) {
            return Err(ArenaError::NotResident {
                node: self.node,
                bytes: self.len as u64,
                report: total,
            });
        }
        Ok(total)
    }

    #[cfg(target_os = "linux")]
    fn mapped(node: u32, len: usize) -> Result<Self, ArenaError> {
        // SAFETY: a private anonymous mapping of `len` > 0 bytes with no file descriptor;
        // the result is compared against MAP_FAILED before use.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(ArenaError::Map { errno: errno() });
        }
        Ok(Self {
            base: base.cast::<u8>(),
            len,
            node,
        })
    }

    #[cfg(not(target_os = "linux"))]
    fn mapped(_node: u32, _len: usize) -> Result<Self, ArenaError> {
        Err(ArenaError::Unsupported)
    }

    /// Bind every page of the untouched mapping to [`Self::node`], policy only.
    #[cfg(target_os = "linux")]
    fn bind(&mut self) -> Result<(), ArenaError> {
        let node = self.node as usize;
        let mut mask = [0 as libc::c_ulong; NODE_MASK_WORDS];
        mask[node / 64] |= 1 << (node % 64);
        // SAFETY: `base`/`len` describe one live private mapping page aligned by `mmap`,
        // `mask` holds `NODE_MASK_WORDS` live words, and flags 0 set the policy without
        // MPOL_MF_MOVE or MPOL_MF_STRICT, so nothing is migrated and nothing is evicted.
        let result = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                self.base,
                self.len,
                MPOL_BIND,
                mask.as_ptr(),
                NODE_MASK_WORDS * 64,
                0,
            )
        };
        if result != 0 {
            return Err(ArenaError::Bind { errno: errno() });
        }
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    fn bind(&mut self) -> Result<(), ArenaError> {
        Err(ArenaError::Unsupported)
    }

    /// First-touch every page, then copy the segments in.
    ///
    /// SAFETY: the caller must own a mapping of `self.len` bytes that is writable, was just
    /// created by `mmap`, is not protected against writes, and is not borrowed elsewhere.
    unsafe fn fill(&mut self, page: usize, segments: &[(usize, &[u8])]) {
        // One write per page allocates it under the installed policy; the rest of the page
        // stays zero, which is the padding the caller did not fill.
        for offset in (0..self.len).step_by(page) {
            // SAFETY: every touched address is the first byte of a page inside this
            // writable mapping.
            unsafe { self.base.add(offset).write_volatile(0) };
        }
        for &(offset, bytes) in segments {
            if !bytes.is_empty() {
                // SAFETY: `checked_len` proved `offset + bytes.len() <= self.len`, and the
                // two ranges cannot overlap because one is the live caller slice and the
                // other is this private mapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        self.base.add(offset),
                        bytes.len(),
                    )
                };
            }
        }
    }

    /// Drop write access, so no later code can change a copy that callers share.
    #[cfg(target_os = "linux")]
    fn protect(&mut self) -> Result<(), ArenaError> {
        // SAFETY: `base`/`len` describe one live private mapping written by `fill`;
        // read-only protection makes any later write a fault instead of a data race.
        let result =
            unsafe { libc::mprotect(self.base.cast::<libc::c_void>(), self.len, libc::PROT_READ) };
        if result != 0 {
            return Err(ArenaError::Protect { errno: errno() });
        }
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    fn protect(&mut self) -> Result<(), ArenaError> {
        Err(ArenaError::Unsupported)
    }

    /// Map and copy without the policy: the contents fixture, on a host that refuses one.
    ///
    /// Nothing in this constructor claims placement, and [`Self::verify`] will reject it
    /// unless the pages happen to be on `node`.
    #[cfg(test)]
    pub(super) fn copied_without_policy(
        node: u32,
        len: usize,
        segments: &[(usize, &[u8])],
    ) -> Result<Self, ArenaError> {
        let (len, page) = checked_len(node, len, segments)?;
        let mut arena = Self::mapped(node, len)?;
        // SAFETY: just created by `mmap` with write access, and not yet protected.
        unsafe { arena.fill(page, segments) };
        arena.protect()?;
        Ok(arena)
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: this mapping came from `mmap` with exactly this length and is released
        // once, here; no borrow of its bytes can outlive `self`.
        unsafe { libc::munmap(self.base.cast::<libc::c_void>(), self.len) };
    }
}

/// The page-rounded mapping length and the page size, after checking the caller's ranges.
///
/// Validation runs before any mapping, so a bad request costs no memory and no syscall.
fn checked_len(
    node: u32,
    len: usize,
    segments: &[(usize, &[u8])],
) -> Result<(usize, usize), ArenaError> {
    if node as usize >= NODE_MASK_WORDS * 64 {
        return Err(ArenaError::NodeOutOfRange { node });
    }
    if len == 0 {
        return Err(ArenaError::Length { len });
    }
    let page = placement::page_size()?;
    let len = len
        .div_ceil(page)
        .checked_mul(page)
        .ok_or(ArenaError::Length { len })?;
    let mut previous_end = 0;
    for (index, &(offset, bytes)) in segments.iter().enumerate() {
        let end = offset
            .checked_add(bytes.len())
            .ok_or(ArenaError::SegmentOutOfBounds {
                index,
                end: usize::MAX,
                len,
            })?;
        if end > len {
            return Err(ArenaError::SegmentOutOfBounds { index, end, len });
        }
        if offset < previous_end {
            return Err(ArenaError::SegmentsOverlap {
                index,
                start: offset,
                previous_end,
            });
        }
        previous_end = end;
    }
    Ok((len, page))
}

/// Every sampled byte is resident on `node`, and the sample covered the whole arena.
fn fully_placed(node: u32, len: usize, report: &Residency) -> bool {
    !report.bounded
        && report.bytes == len as u64
        && report.homed_bytes == report.bytes
        && report.misplaced_bytes == 0
        && report.absent_bytes == 0
        && report.error_bytes == 0
        && report.shared_bytes == 0
        && report.by_node.len() == 1
        && report.by_node.contains_key(&node)
}

impl Residency {
    /// Add one batch's report to a running total.
    fn absorb(&mut self, part: &Self) {
        self.pages += part.pages;
        self.bytes += part.bytes;
        self.homed_bytes += part.homed_bytes;
        self.misplaced_bytes += part.misplaced_bytes;
        self.absent_bytes += part.absent_bytes;
        self.error_bytes += part.error_bytes;
        self.shared_bytes += part.shared_bytes;
        self.bounded |= part.bounded;
        self.first_error = self.first_error.or(part.first_error);
        for (&node, &bytes) in &part.by_node {
            *self.by_node.entry(node).or_default() += bytes;
        }
    }
}

#[cfg(target_os = "linux")]
fn errno() -> i32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn page() -> usize {
        placement::page_size().unwrap_or(4096)
    }

    /// A refusal this host may legitimately make: seccomp and a restricted cpuset both
    /// surface this way, and neither is evidence that the arena is homed.
    #[cfg(target_os = "linux")]
    fn is_refusal(errno: i32) -> bool {
        [libc::EPERM, libc::EACCES, libc::ENOSYS, libc::EINVAL].contains(&errno)
    }

    #[test]
    fn an_out_of_range_node_empty_length_or_overrunning_segment_is_rejected() {
        let page = page();
        assert_eq!(
            checked_len(NODE_MASK_WORDS as u32 * 64, page, &[]),
            Err(ArenaError::NodeOutOfRange {
                node: NODE_MASK_WORDS as u32 * 64
            })
        );
        assert_eq!(
            checked_len(0, 0, &[]),
            Err(ArenaError::Length { len: 0 }),
            "an empty budget allocates nothing"
        );
        assert_eq!(
            checked_len(0, usize::MAX, &[]),
            Err(ArenaError::Length { len: usize::MAX }),
            "a budget that cannot round up to whole pages allocates nothing"
        );
        // The last page is padding, so a segment may end exactly at the rounded length.
        assert_eq!(
            checked_len(0, page + 1, &[(1, &[0u8; 8])]),
            Ok((2 * page, page))
        );
        assert_eq!(
            checked_len(0, page, &[(page - 4, &[0u8; 8])]),
            Err(ArenaError::SegmentOutOfBounds {
                index: 0,
                end: page + 4,
                len: page
            })
        );
        assert_eq!(
            checked_len(0, page, &[(usize::MAX - 1, &[0u8; 8])]),
            Err(ArenaError::SegmentOutOfBounds {
                index: 0,
                end: usize::MAX,
                len: page
            })
        );
    }

    #[test]
    fn overlapping_duplicate_and_unordered_segments_are_rejected() {
        let page = page();
        let four = [0u8; 4];
        // Each segment must start at or after the end of the previous one.
        for (segments, start, previous_end) in [
            ([(0, &four[..]), (2, &four[..])], 2, 4),
            ([(0, &four[..]), (0, &four[..])], 0, 4),
            ([(8, &four[..]), (0, &four[..])], 0, 12),
        ] {
            assert_eq!(
                checked_len(0, page, &segments),
                Err(ArenaError::SegmentsOverlap {
                    index: 1,
                    start,
                    previous_end,
                })
            );
        }
        // Gaps are allowed: they are the zero padding, not an error.
        assert!(checked_len(0, page, &[(0, &four[..]), (page - 4, &four[..])]).is_ok());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_copied_arena_holds_the_exact_segments_and_zeroes_every_gap_and_page_tail() {
        let page = page();
        let first = vec![0x11u8; 96];
        let second = vec![0x22u8; 2 * page];
        let arena =
            Arena::copied_without_policy(0, 3 * page + 100, &[(3, &first), (page, &second)])
                .unwrap();
        assert_eq!(arena.len(), 4 * page);
        assert_eq!(arena.node(), 0);
        let bytes = arena.bytes();
        assert_eq!(bytes.len(), 4 * page);
        assert!(
            bytes[..3].iter().all(|&byte| byte == 0),
            "the head stays zero"
        );
        assert_eq!(&bytes[3..3 + first.len()], &first[..]);
        assert!(
            bytes[3 + first.len()..page].iter().all(|&byte| byte == 0),
            "the gap before the next segment stays zero"
        );
        assert_eq!(&bytes[page..page + second.len()], &second[..]);
        assert!(
            bytes[page + second.len()..].iter().all(|&byte| byte == 0),
            "the padding up to the page boundary stays zero"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_shared_arena_can_be_read_from_several_threads() {
        let payload = (0..=255u8).collect::<Vec<_>>();
        let arena =
            Arc::new(Arena::copied_without_policy(0, payload.len(), &[(0, &payload)]).unwrap());
        let readers = (0..4)
            .map(|_| {
                let arena = Arc::clone(&arena);
                std::thread::spawn(move || {
                    arena.bytes().iter().map(|&byte| byte as u64).sum::<u64>()
                })
            })
            .collect::<Vec<_>>();
        let expected = payload.iter().map(|&byte| byte as u64).sum::<u64>();
        for reader in readers {
            assert_eq!(reader.join().unwrap(), expected);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_bound_arena_is_fully_homed_or_construction_reports_the_refusal() {
        let page = page();
        let len = (VERIFY_PAGES + 1) * page;
        let head = [0x33u8; 64];
        let tail = [0x44u8; 128];
        let segments = [(0, &head[..]), (len - tail.len(), &tail[..])];
        match Arena::copy(0, len, &segments) {
            Ok(arena) => {
                assert_eq!(arena.node(), 0);
                assert_eq!(arena.bytes().len(), len);
                assert_eq!(&arena.bytes()[..head.len()], &head[..]);
                assert_eq!(&arena.bytes()[len - tail.len()..], &tail[..]);
                // More pages than one query batch, so this also covers the chunked walk.
                let report = arena.verify().expect("a constructed arena is resident");
                assert_eq!(report.bytes, len as u64);
                assert_eq!(report.homed_bytes, report.bytes);
                assert_eq!(report.pages, len / page);
                assert!(!report.bounded);
                assert_eq!(report.by_node.get(&0), Some(&report.bytes));
            }
            // This host may refuse the policy or the query. That is a recorded refusal, and
            // no arena was published for it.
            Err(ArenaError::Bind { errno }) => assert!(is_refusal(errno), "errno {errno}"),
            Err(ArenaError::Query(err)) => assert!(
                matches!(err, PlacementError::Denied { errno } if is_refusal(errno)),
                "unexpected query error: {err}"
            ),
            Err(other) => panic!("unexpected arena error: {other}"),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_page_on_another_node_makes_verification_fail_closed() {
        let page = page();
        let payload = [0x55u8; 32];
        let mut arena = Arena::copied_without_policy(0, 2 * page, &[(0, &payload)]).unwrap();
        // Node `NODE_MASK_WORDS * 64 - 1` is not a node any mapping of this process can be
        // resident on, so the claim is wrong whatever the host's real topology is.
        let wrong = NODE_MASK_WORDS as u32 * 64 - 1;
        arena.node = wrong;
        match arena.verify() {
            Err(ArenaError::NotResident {
                node,
                bytes,
                report,
            }) => {
                assert_eq!(node, wrong);
                assert_eq!(bytes, 2 * page as u64);
                assert_eq!(
                    report.bytes,
                    report.homed_bytes
                        + report.misplaced_bytes
                        + report.absent_bytes
                        + report.error_bytes
                        + report.shared_bytes
                );
                assert_eq!(report.homed_bytes, 0);
            }
            // Without a page query there is nothing to check; fail closed either way.
            Err(ArenaError::Query(err)) => assert!(
                matches!(err, PlacementError::Denied { errno } if is_refusal(errno)),
                "unexpected query error: {err}"
            ),
            Ok(report) => panic!("claimed residency {report:?} on a node it cannot be on"),
            Err(other) => panic!("unexpected arena error: {other}"),
        }
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn a_platform_without_node_local_memory_refuses_to_build_an_arena() {
        assert_eq!(
            Arena::copy(0, page(), &[(0, &[0u8; 4])]).map(|_| ()),
            Err(ArenaError::Unsupported)
        );
    }
}
