//! Bounded, read-only verification of where a mapped slice actually lives.
//!
//! The planner states intent; only the kernel says where pages are. This module asks with
//! `move_pages(pid = 0, nodes = NULL)`, which is a query: it neither faults a page in,
//! migrates one, evicts one nor drops a cache. Nothing here changes residency, so it is
//! safe to run against a live shared mapping.
//!
//! A page is the unit of ownership and of attribution, and every page is clipped to the
//! bytes this slice owns, so a tensor that starts or ends inside a page never claims its
//! neighbour's bytes. A page spanned by two different homes cannot be homed for both; it is
//! counted once as shared and claimed by neither.
#![allow(dead_code)] // callers bind this API in their own slice

use core::fmt;
use std::collections::BTreeMap;

/// Contiguous bytes of one mapped slice, in caller order, with one intended home.
///
/// `node` is the Linux node ID; mapping a plan's node index to it belongs to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HomeSpan {
    pub node: u32,
    pub len: usize,
}

/// What the kernel reports for a bounded sample of the slice's pages.
///
/// Every byte of the sample lands in exactly one of `homed`, `misplaced`, `absent`,
/// `error` or `shared`, so the five always sum to `bytes`. `by_node` instead records the
/// actual node of every resident sampled page, whatever category it fell in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Residency {
    /// Pages in the sample.
    pub pages: usize,
    /// Bytes of this slice covered by the sampled pages.
    pub bytes: u64,
    /// Pages resident on their intended home.
    pub homed_bytes: u64,
    /// Pages resident on a different node.
    pub misplaced_bytes: u64,
    /// Pages with no residency yet (`-ENOENT`): expected for a cold file mapping.
    pub absent_bytes: u64,
    /// Pages whose status was some other errno.
    pub error_bytes: u64,
    /// Pages spanned by two or more homes; no single home can claim them.
    pub shared_bytes: u64,
    /// The sample is smaller than the slice.
    pub bounded: bool,
    /// Actual node to bytes, for every sampled page the kernel reported as resident.
    pub by_node: BTreeMap<u32, u64>,
    /// First errno other than `-ENOENT` seen in the sample; absent pages are reported apart.
    pub first_error: Option<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlacementError {
    /// No bytes to verify; an empty slice needs no syscall.
    Empty,
    /// Span lengths do not describe exactly this slice.
    SpanLength { expected: usize, actual: usize },
    /// The platform has no NUMA page query.
    Unsupported,
    /// The kernel refused the query itself (`EPERM`, `EACCES`, `ENOSYS`, ...). Fail closed:
    /// a refusal is not evidence that the pages are homed, nor that they are not.
    Denied { errno: i32 },
    /// The query failed for another reason, so no residency can be reported.
    Query { errno: i32 },
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("nothing to verify"),
            Self::SpanLength { expected, actual } => write!(
                f,
                "home spans cover {actual} bytes but the mapped slice has {expected}"
            ),
            Self::Unsupported => f.write_str("NUMA page query is unavailable on this platform"),
            Self::Denied { errno } => write!(f, "NUMA page query was denied: errno {errno}"),
            Self::Query { errno } => write!(f, "NUMA page query failed: errno {errno}"),
        }
    }
}

impl std::error::Error for PlacementError {}

/// Measure one mapped slice against its intended homes.
///
/// `max_pages` bounds the sample; `0` queries every page. A bounded sample walks the slice
/// at an even stride, so it covers the whole range instead of only the first pages.
pub(crate) fn verify(
    slice: &[u8],
    spans: &[HomeSpan],
    max_pages: usize,
) -> Result<Residency, PlacementError> {
    let page = page_size()?;
    verify_on(slice, spans, max_pages, page, query_nodes)
}

/// The system page size, also used by the planner for its row cuts.
pub(crate) fn page_size() -> Result<usize, PlacementError> {
    // SAFETY: `sysconf` with `_SC_PAGESIZE` has no preconditions and no side effects.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size <= 0 || !(size as usize).is_power_of_two() {
        return Err(PlacementError::Unsupported);
    }
    Ok(size as usize)
}

/// Verification core with the page query injected, so classification is testable without a
/// NUMA host and so the syscall sits in exactly one place.
fn verify_on(
    slice: &[u8],
    spans: &[HomeSpan],
    max_pages: usize,
    page: usize,
    query: impl FnOnce(&[usize]) -> Result<Vec<i32>, PlacementError>,
) -> Result<Residency, PlacementError> {
    let covered = spans
        .iter()
        .try_fold(0usize, |sum, span| sum.checked_add(span.len));
    if covered != Some(slice.len()) {
        return Err(PlacementError::SpanLength {
            expected: slice.len(),
            actual: covered.unwrap_or(spans.len()),
        });
    }
    if slice.is_empty() {
        return Err(PlacementError::Empty);
    }
    let base = slice.as_ptr() as usize;
    let end = base.checked_add(slice.len()).ok_or(PlacementError::Empty)?;
    let first = base & !(page - 1);
    let pages = end.div_ceil(page) - first / page;
    let stride = if max_pages == 0 {
        1
    } else {
        pages.div_ceil(max_pages)
    };
    let sample: Vec<usize> = (0..pages).step_by(stride).collect();

    let addresses: Vec<usize> = sample.iter().map(|&i| first + i * page).collect();
    let statuses = query(&addresses)?;
    if statuses.len() != addresses.len() {
        return Err(PlacementError::Query {
            errno: libc::EINVAL,
        });
    }

    let mut report = Residency {
        bounded: sample.len() < pages,
        ..Residency::default()
    };
    let mut bounds = Vec::with_capacity(spans.len() + 1);
    bounds.push(0usize);
    for span in spans {
        bounds.push(bounds[bounds.len() - 1] + span.len);
    }
    for (&index, &status) in sample.iter().zip(&statuses) {
        let start = (first + index * page).max(base);
        let clip = (first + (index + 1) * page).min(end) - start;
        let (low, high) = (start - base, start - base + clip);
        let mut home = None;
        let mut shared = false;
        for (span, window) in spans.iter().zip(bounds.windows(2)) {
            if window[0] >= high || window[1] <= low {
                continue;
            }
            if home.is_some_and(|node| node != span.node) {
                shared = true;
            }
            home = home.or(Some(span.node));
        }
        let bytes = clip as u64;
        report.pages += 1;
        report.bytes += bytes;
        if status >= 0 {
            *report.by_node.entry(status as u32).or_default() += bytes;
        }
        // A page owned by two homes can never be homed for both, whatever its residency.
        if shared {
            report.shared_bytes += bytes;
        } else if status >= 0 {
            if Some(status as u32) == home {
                report.homed_bytes += bytes;
            } else {
                report.misplaced_bytes += bytes;
            }
        } else if status == -libc::ENOENT {
            report.absent_bytes += bytes;
        } else {
            report.error_bytes += bytes;
            report.first_error.get_or_insert(status);
        }
    }
    debug_assert_eq!(
        report.bytes,
        report.homed_bytes
            + report.misplaced_bytes
            + report.absent_bytes
            + report.error_bytes
            + report.shared_bytes
    );
    Ok(report)
}

/// Query one node per page. `nodes` is null and no flag is set, so this is the query form of
/// `move_pages`: the kernel reports current placement and performs no migration.
#[cfg(target_os = "linux")]
fn query_nodes(addresses: &[usize]) -> Result<Vec<i32>, PlacementError> {
    let mut pointers: Vec<*mut libc::c_void> = addresses
        .iter()
        .map(|&address| address as *mut libc::c_void)
        .collect();
    let mut status = vec![0i32; pointers.len()];
    // SAFETY: `pointers` and `status` are live arrays of the length passed, both writable for
    // that length, and `nodes` is null, which asks for a status-only query.
    let result = unsafe {
        libc::syscall(
            libc::SYS_move_pages,
            0 as libc::pid_t,
            pointers.len() as libc::c_ulong,
            pointers.as_mut_ptr(),
            core::ptr::null_mut::<libc::c_int>(),
            status.as_mut_ptr(),
            0 as libc::c_int,
        )
    };
    if result < 0 {
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        return Err(match errno {
            libc::EPERM | libc::EACCES | libc::ENOSYS => PlacementError::Denied { errno },
            _ => PlacementError::Query { errno },
        });
    }
    Ok(status)
}

#[cfg(not(target_os = "linux"))]
fn query_nodes(_addresses: &[usize]) -> Result<Vec<i32>, PlacementError> {
    Err(PlacementError::Unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page() -> usize {
        page_size().unwrap_or(4096)
    }

    /// A buffer with a page-aligned interior slice, so page arithmetic is exact.
    fn aligned(len_pages: usize) -> (Vec<u8>, usize) {
        let page = page();
        let extra = page;
        let buffer = vec![0u8; len_pages * page + extra];
        let misaligned = buffer.as_ptr() as usize % page;
        (buffer, (page - misaligned) % page)
    }

    fn sample(slice: &[u8], spans: &[HomeSpan], nodes: &[i32]) -> Residency {
        let page = page();
        let statuses = nodes.to_vec();
        verify_on(slice, spans, 0, page, move |_| Ok(statuses)).unwrap()
    }

    #[test]
    fn an_unaligned_slice_owns_only_its_own_bytes_of_each_edge_page() {
        let page = page();
        let (buffer, offset) = aligned(4);
        let slice = &buffer[offset + 100..offset + 100 + 2 * page + 30];
        let spans = [HomeSpan {
            node: 0,
            len: slice.len(),
        }];
        let report = sample(slice, &spans, &[0, 0, 0]);
        assert_eq!(report.pages, 3);
        assert_eq!(report.bytes, slice.len() as u64);
        assert_eq!(report.homed_bytes, slice.len() as u64);
        assert_eq!(report.misplaced_bytes, 0);
        assert!(!report.bounded);
        assert_eq!(report.by_node.get(&0), Some(&(slice.len() as u64)));
    }

    #[test]
    fn a_page_spanned_by_two_homes_is_shared_and_claimed_by_neither() {
        let page = page();
        let (buffer, offset) = aligned(3);
        let slice = &buffer[offset..offset + 3 * page];
        let spans = [
            HomeSpan {
                node: 0,
                len: page + 10,
            },
            HomeSpan {
                node: 1,
                len: 2 * page - 10,
            },
        ];
        let report = sample(slice, &spans, &[0, 0, 0]);
        assert_eq!(report.pages, 3);
        assert_eq!(report.bytes, 3 * page as u64);
        // The middle page is claimed by neither home; the last page is home 1 but sits on 0.
        assert_eq!(report.shared_bytes, page as u64);
        assert_eq!(report.homed_bytes, page as u64);
        assert_eq!(report.misplaced_bytes, page as u64);
        // Actual residency still names the node the bytes really sit on.
        assert_eq!(report.by_node.get(&0), Some(&(3 * page as u64)));
    }

    #[test]
    fn homed_misplaced_absent_and_failed_pages_are_reported_separately() {
        let page = page();
        let (buffer, offset) = aligned(4);
        let slice = &buffer[offset..offset + 4 * page];
        let spans = [HomeSpan {
            node: 0,
            len: slice.len(),
        }];
        let report = sample(slice, &spans, &[0, -libc::ENOENT, 1, -libc::EACCES]);
        assert_eq!(report.pages, 4);
        assert_eq!(report.homed_bytes, page as u64);
        assert_eq!(report.absent_bytes, page as u64);
        assert_eq!(report.misplaced_bytes, page as u64);
        assert_eq!(report.error_bytes, page as u64);
        assert_eq!(report.shared_bytes, 0);
        assert_eq!(report.first_error, Some(-libc::EACCES));
        assert_eq!(report.by_node.get(&0), Some(&(page as u64)));
        assert_eq!(report.by_node.get(&1), Some(&(page as u64)));
        assert_eq!(report.bytes, 4 * page as u64);
    }

    #[test]
    fn a_bounded_sample_walks_the_whole_slice_and_never_exceeds_its_budget() {
        let page = page();
        let (buffer, offset) = aligned(100);
        let slice = &buffer[offset..offset + 100 * page];
        let spans = [HomeSpan {
            node: 0,
            len: slice.len(),
        }];
        let mut seen = Vec::new();
        let report = verify_on(slice, &spans, 4, page, |addresses| {
            seen.extend_from_slice(addresses);
            Ok(vec![0; addresses.len()])
        })
        .unwrap();
        assert!(report.bounded);
        assert!(report.pages <= 4);
        assert_eq!(seen.len(), report.pages);
        assert!(seen.windows(2).all(|pair| pair[1] - pair[0] >= page));
        assert_eq!(
            report.bytes,
            report.pages as u64 * page as u64,
            "a fully aligned sample counts whole pages"
        );
        assert_eq!(report.homed_bytes, report.bytes);
    }

    #[test]
    fn a_refused_query_fails_closed_and_claims_no_residency() {
        let page = page();
        let (buffer, offset) = aligned(1);
        let slice = &buffer[offset..offset + page];
        let spans = [HomeSpan {
            node: 0,
            len: slice.len(),
        }];
        let denied = verify_on(slice, &spans, 0, page, |_| {
            Err(PlacementError::Denied { errno: libc::EPERM })
        });
        assert_eq!(denied, Err(PlacementError::Denied { errno: libc::EPERM }));
    }

    #[test]
    fn spans_must_describe_exactly_the_slice_and_an_empty_slice_is_free() {
        let page = page();
        let (buffer, offset) = aligned(1);
        let slice = &buffer[offset..offset + page];
        let short = [HomeSpan {
            node: 0,
            len: page / 2,
        }];
        assert_eq!(
            verify_on(slice, &short, 0, page, |_| panic!("no query")),
            Err(PlacementError::SpanLength {
                expected: page,
                actual: page / 2
            })
        );
        assert_eq!(
            verify_on(&slice[..0], &[], 0, page, |_| panic!("no query")),
            Err(PlacementError::Empty)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_live_query_accounts_for_every_sampled_byte_or_reports_the_refusal() {
        let page = page();
        let slice = vec![7u8; 3 * page];
        let spans = [HomeSpan {
            node: 0,
            len: slice.len(),
        }];
        match verify(&slice, &spans, 2) {
            Ok(report) => {
                assert!(report.pages >= 1 && report.pages <= 3);
                assert_eq!(
                    report.bytes,
                    report.homed_bytes
                        + report.misplaced_bytes
                        + report.absent_bytes
                        + report.error_bytes
                        + report.shared_bytes
                );
                assert!(report.by_node.values().sum::<u64>() <= report.bytes);
            }
            // A container may deny the query outright; that is a recorded refusal, not a homing claim.
            Err(PlacementError::Denied { errno }) => {
                assert!([libc::EPERM, libc::EACCES, libc::ENOSYS].contains(&errno));
            }
            Err(other) => panic!("unexpected placement error: {other}"),
        }
    }
}
