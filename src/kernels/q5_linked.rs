//! Common routed-down Q5_0 offer; the worker proof and AVX2 executor are test-only.

use crate::manifest::DType;
use std::{fmt, marker::PhantomData};

const WIDTH: usize = 640;
const ROWS: usize = 2560;
const BLOCK_BYTES: usize = 22;
const ROW_BYTES: usize = WIDTH / 32 * BLOCK_BYTES;
const PLANE_BYTES: usize = ROWS * ROW_BYTES;
// Finite FP16 scale < 2^16 and code magnitude <= 16 bound weights by 2^20.
// This input bound keeps products and all 640 ordered additions far from overflow.
#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
const MAX_INPUT: f32 = 1_048_576.0;

/// A checked contiguous plane. The caller still owns tensor and plane identity.
pub(crate) struct PackedQ5Plane<'a> {
    #[cfg_attr(not(all(test, target_arch = "x86_64", target_os = "linux")), allow(dead_code))]
    packed: &'a [u8],
}

impl<'a> PackedQ5Plane<'a> {
    pub(crate) fn checked(
        dtype: DType,
        width: usize,
        rows: usize,
        row_bytes: usize,
        packed: &'a [u8],
    ) -> Option<Self> {
        (dtype == DType::Q5_0
            && width == WIDTH
            && rows == ROWS
            && row_bytes == ROW_BYTES
            && packed.len() == PLANE_BYTES)
            .then_some(Self { packed })
    }
}

pub(crate) struct WorkerProof {
    #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
    cpu: usize,
    #[cfg(not(all(test, target_arch = "x86_64", target_os = "linux")))]
    unavailable: std::convert::Infallible,
    _local: PhantomData<*mut ()>,
}

pub(crate) struct Q5DownPolicy<'a> {
    proof: Option<&'a WorkerProof>,
    mask_avx2: bool,
    #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
    ordered_fixture: bool,
}

impl<'a> Q5DownPolicy<'a> {
    pub(crate) fn portable() -> Self {
        Self {
            proof: None,
            mask_avx2: false,
            #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
            ordered_fixture: false,
        }
    }

    /// Keep the linked/raw witness on its original row-order oracle; the
    /// ordinary policy exercises the production prepared projection instead.
    #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
    pub(crate) fn for_fixture(proof: Option<&'a WorkerProof>, mask_avx2: bool) -> Self {
        Self {
            proof,
            mask_avx2,
            ordered_fixture: true,
        }
    }

    #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
    pub(crate) fn ordered_fixture(&self) -> bool {
        self.ordered_fixture
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(all(test, target_arch = "x86_64", target_os = "linux")), allow(dead_code))]
pub(crate) enum PreTouchReason {
    NoProof,
    Masked,
    InvalidView,
    InvalidDomain,
    WorkerInvalid,
}

#[cfg_attr(not(all(test, target_arch = "x86_64", target_os = "linux")), allow(dead_code))]
pub(crate) enum Q5DownOutcome {
    Declined(PreTouchReason),
    Completed { output: Vec<f32>, leaf_rows: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(all(test, target_arch = "x86_64", target_os = "linux")), allow(dead_code))]
pub(crate) enum Q5DownError {
    OutputAllocation,
}

impl fmt::Display for Q5DownError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutputAllocation => f.write_str("cannot reserve the private Q5_0 down result"),
        }
    }
}

/// Observe the thread that will actually run the synchronous down projection.
///
/// # Safety
/// The fixture owner must hold the calling thread on the given permitted
/// singleton CPU from this observation until the closure returns. In particular,
/// no caller or other thread may change that affinity during the closure.
#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
pub(crate) unsafe fn with_held_worker<R>(
    cpu: usize,
    f: impl for<'p> FnOnce(Option<&'p WorkerProof>) -> R,
) -> R {
    let proof = x86::eligible(cpu).then_some(WorkerProof {
        cpu,
        _local: PhantomData,
    });
    f(proof.as_ref())
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Q5ExecutionCounts {
    pub(crate) offer_entries: usize,
    pub(crate) executor_entries: usize,
    pub(crate) leaf_entries: usize,
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
std::thread_local! {
    static COUNTS: std::cell::Cell<Q5ExecutionCounts> = const {
        std::cell::Cell::new(Q5ExecutionCounts {
            offer_entries: 0,
            executor_entries: 0,
            leaf_entries: 0,
        })
    };
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
pub(crate) fn q5_execution_counts() -> Q5ExecutionCounts {
    COUNTS.with(std::cell::Cell::get)
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
fn count_entry(field: impl FnOnce(&mut Q5ExecutionCounts) -> &mut usize) {
    COUNTS.with(|counts| {
        let mut updated = counts.get();
        let entries = field(&mut updated);
        *entries += 1;
        counts.set(updated);
    });
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
fn exact_domain(plane: &PackedQ5Plane<'_>, input: &[f32; WIDTH]) -> bool {
    input.iter().all(|x| x.abs() <= MAX_INPUT)
        && plane
            .packed
            .chunks_exact(BLOCK_BYTES)
            .all(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 != 0x7c00)
}

/// Raw, nonfused ordered F32 on one ready routed-down input. The mask only
/// subtracts from a live, held worker proof. Only a pre-touch decline may fall
/// through to the caller's original scalar operation.
pub(crate) fn offer_q5_down(
    plane: Option<PackedQ5Plane<'_>>,
    input: &[f32],
    policy: &Q5DownPolicy<'_>,
) -> Result<Q5DownOutcome, Q5DownError> {
    use PreTouchReason::*;
    use Q5DownOutcome::Declined;

    #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
    count_entry(|c| &mut c.offer_entries);

    if policy.mask_avx2 {
        return Ok(Declined(Masked));
    }
    let Some(proof) = policy.proof else {
        return Ok(Declined(NoProof));
    };

    #[cfg(not(all(test, target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (plane, input);
        match proof.unavailable {}
    }
    #[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
    {
        let Some(plane) = plane else {
            return Ok(Declined(InvalidView));
        };
        let Ok(input) = <&[f32; WIDTH]>::try_from(input) else {
            return Ok(Declined(InvalidDomain));
        };
        if !exact_domain(&plane, input) {
            return Ok(Declined(InvalidDomain));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(ROWS)
            .map_err(|_| Q5DownError::OutputAllocation)?;
        if !x86::eligible(proof.cpu) {
            return Ok(Declined(WorkerInvalid));
        }
        // Safety: this exact plane and input passed the extent/domain checks.
        // The recheck above and the held-worker contract cover the synchronous
        // call, and the only output allocation is private and fully reserved.
        let leaf_rows = unsafe { x86::execute(&plane, input, &mut output) };
        Ok(Q5DownOutcome::Completed { output, leaf_rows })
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod x86 {
    use super::{BLOCK_BYTES, PackedQ5Plane, ROW_BYTES, ROWS, WIDTH, count_entry, q5_execution_counts};
    use crate::kernels::half;
    use std::arch::{asm, x86_64::*};
    use std::mem::{size_of, zeroed};

    pub(super) fn singleton_cpu() -> Option<usize> {
        // Safety: an all-zero cpu_set_t is empty. The pointer and size describe
        // that entire initialized C object.
        let mut set: libc::cpu_set_t = unsafe { zeroed() };
        if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) } != 0 {
            return None;
        }
        // Safety: C initialized the returned set and sched_getcpu takes no arguments.
        if unsafe { libc::CPU_COUNT(&set) } != 1 {
            return None;
        }
        let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).ok()?;
        if cpu >= libc::CPU_SETSIZE as usize {
            return None;
        }
        // Safety: cpu is a checked index into the initialized set.
        unsafe { libc::CPU_ISSET(cpu, &set) }.then_some(cpu)
    }

    pub(super) fn eligible(cpu: usize) -> bool {
        if singleton_cpu() != Some(cpu) || __cpuid(0).eax < 7 {
            return false;
        }
        let avx_os = (1 << 26) | (1 << 27) | (1 << 28); // XSAVE, OSXSAVE, AVX
        if __cpuid(1).ecx & avx_os != avx_os || __cpuid_count(7, 0).ebx & (1 << 5) == 0 {
            return false;
        }
        // Safety: XSAVE and OSXSAVE were just observed; XCR0 is index zero.
        if unsafe { _xgetbv(0) } & 0x6 != 0x6 {
            return false;
        }

        let mut mxcsr = 0_u32;
        // Safety: SSE is baseline on x86-64; stmxcsr writes only this u32.
        unsafe {
            asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut mxcsr, options(nostack, preserves_flags));
        }
        // RN, exception masks set, FTZ/DAZ disabled; ignore sticky flags.
        mxcsr & 0xffc0 == 0x1f80 && singleton_cpu() == Some(cpu)
    }

    /// Safety: the caller checked the exact plane/input, reserved ROWS in a
    /// private empty output, and rechecked the held worker immediately before
    /// entry. There is no refusal or alternate route once this executor enters.
    #[inline(never)]
    pub(super) unsafe fn execute(
        plane: &PackedQ5Plane<'_>,
        input: &[f32; WIDTH],
        output: &mut Vec<f32>,
    ) -> usize {
        count_entry(|c| &mut c.executor_entries);
        let before = q5_execution_counts().leaf_entries;
        debug_assert!(output.is_empty() && output.capacity() >= ROWS);
        for row in plane.packed.chunks_exact(ROW_BYTES) {
            let row = row.try_into().expect("checked Q5 row extent");
            // Safety: the caller's checked view and held proof cover each row.
            output.push(unsafe { dot_avx2_ordered(row, input) });
        }
        q5_execution_counts().leaf_entries - before
    }

    // Arithmetic adapted from the audited R1 v2 exact ordered AVX2 leaf. Keep
    // each f32 product separate and the subsequent scalar adds in lane order.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_avx2_ordered(
        packed: &[u8; ROW_BYTES],
        input: &[f32; WIDTH],
    ) -> f32 {
        count_entry(|c| &mut c.leaf_entries);
        let mut acc = 0.0f32;
        for (block, x) in packed.chunks_exact(BLOCK_BYTES).zip(input.chunks_exact(32)) {
            let d = _mm256_set1_ps(half(block));
            let high = _mm256_set1_epi32(i32::from_le_bytes(block[2..6].try_into().unwrap()));
            // Safety: [6,22) is exactly 16 bytes within the current block.
            let qs = unsafe { _mm_loadu_si128(block.as_ptr().add(6).cast()) };
            for half_index in 0..2 {
                for group in 0..2 {
                    let bytes = if group == 0 {
                        qs
                    } else {
                        _mm_srli_si128::<8>(qs)
                    };
                    let lanes = _mm256_cvtepu8_epi32(bytes);
                    let nibbles = if half_index == 0 {
                        lanes
                    } else {
                        _mm256_srli_epi32::<4>(lanes)
                    };
                    let lo = _mm256_and_si256(nibbles, _mm256_set1_epi32(15));
                    let i = (16 * half_index + 8 * group) as i32;
                    let shifts = _mm256_add_epi32(
                        _mm256_set1_epi32(i),
                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    );
                    let hi =
                        _mm256_and_si256(_mm256_srlv_epi32(high, shifts), _mm256_set1_epi32(1));
                    let code = _mm256_sub_epi32(
                        _mm256_or_si256(lo, _mm256_slli_epi32::<4>(hi)),
                        _mm256_set1_epi32(16),
                    );
                    let weights = _mm256_mul_ps(_mm256_cvtepi32_ps(code), d);
                    // Safety: starts are 0/8/16/24 in a complete activation block.
                    let activation = unsafe { _mm256_loadu_ps(x.as_ptr().add(i as usize)) };
                    let mut products = [0.0f32; 8];
                    // Safety: products holds eight f32s; storeu permits unaligned storage.
                    unsafe {
                        _mm256_storeu_ps(products.as_mut_ptr(), _mm256_mul_ps(weights, activation));
                    }
                    for product in products {
                        acc += product;
                    }
                }
            }
        }
        acc
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
#[test]
#[ignore = "requires externally held eligible singleton worker"]
fn q5_linked_admission_leaves_output_private() {
    use PreTouchReason::*;
    use Q5DownOutcome::*;

    let mut packed = vec![0_u8; PLANE_BYTES];
    let mut input = [1.0; WIDTH];
    fn view(bytes: &[u8]) -> Option<PackedQ5Plane<'_>> {
        PackedQ5Plane::checked(DType::Q5_0, WIDTH, ROWS, ROW_BYTES, bytes)
    }

    fn decline(
        plane: Option<PackedQ5Plane<'_>>,
        input: &[f32],
        policy: &Q5DownPolicy<'_>,
        reason: PreTouchReason,
    ) {
        let before = q5_execution_counts();
        assert!(matches!(
            offer_q5_down(plane, input, policy),
            Ok(Declined(got)) if got == reason
        ));
        let after = q5_execution_counts();
        assert_eq!(after.offer_entries - before.offer_entries, 1);
        assert_eq!(after.executor_entries, before.executor_entries);
        assert_eq!(after.leaf_entries, before.leaf_entries);
    }

    assert!(view(&packed[..PLANE_BYTES - 1]).is_none());
    assert!(PackedQ5Plane::checked(DType::Q8_0, WIDTH, ROWS, ROW_BYTES, &packed).is_none());
    assert!(PackedQ5Plane::checked(DType::Q5_0, WIDTH, ROWS, ROW_BYTES + 1, &packed).is_none());

    let cpu = x86::singleton_cpu().expect("pin the focused process to one CPU through both arms");
    // Safety: the focused runner holds this permitted singleton through the
    // closure; this test never mutates its affinity.
    unsafe {
        with_held_worker(cpu, |proof| {
            let held = proof.expect("focused admission requires actual positive worker proof");
            let permitted = Q5DownPolicy::for_fixture(Some(held), false);
            let before = q5_execution_counts();
            let Completed { output, leaf_rows } =
                offer_q5_down(view(&packed), &input, &permitted).unwrap()
            else {
                panic!("valid focused control must enter the ordered executor");
            };
            assert_eq!((output.len(), leaf_rows), (ROWS, ROWS));
            assert!(output.iter().all(|x| x.to_bits() == 0));
            drop(output);
            let positive = q5_execution_counts();
            let measured = (
                positive.offer_entries - before.offer_entries,
                positive.executor_entries - before.executor_entries,
                positive.leaf_entries - before.leaf_entries,
            );
            assert_eq!(measured, (1, 1, ROWS));
            eprintln!("cpu={cpu} valid plane offer/executor/leaf={measured:?}");

            let masked = Q5DownPolicy::for_fixture(Some(held), true);
            let portable = Q5DownPolicy::portable();
            decline(view(&packed), &input, &masked, Masked);
            decline(view(&packed), &input, &portable, NoProof);
            decline(None, &input, &permitted, InvalidView);
            input[WIDTH - 1] = f32::MAX;
            decline(view(&packed), &input, &permitted, InvalidDomain);
            input[WIDTH - 1] = 1.0;

            // Same checked shape and live proof: only the last scale changes.
            let last = PLANE_BYTES - BLOCK_BYTES;
            packed[last..last + 2].copy_from_slice(&0x7c01_u16.to_le_bytes());
            let before = q5_execution_counts();
            decline(view(&packed), &input, &permitted, InvalidDomain);
            let after = q5_execution_counts();
            eprintln!(
                "cpu={cpu} final-block refusal offer/executor/leaf={:?}",
                (
                    after.offer_entries - before.offer_entries,
                    after.executor_entries - before.executor_entries,
                    after.leaf_entries - before.leaf_entries,
                )
            );
            // Prove the cheap gates also win over this invalid numeric domain.
            decline(view(&packed), &input, &masked, Masked);
            decline(view(&packed), &input, &portable, NoProof);
        });
    }
}
