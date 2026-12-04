//! Per-card prepared experts: a pinned transfer workspace and two CUDA streams.
//!
//! The private context owns all device allocations and streams. A wave owns
//! disjoint arena ranges and indexed staging until its down readback settles.
//! The host retains the M12b SiLU and Q8 encoding between the two launches.
use super::{
    CUcontext, CUdeviceptr, CUfunction, Driver, PROJECTIONS, allocate, check, expert_mmvq,
    moe_ffn::*, scoped,
};
use crate::manifest::DType;
use std::{ffi::c_void, ptr};

pub(super) const RANKS: usize = 11;
const GATE_ROW: usize = 4 * HIDDEN;
const DOWN_ROW: usize = 4 * WIDTH;
const INPUT_STRIDE: usize = 3072; // Largest approved gate input: 2920 bytes.
const DOWN_INPUT: usize = HIDDEN / 32 * 34;
// Ten routed triples and one shared triple at the largest pinned geometries.
// Include up to 255 alignment bytes for each arena plane.
const WEIGHTS: usize = 10 * (2 * 870400 + 1126400 + 3 * 255) + 2 * 1740800 + 1740800 + 3 * 255;
const PREFILL_ACTIVATIONS: usize = 32;
const PREFILL_DESCRIPTORS: usize = 2 * RANKS * PREFILL_ACTIVATIONS; // v1 grid-y limit
pub(super) const MAX_PREFILL_WIDTH: usize = 512;
const PREFILL_WEIGHTS: usize = 384 << 20;

fn prefill_bands(first: usize, count: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (first..first + count)
        .step_by(PREFILL_DESCRIPTORS)
        .map(move |start| start..(start + PREFILL_DESCRIPTORS).min(first + count))
}

#[test]
fn prefill_descriptor_bands_preserve_offsets() {
    assert!(prefill_bands(13, 0).next().is_none());
    assert_eq!(prefill_bands(13, 704).collect::<Vec<_>>(), vec![13..717]);
    assert_eq!(
        prefill_bands(13, 705).collect::<Vec<_>>(),
        vec![13..717, 717..718],
    );
}

/// Only an explicit prefill image and route use the larger staging window.
#[derive(Clone, Copy)]
struct Layout {
    ranks: usize,
    weights: usize,
    device_down: bool,
}
impl Layout {
    fn down_start(self) -> usize {
        if self.device_down { 2 * self.ranks } else { 0 }
    }

    fn input(self) -> usize {
        self.ranks * (2 + usize::from(self.device_down)) * size_of::<Descriptor>()
    }
    fn output(self) -> usize {
        self.input() + self.ranks * INPUT_STRIDE
    }
    fn bytes(self) -> usize {
        self.output() + self.ranks * DOWN_ROW + usize::from(self.device_down) * size_of::<u32>()
    }

    fn status(self) -> usize {
        self.output() + self.ranks * DOWN_ROW
    }
}
const WRITE_COMBINED: u32 = 4; // CU_MEMHOSTALLOC_WRITECOMBINED

#[repr(C)]
#[derive(Clone, Copy)]
struct Descriptor {
    plane: CUdeviceptr,
    input: CUdeviceptr,
    output: CUdeviceptr,
    kind: u32,
    reserved: u32,
}
const _: () = assert!(size_of::<Descriptor>() == 32 && align_of::<Descriptor>() == 8);

pub(super) struct Job<'a> {
    pub(super) gate: CUdeviceptr,
    pub(super) up: CUdeviceptr,
    pub(super) down: CUdeviceptr,
    pub(super) gate_kind: usize,
    pub(super) down_kind: usize,
    pub(super) down_dtype: DType,
    pub(super) input: &'a [u8],
    pub(super) prepare: fn(DType, &[f32], &[f32]) -> Result<Vec<u8>, String>,
    pub(super) cold: Option<FfnExpert<'a>>,
}

#[test]
fn prefill_cold_continuations_wait_for_the_first_upload() {
    let jobs: Vec<_> = (0..70)
        .map(|i| Job {
            gate: if i < 67 { 10 } else { 20 },
            up: 0,
            down: 0,
            gate_kind: 0,
            down_kind: 0,
            down_dtype: DType::Q8_0,
            input: &[],
            prepare: |_, _, _| unreachable!("descriptor planning only"),
            cold: (i == 0).then_some(FfnExpert {
                gate: &[],
                up: &[],
                down: &[],
            }),
        })
        .collect();
    assert_eq!(
        Batch::groups(true, &jobs),
        vec![(0, 32, true), (32, 32, true), (64, 3, true), (67, 3, false)]
    );
}

/// All slices are from one settled gate wave. Each worker fills only its
/// own complete input strides; the scope joins before the caller can submit DMA.
fn prepare_down_rows(
    gate: &[f32],
    input: &mut [u8],
    jobs: &[Job<'_>],
    workers: usize,
) -> Result<(), String> {
    fn fill(gate: &[f32], input: &mut [u8], jobs: &[Job<'_>]) -> Result<(), String> {
        for ((pair, slot), job) in gate
            .chunks_exact(2 * HIDDEN)
            .zip(input.chunks_exact_mut(INPUT_STRIDE))
            .zip(jobs)
        {
            let q8 = (job.prepare)(job.down_dtype, &pair[..HIDDEN], &pair[HIDDEN..])?;
            if q8.len() != DOWN_INPUT {
                return Err("invalid expert down extent".into());
            }
            slot[..DOWN_INPUT].copy_from_slice(&q8);
        }
        Ok(())
    }
    debug_assert_eq!(gate.len(), jobs.len() * 2 * HIDDEN);
    debug_assert_eq!(input.len(), jobs.len() * INPUT_STRIDE);
    if workers <= 1 || jobs.len() < workers * 32 {
        return fill(gate, input, jobs);
    }
    let rows = jobs.len().div_ceil(workers);
    let mut shards = gate
        .chunks(rows * 2 * HIDDEN)
        .zip(input.chunks_mut(rows * INPUT_STRIDE))
        .zip(jobs.chunks(rows));
    let ((gate, input), jobs) = shards.next().expect("nonempty wave");
    std::thread::scope(|scope| {
        let helpers: Vec<_> = shards
            .map(|((g, i), j)| scope.spawn(move || fill(g, i, j)))
            .collect();
        let mut result = fill(gate, input, jobs);
        for helper in helpers {
            let status = helper
                .join()
                .unwrap_or_else(|_| Err("expert down prep helper panicked".into()));
            if result.is_ok() {
                result = status;
            }
        }
        result
    })
}

#[cfg(test)]
mod down_prep_tests {
    use super::*;
    use std::{
        sync::{Condvar, Mutex},
        time::Duration,
    };

    const PAD: u8 = 0xa5;

    fn wave(rows: usize) -> (Vec<f32>, Vec<Job<'static>>) {
        fn prepare(dtype: DType, gate: &[f32], up: &[f32]) -> Result<Vec<u8>, String> {
            let tag = match dtype {
                DType::Q2_0 => 1u8,
                DType::IQ4NL => 2,
                DType::Q5_0 => 3,
                DType::Q8_0 => 4,
                _ => unreachable!(),
            };
            Ok((0..DOWN_INPUT)
                .map(|i| {
                    (gate[i % HIDDEN] as u8)
                        .wrapping_add((up[i % HIDDEN] as u8).rotate_left(3))
                        .wrapping_add(tag)
                })
                .collect())
        }
        let jobs = (0..rows)
            .map(|row| Job {
                gate: 0,
                up: 0,
                down: 0,
                gate_kind: 0,
                down_kind: 0,
                down_dtype: [DType::Q2_0, DType::IQ4NL, DType::Q5_0, DType::Q8_0][row % 4],
                input: &[],
                prepare,
                cold: None,
            })
            .collect();
        let gate = (0..rows * 2 * HIDDEN)
            .map(|i| ((i * 17 + i / HIDDEN) % 251) as f32)
            .collect();
        (gate, jobs)
    }

    #[test]
    fn matches_serial_bytes_including_padding_and_uneven_tail() {
        for rows in [95, 96, 101] {
            let (gate, jobs) = wave(rows);
            let mut serial = vec![PAD; rows * INPUT_STRIDE];
            let mut parallel = serial.clone();
            prepare_down_rows(&gate, &mut serial, &jobs, 1).unwrap();
            prepare_down_rows(&gate, &mut parallel, &jobs, 3).unwrap();
            assert_eq!(serial, parallel);
            for (i, (slot, job)) in parallel.chunks_exact(INPUT_STRIDE).zip(jobs).enumerate() {
                let start = i * 2 * HIDDEN;
                let expected = (job.prepare)(
                    job.down_dtype,
                    &gate[start..start + HIDDEN],
                    &gate[start + HIDDEN..start + 2 * HIDDEN],
                )
                .unwrap();
                assert_eq!(slot[..DOWN_INPUT], expected);
                assert!(slot[DOWN_INPUT..].iter().all(|&byte| byte == PAD));
            }
        }
    }

    #[test]
    fn fault_joins_the_active_peer_through_its_tail() {
        static PEER: (Mutex<u8>, Condvar) = (Mutex::new(0), Condvar::new());
        fn advance_to(step: u8) {
            *PEER.0.lock().unwrap() = step;
            PEER.1.notify_all();
        }
        fn wait_for(step: u8) {
            let (guard, _) = PEER
                .1
                .wait_timeout_while(PEER.0.lock().unwrap(), Duration::from_secs(5), |n| {
                    *n < step
                })
                .unwrap();
            assert!(*guard >= step, "peer did not reach step {step}");
        }

        let (gate, mut jobs) = wave(101);
        jobs[34].prepare = |_, _, _| {
            wait_for(1); // The other helper is in its first callback.
            let error = Err("fixture failed".into());
            advance_to(2);
            error
        };
        jobs[68].prepare = |_, _, _| {
            advance_to(1);
            wait_for(2);
            Ok(vec![0x5a; DOWN_INPUT])
        };
        jobs[100].prepare = |_, _, _| Ok(vec![0x5b; DOWN_INPUT]);
        let mut input = vec![PAD; jobs.len() * INPUT_STRIDE];
        assert_eq!(
            prepare_down_rows(&gate, &mut input, &jobs, 3).unwrap_err(),
            "fixture failed",
        );
        assert_eq!(
            input[34 * INPUT_STRIDE..35 * INPUT_STRIDE],
            [PAD; INPUT_STRIDE]
        );
        assert_eq!(
            input[68 * INPUT_STRIDE..68 * INPUT_STRIDE + DOWN_INPUT],
            [0x5a; DOWN_INPUT]
        );
        assert_eq!(
            input[100 * INPUT_STRIDE..100 * INPUT_STRIDE + DOWN_INPUT],
            [0x5b; DOWN_INPUT]
        );
    }
}

struct Upload<'a> {
    offset: usize,
    plane: CUdeviceptr,
    up: usize,
    down: usize,
    source: FfnExpert<'a>,
}

/// Owns the immutable inputs to a gate wave while its hit kernel is running.
pub(crate) struct GatePlan<'a> {
    owner: usize,
    ranks: usize,
    hit_rows: usize,
    cold: Vec<Descriptor>,
    uploads: Vec<Upload<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Piece {
    Whole,
    Gate,
    Down,
}

pub(crate) struct PackJob<'b, 'a> {
    target: &'b mut [u8],
    upload: &'b Upload<'a>,
    owner: usize,
    ordinal: usize,
    piece: Piece,
}

pub(crate) struct PackedJob<'b, 'a> {
    bytes: &'b [u8],
    upload: &'b Upload<'a>,
    owner: usize,
    ordinal: usize,
    piece: Piece,
}

impl<'b, 'a> PackJob<'b, 'a> {
    pub(crate) fn is_down(&self) -> bool {
        self.piece == Piece::Down
    }

    pub(crate) fn pack(self) -> PackedJob<'b, 'a> {
        let src = self.upload.source;
        let up = self.upload.up;
        match self.piece {
            Piece::Whole => {
                self.target[..src.gate.len()].copy_from_slice(src.gate);
                self.target[up..up + src.up.len()].copy_from_slice(src.up);
                self.target[self.upload.down..].copy_from_slice(src.down);
            }
            Piece::Gate => {
                self.target[..src.gate.len()].copy_from_slice(src.gate);
                self.target[up..up + src.up.len()].copy_from_slice(src.up);
            }
            Piece::Down => self.target.copy_from_slice(src.down),
        }
        // SAFETY: x86_64 SSE2; publish only after issuing the WC fence.
        unsafe { std::arch::x86_64::_mm_sfence() };
        PackedJob {
            bytes: self.target,
            upload: self.upload,
            owner: self.owner,
            ordinal: self.ordinal,
            piece: self.piece,
        }
    }
}

/// Packs `jobs` with up to `helpers` scoped CPU threads and hands each packed
/// piece to `deliver` on this thread, which owns every CUDA enqueue.
///
/// Every job owns its own slice of the window's staging, so the helpers write
/// disjoint bytes only and never see the context, the arena or a lane. Each
/// piece is published after its own WC fence, and the channel send orders it
/// with the enqueue that copies it. The queue is drained and every helper is
/// joined before this returns, error or not, so no writer outlives the call even
/// when `deliver` stops accepting pieces. `helpers` below two packs in place.
///
/// The stock wave keeps its own inline fan-out: it interleaves two lanes and a
/// peer down poke per piece, which this sink does not model.
pub(crate) fn pack_on_helpers<'b, 'a, F>(
    jobs: Vec<PackJob<'b, 'a>>,
    helpers: usize,
    mut deliver: F,
) -> Result<(), String>
where
    F: FnMut(PackedJob<'b, 'a>) -> Result<(), String>,
{
    if helpers < 2 || jobs.len() < 2 {
        for job in jobs {
            deliver(job.pack())?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let (ready, packed) = std::sync::mpsc::channel();
        let workers = helpers.min(jobs.len());
        let mut work: Vec<Vec<_>> = (0..workers).map(|_| Vec::new()).collect();
        for (index, job) in jobs.into_iter().enumerate() {
            work[index % workers].push(job);
        }
        let spawned: Vec<_> = work
            .into_iter()
            .map(|jobs| {
                let ready = ready.clone();
                scope.spawn(move || {
                    for job in jobs {
                        if ready.send(job.pack()).is_err() {
                            break;
                        }
                    }
                })
            })
            .collect();
        drop(ready);
        let mut failed = None;
        for item in packed {
            if failed.is_none() {
                failed = deliver(item).err();
            }
        }
        for helper in spawned {
            if helper.join().is_err() && failed.is_none() {
                failed = Some("expert host pack panicked".into());
            }
        }
        match failed {
            Some(error) => Err(error),
            None => Ok(()),
        }
    })
}

/// Owner-thread CUDA submission view. Only the CPU PackJob values may be
/// handed to the helper. Each job owns a distinct source range through H2D.
pub(crate) struct CopyLane<'b, 'a> {
    driver: Driver,
    context: CUcontext,
    batch: &'b mut Batch,
    plan: &'b GatePlan<'a>,
    copied: &'b mut u64,
    whole_remaining: Option<usize>,
    gate_missing: u16,
    down_missing: u16,
    down_ready: u16,
    jobs: Vec<Job<'a>>,
}

impl CopyLane<'_, '_> {
    pub(crate) fn close_if_ready(&mut self) -> Result<(), String> {
        if self.whole_remaining.is_some_and(|n| n != 0) || self.gate_missing != 0 {
            return Ok(());
        }
        let driver = self.driver;
        // SAFETY: this private context owns the wave. A down readiness bit is
        // set only when its disjoint slice is fully written and fenced.
        unsafe {
            scoped(&driver, self.context, || {
                if self.batch.phase == Phase::Packed(self.plan.ranks) {
                    self.batch
                        .submit_gate(&driver, self.plan, self.copied, true)?;
                }
                let available = self.down_ready & self.down_missing;
                for (i, upload) in self.plan.uploads.iter().enumerate() {
                    let bit = 1 << i;
                    if available & bit == 0 {
                        continue;
                    }
                    let bytes = upload.source.down.len();
                    check(
                        (driver.memcpy_h_to_d_async)(
                            upload.plane + upload.down as u64,
                            self.batch.weights.add(upload.offset + upload.down).cast(),
                            bytes,
                            self.batch.upload,
                        ),
                        "expert down upload",
                    )?;
                    *self.copied += bytes as u64;
                    self.down_missing &= !bit;
                }
                if available != 0 && self.down_missing == 0 {
                    check(
                        (driver.event_record)(self.batch.down_ready, self.batch.upload),
                        "expert down event",
                    )?;
                    self.batch.down_pending = true;
                }
                Ok(())
            })
        }
    }

    pub(crate) fn push(&mut self, item: PackedJob<'_, '_>) -> Result<(), String> {
        if item.owner != self.plan.owner
            || !self
                .plan
                .uploads
                .get(item.ordinal)
                .is_some_and(|u| std::ptr::eq(u, item.upload))
        {
            return Err("expert upload sent to wrong wave".into());
        }
        let u = item.upload;
        if let Some(remaining) = &mut self.whole_remaining {
            if item.piece != Piece::Whole
                || *remaining == 0
                || item.bytes.len() != u.down + u.source.down.len()
            {
                return Err("unexpected whole expert upload".into());
            }
            // SAFETY: after its WC fence, this disjoint staging slice is
            // immutable until the wave settles, including grouped waves.
            unsafe {
                scoped(&self.driver, self.context, || {
                    check(
                        (self.driver.memcpy_h_to_d_async)(
                            u.plane,
                            item.bytes.as_ptr().cast(),
                            item.bytes.len(),
                            self.batch.upload,
                        ),
                        "expert pipelined upload",
                    )
                })
            }?;
            *self.copied += (u.source.gate.len() + u.source.up.len() + u.source.down.len()) as u64;
            *remaining -= 1;
            return self.close_if_ready();
        }
        let bit = 1 << item.ordinal;
        match item.piece {
            Piece::Whole => return Err("whole expert upload in split wave".into()),
            Piece::Gate => {
                if self.gate_missing & bit == 0 || item.bytes.len() != u.down {
                    return Err("unexpected expert gate piece".into());
                }
                // SAFETY: the context owns this destination. The piece is
                // fenced, and remains immutable through the wave's readback.
                unsafe {
                    scoped(&self.driver, self.context, || {
                        check(
                            (self.driver.memcpy_h_to_d_async)(
                                u.plane,
                                item.bytes.as_ptr().cast(),
                                item.bytes.len(),
                                self.batch.upload,
                            ),
                            "expert pipelined gate upload",
                        )
                    })
                }?;
                *self.copied += (u.source.gate.len() + u.source.up.len()) as u64;
                self.gate_missing &= !bit;
            }
            Piece::Down => {
                if self.down_missing & bit == 0
                    || self.down_ready & bit != 0
                    || item.bytes.len() != u.source.down.len()
                {
                    return Err("unexpected expert down piece".into());
                }
                self.down_ready |= bit;
            }
        }
        self.close_if_ready()
    }

    pub(crate) fn maybe_submit_down(&mut self) -> Result<(), String> {
        if self.whole_remaining.is_some()
            || self.gate_missing != 0
            || self.down_missing != 0
            || self.batch.phase != Phase::Gate(self.plan.ranks)
        {
            return Ok(());
        }
        let driver = self.driver;
        // SAFETY: only this thread submits to the bound context. Both copies
        // have been scheduled and the phase owns the gate-result readback.
        unsafe {
            scoped(&driver, self.context, || {
                let status = (driver.stream_query)(self.batch.compute);
                if status == 600 {
                    return Ok(());
                } // CUDA_ERROR_NOT_READY
                check(status, "expert gate status")?;
                self.batch.submit_down(&driver, &self.jobs)
            })
        }
    }

    pub(crate) fn complete(&self) -> bool {
        self.whole_remaining.is_none_or(|n| n == 0)
            && self.gate_missing == 0
            && self.down_missing == 0
            && (self.batch.phase == Phase::Gate(self.plan.ranks) || self.early_down())
    }

    pub(crate) fn early_down(&self) -> bool {
        self.batch.phase == Phase::Down(self.plan.ranks)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Hits(usize),
    Packed(usize),
    Gate(usize),
    Down(usize),
}

/// Whether a workspace sits at a promotion boundary: every wave has read back,
/// so both streams owe this workspace no work, and no down copy is still in
/// flight on the upload stream.
fn settled(phase: Phase, down_pending: bool) -> bool {
    phase == Phase::Idle && !down_pending
}

#[test]
fn promotion_waits_for_a_settled_workspace() {
    assert!(settled(Phase::Idle, false));
    assert!(!settled(Phase::Idle, true));
    for pending in [
        Phase::Hits(1),
        Phase::Packed(1),
        Phase::Gate(1),
        Phase::Down(1),
    ] {
        assert!(!settled(pending, false));
        assert!(!settled(pending, true));
    }
}

struct DeviceDown {
    prepare: CUfunction,
    status: CUdeviceptr,
}

pub(super) struct Batch {
    device_down: Option<DeviceDown>,
    host: *mut u8,
    weights: *mut u8,
    descriptor: CUdeviceptr,
    input: CUdeviceptr,
    output: CUdeviceptr,
    compute: *mut c_void,
    upload: *mut c_void,
    weights_ready: *mut c_void,
    down_ready: *mut c_void,
    gate: CUfunction,
    down: CUfunction,
    rows_per_block: usize,
    layout: Layout,
    grouped: bool,
    phase: Phase,
    down_pending: bool,
    mmvq: Option<expert_mmvq::Decode>,
}

/// One batch entry, or `None` when the image does not advertise it.
///
/// The caller's current context owns `module`, so a lookup cannot outlive it;
/// a failed lookup changes no context state.
pub(super) fn entry(
    driver: &Driver,
    module: super::CUmodule,
    name: &std::ffi::CStr,
) -> Result<Option<CUfunction>, String> {
    let mut function = ptr::null_mut();
    // SAFETY: the module is live and the result slot is writable.
    let result = unsafe { (driver.module_get_function)(&mut function, module, name.as_ptr()) };
    if result == 500 {
        return Ok(None);
    } // CUDA_ERROR_NOT_FOUND
    check(result, "expert batch entry")?;
    if function.is_null() {
        return Err("null expert batch entry".into());
    }
    Ok(Some(function))
}

/// A gate/down pair the image either serves completely or not at all.
fn pair(
    driver: &Driver,
    module: super::CUmodule,
    gate: &std::ffi::CStr,
    down: &std::ffi::CStr,
) -> Result<Option<(CUfunction, CUfunction)>, String> {
    match (entry(driver, module, gate)?, entry(driver, module, down)?) {
        (Some(gate), Some(down)) => Ok(Some((gate, down))),
        (None, None) => Ok(None),
        _ => Err(format!(
            "incomplete prepared expert image: only one of {} and {}",
            gate.to_string_lossy(),
            down.to_string_lossy()
        )),
    }
}

/// The grouped prefill entries every image serves: the gate the stock grouped
/// wave and the original image keep, the candidate image's IMMA twin, and the
/// down entry both gates read their packed triples through.
const GATE_PREFILL: &std::ffi::CStr = c"daflash_expert_prepared_gate_prefill_v1";
const GATE_PREFILL_IMMA: &std::ffi::CStr = c"daflash_expert_prepared_gate_prefill_imma_v1";
const DOWN_PREFILL: &std::ffi::CStr = c"daflash_expert_prepared_down_prefill_v1";

/// The gate entry a long window launches instead of the stock one it already
/// bound: the candidate image's IMMA entry, when the image advertises it. The
/// stock grouped wave and an original image, which carries neither candidate
/// symbol, keep the stock entry they bound.
fn window_gate(long_window: bool, candidate: Option<CUfunction>) -> Option<CUfunction> {
    if long_window { candidate } else { None }
}

#[test]
fn only_a_long_window_takes_the_candidate_gate() {
    let candidate = ptr::dangling_mut::<c_void>();
    assert_eq!(window_gate(true, Some(candidate)), Some(candidate));
    assert_eq!(window_gate(true, None), None);
    assert_eq!(window_gate(false, Some(candidate)), None);
    assert_eq!(window_gate(false, None), None);
}

/// The stock decode entries and their rows per block: v2 whenever the image
/// carries both of its symbols, else the original v1 pair, else neither.
fn decode_entries(
    driver: &Driver,
    module: super::CUmodule,
) -> Result<Option<(CUfunction, CUfunction, usize)>, String> {
    match pair(
        driver,
        module,
        c"daflash_expert_prepared_gate_batch_v2",
        c"daflash_expert_prepared_down_batch_v2",
    )? {
        Some((gate, down)) => Ok(Some((gate, down, 16))),
        None => Ok(pair(
            driver,
            module,
            c"daflash_expert_prepared_gate_batch_v1",
            c"daflash_expert_prepared_down_batch_v1",
        )?
        .map(|(gate, down)| (gate, down, 4))),
    }
}

/// Pins allocated during an unpublished window admission. When the two
/// allocations succeed, Batch takes them; an incomplete pair stays here.
#[derive(Default)]
pub(super) struct AdmissionPins {
    host: *mut c_void,
    weights: *mut c_void,
}

impl AdmissionPins {
    /// SAFETY: these pins have never been submitted and this context owns them.
    pub(super) unsafe fn release(&mut self, driver: &Driver) -> Result<(), String> {
        let mut result = Ok(());
        for pin in [&mut self.weights, &mut self.host] {
            if !pin.is_null() {
                result = result.and(check(
                    unsafe { (driver.mem_free_host)(*pin) },
                    "free partial prefill pin",
                ));
                *pin = ptr::null_mut();
            }
        }
        result
    }
}

impl Batch {
    /// SAFETY: the current private context owns `module` and every object
    /// created here. An allocation failure retires it without publishing a wave.
    pub(super) unsafe fn open(
        driver: &Driver,
        module: super::CUmodule,
        prefill_width: Option<usize>,
    ) -> Result<Option<Self>, String> {
        if prefill_width.is_some_and(|width| !(2..=MAX_PREFILL_WIDTH).contains(&width)) {
            return Err("invalid expert prefill workspace width".into());
        }
        // SAFETY: the caller's context owns `module`; a failure retires it.
        unsafe { Self::sized(driver, module, prefill_width, None, None) }
    }

    /// One bounded window of the opt-in long prefill: the same image, streams and
    /// phase machine as `open`, sized by the caller's own slot and staging caps
    /// instead of the stock `RANKS * width` slots and `PREFILL_WEIGHTS` bytes.
    ///
    /// A window is a whole wave, so `slots` bounds the descriptors it stages and
    /// `weights` the packed triples it may fill at once; both are fixed here, and
    /// `prefill_limits` reports them to the caller that budgets the window. Only
    /// an image carrying both grouped prefill entries can open one, and it is the
    /// one wave that may take the candidate image's IMMA gate entry.
    ///
    /// SAFETY: as for `open`, and `slots` is at least one descriptor's worth.
    pub(super) unsafe fn open_window(
        driver: &Driver,
        module: super::CUmodule,
        slots: usize,
        weights: usize,
        admission_pins: Option<&mut AdmissionPins>,
        device_down: bool,
    ) -> Result<Option<Self>, String> {
        if slots < PREFILL_DESCRIPTORS || weights == 0 {
            return Err("invalid expert prefill window".into());
        }
        // SAFETY: same context, module and failure contract as `open`.
        unsafe {
            Self::sized(
                driver,
                module,
                Some(MAX_PREFILL_WIDTH),
                Some(Layout {
                    ranks: slots,
                    weights,
                    device_down,
                }),
                admission_pins,
            )
        }
    }

    /// The shared body of `open` and `open_window`: `window` replaces the layout
    /// `prefill_width` would derive and marks the wave as the long one, whose gate
    /// entry `window_gate` then picks; nothing else differs.
    ///
    /// SAFETY: the current private context owns `module` and every object
    /// created here. An allocation failure retires it without publishing a wave.
    unsafe fn sized(
        driver: &Driver,
        module: super::CUmodule,
        prefill_width: Option<usize>,
        window: Option<Layout>,
        admission_pins: Option<&mut AdmissionPins>,
    ) -> Result<Option<Self>, String> {
        let long_window = window.is_some();
        let grouped = if prefill_width.is_some() {
            pair(driver, module, GATE_PREFILL, DOWN_PREFILL)?.map(|(gate, down)| (gate, down, 16))
        } else {
            None
        };
        let (mut gate, down, rows_per_block) = match grouped {
            Some(entries) => entries,
            None => match decode_entries(driver, module)? {
                Some(entries) => entries,
                None => return Ok(None),
            },
        };
        let layout = match window {
            Some(_) if grouped.is_none() => {
                return Err("expert prefill window needs both grouped entries".into());
            }
            Some(layout) => layout,
            None => match prefill_width.filter(|_| grouped.is_some()) {
                Some(width) => Layout {
                    ranks: RANKS * width.max(PREFILL_ACTIVATIONS),
                    weights: PREFILL_WEIGHTS,
                    device_down: false,
                },
                None => Layout {
                    ranks: RANKS,
                    weights: WEIGHTS,
                    device_down: false,
                },
            },
        };
        // The stock pair above is complete, so a partial one is refused even on an
        // image that also carries the candidate entry, and only its gate can be
        // replaced. One lookup, and only the long window makes it: the down
        // entry, rows per block and workspace stay the stock ones, so one record
        // per window is the whole trace of the choice.
        if long_window {
            let candidate = window_gate(long_window, entry(driver, module, GATE_PREFILL_IMMA)?);
            println!(
                "gpu_expert_prefill_gate mode={}",
                if candidate.is_some() { "imma" } else { "stock" }
            );
            gate = candidate.unwrap_or(gate);
        }
        let (mut compute, mut upload, mut weights_ready, mut down_ready) = (
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        // SAFETY: all out-slots are local and all allocations are owned by this context.
        unsafe {
            check(
                (driver.stream_create)(&mut compute, 1),
                "expert compute stream",
            )?;
            check(
                (driver.stream_create)(&mut upload, 1),
                "expert upload stream",
            )?;
            check(
                (driver.event_create)(&mut weights_ready, 2),
                "expert upload event",
            )?;
            check(
                (driver.event_create)(&mut down_ready, 2),
                "expert down upload event",
            )?;
        }
        // SAFETY: the current context owns these fixed allocations.
        let (descriptor, input, output) = unsafe {
            (
                allocate(driver, layout.input())?,
                allocate(driver, layout.ranks * INPUT_STRIDE)?,
                allocate(driver, layout.ranks * DOWN_ROW)?,
            )
        };
        let device_down = if layout.device_down {
            // SAFETY: the current context owns this module and fixed status word.
            let prepare = entry(driver, module, c"daflash_expert_down_q8_prefill_v1")?
                .ok_or("expert image is missing device down preparation")?;
            let status = unsafe { allocate(driver, size_of::<u32>()) }?;
            Some(DeviceDown { prepare, status })
        } else {
            None
        };
        let mut local = AdmissionPins::default();
        let (retained, pins) = match admission_pins {
            Some(owner) => (true, owner),
            None => (false, &mut local),
        };
        // SAFETY: the out-pointers belong to the selected owner. The eval
        // admission pair keeps even a partial allocation until verified leave.
        let pin_result = unsafe {
            check(
                (driver.mem_host_alloc)(&mut pins.host, layout.bytes(), 0),
                "expert pinned workspace",
            )
            .and_then(|()| {
                if pins.host.is_null() {
                    return Err("null expert pinned workspace".into());
                }
                check(
                    (driver.mem_host_alloc)(&mut pins.weights, layout.weights, WRITE_COMBINED),
                    "expert write-combined weight staging",
                )?;
                if pins.weights.is_null() {
                    return Err("null expert weight staging".into());
                }
                Ok(())
            })
        };
        if let Err(error) = pin_result {
            if !retained {
                // SAFETY: no wave has been submitted on the legacy path either.
                if let Err(cleanup) = unsafe { pins.release(driver) } {
                    return Err(format!("{error}; {cleanup}"));
                }
            }
            return Err(error);
        }
        let AdmissionPins { host, weights } = std::mem::take(pins);
        // SAFETY: initialize padding covered by the coalesced transfers once.
        unsafe {
            ptr::write_bytes(host.cast::<u8>(), 0, layout.bytes());
            ptr::write_bytes(weights.cast::<u8>(), 0, layout.weights);
        }
        Ok(Some(Self {
            device_down,
            host: host.cast(),
            weights: weights.cast(),
            descriptor,
            input,
            output,
            compute,
            upload,
            weights_ready,
            down_ready,
            gate,
            down,
            rows_per_block,
            layout,
            grouped: grouped.is_some(),
            phase: Phase::Idle,
            down_pending: false,
            mmvq: None,
        }))
    }

    pub(super) fn prefill_limits(&self) -> Option<(usize, usize)> {
        self.grouped
            .then_some((self.layout.ranks, self.layout.weights))
    }

    /// Settles a wave whose DMA or launches may still be in flight and leaves
    /// this window idle, without freeing either allocation.
    ///
    /// A failure path calls this before the context is retired, so no uncertain
    /// transfer is reused and no half-written span outlives the error. It is the
    /// failure twin of `finish`: nothing is published, and the caller keeps the
    /// window only to abort it.
    ///
    /// SAFETY: this wave's owning CUDA context is current.
    pub(super) unsafe fn abort(&mut self, driver: &Driver) -> Result<(), String> {
        let settled = if self.phase == Phase::Idle {
            0
        } else {
            // SAFETY: both streams belong to the current context, which covers
            // every submission this window made.
            unsafe { (driver.ctx_synchronize)() }
        };
        check(settled, "expert window abort")?;
        self.phase = Phase::Idle;
        Ok(())
    }

    /// Whether this workspace was opened with the wide grouped layout.
    /// SAFETY: this idle scalar workspace, modules and scratch share the
    /// current owner and have not issued any decode work.
    pub(super) unsafe fn enable_mmvq(
        &mut self,
        driver: &Driver,
        dir: &std::path::Path,
    ) -> Result<(), String> {
        if self.grouped
            || self.layout.ranks != RANKS
            || self.phase != Phase::Idle
            || self.device_down.is_some()
            || self.mmvq.is_some()
        {
            return Err("MMVQ requires a fresh scalar decode workspace".into());
        }
        // SAFETY: checked fresh workspace; the backend owns context retirement.
        self.mmvq = Some(unsafe { expert_mmvq::Decode::open(driver, dir)? });
        Ok(())
    }

    pub(super) fn grouped(&self) -> bool {
        self.grouped
    }

    /// The pinned host bytes and the device bytes this workspace holds.
    pub(super) fn footprint(&self) -> (usize, usize) {
        // The three fixed device spans cover the same descriptor, activation and
        // readback regions as the pinned workspace, so one layout sizes both.
        (
            self.layout.bytes() + self.layout.weights,
            self.layout.bytes() + self.mmvq.as_ref().map_or(0, expert_mmvq::Decode::bytes),
        )
    }

    /// Fences both streams of this workspace at a settled boundary.
    ///
    /// Every wave has read back, so no descriptor, activation or staging range
    /// still has a reader. A split down copy is queued on the upload stream, so
    /// the fence records there and makes the compute stream wait for it before
    /// the single completion sync. An error changes nothing, which leaves the
    /// workspace whole for the caller's quarantine path.
    ///
    /// SAFETY: the owning context is current.
    pub(super) unsafe fn fence(&self, driver: &Driver) -> Result<(), String> {
        if !settled(self.phase, self.down_pending) {
            return Err("expert workspace is not settled".into());
        }
        // SAFETY: the events and streams belong to the current context, and the
        // record is ordered after every copy this workspace queued on the upload
        // stream.
        unsafe {
            check(
                (driver.event_record)(self.weights_ready, self.upload),
                "expert release fence",
            )?;
            check(
                (driver.stream_wait_event)(self.compute, self.weights_ready, 0),
                "expert release barrier",
            )?;
            check(
                (driver.stream_sync)(self.compute),
                "expert release completion",
            )
        }
    }

    /// Frees every allocation and object of a fenced workspace.
    ///
    /// Every call is attempted, so one failure cannot strand the rest, and the
    /// first error is returned. The workspace holds nothing afterwards either
    /// way, so it must be dropped rather than released or retired again.
    ///
    /// SAFETY: `fence` returned `Ok` on this workspace's owning context, and no
    /// other owner references it afterwards.
    pub(super) unsafe fn free(self, driver: &Driver) -> Result<(), String> {
        // SAFETY: the fence settled both streams, so each span and object is
        // released exactly once here even when one of the calls reports an error.
        let mut failure = Ok(());
        for (span, operation) in [
            (self.descriptor, "free expert descriptor workspace"),
            (self.input, "free expert activation workspace"),
            (self.output, "free expert readback workspace"),
        ] {
            failure = failure.and(check(unsafe { (driver.mem_free)(span) }, operation));
        }
        if let Some(prep) = self.device_down {
            // SAFETY: the same fence settled the prepare/status readers.
            failure = failure.and(check(
                unsafe { (driver.mem_free)(prep.status) },
                "free expert down status",
            ));
        }
        for (event, operation) in [
            (self.weights_ready, "destroy expert upload event"),
            (self.down_ready, "destroy expert down event"),
        ] {
            failure = failure.and(check(unsafe { (driver.event_destroy)(event) }, operation));
        }
        for (stream, operation) in [
            (self.compute, "destroy expert compute stream"),
            (self.upload, "destroy expert upload stream"),
        ] {
            failure = failure.and(check(unsafe { (driver.stream_destroy)(stream) }, operation));
        }
        failure = failure.and(check(
            unsafe { (driver.mem_free_host)(self.weights.cast()) },
            "free expert pinned weights",
        ));
        failure.and(check(
            unsafe { (driver.mem_free_host)(self.host.cast()) },
            "free expert pinned workspace",
        ))
    }

    /// SAFETY: this wave's owning CUDA context is current. On uncertain
    /// completion, leave the pinned allocation alone and retire the context.
    pub(super) unsafe fn release_host(self, driver: &Driver) -> Result<(), String> {
        if self.phase != Phase::Idle {
            // SAFETY: the owning context covers both the upload and compute
            // streams, including submission failures before their event edge.
            check(
                unsafe { (driver.ctx_synchronize)() },
                "quarantine expert staging after unconfirmed DMA",
            )?;
        }
        // SAFETY: no DMA can still read or write either allocation. Free both
        // even if the first driver call reports an error.
        let weights = check(
            unsafe { (driver.mem_free_host)(self.weights.cast()) },
            "free expert pinned weights",
        );
        let host = check(
            unsafe { (driver.mem_free_host)(self.host.cast()) },
            "free expert pinned workspace",
        );
        weights.and(host)
    }

    /// SAFETY: fixed `offset` and `bytes` fit the pinned allocation, and the
    /// caller has exclusive access until the copy's consumer has completed.
    unsafe fn stage(&self, offset: usize, bytes: &[u8]) {
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.host.add(offset), bytes.len()) };
    }

    /// SAFETY: the stream belongs to this private context and retains the host
    /// and device ranges through its last consumer.
    unsafe fn h2d(
        &self,
        driver: &Driver,
        dest: CUdeviceptr,
        offset: usize,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        check(
            unsafe {
                (driver.memcpy_h_to_d_async)(dest, self.host.add(offset).cast(), bytes, stream)
            },
            "expert async upload",
        )
    }

    /// SAFETY: the existing wave owns weights, prepared operands and output.
    unsafe fn project_rows(
        &self,
        driver: &Driver,
        down: bool,
        first: usize,
        rows: &[Descriptor],
    ) -> Result<(), String> {
        if let Some(mmvq) = &self.mmvq {
            for row in rows {
                let dtype = PROJECTIONS[row.kind as usize].dtype;
                let project = mmvq.project(dtype, down)?;
                // SAFETY: checked by admission and staged in this wave's stream order.
                unsafe { project.enqueue(driver, self.compute, row.plane, row.input, row.output)? };
            }
            return Ok(());
        }
        let (entry, n) = if down {
            (self.down, WIDTH)
        } else {
            (self.gate, HIDDEN)
        };
        // SAFETY: the stock descriptor ranges are unchanged.
        unsafe { self.rows(driver, entry, (n / self.rows_per_block) as u32, first, rows) }
    }

    /// SAFETY: all array extents and device pointers in the launch are checked
    /// by the caller. Each launch owns its descriptor region through completion.
    unsafe fn rows(
        &self,
        driver: &Driver,
        entry: CUfunction,
        blocks: u32,
        first: usize,
        rows: &[Descriptor],
    ) -> Result<(), String> {
        // The same workspace covers both hit and cold bands, but the v1 cubin
        // validates a smaller grid-y than a wide session can produce.
        if self.grouped && rows.len() > PREFILL_DESCRIPTORS {
            for band in prefill_bands(first, rows.len()) {
                // SAFETY: each band owns disjoint staging/device descriptors;
                // the compute stream retains their lifetime through the fence.
                unsafe {
                    self.launch_rows(
                        driver,
                        entry,
                        blocks,
                        band.start,
                        &rows[band.start - first..band.end - first],
                    )?;
                }
            }
            Ok(())
        } else {
            // SAFETY: same bounds and lifetime required of this method.
            unsafe { self.launch_rows(driver, entry, blocks, first, rows) }
        }
    }

    /// SAFETY: `rows` fit one kernel launch at the disjoint descriptor region
    /// `first..first+rows.len()` for both host staging and device workspace.
    unsafe fn launch_rows(
        &self,
        driver: &Driver,
        entry: CUfunction,
        blocks: u32,
        first: usize,
        rows: &[Descriptor],
    ) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let offset = first * size_of::<Descriptor>();
        let bytes = std::mem::size_of_val(rows);
        let mut desc = self.descriptor + offset as u64;
        // SAFETY: repr(C) descriptors have no padding (32 bytes), and the two
        // gate launches use disjoint descriptor spans. Down reuses after its fence.
        unsafe {
            let src = std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), bytes);
            self.stage(offset, src);
            self.h2d(driver, desc, offset, bytes, self.compute)?;
            let mut args = [ptr::from_mut(&mut desc).cast::<c_void>()];
            check(
                (driver.launch_kernel)(
                    entry,
                    blocks,
                    rows.len() as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.compute,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "expert batch launch",
            )
        }
    }

    /// SAFETY: output slots are disjoint; the compute stream orders readback
    /// after all of their writers. The host reads them only after stream sync.
    unsafe fn readback(&self, driver: &Driver, bytes: usize) -> Result<(), String> {
        check(
            unsafe {
                (driver.memcpy_d_to_h_async)(
                    self.host.add(self.layout.output()).cast(),
                    self.output,
                    bytes,
                    self.compute,
                )
            },
            "expert batch readback",
        )
    }

    /// Physical jobs are contiguous by resident triple after chronological
    /// admission. This affects descriptor order only, never output slots.
    fn groups(grouped: bool, jobs: &[Job<'_>]) -> Vec<(usize, usize, bool)> {
        let mut groups = Vec::new();
        let mut first = 0;
        while first < jobs.len() {
            let lead = &jobs[first];
            let len = if grouped {
                jobs[first..]
                    .iter()
                    .take_while(|job| job.gate == lead.gate)
                    .count()
            } else {
                1
            };
            for offset in (0..len).step_by(PREFILL_ACTIVATIONS) {
                // Only the first job owns the source. Every descriptor for
                // a fresh triple must wait for that one upload, including
                // continuations after the ABI's 32-slot limit.
                groups.push((
                    first + offset,
                    (len - offset).min(PREFILL_ACTIVATIONS),
                    lead.cold.is_some(),
                ));
            }
            first += len;
        }
        groups
    }

    /// SAFETY: called with the owning context, settled staging, and disjoint
    /// prepared/validated resident triples. Cold triples occupy fresh ranges.
    pub(super) unsafe fn begin_gate<'a>(
        &mut self,
        driver: &Driver,
        jobs: &[Job<'a>],
        raw: Option<&[f32]>,
    ) -> Result<GatePlan<'a>, String> {
        if self.phase != Phase::Idle || jobs.is_empty() || jobs.len() > self.layout.ranks {
            return Err("invalid expert gate wave".into());
        }
        let raw = if let Some(mmvq) = &self.mmvq {
            let raw = raw
                .filter(|x| x.len() == WIDTH && x.iter().all(|v| v.is_finite()))
                .ok_or("MMVQ wave needs the finite F32 decode input")?;
            for job in jobs {
                mmvq.project(PROJECTIONS[job.gate_kind].dtype, false)?;
                mmvq.project(job.down_dtype, true)?;
            }
            Some(raw)
        } else {
            None
        };
        let mut hit = Vec::with_capacity(2 * jobs.len());
        let mut cold = Vec::with_capacity(2 * jobs.len());
        let mut uploads = Vec::new();
        let mut offset = 0usize;
        for (i, job) in jobs.iter().enumerate() {
            if let Some(source) = job.cold {
                let up = job
                    .up
                    .checked_sub(job.gate)
                    .ok_or("expert up address order")? as usize;
                let down = job
                    .down
                    .checked_sub(job.gate)
                    .ok_or("expert down address order")? as usize;
                let end = offset
                    .checked_add(down)
                    .and_then(|n| n.checked_add(source.down.len()))
                    .filter(|&n| n <= self.layout.weights)
                    .ok_or("expert cold staging extent")?;
                if source.gate.len() > up
                    || up.checked_add(source.up.len()).is_none_or(|n| n > down)
                {
                    return Err("expert cold plane layout".into());
                }
                uploads.push(Upload {
                    offset,
                    plane: job.gate,
                    up,
                    down,
                    source,
                });
                offset = end;
            }
            if raw.is_none() {
                if job.input.len() > INPUT_STRIDE {
                    return Err("expert gate exceeds staging stride".into());
                }
                let offset = i * INPUT_STRIDE;
                // SAFETY: each index owns one disjoint fixed stride.
                unsafe { self.stage(self.layout.input() + offset, job.input) };
            }
        }
        for (i, count, group_cold) in Self::groups(self.grouped, jobs) {
            let job = &jobs[i];
            let input = self
                .mmvq
                .as_ref()
                .map_or(self.input + (i * INPUT_STRIDE) as u64, |mmvq| mmvq.gate_y);
            let list = if group_cold { &mut cold } else { &mut hit };
            for (j, plane) in [job.gate, job.up].into_iter().enumerate() {
                list.push(Descriptor {
                    plane,
                    input,
                    output: self.output + ((2 * i + j) * GATE_ROW) as u64,
                    kind: job.gate_kind as u32,
                    reserved: if self.grouped { count as u32 } else { 0 },
                });
            }
        }
        self.phase = Phase::Hits(jobs.len());
        // SAFETY: the hit launch and its inputs do not alias the fresh cold
        // ranges or their staging. Its descriptor region remains live.
        unsafe {
            if let (Some(raw), Some(mmvq)) = (raw, &self.mmvq) {
                let bytes = std::slice::from_raw_parts(raw.as_ptr().cast::<u8>(), WIDTH * 4);
                self.stage(self.layout.input(), bytes);
                self.h2d(
                    driver,
                    mmvq.raw,
                    self.layout.input(),
                    bytes.len(),
                    self.compute,
                )?;
                mmvq.encode_gate(driver, self.compute)?;
            } else {
                self.h2d(
                    driver,
                    self.input,
                    self.layout.input(),
                    jobs.len() * INPUT_STRIDE,
                    self.compute,
                )?;
            }
            self.project_rows(driver, false, 0, &hit)?;
        }
        Ok(GatePlan {
            owner: self.weights.addr(),
            ranks: jobs.len(),
            hit_rows: hit.len(),
            cold,
            uploads,
        })
    }

    /// Split the backing into ordered disjoint jobs, keeping CUDA enqueues
    /// on the owner thread. Callers must drain the worker and its ready queue
    /// before calling submit_gate; neither stream may recycle this wave yet.
    pub(super) fn pipe<'b, 'a>(
        &'b mut self,
        plan: &'b GatePlan<'a>,
        driver: Driver,
        context: CUcontext,
        copied: &'b mut u64,
        decode_jobs: Option<Vec<Job<'a>>>,
    ) -> Result<(Vec<PackJob<'b, 'a>>, CopyLane<'b, 'a>), String> {
        if self.phase != Phase::Hits(plan.ranks) || plan.owner != self.weights.addr() {
            return Err("expert pipeline does not match gate wave".into());
        }
        let split = decode_jobs.is_some();
        if split && (plan.ranks > RANKS || plan.uploads.len() > RANKS) {
            return Err("split expert wave exceeds decode ranks".into());
        }
        // SAFETY: phase and plan match; each weight slice is initialized and
        // has no users, and take/split_at_mut make their writes disjoint.
        let mut tail = unsafe { std::slice::from_raw_parts_mut(self.weights, self.layout.weights) };
        let mut offset = 0;
        let mut packs = Vec::with_capacity(2 * plan.uploads.len());
        for (ordinal, upload) in plan.uploads.iter().enumerate() {
            if upload.offset != offset {
                return Err("expert pipeline span order".into());
            }
            let bytes = upload.down + upload.source.down.len();
            let (target, rest) = tail.split_at_mut(bytes);
            let mut push = |target, piece| {
                packs.push(PackJob {
                    target,
                    upload,
                    owner: plan.owner,
                    ordinal,
                    piece,
                });
            };
            if split {
                let (gate, down) = target.split_at_mut(upload.down);
                push(gate, Piece::Gate);
                push(down, Piece::Down);
            } else {
                push(target, Piece::Whole);
            }
            tail = rest;
            offset += bytes;
        }
        self.phase = Phase::Packed(plan.ranks);
        Ok((
            packs,
            CopyLane {
                driver,
                context,
                batch: self,
                plan,
                copied,
                whole_remaining: (!split).then_some(plan.uploads.len()),
                gate_missing: if split {
                    (1 << plan.uploads.len()) - 1
                } else {
                    0
                },
                down_missing: if split {
                    (1 << plan.uploads.len()) - 1
                } else {
                    0
                },
                down_ready: 0,
                jobs: decode_jobs.unwrap_or_default(),
            },
        ))
    }

    /// The caller retains the device that produced this plan, and has not yet
    /// queued any cold DMA for this wave. CPU-only; no context needs to be current.
    pub(super) fn pack_gate(&mut self, plan: &GatePlan<'_>) -> Result<(), String> {
        if self.phase != Phase::Hits(plan.ranks) {
            return Err("expert weight packing does not match gate wave".into());
        }
        for upload in &plan.uploads {
            let src = &upload.source;
            // SAFETY: begin_gate bounded all three disjoint host ranges;
            // Phase::Hits has no readers of the cold staging allocation.
            unsafe {
                let base = self.weights.add(upload.offset);
                ptr::copy_nonoverlapping(src.gate.as_ptr(), base, src.gate.len());
                ptr::copy_nonoverlapping(src.up.as_ptr(), base.add(upload.up), src.up.len());
                ptr::copy_nonoverlapping(src.down.as_ptr(), base.add(upload.down), src.down.len());
            }
        }
        if !plan.uploads.is_empty() {
            // SAFETY: x86_64 SSE2; order WC stores on this staging thread.
            unsafe { std::arch::x86_64::_mm_sfence() };
        }
        self.phase = Phase::Packed(plan.ranks);
        Ok(())
    }

    /// SAFETY: the owning context is current. This is the same plan that was
    /// packed on this device and both sets of ranges live through completion.
    /// A pipelined wave has already sent every gate/up prefix, so this only
    /// closes the gate dependency and starts the down bursts behind it.
    pub(super) unsafe fn submit_gate(
        &mut self,
        driver: &Driver,
        plan: &GatePlan<'_>,
        copied: &mut u64,
        pipelined: bool,
    ) -> Result<(), String> {
        if self.phase != Phase::Packed(plan.ranks) {
            return Err("expert DMA does not match packed gate wave".into());
        }
        self.phase = Phase::Gate(plan.ranks);
        // SAFETY: descriptor and cold spans were bounded at begin_gate, and
        // the dependency event orders every cold reader behind the last gate/up
        // DMA; the down burst has its own event above it.
        unsafe {
            for upload in plan.uploads.iter().filter(|_| !pipelined) {
                let src = &upload.source;
                let base = self.weights.add(upload.offset);
                check(
                    (driver.memcpy_h_to_d_async)(
                        upload.plane,
                        base.cast(),
                        upload.down + src.down.len(),
                        self.upload,
                    ),
                    "expert async weight upload",
                )?;
                *copied += (src.gate.len() + src.up.len() + src.down.len()) as u64;
            }
            if !plan.uploads.is_empty() {
                check(
                    (driver.event_record)(self.weights_ready, self.upload),
                    "expert cold event",
                )?;
                check(
                    (driver.stream_wait_event)(self.compute, self.weights_ready, 0),
                    "expert cold dependency",
                )?;
                self.project_rows(driver, false, plan.hit_rows, &plan.cold)?;
            }
            if self.device_down.is_some() || self.mmvq.is_some() {
                Ok(())
            } else {
                self.readback(driver, 2 * plan.ranks * GATE_ROW)
            }
        }
    }

    /// SAFETY: matches the preceding gate submit on this context. The stream
    /// fence returns host ownership of gate/up, input and descriptors. The
    /// split weight slices stay pinned until the down wait and finish fence.
    pub(super) unsafe fn submit_down(
        &mut self,
        driver: &Driver,
        jobs: &[Job<'_>],
    ) -> Result<(), String> {
        // SAFETY: the caller supplies the live gate wave on this context.
        unsafe { self.submit_down_with_prep(driver, jobs, 1) }
    }

    /// SAFETY: identical to `submit_down`; helpers only borrow settled host spans.
    pub(super) unsafe fn submit_down_with_prep(
        &mut self,
        driver: &Driver,
        jobs: &[Job<'_>],
        workers: usize,
    ) -> Result<(), String> {
        if self.phase != Phase::Gate(jobs.len()) {
            return Err("expert down wave does not match gate".into());
        }
        if self.device_down.is_some() {
            // SAFETY: the same stream orders gate readers before its input is
            // replaced. Down gets disjoint host and device descriptor spans.
            return unsafe { self.submit_device_down(driver, jobs, None) };
        }
        if let Some(mmvq) = &self.mmvq {
            // SAFETY: gate/up are preceding commands on this same stream.
            unsafe { mmvq.encode_down(driver, self.compute, self.output, jobs.len())? };
        } else {
            // SAFETY: the stream and its context are live and owned by this card.
            check(
                unsafe { (driver.stream_sync)(self.compute) },
                "expert gate completion",
            )?;
            // SAFETY: the gate fence settled the gate/up readback and retired the
            // previous input reader. Both initialized spans fit this wave's layout
            // and are disjoint. No DMA uses them while the scoped CPU borrows live.
            let (gate, input) = unsafe {
                (
                    self.row(0, jobs.len() * 2 * HIDDEN),
                    std::slice::from_raw_parts_mut(
                        self.host.add(self.layout.input()),
                        jobs.len() * INPUT_STRIDE,
                    ),
                )
            };
            prepare_down_rows(gate, input, jobs, workers)?;
        }
        let rows = self.down_rows(jobs, self.output, |i| match &self.mmvq {
            Some(mmvq) => expert_mmvq::down_operand(mmvq.down_y, i),
            None => self.input + (i * INPUT_STRIDE) as u64,
        });
        self.phase = Phase::Down(jobs.len());
        // SAFETY: the next readers are ordered behind the fixed prepared bytes
        // and, on a pipelined wave, behind the second weight burst.
        unsafe {
            if self.mmvq.is_none() {
                self.h2d(
                    driver,
                    self.input,
                    self.layout.input(),
                    jobs.len() * INPUT_STRIDE,
                    self.compute,
                )?;
            }
            if self.down_pending {
                check(
                    (driver.stream_wait_event)(self.compute, self.down_ready, 0),
                    "expert down dependency",
                )?;
                self.down_pending = false;
            }
            self.project_rows(driver, true, 0, &rows)?;
            self.readback(driver, jobs.len() * DOWN_ROW)
        }
    }

    fn down_rows(
        &self,
        jobs: &[Job<'_>],
        output: CUdeviceptr,
        input: impl Fn(usize) -> CUdeviceptr,
    ) -> Vec<Descriptor> {
        Self::groups(self.grouped, jobs)
            .into_iter()
            .map(|(i, count, _)| Descriptor {
                plane: jobs[i].down,
                input: input(i),
                output: output + (i * DOWN_ROW) as u64,
                kind: jobs[i].down_kind as u32,
                reserved: if self.grouped { count as u32 } else { 0 },
            })
            .collect()
    }

    /// SAFETY: the window owns its module/context and a live gate wave.
    /// If set, `layer_output` is a disjoint span that holds all of these
    /// down rows through wave completion and the layer fold.
    pub(super) unsafe fn submit_device_down(
        &mut self,
        driver: &Driver,
        jobs: &[Job<'_>],
        layer_output: Option<CUdeviceptr>,
    ) -> Result<(), String> {
        let prep = self.device_down.as_ref().ok_or("no device prepare entry")?;
        if self.phase != Phase::Gate(jobs.len())
            || self.down_pending
            || !jobs.iter().all(|j| {
                matches!(
                    j.down_dtype,
                    DType::IQ4NL | DType::Q2_0 | DType::Q5_0 | DType::Q8_0
                )
            })
        {
            return Err("device prepare requires a complete whole-weight Q8_0 gate wave".into());
        }
        let mut gate_up = self.output;
        let mut input = self.input;
        let mut slots = jobs.len() as u32;
        let mut status = prep.status;
        let entry = prep.prepare;
        let mut args = [
            ptr::from_mut(&mut gate_up).cast(),
            ptr::from_mut(&mut input).cast(),
            ptr::from_mut(&mut slots).cast(),
            ptr::from_mut(&mut status).cast(),
        ];
        let rows = self.down_rows(jobs, layer_output.unwrap_or(self.output), |i| {
            self.input + (i * INPUT_STRIDE) as u64
        });
        self.phase = Phase::Down(jobs.len());
        // SAFETY: gate_up and input do not overlap. That input's prior gate
        // readers and the output's later down writers share this compute
        // stream. Down descriptors cannot clobber the gate staging.
        unsafe {
            // The pinned status word belongs solely to this wave until settle.
            self.stage(self.layout.status(), &0u32.to_ne_bytes());
            self.h2d(
                driver,
                status,
                self.layout.status(),
                size_of::<u32>(),
                self.compute,
            )?;
            check(
                (driver.launch_kernel)(
                    entry,
                    slots,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.compute,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "expert device Q8 down prepare",
            )?;
            self.rows(
                driver,
                self.down,
                (WIDTH / self.rows_per_block) as u32,
                self.layout.down_start(),
                &rows,
            )?;
            if layer_output.is_none() {
                self.readback(driver, jobs.len() * DOWN_ROW)?;
            }
            check(
                (driver.memcpy_d_to_h_async)(
                    self.host.add(self.layout.status()).cast(),
                    status,
                    size_of::<u32>(),
                    self.compute,
                ),
                "expert device Q8 status readback",
            )
        }
    }

    /// SAFETY: the readback into this initialized range completed; its
    /// caller must not enqueue another write while the borrowed row is live.
    unsafe fn row(&self, offset: usize, n: usize) -> &[f32] {
        unsafe {
            std::slice::from_raw_parts(
                self.host.add(self.layout.output() + offset).cast::<f32>(),
                n,
            )
        }
    }

    /// SAFETY: matches the pending down wave in this card's current context.
    pub(super) unsafe fn finish(
        &mut self,
        driver: &Driver,
        n: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        // SAFETY: caller's finished wave read back all outputs on this stream.
        unsafe { self.settle_down(driver, n) }?;
        Ok((0..n)
            .map(|i| {
                // SAFETY: the completed readback initializes exactly these rows.
                unsafe { self.row(i * DOWN_ROW, WIDTH) }.to_vec()
            })
            .collect())
    }

    /// SAFETY: this is the original compute stream; async transfers and all
    /// writers against the workspace belong to the pending wave.
    pub(super) unsafe fn settle_down(&mut self, driver: &Driver, n: usize) -> Result<(), String> {
        if self.phase != Phase::Down(n) {
            return Err("expert readback does not match down wave".into());
        }
        check(
            unsafe { (driver.stream_sync)(self.compute) },
            "expert down completion",
        )?;
        self.phase = Phase::Idle;
        // SAFETY: status D2H, when selected, settled with the same wave.
        if self.device_down.is_some()
            && unsafe {
                self.host
                    .add(self.layout.status())
                    .cast::<u32>()
                    .read_unaligned()
            } != 0
        {
            return Err("expert device Q8 rejected a nonfinite or unencodable row".into());
        }
        Ok(())
    }
}
