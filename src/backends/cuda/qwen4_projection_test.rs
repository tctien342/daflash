//! MOD-05: the ignored SM120 T1 and CUDA-event rate witness for the Qwen4 packed
//! matrix-vector ABI of `qwen4_projection.cu`; the call contract and launch
//! geometry of both directions are this module's README section and `docs/qwen4.md`.
//!
//! Every case is a shape the pinned first split stores, read from its index: each
//! rank-2 tensor of a served dtype, plus one complete real expert plane for
//! `Q4_K`/`Q6_K`, which store no matrix at the expert width. `kernels::dot_row` is
//! the reference, compared as a relative L2 in F64: one reference at the widest `n`
//! serves every narrower `n`, a matrix above `FULL_ROWS_ABOVE` stored values has
//! `SAMPLE_BLOCKS` evenly spread output blocks compared row by row, and every
//! slot's whole output must be finite.
//!
//! Run under `gpu-batch` (it owns the card lease and sets `DAFLASH_GPU_LEASE`) with
//! `DAFLASH_QWEN4_PACK` (pinned split), `DAFLASH_QWEN4_CUBIN` (aggregate image) and
//! optionally `DAFLASH_QWEN4_TEST_UUID`. A tagged `qwen4_rate` line times one warmed
//! resident series between two events with no copy in the interval and divides it
//! into the distinct packed bytes one launch reads: those are effective operand
//! bytes, not DRAM traffic, so the line also states whether one launch fits the
//! declared 32 MiB L2.

use super::{
    CUdeviceptr, CUfunction, CUmodule, Driver, MixerContext, POISON, allocate, check, discover,
    scoped, symbol,
};
use crate::{
    kernels::dot_row,
    loader::VerifiedShard,
    manifest::{DType, Metadata, TensorInfo, Value},
};
use std::{
    env,
    ffi::{CString, c_int, c_void},
    mem::size_of,
    path::{Path, PathBuf},
    ptr,
};

/// The pinned first split of `Qwen4-35B-A3B-UD-Q4_K_XL` (`docs/qwen4.md`).
const SPLIT1_BYTES: u64 = 24_719_106_144;
const SPLIT1_SHA256: &str = "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8";

/// The ABI's block and extent, and the routed layout: 8 experts per token, 4 slots
/// per group, `UINT32_MAX` padding.
const THREADS: u32 = 128;
const ROWS_PER_BLOCK: u32 = 4;
const LANES: usize = 16;
const TOP_K: usize = 8;
const GROUP: usize = 4;
const PAD: u32 = u32::MAX;

/// A matrix wider than this many stored values has `SAMPLE_BLOCKS` of its output
/// blocks compared row by row.
const FULL_ROWS_ABOVE: usize = 1 << 26;
const SAMPLE_BLOCKS: usize = 64;
/// A raw projection is one dot per row, so it must track `kernels::dot_row` well
/// inside the 10^-5 a downstream requantization is allowed.
const RELATIVE_LIMIT: f64 = 1e-5;
const WARMUP: usize = 3;
const MIN_TRAFFIC: usize = 64 << 20;
/// The card family's declared L2 (two RTX 5060 Ti 16 GiB); not measured here.
const DECLARED_L2_BYTES: usize = 32 << 20;

/// Gate and up are separate stored tensors, so neither is qualified through the
/// other; down is the one role that reads a row per slot.
const ROUTED_ROLES: [(DType, &str); 6] = [
    (DType::Q4K, "ffn_gate_exps.weight"),
    (DType::Q4K, "ffn_up_exps.weight"),
    (DType::Q5K, "ffn_gate_exps.weight"),
    (DType::Q5K, "ffn_up_exps.weight"),
    (DType::Q5K, "ffn_down_exps.weight"),
    (DType::Q6K, "ffn_down_exps.weight"),
];

/// `cuEventElapsedTime`, resolved from this module's driver library because only
/// this witness times a series.
type Elapsed = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;

/// The dense entry of each served dtype and its routed entry, if any.
fn entries(dtype: DType) -> Option<(&'static str, Option<&'static str>)> {
    match dtype {
        DType::Q4K => Some((
            "daflash_qwen4_q4_k_mmvq_v1",
            Some("daflash_qwen4_q4_k_routed_v1"),
        )),
        DType::Q5K => Some((
            "daflash_qwen4_q5_k_mmvq_v1",
            Some("daflash_qwen4_q5_k_routed_v1"),
        )),
        DType::Q6K => Some((
            "daflash_qwen4_q6_k_mmvq_v1",
            Some("daflash_qwen4_q6_k_routed_v1"),
        )),
        DType::Q8_0 => Some(("daflash_qwen4_q8_0_mmvq_v1", None)),
        DType::BF16 => Some(("daflash_qwen4_bf16_mmvq_v1", None)),
        _ => None,
    }
}

#[test]
#[ignore = "requires an SM120 card, the pinned split 1 and an explicit aggregate cubin"]
fn qwen4_projection_t1_and_rates() {
    let lease = env::var("DAFLASH_GPU_LEASE").expect("run this under gpu-batch");
    assert!(
        lease.starts_with("gpu-batch:"),
        "DAFLASH_GPU_LEASE is {lease}, not a gpu-batch window"
    );
    let pack = PathBuf::from(
        env::var_os("DAFLASH_QWEN4_PACK").expect("DAFLASH_QWEN4_PACK must name the split"),
    );
    let cubin = PathBuf::from(
        env::var_os("DAFLASH_QWEN4_CUBIN").expect("DAFLASH_QWEN4_CUBIN must name the image"),
    );
    let cards = discover().unwrap_or_else(|error| refuse(&error));
    let id = match env::var("DAFLASH_QWEN4_TEST_UUID") {
        Ok(text) => hex(&text).try_into().expect("a UUID is 16 bytes"),
        Err(_) => *cards.first().unwrap_or_else(|| refuse("no SM120 card")),
    };
    // Safety: the operator keeps the pinned split 1 inode unmodified and
    // untruncated for this run. The retained length, identity and metadata are
    // still checked; only the payload digest is the operator's statement.
    let shard = unsafe {
        VerifiedShard::open_trusted_file_backed(
            &pack,
            SPLIT1_BYTES,
            hex(SPLIT1_SHA256).try_into().expect("a digest is 32 bytes"),
        )
        .unwrap_or_else(|error| refuse(&format!("{}: {error}", pack.display())))
    };
    let owner = MixerContext::open(id).unwrap_or_else(|error| refuse(&error));
    let driver = owner.driver();
    // Safety: `owner` keeps this library live for the whole run.
    let elapsed = unsafe { symbol::<Elapsed>(owner.library(), "cuEventElapsedTime") }
        .unwrap_or_else(|error| refuse(&error));
    // Safety: this thread owns the freshly created context, every span and module
    // in the closure belongs to it, and its terminal synchronize runs before the
    // lease is released.
    let outcome = unsafe {
        scoped(&driver, owner.raw(), || {
            run(&driver, &shard, &cubin, elapsed)
        })
    };
    // No teardown is attempted after an indeterminate driver boundary.
    outcome.unwrap_or_else(|error| refuse(&error));
    MixerContext::release(owner).unwrap_or_else(|error| refuse(&error));
    let card: String = id.iter().map(|byte| format!("{byte:02x}")).collect();
    println!("qwen4_projection_card uuid={card} lease={lease} status=OK");
}

fn refuse(error: &str) -> ! {
    eprintln!("qwen4 projection witness refused: {error}");
    std::process::exit(1)
}

/// Hex text to bytes, either a card UUID or the pinned split digest.
fn hex(text: &str) -> Vec<u8> {
    let text = text.trim().trim_start_matches("GPU-").replace('-', "");
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

/// One matrix the split stores: a dense `K x M` matrix, or a rank-3 expert tensor
/// whose planes a routed worklist addresses by id.
#[derive(Debug, Clone, Copy)]
struct Case<'a> {
    /// The stored tensor this case reads; it is also the case's label.
    tensor: &'a str,
    /// The module entry that serves this dtype and direction.
    entry: &'static str,
    dtype: DType,
    /// Packed contiguous row width, and the rows one plane stores.
    k: usize,
    m: usize,
    /// Planes in the stored tensor: the expert count of a routed case.
    planes: usize,
    routed: bool,
    /// Down projects `K = width` to `M = hidden` and reads a row per slot.
    down: bool,
}

impl<'a> Case<'a> {
    fn new(info: &'a TensorInfo, planes: usize, routed: bool) -> Self {
        let (dense, routed_entry) =
            entries(info.dtype).unwrap_or_else(|| panic!("{} is not a served dtype", info.name));
        let entry = match (routed, routed_entry) {
            (true, Some(name)) => name,
            (false, _) => dense,
            (true, None) => panic!("{:?} has no routed entry", info.dtype),
        };
        Self {
            tensor: &info.name,
            entry,
            dtype: info.dtype,
            k: info.shape[0] as usize,
            m: info.shape[1] as usize,
            planes,
            routed,
            down: info.name.contains("down"),
        }
    }

    fn row_bytes(&self) -> usize {
        self.dtype
            .row_bytes(self.k as u64)
            .unwrap_or_else(|| panic!("{} row width {}", self.tensor, self.k))
    }

    fn plane_bytes(&self) -> usize {
        self.row_bytes() * self.m
    }

    /// Rows this case's reference covers: all of them, or every row of
    /// `SAMPLE_BLOCKS` output blocks spread across the matrix, first and last
    /// included. A block owns `ROWS_PER_BLOCK` warp outputs, so stepping a fixed
    /// row stride would probe one warp position only; whole blocks probe all four,
    /// and a block that writes nothing cannot hide behind its neighbours.
    fn rows(&self) -> Vec<usize> {
        if self.k.saturating_mul(self.m) <= FULL_ROWS_ABOVE {
            return (0..self.m).collect();
        }
        let blocks = self.m.div_ceil(ROWS_PER_BLOCK as usize);
        assert!(blocks >= SAMPLE_BLOCKS, "{blocks} blocks cannot be sampled");
        let mut rows = Vec::with_capacity(SAMPLE_BLOCKS * ROWS_PER_BLOCK as usize);
        for at in 0..SAMPLE_BLOCKS {
            let first = at * (blocks - 1) / (SAMPLE_BLOCKS - 1) * ROWS_PER_BLOCK as usize;
            rows.extend(first..(first + ROWS_PER_BLOCK as usize).min(self.m));
        }
        rows
    }
}

/// Every distinct stored matrix shape, one representative tensor each, split into
/// the dense and the routed cases.
fn cases<'a>(shard: &'a VerifiedShard) -> Result<(Vec<Case<'a>>, Vec<Case<'a>>), String> {
    let index = shard.index();
    // `Q4_K` and `Q6_K` store no matrix at the expert width, so one complete real
    // plane is their dense matrix: no seeded block and no invented geometry.
    let planes: Vec<&TensorInfo> = [DType::Q4K, DType::Q6K]
        .into_iter()
        .map(|dtype| {
            index
                .tensors
                .iter()
                .find(|info| info.dtype == dtype && info.shape.len() == 3)
                .ok_or_else(|| format!("the split stores no {dtype:?} expert plane"))
        })
        .collect::<Result<_, _>>()?;
    let stored = index
        .tensors
        .iter()
        .filter(|info| info.shape.len() == 2 && entries(info.dtype).is_some());
    let (mut seen, mut dense) = (Vec::new(), Vec::new());
    for info in stored.chain(planes) {
        let shape = (info.dtype, info.shape[0], info.shape[1]);
        if !seen.contains(&shape) {
            seen.push(shape);
            dense.push(Case::new(info, 1, false));
        }
    }
    let mut routed = Vec::new();
    for (dtype, suffix) in ROUTED_ROLES {
        // The target layers precede the built-in MTP layer, so the first role
        // match is a target layer of that dtype.
        let info = index
            .tensors
            .iter()
            .find(|info| {
                info.dtype == dtype && info.shape.len() == 3 && info.name.ends_with(suffix)
            })
            .ok_or_else(|| format!("the split stores no {dtype:?} {suffix}"))?;
        routed.push(Case::new(info, info.shape[2] as usize, true));
    }
    if dense.is_empty() || routed.is_empty() {
        return Err("the split stores no supported projection of this kind".to_owned());
    }
    Ok((dense, routed))
}

/// One `(expert, operand row)` per slot at the widest `n`: plane 0 and one lane per
/// slot dense, the routed expert and `slot / 8` or `slot` (down). Clustered repeats
/// a few high ids, so most slots re-read a plane the worklist already touched;
/// dispersed spreads distinct high ids, so every slot reads its own. The id depends
/// on (token, rank) alone, so a narrower `n` is a prefix of this list.
fn slots(case: &Case, dispersed: bool) -> Vec<(usize, usize)> {
    const HIGH: [usize; TOP_K] = [255, 249, 241, 200, 199, 131, 129, 128];
    let count = match case.routed {
        true => LANES * TOP_K,
        false => LANES,
    };
    (0..count)
        .map(|slot| {
            if !case.routed {
                return (0, slot);
            }
            let (token, rank) = (slot / TOP_K, slot % TOP_K);
            let expert = match dispersed {
                true => 128 + slot % 128,
                false => HIGH[(rank + token) % TOP_K],
            };
            assert!(expert != 0 && expert < case.planes, "expert {expert}");
            (expert, if case.down { slot } else { slot / TOP_K })
        })
        .collect()
}

/// The worklist for the leading `experts[..slots]`: every slot exactly once,
/// grouped by expert in id order and chunked by four with `UINT32_MAX` padding.
fn worklist(experts: &[usize], planes: usize) -> Vec<u32> {
    let mut groups = Vec::with_capacity(experts.len() * (GROUP + 1) / GROUP + GROUP);
    for expert in 0..planes {
        let named: Vec<usize> = experts
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == expert)
            .map(|(slot, _)| slot)
            .collect();
        for chunk in named.chunks(GROUP) {
            groups.push(expert as u32);
            for at in 0..GROUP {
                groups.push(chunk.get(at).map_or(PAD, |&slot| slot as u32));
            }
        }
    }
    let mut found: Vec<u32> = groups
        .chunks_exact(GROUP + 1)
        .flat_map(|group| group[1..].iter().copied().filter(|&slot| slot != PAD))
        .collect();
    found.sort_unstable();
    assert_eq!(
        found,
        (0..experts.len() as u32).collect::<Vec<u32>>(),
        "the worklist does not name every slot once"
    );
    groups
}

#[test]
fn worklist_groups_disjoint_slots_by_expert() {
    // Expert 7 repeats five times, so its second group is mostly padding; 3 and 9
    // are nonidentity ids covering a single and a partial group.
    let experts = [7, 7, 7, 7, 7, 3, 9, 9];
    assert_eq!(
        worklist(&experts, 16),
        vec![
            3, 5, PAD, PAD, PAD, 7, 0, 1, 2, 3, 7, 4, PAD, PAD, PAD, 9, 6, 7, PAD, PAD,
        ]
    );
}

/// The operand block: `K` values per distinct operand row, deterministic and
/// asymmetric, so a transposed slot, a dropped lane or a symmetric pairing cannot
/// cancel into a pass.
fn operands(case: &Case, items: &[(usize, usize)]) -> Vec<f32> {
    let rows = items.iter().map(|&(_, input)| input + 1).max().unwrap_or(1);
    let mut values = Vec::with_capacity(case.k * rows);
    for row in 0..rows {
        for lane in 0..case.k {
            let sign = if (lane * 3 + row) % 7 < 3 { -1.0 } else { 1.0 };
            let magnitude = 0.125 + ((lane * 11 + row * 5) % 29) as f32 * 0.0625;
            values.push(sign * magnitude);
        }
    }
    values
}

/// `kernels::dot_row` for every (slot, compared row), indexed as
/// `want[slot * rows.len() + position]`: the oracle itself, with no second
/// accumulation and no single-row proof of it.
fn reference(
    case: &Case,
    plane: &[u8],
    items: &[(usize, usize)],
    operands: &[f32],
    rows: &[usize],
) -> Vec<f32> {
    let (row_bytes, plane_bytes) = (case.row_bytes(), case.plane_bytes());
    let mut want = vec![0.0f32; items.len() * rows.len()];
    for (slot, &(expert, input)) in items.iter().enumerate() {
        let stored = &plane[expert * plane_bytes..][..plane_bytes];
        let values = &operands[input * case.k..][..case.k];
        for (position, &row) in rows.iter().enumerate() {
            let packed = &stored[row * row_bytes..][..row_bytes];
            want[slot * rows.len() + position] = dot_row(case.dtype, packed, values)
                .expect("the descriptor verified this row width");
        }
    }
    want
}

/// Every slot's whole output is finite, and every accounted row tracks the
/// reference. Padding slots belong to no slot and are not read.
fn compare(
    case: &Case,
    items: &[(usize, usize)],
    rows: &[usize],
    want: &[f32],
    got: &[f32],
    at: &str,
) -> Result<f64, String> {
    let (mut squared_error, mut squared_norm) = (0.0f64, 0.0f64);
    for (slot, &(_, input)) in items.iter().enumerate() {
        let output = &got[slot * case.m..][..case.m];
        if let Some(row) = output.iter().position(|value| !value.is_finite()) {
            return Err(format!("{at} slot {slot} row {row} is {}", output[row]));
        }
        for (position, &row) in rows.iter().enumerate() {
            let want = f64::from(want[slot * rows.len() + position]);
            if !want.is_finite() {
                return Err(format!(
                    "{at} slot {slot} input {input} row {row}: the reference is {want}"
                ));
            }
            squared_error += (f64::from(output[row]) - want).powi(2);
            squared_norm += want.powi(2);
        }
    }
    match squared_norm {
        0.0 => Err(format!("{at}: the reference is exactly zero")),
        norm => Ok((squared_error / norm).sqrt()),
    }
}

/// Submits `entry` with one 64-bit word per argument in the ABI's declaration
/// order and this block. Linux x86-64 is little endian, so a `u32` argument is the
/// low word of its slot and a device pointer fills it.
fn launch(
    driver: &Driver,
    entry: CUfunction,
    grid: (u32, u32),
    args: &mut [u64],
) -> Result<(), String> {
    let mut parameters = [ptr::null_mut(); 8];
    for (at, arg) in args.iter_mut().enumerate() {
        parameters[at] = ptr::from_mut(arg).cast();
    }
    check(
        // Safety: the entry came from this driver's module on the current
        // context, every word names a live local, and the spans those words hold
        // stay live until the launch completes.
        unsafe {
            (driver.launch_kernel)(
                entry,
                grid.0,
                grid.1,
                1,
                THREADS,
                1,
                1,
                0,
                ptr::null_mut(),
                parameters.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        "kernel launch",
    )
}

/// One warmed, resident series between two events with no copy in the interval:
/// the interval in milliseconds and the repeats it covers, sized by traffic so a
/// small case is not timed by launch latency alone.
fn time(
    driver: &Driver,
    elapsed: Elapsed,
    entry: CUfunction,
    grid: (u32, u32),
    args: &mut [u64],
    bytes: usize,
) -> Result<(f32, usize), String> {
    for _ in 0..WARMUP {
        launch(driver, entry, grid, args)?;
    }
    sync(driver)?;
    let mut events = [ptr::null_mut(); 2];
    for event in events.iter_mut() {
        // Safety: the out parameter points at one live event slot.
        check(unsafe { (driver.event_create)(event, 0) }, "create event")?;
    }
    let (start, end) = (events[0], events[1]);
    let repeats = MIN_TRAFFIC.div_ceil(bytes.max(1)).clamp(16, 256);
    // Safety: both events are this context's, and the warmup synchronize left
    // nothing pending on its default stream.
    check(
        unsafe { (driver.event_record)(start, ptr::null_mut()) },
        "record start",
    )?;
    for _ in 0..repeats {
        launch(driver, entry, grid, args)?;
    }
    check(
        unsafe { (driver.event_record)(end, ptr::null_mut()) },
        "record end",
    )?;
    sync(driver)?;
    let mut milliseconds = 0.0f32;
    // Safety: both events were recorded on this stream and completed above.
    check(
        unsafe { elapsed(&mut milliseconds, start, end) },
        "elapsed time",
    )?;
    for event in events {
        // Safety: the series is complete and no launch waits on the event.
        check(unsafe { (driver.event_destroy)(event) }, "destroy event")?;
    }
    match milliseconds.is_finite() && milliseconds > 0.0 {
        true => Ok((milliseconds, repeats)),
        false => Err(format!(
            "the series timed {milliseconds} ms over {repeats} repeats"
        )),
    }
}

fn run(
    driver: &Driver,
    shard: &VerifiedShard,
    cubin: &Path,
    elapsed: Elapsed,
) -> Result<(), String> {
    let metadata = &shard.index().metadata;
    let planes = geometry(metadata, "qwen4exp.expert_count")?;
    if geometry(metadata, "qwen4exp.expert_used_count")? != TOP_K {
        return Err(format!("the split does not select {TOP_K} experts"));
    }
    let path = CString::new(cubin.as_os_str().as_encoded_bytes())
        .map_err(|_| format!("{} contains a NUL byte", cubin.display()))?;
    let mut module: CUmodule = ptr::null_mut();
    check(
        // Safety: the path is NUL terminated and this thread owns the current
        // context.
        unsafe { (driver.module_load)(&mut module, path.as_ptr()) },
        &format!("load {}", cubin.display()),
    )?;
    let (dense, routed) = cases(shard)?;
    let (mut worst, mut sampled) = (0.0f64, 0usize);
    for case in dense.iter().chain(&routed).copied() {
        if case.routed && case.planes != planes {
            return Err(format!(
                "{} has {} planes, not {planes}",
                case.tensor, case.planes
            ));
        }
        // A dense case has one pattern; a routed case is checked over both a
        // clustered and a dispersed worklist of the same size.
        let patterns: &[bool] = if case.routed {
            &[false, true]
        } else {
            &[false]
        };
        for &dispersed in patterns {
            sampled += usize::from(case.rows().len() != case.m);
            worst = worst.max(check_case(driver, elapsed, module, shard, case, dispersed)?);
        }
    }
    println!(
        "qwen4_projection_summary dense_cases={} routed_cases={} sampled_series={sampled} \
         worst_rel_l2={worst:.8e} limit={RELATIVE_LIMIT:e} status=PASS",
        dense.len(),
        routed.len(),
    );
    Ok(())
}

/// One case over every token count, with a tagged rate at the two endpoints the
/// model issues: one token of decode and a full batch.
fn check_case(
    driver: &Driver,
    elapsed: Elapsed,
    module: CUmodule,
    shard: &VerifiedShard,
    case: Case,
    dispersed: bool,
) -> Result<f64, String> {
    let stored = shard
        .tensor(case.tensor)
        .ok_or_else(|| format!("the split stores no {}", case.tensor))?;
    let info = stored.info();
    let plane_bytes = case.plane_bytes();
    let span = stored.bytes().len();
    if info.dtype != case.dtype
        || info.shape[0] != case.k as u64
        || info.shape[1] != case.m as u64
        || !span.is_multiple_of(plane_bytes)
        || span / plane_bytes < case.planes
    {
        return Err(format!("{} does not store {case:?}", info.name));
    }
    let name = CString::new(case.entry).map_err(|_| "entry name contains a NUL")?;
    let mut entry: CUfunction = ptr::null_mut();
    check(
        // Safety: the module is live in the current context and the name is NUL
        // terminated.
        unsafe { (driver.module_get_function)(&mut entry, module, name.as_ptr()) },
        case.entry,
    )?;
    let route = match (case.routed, dispersed) {
        (true, false) => "routed/clustered",
        (true, true) => "routed/dispersed",
        (false, _) => "dense",
    };
    let base = format!(
        "tensor={} dtype={:?} K={} M={} route={route}",
        case.tensor, case.dtype, case.k, case.m
    );
    // A routed launch indexes the fixed 256-plane stack, so it reads the whole
    // stored tensor; a dense one reads a single plane.
    let plane = match case.routed {
        true => stored.bytes(),
        false => &stored.bytes()[..plane_bytes],
    };
    let items = slots(&case, dispersed);
    let values = operands(&case, &items);
    let rows = case.rows();
    // Every span is sized once at the widest selection; a narrower `n` is a prefix.
    let packed = unsafe { allocate(driver, plane.len()) }?;
    upload(driver, packed, plane)?;
    let x = unsafe { allocate(driver, values.len() * size_of::<f32>()) }?;
    upload(driver, x, &values)?;
    let widest = match case.routed {
        true => items.len().div_ceil(GROUP) * GROUP,
        false => LANES,
    };
    let y = unsafe { allocate(driver, widest * case.m * size_of::<f32>()) }?;
    let groups = match case.routed {
        true => Some(unsafe { allocate(driver, widest * (GROUP + 1) * size_of::<u32>()) }?),
        false => None,
    };
    let want = reference(&case, plane, &items, &values, &rows);
    let mut worst = 0.0f64;
    for tokens in 1..=LANES {
        let count = match case.routed {
            true => tokens * TOP_K,
            false => tokens,
        };
        let items = &items[..count];
        let ids: Vec<usize> = items.iter().map(|&(expert, _)| expert).collect();
        let grid_x = (case.m as u32).div_ceil(ROWS_PER_BLOCK);
        let grid = match groups {
            Some(span) => {
                let words = worklist(&ids, case.planes);
                upload(driver, span, &words)?;
                (grid_x, (words.len() / (GROUP + 1)) as u32)
            }
            None => (grid_x, (tokens as u32).div_ceil(ROWS_PER_BLOCK)),
        };
        let y_rows = match groups {
            Some(_) => count.div_ceil(GROUP) * GROUP,
            None => tokens,
        };
        let mut args = vec![packed, x, y];
        if let Some(span) = groups {
            args.push(span);
        }
        args.extend([case.k as u64, case.m as u64, tokens as u64]);
        if case.routed {
            args.push(u64::from(case.down));
        }
        poison(driver, y, y_rows * case.m)?;
        launch(driver, entry, grid, &mut args)?;
        sync(driver)?;
        let got = read(driver, y, y_rows * case.m)?;
        let at = format!("{base} n={tokens}");
        let relative = compare(&case, items, &rows, &want, &got, &at)?;
        if relative > RELATIVE_LIMIT {
            return Err(format!("{at}: relative L2 {relative:e} over the limit"));
        }
        worst = worst.max(relative);
        if tokens == 1 || tokens == LANES {
            let mut distinct = ids.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let bytes = match case.routed {
                true => distinct.len() * plane_bytes,
                false => plane_bytes,
            };
            let (milliseconds, repeats) = time(driver, elapsed, entry, grid, &mut args, bytes)?;
            let gbs = bytes as f64 * repeats as f64 * 1000.0 / f64::from(milliseconds) / 1e9;
            println!(
                "qwen4_rate {base} n={tokens} items={count} grid_y={} effective_packed_bytes={bytes} \
                 repeats={repeats} elapsed_ms={:.3} us_per_launch={:.1} gbs_effective={gbs:.2} l2={} \
                 dram=not-measured",
                grid.1,
                f64::from(milliseconds),
                f64::from(milliseconds) * 1000.0 / repeats as f64,
                match bytes > DECLARED_L2_BYTES {
                    true => "beyond-declared-l2",
                    false => "within-declared-l2",
                },
            );
        }
    }
    println!(
        "qwen4_t1 {base} n=1..{LANES} items={} rows={} sampled={} worst_rel_l2={worst:.8e} status=PASS",
        items.len(),
        rows.len(),
        rows.len() != case.m,
    );
    for span in [Some(packed), Some(x), Some(y), groups]
        .into_iter()
        .flatten()
    {
        free(driver, span)?;
    }
    Ok(worst)
}

fn geometry(metadata: &Metadata, key: &str) -> Result<usize, String> {
    match metadata.get(key) {
        Some(Value::Uint(value)) => usize::try_from(*value).map_err(|error| error.to_string()),
        _ => Err(format!("the split has no {key}")),
    }
}

fn upload<T>(driver: &Driver, span: CUdeviceptr, values: &[T]) -> Result<(), String> {
    check(
        // Safety: `span` is this thread's live allocation of at least these bytes
        // and the source is a live host slice of exactly their length.
        unsafe {
            (driver.memcpy_h_to_d)(span, values.as_ptr().cast::<c_void>(), size_of_val(values))
        },
        "upload",
    )
}

fn read(driver: &Driver, span: CUdeviceptr, values: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; values * size_of::<f32>()];
    check(
        // Safety: the source span holds `values` f32 and the destination is exactly
        // that many bytes.
        unsafe { (driver.memcpy_d_to_h)(raw.as_mut_ptr().cast::<c_void>(), span, raw.len()) },
        "read back output",
    )?;
    Ok(raw
        .chunks_exact(4)
        .map(|lane| f32::from_le_bytes([lane[0], lane[1], lane[2], lane[3]]))
        .collect())
}

/// Quiet NaN over `values` f32: no ordered finite accumulation produces it, so a
/// value that is not finite afterwards was never stored by the entry.
fn poison(driver: &Driver, span: CUdeviceptr, values: usize) -> Result<(), String> {
    // Safety: the span holds `values` f32.
    check(
        unsafe { (driver.mem_set_d32)(span, POISON, values) },
        "poison",
    )
}

fn sync(driver: &Driver) -> Result<(), String> {
    // Safety: the card's context is current on this thread.
    check(unsafe { (driver.ctx_synchronize)() }, "synchronize")
}

fn free(driver: &Driver, span: CUdeviceptr) -> Result<(), String> {
    // Safety: the caller synchronized after its last submission and no launch
    // refers to this span.
    check(unsafe { (driver.mem_free)(span) }, "free span")
}
