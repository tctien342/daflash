//! Opt-in MMVQ decode projections. The existing wave owns stream scheduling,
//! packed weight residency, output rank order and the terminal readback.

use super::{CUdeviceptr, CUfunction, CUmodule, Driver, allocate, check, moe_ffn::*};
use crate::manifest::DType;
use std::{
    ffi::{CStr, CString, c_void},
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr,
};

#[cfg(test)]
#[path = "expert_mmvq_qualification.rs"]
mod qualification;

pub(crate) const CONFIG: &str = "DAFLASH_EXPERT_MMVQ_DIR";
const HEADER: &str = "dtype\twidth\trows\tncols\tnwarps\twarp\trpb\tbpr\tsmall_k\tsymbol";
const Q2_SYMBOL: &str = "daflash_expert_q2_0_mmvq_v1";
const GATE_BLOCKS: u32 = 80;
const DOWN_BLOCKS: u32 = 32;
const Q8_BYTES: usize = 36;
const MAX_RANKS: usize = 11;

const CASES: [(DType, usize, usize); 9] = [
    (DType::IQ2S, WIDTH, HIDDEN),
    (DType::IQ3XXS, WIDTH, HIDDEN),
    (DType::IQ4XS, WIDTH, HIDDEN),
    (DType::Q6K, WIDTH, HIDDEN),
    (DType::Q8_0, WIDTH, HIDDEN),
    (DType::Q2_0, HIDDEN, WIDTH),
    (DType::IQ4NL, HIDDEN, WIDTH),
    (DType::Q5_0, HIDDEN, WIDTH),
    (DType::Q8_0, HIDDEN, WIDTH),
];

fn case(dtype: DType, width: usize, rows: usize) -> Option<usize> {
    CASES
        .iter()
        .position(|&tuple| tuple == (dtype, width, rows))
}

pub(crate) fn supports(gate: DType, down: DType) -> bool {
    case(gate, WIDTH, HIDDEN).is_some() && case(down, HIDDEN, WIDTH).is_some()
}

struct Spec<'a> {
    name: &'a str,
    warps: u32,
    grid: u32,
    bpr: u32,
}

/// The sealed build derives rows from the selected upstream instantiations.
/// Never infer a DaFlash dtype or a custom Q2 layout from a ggml type number.
fn specs(tsv: &str) -> Result<Vec<Spec<'_>>, String> {
    let mut lines = tsv.lines();
    if lines.next() != Some(HEADER) {
        return Err("wrong MMVQ manifest header".into());
    }
    let mut slots: [Option<Spec<'_>>; 9] = std::array::from_fn(|_| None);
    let mut seen = [[false; 8]; 9];
    for line in lines {
        let f: Vec<_> = line.split('\t').collect();
        if f.len() != 10 {
            return Err("wrong MMVQ manifest row".into());
        }
        let dtype = match f[0] {
            "IQ2_S" => DType::IQ2S,
            "IQ3_XXS" => DType::IQ3XXS,
            "IQ4_XS" => DType::IQ4XS,
            "Q6_K" => DType::Q6K,
            "Q8_0" => DType::Q8_0,
            "Q2_0" => DType::Q2_0,
            "IQ4_NL" => DType::IQ4NL,
            "Q5_0" => DType::Q5_0,
            _ => return Err("unknown MMVQ dtype".into()),
        };
        let number = |i: usize| {
            f[i].parse::<u32>()
                .map_err(|_| "invalid MMVQ geometry".to_owned())
        };
        let (width, rows, n, warps, warp, rpb, bpr, small) = (
            number(1)?,
            number(2)?,
            number(3)?,
            number(4)?,
            number(5)?,
            number(6)?,
            number(7)?,
            number(8)?,
        );
        let i = case(dtype, width as usize, rows as usize).ok_or("unsupported MMVQ shape")?;
        if !(1..=8).contains(&n)
            || seen[i][(n - 1) as usize]
            || !matches!(warps, 1 | 2 | 4 | 8)
            || warp != 32
            || !matches!(rpb, 1 | 2 | 4 | 8)
            || !rows.is_multiple_of(rpb)
            || small > u32::from(n == 1)
            || f[9].is_empty()
            || !f[9].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err("invalid or duplicate MMVQ binding".into());
        }
        if dtype == DType::Q2_0 {
            if (warps, rpb, bpr, small, f[9]) != (4, 4, 10, 0, Q2_SYMBOL) {
                return Err("wrong custom Q2_0 binding".into());
            }
        } else {
            let (blocks, _) = dtype.block();
            if bpr as usize != width as usize / blocks || !f[9].starts_with("_Z13mul_mat_vec_q") {
                return Err("wrong stock MMVQ binding".into());
            }
        }
        seen[i][(n - 1) as usize] = true;
        if n == 1 {
            slots[i] = Some(Spec {
                name: f[9],
                warps,
                grid: rows / rpb,
                bpr,
            });
        }
    }
    if seen.iter().flatten().any(|&it| !it) {
        return Err("incomplete MMVQ manifest".into());
    }
    Ok(slots
        .into_iter()
        .map(|it| it.expect("complete manifest"))
        .collect())
}

fn module(driver: &Driver, path: &Path) -> Result<CUmodule, String> {
    let name = CString::new(path.as_os_str().as_bytes()).map_err(|_| "invalid MMVQ image path")?;
    let mut image = ptr::null_mut();
    // SAFETY: caller made the owning context current; the out slot and path are live.
    check(
        unsafe { (driver.module_load)(&mut image, name.as_ptr()) },
        "load MMVQ module",
    )?;
    if image.is_null() {
        return Err("MMVQ module is null".into());
    }
    Ok(image)
}

fn entry(driver: &Driver, image: CUmodule, symbol: &CStr) -> Result<CUfunction, String> {
    let mut fun = ptr::null_mut();
    // SAFETY: caller holds the current context and this loaded module.
    check(
        unsafe { (driver.module_get_function)(&mut fun, image, symbol.as_ptr()) },
        "bind MMVQ entry",
    )
    .map_err(|err| format!("{}: {err}", symbol.to_string_lossy()))?;
    if fun.is_null() {
        return Err("MMVQ entry is null".into());
    }
    Ok(fun)
}

#[derive(Clone, Copy)]
pub(super) struct Project {
    fun: CUfunction,
    grid: u32,
    warps: u32,
    bpr: u32,
    width: u32,
    rows: u32,
    custom: bool,
}

macro_rules! args {
    ($($arg:ident),+ $(,)?) => { [$(ptr::from_mut(&mut $arg).cast::<c_void>()),+] };
}

/// SAFETY: entry, stream and parameter spans belong to the current context.
unsafe fn launch(
    driver: &Driver,
    stream: *mut c_void,
    fun: CUfunction,
    grid: (u32, u32),
    block: (u32, u32),
    params: &mut [*mut c_void],
    label: &str,
) -> Result<(), String> {
    // SAFETY: parameter addresses remain live through the Driver call.
    check(
        unsafe {
            (driver.launch_kernel)(
                fun,
                grid.0,
                grid.1,
                1,
                block.0,
                block.1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        label,
    )
}

impl Project {
    /// SAFETY: checked row extent and prepared Q8_1 encoding for this entry;
    /// weights, input and output are local and remain live through the wave.
    pub(super) unsafe fn enqueue(
        self,
        driver: &Driver,
        stream: *mut c_void,
        mut plane: CUdeviceptr,
        mut y: CUdeviceptr,
        mut out: CUdeviceptr,
    ) -> Result<(), String> {
        let mut ys = if self.width == WIDTH as u32 {
            GATE_BLOCKS
        } else {
            DOWN_BLOCKS
        };
        let mut rows = self.rows;
        if self.custom {
            let mut cols = 1u32;
            // SAFETY: this custom Q2 binding has the six-argument local ABI.
            return unsafe {
                launch(
                    driver,
                    stream,
                    self.fun,
                    (self.grid, 1),
                    (128, 1),
                    &mut args![plane, y, out, cols, ys, rows],
                    "MMVQ Q2_0 projection",
                )
            };
        }
        let mut ids = 0u64;
        let mut fusion = [0u64; 10]; // sealed 80 B by-value ABI, dense and unfused
        let mut width = self.width;
        let mut channels = [0u32; 3];
        let mut bpr = self.bpr;
        let (mut ratio, mut samples) = ([0u32, 0, 1], [0u32, 0, 1]);
        let (mut cx, mut cy, mut cd, mut sx, mut sy, mut sd, mut id_stride) =
            (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        // SAFETY: upstream dense projection ABI at the sealed revision; block.y is warps.
        unsafe {
            launch(
                driver,
                stream,
                self.fun,
                (self.grid, 1),
                (32, self.warps),
                &mut args![
                    plane, y, ids, fusion, out, width, channels, bpr, ys, rows, ratio, cx, cy, cd,
                    samples, sx, sy, sd, id_stride
                ],
                "MMVQ projection",
            )
        }
    }
}

/// Same-context scratch and bindings; the outer backend owns context retirement.
/// No uploads or asynchronous work are issued during admission.
pub(super) struct Decode {
    entries: [Project; 9],
    encode: CUfunction,
    silu: CUfunction,
    pub(super) raw: CUdeviceptr,
    pub(super) gate_y: CUdeviceptr,
    pub(super) down_y: CUdeviceptr,
    activated: CUdeviceptr,
}

impl Decode {
    pub(super) fn bytes(&self) -> usize {
        (WIDTH + MAX_RANKS * HIDDEN) * 4
            + (GATE_BLOCKS as usize + MAX_RANKS * DOWN_BLOCKS as usize) * Q8_BYTES
    }

    /// SAFETY: context is current before budget measurement, owns modules and
    /// scratch, and will keep them through every use or quarantine on failure.
    pub(super) unsafe fn open(driver: &Driver, dir: &Path) -> Result<Self, String> {
        let content = std::fs::read_to_string(dir.join("adoption-entries.tsv"))
            .map_err(|err| format!("read MMVQ manifest: {err}"))?;
        let specs = specs(&content)?;
        let mmvq = module(driver, &dir.join("mmvq.cubin"))?;
        let q2 = module(driver, &dir.join("q2_0.cubin"))?;
        let encode = entry(
            driver,
            module(driver, &dir.join("q8_1.cubin"))?,
            c"_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3",
        )?;
        let silu = entry(
            driver,
            module(driver, &dir.join("silu.cubin"))?,
            c"daflash_swiglu_640_v1",
        )?;
        let entries = CASES
            .into_iter()
            .zip(specs)
            .map(|((dtype, width, rows), spec)| {
                let custom = dtype == DType::Q2_0;
                let name = CString::new(spec.name).map_err(|_| "invalid MMVQ entry name")?;
                Ok(Project {
                    fun: entry(driver, if custom { q2 } else { mmvq }, &name)?,
                    grid: spec.grid,
                    warps: spec.warps,
                    bpr: spec.bpr,
                    width: width as u32,
                    rows: rows as u32,
                    custom,
                })
            })
            .collect::<Result<Vec<_>, String>>()?
            .try_into()
            .ok()
            .unwrap();
        // SAFETY: fixed, disjoint spans on this owning context, before arena sizing.
        unsafe {
            Ok(Self {
                entries,
                encode,
                silu,
                raw: allocate(driver, WIDTH * 4)?,
                gate_y: allocate(driver, GATE_BLOCKS as usize * Q8_BYTES)?,
                down_y: allocate(driver, MAX_RANKS * DOWN_BLOCKS as usize * Q8_BYTES)?,
                activated: allocate(driver, MAX_RANKS * HIDDEN * 4)?,
            })
        }
    }

    pub(super) fn project(&self, dtype: DType, down: bool) -> Result<Project, String> {
        let (width, rows) = if down {
            (HIDDEN, WIDTH)
        } else {
            (WIDTH, HIDDEN)
        };
        case(dtype, width, rows)
            .map(|i| self.entries[i])
            .ok_or_else(|| "unsupported MMVQ projection".into())
    }

    /// SAFETY: the raw copy, output and stream are local and correctly ordered.
    pub(super) unsafe fn encode_gate(
        &self,
        driver: &Driver,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: admitted one-row raw and encoded spans.
        unsafe { self.quantize(driver, stream, self.raw, self.gate_y, WIDTH, WIDTH, 1) }
    }

    /// SAFETY: gate/up for these exact ranks have finished or precede this on
    /// the same stream. Every temporary is disjoint from wave output.
    pub(super) unsafe fn encode_down(
        &self,
        driver: &Driver,
        stream: *mut c_void,
        output: CUdeviceptr,
        count: usize,
    ) -> Result<(), String> {
        if !(1..=MAX_RANKS).contains(&count) {
            return Err("invalid MMVQ rank count".into());
        }
        for i in 0..count {
            let mut gate = output + (i * 2 * HIDDEN * 4) as u64;
            let mut up = gate + (HIDDEN * 4) as u64;
            let mut dest = self.activated + (i * HIDDEN * 4) as u64;
            // SAFETY: initialized disjoint operands, one stream orders their readers.
            unsafe {
                launch(
                    driver,
                    stream,
                    self.silu,
                    (5, 1),
                    (128, 1),
                    &mut args![gate, up, dest],
                    "MMVQ SiLU",
                )?;
            }
        }
        // SAFETY: the stream orders this full slab after all SiLU writers.
        unsafe {
            self.quantize(
                driver,
                stream,
                self.activated,
                self.down_y,
                HIDDEN,
                1024,
                count,
            )
        }
    }

    unsafe fn quantize(
        &self,
        driver: &Driver,
        stream: *mut c_void,
        mut x: CUdeviceptr,
        mut y: CUdeviceptr,
        width: usize,
        padded: usize,
        count: usize,
    ) -> Result<(), String> {
        let (mut width, mut stride, mut s2, mut s3, mut pad, mut count, mut div) = (
            width as i64,
            width as i64,
            0i64,
            0i64,
            padded as i64,
            count as u32,
            [0u32, 0, 1],
        );
        // SAFETY: upstream pinned quantize_q8_1 ABI and validated F32/Q8_1 shape.
        unsafe {
            launch(
                driver,
                stream,
                self.encode,
                ((padded / 256) as u32, count),
                (256, 1),
                &mut args![x, y, width, stride, s2, s3, pad, count, div],
                "MMVQ Q8_1 encode",
            )
        }
    }
}

pub(super) fn down_operand(root: CUdeviceptr, rank: usize) -> CUdeviceptr {
    root + (rank * DOWN_BLOCKS as usize * Q8_BYTES) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    fn manifest() -> String {
        let names = [
            "IQ2_S", "IQ3_XXS", "IQ4_XS", "Q6_K", "Q8_0", "Q2_0", "IQ4_NL", "Q5_0", "Q8_0",
        ];
        let mut text = format!("{HEADER}\n");
        for ((dtype, width, rows), name) in CASES.into_iter().zip(names) {
            let bpr = width / dtype.block().0;
            let rpb = if dtype == DType::Q2_0 { 4 } else { 1 };
            let symbol = if dtype == DType::Q2_0 {
                Q2_SYMBOL
            } else {
                "_Z13mul_mat_vec_q_fixture"
            };
            for cols in 1..=8 {
                writeln!(
                    text,
                    "{name}\t{width}\t{rows}\t{cols}\t4\t32\t{rpb}\t{bpr}\t0\t{symbol}"
                )
                .unwrap();
            }
        }
        text
    }

    #[test]
    fn mmvq_manifest_requires_every_typed_shape() {
        let full = manifest();
        let bound = specs(&full).unwrap();
        assert_eq!(bound.len(), 9);
        assert_eq!(bound[5].grid, 640);
        assert_eq!(bound[5].name, Q2_SYMBOL);
        assert_eq!(bound[4].grid, HIDDEN as u32);
        assert_eq!(bound[8].grid, WIDTH as u32);
        assert!(
            specs(
                full.lines()
                    .take(72)
                    .collect::<Vec<_>>()
                    .join("\n")
                    .as_str()
            )
            .is_err()
        );
        assert!(specs(&(full.clone() + full.lines().nth(1).unwrap())).is_err());
        assert!(specs(&full.replacen("Q2_0", "42", 1)).is_err());
        assert!(specs(&full.replacen(Q2_SYMBOL, "_Z13mul_mat_vec_q_fake", 1)).is_err());
    }

    #[test]
    fn mmvq_down_offsets_include_quantizer_padding() {
        assert_eq!(GATE_BLOCKS as usize * Q8_BYTES, 2880);
        assert_eq!(down_operand(0, 1), 1152);
        assert_eq!(down_operand(0, MAX_RANKS), 12_672);
    }
}
