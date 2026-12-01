//! Shared plumbing for the `q5_down` acceptance target: the pinned-shard plane
//! stack, the layer-0 pack fixture, the G1 capture reader, the comparator and
//! the environment parsers. The feature files are included at the target root
//! and reach these items through `use support::*`.

use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    str,
};

use sha2::{Digest, Sha256};

use daflash::{
    kernels::dot_row,
    loader::{TensorView, VerifiedShard},
    manifest::DType,
};

use super::q5_plane::{DeviceStats, ExpertBackend, FfnExpert};

/// The routed down projection: 640 inputs, 2,560 outputs per expert.
pub(crate) const WIDTH: usize = 640;
pub(crate) const ROWS: usize = 2_560;
/// Gate/up routed projections store 2,560 inputs and 640 outputs per expert.
pub(crate) const GATE_WIDTH: usize = 2_560;
pub(crate) const GATE_ROWS: usize = 640;
pub(crate) const EXPERTS: usize = 512;
/// A raw projection is one dot per row, so it must match its reference within
/// one relative unit in 10^6. Anything downstream of SiLU, a weighted sum or a
/// second projection compounds the codec error and is held to 10^-5.
pub(crate) const RELATIVE_LIMIT: f64 = 1e-6;
pub(crate) const EFFECT_LIMIT: f64 = 1e-5;
/// A 133-node capture's manifest is a few kilobytes; the read stays bounded.
pub(crate) const MANIFEST_BYTES: usize = 64 * 1024;
/// Physical GPU 0 then GPU 1, in the order `DAFLASH_Q5_GPU_UUIDS` names them.
pub(crate) const CARDS: usize = 2;

/// The six routed planes `DAFLASH_EXPERT_CASES` must name, in order: the layer
/// and the stored type of its `ffn_gate_exps` or `ffn_down_exps` tensor.
pub(crate) const EXPERT_MATRIX: [(usize, DType); 6] = [
    (0, DType::Q5_0),
    (0, DType::IQ3XXS),
    (4, DType::IQ4XS),
    (7, DType::IQ4NL),
    (8, DType::IQ2S),
    (8, DType::Q2_0),
];

/// Layer 0's routed MoE planes: an IQ3_XXS gate/up over 2,560 inputs and the
/// Q5_0 down the expert matrix already checks one plane at a time.
const MOE_GATE: &str = "blk.0.ffn_gate_exps.weight";
const MOE_UP: &str = "blk.0.ffn_up_exps.weight";
const MOE_DOWN: &str = "blk.0.ffn_down_exps.weight";
/// Layer 0's shared expert: a Q6_K gate/up, a Q8_0 down and the F32 router row.
const MOE_SHEXP_GATE: &str = "blk.0.ffn_gate_shexp.weight";
const MOE_SHEXP_UP: &str = "blk.0.ffn_up_shexp.weight";
const MOE_SHEXP_DOWN: &str = "blk.0.ffn_down_shexp.weight";
const MOE_SHEXP_ROUTER: &str = "blk.0.ffn_gate_inp_shexp.weight";

/// Canonical `nvidia-smi` UUID text to native API byte order.
fn parse_uuid(text: &str) -> [u8; 16] {
    let hex: String = text
        .trim()
        .trim_start_matches("GPU-")
        .chars()
        .filter(|&c| c != '-')
        .collect();
    assert!(
        hex.len() == 32 && hex.chars().all(|c| c.is_ascii_hexdigit()),
        "\"{text}\" is not a 16-byte UUID"
    );
    let mut uuid = [0; 16];
    for (byte, pair) in uuid.iter_mut().zip(hex.as_bytes().chunks_exact(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
    }
    assert!(uuid != [0; 16], "\"{text}\" is the nil UUID");
    uuid
}

pub(crate) fn digest(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Comparison {
    pub(crate) differing_rows: usize,
    pub(crate) differing_bits: u32,
    pub(crate) max_relative: f64,
}

/// Equality is the contract and a bounded relative difference is the only
/// tolerated deviation. A non-finite value on either side fails before the
/// equality test, so identical NaNs or infinities cannot pass. The sign of
/// zero is a bit difference with a zero relative error and is reported, and a
/// relative error needs a finite, nonzero reference.
pub(crate) fn compare(gpu: &[f32], cpu: &[f32], limit: f64) -> Result<Comparison, String> {
    if gpu.len() != cpu.len() {
        return Err(format!(
            "device {} values, reference {}",
            gpu.len(),
            cpu.len()
        ));
    }
    let mut comparison = Comparison {
        differing_rows: 0,
        differing_bits: 0,
        max_relative: 0.0,
    };
    for (row, (&device, &reference)) in gpu.iter().zip(cpu).enumerate() {
        if !device.is_finite() || !reference.is_finite() {
            return Err(format!("row {row}: {device} vs {reference} is not finite"));
        }
        if device.to_bits() == reference.to_bits() {
            continue;
        }
        // After the finiteness check, equal values with different bits are the
        // opposite signed zeros: a bit difference with no numeric distance.
        let relative = if device == reference {
            0.0
        } else {
            if reference == 0.0 {
                return Err(format!("row {row}: {device} vs an exact zero"));
            }
            let relative =
                (f64::from(device) - f64::from(reference)).abs() / reference.abs() as f64;
            if relative > limit {
                return Err(format!(
                    "row {row}: {device} vs {reference} is {relative:e}"
                ));
            }
            relative
        };
        comparison.differing_rows += 1;
        comparison.differing_bits += (device.to_bits() ^ reference.to_bits()).count_ones();
        comparison.max_relative = comparison.max_relative.max(relative);
    }
    Ok(comparison)
}

/// Compares one readback with its CPU reference and prints the per-vector
/// evidence, including both hashes.
pub(crate) fn report(
    case: usize,
    label: &str,
    expert: usize,
    gpu: &[f32],
    cpu: &[f32],
    limit: f64,
) {
    assert_eq!(
        gpu.len(),
        cpu.len(),
        "case {case} {label}: {} of {} rows",
        gpu.len(),
        cpu.len()
    );
    let comparison = compare(gpu, cpu, limit)
        .unwrap_or_else(|error| panic!("case {case} expert {expert} {label}: {error}"));
    println!(
        "case {case} expert {expert} {label} rows {} gate {} bitwise_exact {} \
         differing_rows {} differing_bits {} max_relative {:e} gpu_sha256 {} cpu_sha256 {}",
        cpu.len(),
        if comparison.differing_rows == 0 {
            "exact"
        } else {
            "bounded"
        },
        comparison.differing_rows == 0,
        comparison.differing_rows,
        comparison.differing_bits,
        comparison.max_relative,
        digest(gpu),
        digest(cpu),
    );
}

pub(crate) fn env_path(name: &str) -> PathBuf {
    PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("{name} must name an input")))
}

/// The trace slice is one `width`-f32 activation; the read stays bounded.
pub(crate) fn read_operand(path: &Path, width: usize) -> Vec<f32> {
    let mut raw = Vec::with_capacity(width * 4);
    let file = fs::File::open(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    file.take(width as u64 * 4 + 1)
        .read_to_end(&mut raw)
        .unwrap();
    assert_eq!(
        raw.len(),
        width * 4,
        "operand is not one {width}-value slice"
    );
    let operand: Vec<f32> = raw
        .chunks_exact(4)
        .map(|lane| f32::from_le_bytes([lane[0], lane[1], lane[2], lane[3]]))
        .collect();
    assert!(
        operand.iter().all(|value| value.is_finite()),
        "operand is not finite"
    );
    operand
}

/// Stored geometry of one routed plane: its tensor suffix, packed input width
/// and output rows. Gate/up projects 2,560→640 and down 640→2,560.
pub(crate) fn geometry(dtype: DType) -> (&'static str, usize, usize) {
    match dtype {
        DType::IQ2S | DType::IQ3XXS | DType::IQ4XS => {
            ("ffn_gate_exps.weight", GATE_WIDTH, GATE_ROWS)
        }
        DType::Q5_0 | DType::IQ4NL | DType::Q2_0 => ("ffn_down_exps.weight", WIDTH, ROWS),
        other => panic!("{other:?} is not a routed expert type"),
    }
}

/// One opened tensor stack: a routed expert's planes or a single shared plane.
/// Every extent is checked against the header once, so a later plane slice is
/// bounded by the span the shard's own index declared.
pub(crate) struct Stack<'a> {
    pub(crate) dtype: DType,
    width: usize,
    row_bytes: usize,
    rows: usize,
    bytes: &'a [u8],
}

pub(crate) fn stack<'a>(
    bank: &'a TensorView,
    dtype: DType,
    width: usize,
    rows: usize,
    planes: usize,
) -> Stack<'a> {
    let info = bank.info();
    assert_eq!(info.dtype, dtype, "{} stored type", info.name);
    let shape: Vec<u64> = if planes > 1 {
        vec![width as u64, rows as u64, planes as u64]
    } else {
        vec![width as u64, rows as u64]
    };
    assert_eq!(info.shape, shape, "{} shape", info.name);
    let row_bytes = dtype
        .row_bytes(width as u64)
        .unwrap_or_else(|| panic!("{} row does not fit {dtype:?}", info.name));
    assert_eq!(
        bank.bytes().len(),
        row_bytes * rows * planes,
        "{} byte span",
        info.name
    );
    Stack {
        dtype,
        width,
        row_bytes,
        rows,
        bytes: bank.bytes(),
    }
}

impl<'a> Stack<'a> {
    /// The packed bytes of one expert plane, bounded by the stored span.
    pub(crate) fn expert(&self, expert: usize) -> &'a [u8] {
        let plane = self.row_bytes * self.rows;
        let offset = expert * plane;
        assert!(
            offset + plane <= self.bytes.len(),
            "expert {expert} is outside the stored span"
        );
        &self.bytes[offset..offset + plane]
    }

    /// Every row of one expert plane dotted with `input`, in row order.
    pub(crate) fn project(&self, expert: usize, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.width, "operand width");
        self.expert(expert)
            .chunks_exact(self.row_bytes)
            .map(|row| dot_row(self.dtype, row, input).unwrap())
            .collect()
    }
}

/// Layer 0's seven stored MoE tensors from one verified shard snapshot: the
/// routed IQ3_XXS gate/up and Q5_0 down over all experts, the shared Q6_K
/// gate/up and Q8_0 down, and the F32 shared-router row. Every accessor checks
/// the extent it hands out against the shard's own index, so a plane slice
/// stays inside the span the pack declared.
pub(crate) struct Layer0Pack {
    gate: TensorView,
    up: TensorView,
    down: TensorView,
    shexp_gate: TensorView,
    shexp_up: TensorView,
    shexp_down: TensorView,
    router: TensorView,
}

impl Layer0Pack {
    /// Resolves the seven tensors; a shard without one of them is not the pack.
    pub(crate) fn new(shard: &VerifiedShard) -> Self {
        let bank = |name: &str| {
            shard
                .tensor(name)
                .unwrap_or_else(|| panic!("shard 2 has no {name}"))
        };
        Self {
            gate: bank(MOE_GATE),
            up: bank(MOE_UP),
            down: bank(MOE_DOWN),
            shexp_gate: bank(MOE_SHEXP_GATE),
            shexp_up: bank(MOE_SHEXP_UP),
            shexp_down: bank(MOE_SHEXP_DOWN),
            router: bank(MOE_SHEXP_ROUTER),
        }
    }

    /// Routed gate/up IQ3_XXS and down Q5_0 of one expert plane.
    pub(crate) fn routed(&self, id: usize) -> FfnExpert<'_> {
        FfnExpert {
            gate: self.gate().expert(id),
            up: self.up().expert(id),
            down: self.down().expert(id),
        }
    }

    /// The shared Q6_K gate/up and Q8_0 down; one plane, so its ID is 0.
    pub(crate) fn shared(&self) -> FfnExpert<'_> {
        FfnExpert {
            gate: self.shared_gate().expert(0),
            up: self.shared_up().expert(0),
            down: self.shared_down().expert(0),
        }
    }

    /// The stored F32 shared-router row, one value per gate/up input.
    pub(crate) fn router(&self) -> &[u8] {
        let info = self.router.info();
        assert_eq!(info.dtype, DType::F32, "{MOE_SHEXP_ROUTER} stored type");
        assert_eq!(info.shape, [GATE_WIDTH as u64], "{MOE_SHEXP_ROUTER} shape");
        assert_eq!(
            self.router.bytes().len(),
            4 * GATE_WIDTH,
            "{MOE_SHEXP_ROUTER} bytes"
        );
        self.router.bytes()
    }

    pub(crate) fn gate(&self) -> Stack<'_> {
        stack(&self.gate, DType::IQ3XXS, GATE_WIDTH, GATE_ROWS, EXPERTS)
    }

    pub(crate) fn up(&self) -> Stack<'_> {
        stack(&self.up, DType::IQ3XXS, GATE_WIDTH, GATE_ROWS, EXPERTS)
    }

    pub(crate) fn down(&self) -> Stack<'_> {
        stack(&self.down, DType::Q5_0, WIDTH, ROWS, EXPERTS)
    }

    pub(crate) fn shared_gate(&self) -> Stack<'_> {
        stack(&self.shexp_gate, DType::Q6K, GATE_WIDTH, GATE_ROWS, 1)
    }

    pub(crate) fn shared_up(&self) -> Stack<'_> {
        stack(&self.shexp_up, DType::Q6K, GATE_WIDTH, GATE_ROWS, 1)
    }

    pub(crate) fn shared_down(&self) -> Stack<'_> {
        stack(&self.shexp_down, DType::Q8_0, WIDTH, ROWS, 1)
    }
}

/// One G1 capture directory: `manifest.tsv` names every recorded node and the
/// exact f32 length its `{seq:03}-{name}.f32le` file was written with, so a read
/// is checked against the capture's own declaration and never the file size.
pub(crate) struct Trace {
    dir: PathBuf,
    entries: Vec<(String, usize)>,
}

impl Trace {
    pub(crate) fn read(dir: &Path) -> Self {
        let path = dir.join("manifest.tsv");
        let mut raw = Vec::new();
        fs::File::open(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
            .take(MANIFEST_BYTES as u64 + 1)
            .read_to_end(&mut raw)
            .unwrap();
        assert!(
            raw.len() <= MANIFEST_BYTES,
            "{} is larger than a capture manifest",
            path.display()
        );
        let text =
            str::from_utf8(&raw).unwrap_or_else(|_| panic!("{} is not UTF-8", path.display()));
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("seq\tname\tlen"),
            "{} heading",
            path.display()
        );
        let mut entries: Vec<(String, usize)> = Vec::new();
        for (at, line) in lines.enumerate() {
            let mut fields = line.split('\t');
            let mut field = |what: &str| {
                fields
                    .next()
                    .unwrap_or_else(|| panic!("manifest row {at} has no {what}"))
            };
            assert_eq!(
                field("seq")
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("row {at} seq")),
                at,
                "manifest row {at} is out of order"
            );
            let name = field("name").to_owned();
            let len: usize = field("len")
                .parse()
                .unwrap_or_else(|_| panic!("row {at} of {name} has no length"));
            assert!(
                fields.next().is_none(),
                "manifest row {at} has extra fields"
            );
            entries.push((name, len));
        }
        assert!(!entries.is_empty(), "{} is empty", path.display());
        Self {
            dir: dir.to_path_buf(),
            entries,
        }
    }

    /// One captured tensor, exactly `wire` values long as the manifest and the
    /// file must both agree.
    pub(crate) fn values(&self, name: &str, wire: usize) -> Vec<f32> {
        let found: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, (entry, _))| entry == name)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            found.len(),
            1,
            "{name} appears {} times in the manifest",
            found.len()
        );
        self.values_at(found[0], name, wire)
    }

    /// Every occurrence of `name` in manifest order, each exactly `wire` values
    /// long. A node the capture recorded once per rank appears that many times.
    #[allow(dead_code)] // the M5 residency check reads repeated occurrences
    pub(crate) fn occurrences(&self, name: &str, wire: usize) -> Vec<Vec<f32>> {
        let found: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, (entry, _))| entry == name)
            .map(|(at, _)| at)
            .collect();
        assert!(!found.is_empty(), "{name} is not in the manifest");
        found
            .into_iter()
            .map(|at| self.values_at(at, name, wire))
            .collect()
    }

    fn values_at(&self, at: usize, name: &str, wire: usize) -> Vec<f32> {
        let declared = self.entries[at].1;
        assert_eq!(declared, wire, "{name} is {declared} values, not {wire}");
        read_operand(&self.dir.join(format!("{at:03}-{name}.f32le")), wire)
    }
}

pub(crate) fn env_uuids() -> [[u8; 16]; CARDS] {
    let text = env::var("DAFLASH_Q5_GPU_UUIDS").expect("DAFLASH_Q5_GPU_UUIDS");
    let parts: Vec<&str> = text.split(',').collect();
    assert_eq!(
        parts.len(),
        CARDS,
        "DAFLASH_Q5_GPU_UUIDS is not physical GPU 0 and GPU 1"
    );
    let uuids = [parse_uuid(parts[0]), parse_uuid(parts[1])];
    assert_ne!(uuids[0], uuids[1], "both entries name the same device");
    uuids
}

pub(crate) fn stats(backend: &ExpertBackend, uuid: [u8; 16]) -> DeviceStats {
    backend
        .stats(uuid)
        .unwrap_or_else(|| panic!("device {uuid:02x?} has no counters"))
}
