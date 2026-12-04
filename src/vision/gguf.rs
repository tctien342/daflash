//! The pinned vision projector: identity, geometry and bound tensor views.
//!
//! `mmproj-F16.gguf` of `unsloth/Qwen3.8-Flash-Next-GGUF` at revision
//! `f5d175de2cf7f720d45d6064019a81fcf056e986`. Matrices are read from the
//! operator-trusted file and packed into immutable 16-channel F16 panels.
//! Norms, biases and positions are decoded once to `f32`. Neither a whole-file
//! copy nor a source mapping is retained.

use std::{
    fs::{File, Metadata as Stat, OpenOptions},
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    path::Path,
};

use crate::{
    kernels::decode_row,
    loader::parse_header,
    manifest::{DType, Metadata, ShardIndex, Value},
};

use super::{
    VisionError,
    kernels::{Isa, PackedMatrix},
};

/// Projector revision of the pinned text model's sibling mmproj.
pub(crate) const REVISION: &str = "f5d175de2cf7f720d45d6064019a81fcf056e986";
/// Exact byte length of the pinned file.
pub(crate) const BYTES: u64 = 904_004_000;
/// Exact byte length of the pinned Qwen4 release's `mmproj-F16.gguf`.
pub(super) const DEVICE_BYTES: u64 = 899_283_200;
/// Declared projection width of that release.
pub(super) const DEVICE_PROJECTION: usize = 2048;
/// Expected release digest, used to name the release in embedding keys.
/// Operator-trust loading does not check this digest against the supplied bytes.
pub(crate) const SHA256: [u8; 32] =
    digest(b"1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980");

pub(crate) const PATCH: usize = 16;
pub(crate) const MERGE: usize = 2;
/// Pixels per side of one image token.
pub(crate) const ALIGN: usize = PATCH * MERGE;
pub(crate) const N_EMBD: usize = 1152;
pub(crate) const N_HEAD: usize = 16;
pub(crate) const D_HEAD: usize = N_EMBD / N_HEAD;
pub(crate) const N_LAYER: usize = 27;
pub(crate) const N_FF: usize = 4304;
pub(crate) const MERGER_IN: usize = N_EMBD * MERGE * MERGE;
pub(crate) const PROJ_DIM: usize = 2560;
/// Side of the learned position grid: `num_position_embeddings` is its square.
pub(crate) const POS_SIDE: usize = 48;
/// `clip.vision.attention.layer_norm_epsilon` of the pinned asset.
pub(crate) const EPS: f32 = 1e-6;

const fn digest(hex: &[u8; 64]) -> [u8; 32] {
    const fn nibble(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("invalid pinned SHA-256"),
        }
    }
    let mut out = [0; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = nibble(hex[2 * i]) << 4 | nibble(hex[2 * i + 1]);
        i += 1;
    }
    out
}

/// A projection matrix: `rows` output rows of `cols` F16 operands, packed into
/// 16-channel panels once at load. The patch kernels are the same layout
/// collapsed over their spatial axes.
pub(crate) type Matrix = PackedMatrix;

pub(crate) struct Layer {
    pub ln1: Vec<f32>,
    pub ln1_bias: Vec<f32>,
    pub ln2: Vec<f32>,
    pub ln2_bias: Vec<f32>,
    pub qkv: Matrix,
    pub qkv_bias: Vec<f32>,
    pub attn_out: Matrix,
    pub attn_out_bias: Vec<f32>,
    pub ffn_up: Matrix,
    pub ffn_up_bias: Vec<f32>,
    pub ffn_down: Matrix,
    pub ffn_down_bias: Vec<f32>,
}

pub(crate) struct Projector {
    /// Fastest instruction set this CPU offers, detected once at load.
    pub isa: Isa,
    /// Patch kernels, one per temporal frame of the Conv3D split.
    pub patch: [Matrix; 2],
    pub patch_bias: Vec<f32>,
    /// Learned position grid, `[POS_SIDE * POS_SIDE, N_EMBD]`.
    pub position: Vec<f32>,
    pub post_ln: Vec<f32>,
    pub post_ln_bias: Vec<f32>,
    /// Merger `linear_fc1` and `linear_fc2`.
    pub merger: [Matrix; 2],
    pub merger_bias: [Vec<f32>; 2],
    pub layers: Vec<Layer>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct SourceStat {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl From<Stat> for SourceStat {
    fn from(s: Stat) -> Self {
        Self {
            dev: s.dev(),
            ino: s.ino(),
            size: s.len(),
            mtime: (s.mtime(), s.mtime_nsec()),
            ctime: (s.ctime(), s.ctime_nsec()),
        }
    }
}

/// Bound reads of the pinned header independently of the tensor file.
const HEADER_PREFIX: usize = 1 << 20;

fn open_index(path: &Path, expected: usize) -> Result<(File, SourceStat, ShardIndex), VisionError> {
    let error = |e: std::io::Error| VisionError::Asset(format!("{}: {e}", path.display()));
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .map_err(error)?;
    let stat = file.metadata().map_err(error)?;
    if !stat.is_file() || stat.len() != expected as u64 {
        return Err(VisionError::Asset(format!(
            "{}: expected a regular {expected}-byte projector",
            path.display()
        )));
    }
    let source = SourceStat::from(stat);
    let mut header = vec![0; expected.min(HEADER_PREFIX)];
    file.read_exact_at(&mut header, 0).map_err(error)?;
    let index = parse_header(&header, expected as u64).map_err(VisionError::Asset)?;
    Ok((file, source, index))
}

impl Projector {
    /// Load the operator-supplied release asset without SHA-256 verification.
    /// The operator must supply the exact release bytes. Read checked tensor
    /// ranges from one opened descriptor into bounded packing scratch.
    pub(crate) fn open(path: &Path) -> Result<Self, VisionError> {
        let (file, source, index) = open_index(path, BYTES as usize)?;
        validate(&index)?;
        let metadata = &index.metadata;
        if metadata.get("clip.vision.projection_dim") != Some(&Value::Uint(PROJ_DIM as u64)) {
            return Err(VisionError::Asset(format!(
                "pinned metadata clip.vision.projection_dim is {:?}, expected {PROJ_DIM}",
                metadata.get("clip.vision.projection_dim")
            )));
        }
        let tensor = |name: &str| {
            let info = index
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .ok_or_else(|| VisionError::Asset(format!("pinned tensor {name} is missing")))?;
            Ok::<_, VisionError>(info)
        };
        let read = |info: &crate::manifest::TensorInfo| -> Result<Vec<u8>, VisionError> {
            let mut data = vec![0; info.range.len()];
            file.read_exact_at(&mut data, info.range.start as u64)
                .map_err(|e| {
                    VisionError::Asset(format!("{}: {}: {e}", path.display(), info.name))
                })?;
            Ok(data)
        };
        let matrix = |name: &str, cols: usize, rows: usize| -> Result<Matrix, VisionError> {
            let info = tensor(name)?;
            // Dimension zero is contiguous: every axis but the last collapses
            // into the row width.
            let width: u64 = info.shape[..info.shape.len() - 1].iter().product();
            let height = info.shape[info.shape.len() - 1];
            if info.dtype != DType::F16 || width != cols as u64 || height != rows as u64 {
                return Err(VisionError::Asset(format!(
                    "pinned tensor {name} is {:?} {:?}, expected F16 [{cols}, {rows}]",
                    info.dtype, info.shape
                )));
            }
            Matrix::pack_f16_le(cols, rows, &read(info)?)
        };
        let floats = |name: &str, shape: &[u64]| -> Result<Vec<f32>, VisionError> {
            let info = tensor(name)?;
            if info.dtype != DType::F32 || info.shape != shape {
                return Err(VisionError::Asset(format!(
                    "pinned tensor {name} is {:?} {:?}, expected F32 {shape:?}",
                    info.dtype, info.shape
                )));
            }
            let mut values = vec![0f32; shape.iter().map(|&dim| dim as usize).product()];
            decode_row(DType::F32, &read(info)?, &mut values)
                .map_err(|error| VisionError::Asset(error.to_string()))?;
            Ok(values)
        };
        let vector = |name: &str, len: usize| floats(name, &[len as u64]);
        let mut layers = Vec::with_capacity(N_LAYER);
        for index in 0..N_LAYER {
            let at = |suffix: &str| format!("v.blk.{index}.{suffix}");
            layers.push(Layer {
                ln1: vector(&at("ln1.weight"), N_EMBD)?,
                ln1_bias: vector(&at("ln1.bias"), N_EMBD)?,
                ln2: vector(&at("ln2.weight"), N_EMBD)?,
                ln2_bias: vector(&at("ln2.bias"), N_EMBD)?,
                qkv: matrix(&at("attn_qkv.weight"), N_EMBD, 3 * N_EMBD)?,
                qkv_bias: vector(&at("attn_qkv.bias"), 3 * N_EMBD)?,
                attn_out: matrix(&at("attn_out.weight"), N_EMBD, N_EMBD)?,
                attn_out_bias: vector(&at("attn_out.bias"), N_EMBD)?,
                ffn_up: matrix(&at("ffn_up.weight"), N_EMBD, N_FF)?,
                ffn_up_bias: vector(&at("ffn_up.bias"), N_FF)?,
                ffn_down: matrix(&at("ffn_down.weight"), N_FF, N_EMBD)?,
                ffn_down_bias: vector(&at("ffn_down.bias"), N_EMBD)?,
            });
        }
        let projector = Self {
            isa: Isa::detect(),
            patch: [
                matrix("v.patch_embd.weight", PATCH * PATCH * 3, N_EMBD)?,
                matrix("v.patch_embd.weight.1", PATCH * PATCH * 3, N_EMBD)?,
            ],
            patch_bias: vector("v.patch_embd.bias", N_EMBD)?,
            position: floats(
                "v.position_embd.weight",
                &[N_EMBD as u64, (POS_SIDE * POS_SIDE) as u64],
            )?,
            post_ln: vector("v.post_ln.weight", N_EMBD)?,
            post_ln_bias: vector("v.post_ln.bias", N_EMBD)?,
            merger: [
                matrix("mm.0.weight", MERGER_IN, MERGER_IN)?,
                matrix("mm.2.weight", MERGER_IN, PROJ_DIM)?,
            ],
            merger_bias: [
                vector("mm.0.bias", MERGER_IN)?,
                vector("mm.2.bias", PROJ_DIM)?,
            ],
            layers,
        };
        ensure_unchanged(path, &file, &source)?;
        eprintln!("vision projector: hash skipped (operator trust); {source:?}");
        Ok(projector)
    }
}

/// The header checks every reader of the pinned projector must pass. The
/// projection width is compared by each reader against the tensor it reads.
fn validate(index: &ShardIndex) -> Result<(), VisionError> {
    let metadata = &index.metadata;
    expect_text(metadata, "general.architecture", "clip")?;
    expect_text(metadata, "general.type", "mmproj")?;
    expect_text(metadata, "clip.projector_type", "qwen3vl_merger")?;
    for (key, expected) in [
        ("clip.vision.block_count", N_LAYER as u64),
        ("clip.vision.embedding_length", N_EMBD as u64),
        ("clip.vision.attention.head_count", N_HEAD as u64),
        ("clip.vision.feed_forward_length", N_FF as u64),
        ("clip.vision.patch_size", PATCH as u64),
        ("clip.vision.spatial_merge_size", MERGE as u64),
    ] {
        if metadata.get(key) != Some(&Value::Uint(expected)) {
            return Err(VisionError::Asset(format!(
                "pinned metadata {key} is {:?}, expected {expected}",
                metadata.get(key)
            )));
        }
    }
    if metadata.get("clip.use_gelu") != Some(&Value::Bool(true)) {
        return Err(VisionError::Asset("pinned GELU flag is not set".into()));
    }
    match metadata.get("clip.vision.is_deepstack_layers") {
        Some(Value::Array(layers)) if layers.iter().all(|layer| *layer == Value::Bool(false)) => {}
        other => {
            return Err(VisionError::Asset(format!(
                "pinned DeepStack layers are {other:?}, expected none"
            )));
        }
    }
    // `v.pre_ln` would add a norm the pinned tower does not have.
    if index
        .tensors
        .iter()
        .any(|tensor| tensor.name == "v.pre_ln.weight")
    {
        return Err(VisionError::Asset(
            "pinned tower has an unexpected pre-norm".into(),
        ));
    }
    Ok(())
}

/// The validated index of the pinned projector and its opened descriptor, for a
/// device backend that reads the same release bytes without the CPU packing.
pub(super) fn device_source(path: &Path) -> Result<(File, SourceStat, ShardIndex), VisionError> {
    let (file, source, index) = open_index(path, DEVICE_BYTES as usize)?;
    validate(&index)?;
    // The pinned Qwen4 projector is wider than the QFN one, so it carries its own
    // identity: each reader opens only the release it was written for.
    if index.metadata.get("clip.vision.projection_dim")
        != Some(&Value::Uint(DEVICE_PROJECTION as u64))
    {
        return Err(VisionError::Asset(format!(
            "pinned metadata clip.vision.projection_dim is {:?}, expected {DEVICE_PROJECTION}",
            index.metadata.get("clip.vision.projection_dim")
        )));
    }
    if let Some(Value::Float(eps)) = index
        .metadata
        .get("clip.vision.attention.layer_norm_epsilon")
        && (eps - f64::from(EPS)).abs() > 1e-9
    {
        return Err(VisionError::Asset(format!(
            "pinned layer-norm epsilon is {eps}, expected {EPS}"
        )));
    }
    Ok((file, source, index))
}

/// The opened descriptor and the path still name the bytes the index was read
/// from, so a staged copy cannot mix two releases.
pub(super) fn ensure_unchanged(
    path: &Path,
    file: &File,
    source: &SourceStat,
) -> Result<(), VisionError> {
    let stat = |result: std::io::Result<Stat>| {
        result
            .map(SourceStat::from)
            .map_err(|e| VisionError::Asset(format!("{}: {e}", path.display())))
    };
    if stat(file.metadata())? != *source || stat(path.metadata())? != *source {
        return Err(VisionError::Asset(format!(
            "{}: projector changed during load",
            path.display()
        )));
    }
    Ok(())
}

fn expect_text(metadata: &Metadata, key: &str, expected: &str) -> Result<(), VisionError> {
    match metadata.get(key) {
        Some(Value::Text(text)) if text == expected => Ok(()),
        other => Err(VisionError::Asset(format!(
            "pinned metadata {key} is {other:?}, expected {expected}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_identity_is_fixed_at_build_time() {
        assert_eq!(BYTES, 904_004_000);
        assert_eq!(
            SHA256
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            "1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980"
        );
        assert_eq!(REVISION, "f5d175de2cf7f720d45d6064019a81fcf056e986");
    }

    #[test]
    fn geometry_is_consistent() {
        assert_eq!(D_HEAD, 72);
        assert_eq!(MERGER_IN, 4608);
        assert_eq!(ALIGN, 32);
        assert_eq!(POS_SIDE * POS_SIDE, 2304);
    }

    #[test]
    fn trust_mode_checks_header_and_bounds_but_not_the_tensor_digest() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "daflash-vision-trust-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let check = |data: &[u8], expected| {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&path)
                .unwrap();
            std::io::Write::write_all(&mut file, data).unwrap();
            drop(file);
            let result = open_index(&path, expected);
            std::fs::remove_file(&path).unwrap();
            result
        };
        let mut fixture = b"GGUF".to_vec();
        fixture.extend(3u32.to_le_bytes());
        fixture.extend(1u64.to_le_bytes()); // tensors
        fixture.extend(0u64.to_le_bytes()); // metadata
        fixture.extend(1u64.to_le_bytes());
        fixture.push(b'w');
        fixture.extend(1u32.to_le_bytes()); // rank
        fixture.extend(1u64.to_le_bytes()); // extent
        fixture.extend(1u32.to_le_bytes()); // f16
        fixture.extend(0u64.to_le_bytes()); // offset
        fixture.resize(66, 0); // aligned data starts at 64
        for bits in [0x3c00u16, 0x4000] {
            fixture[64..].copy_from_slice(&bits.to_le_bytes());
            let (file, _, index) = check(&fixture, 66).unwrap();
            let mut bytes = [0; 2];
            file.read_exact_at(&mut bytes, index.tensors[0].range.start as u64)
                .unwrap();
            assert_eq!(bytes, bits.to_le_bytes());
        }
        assert!(check(&fixture, 67).is_err());
        assert!(check(&fixture[..65], 65).is_err());
        fixture[0] = 0;
        assert!(check(&fixture, 66).is_err());
        fixture[0] = b'G';

        // A tensor outside the read prefix is still bounded by logical EOF.
        fixture[49..57].copy_from_slice(&(HEADER_PREFIX as u64).to_le_bytes());
        fixture.resize(HEADER_PREFIX + 66, 0);
        let (_, _, index) = check(&fixture, fixture.len()).unwrap();
        assert_eq!(
            index.tensors[0].range,
            HEADER_PREFIX + 64..HEADER_PREFIX + 66
        );
        fixture.pop();
        assert!(check(&fixture, fixture.len()).is_err());
    }

    #[test]
    fn another_architecture_or_projector_is_rejected() {
        let mut metadata = Metadata::new();
        metadata.insert("general.architecture".into(), Value::Text("clip".into()));
        metadata.insert(
            "clip.projector_type".into(),
            Value::Text("qwen3vl_merger".into()),
        );
        assert!(expect_text(&metadata, "general.architecture", "clip").is_ok());
        assert!(expect_text(&metadata, "clip.projector_type", "qwen3vl_merger").is_ok());
        assert!(expect_text(&metadata, "clip.projector_type", "siglip").is_err());
        assert!(expect_text(&metadata, "clip.projector_type", "llava").is_err());
        metadata.insert(
            "clip.projector_type".into(),
            Value::Text("qwen25vl_merger".into()),
        );
        assert!(expect_text(&metadata, "clip.projector_type", "qwen3vl_merger").is_err());
    }
}
