//! PRO-02/PRO-03: additive LoRA contributions for the canonical base projections.
//!
//! The loader, factor pairing and `alpha / rank` scaling port llama.cpp
//! `src/llama-adapter.{h,cpp}` at 74e7f44650e264c311e777cd894e24f9847dc050 (MIT,
//! `LICENSE.ggml`). Factor validation and the zero-strength no-op port Basalt
//! `src/models/qwen4exp/{swift_lora,atomic_lora}.cpp` at
//! 8471072850205167958f474f5898f1a5fb8d8902 (MIT, derived in part from Strata,
//! `LICENSE.basalt`).

use std::{collections::BTreeMap, collections::BTreeSet, ops::Range};

use crate::{
    kernels,
    loader::parse_shard,
    manifest::{DType, Metadata, ShardIndex, TensorInfo, Value},
};

pub mod peft;

/// The architecture both the base pack and the adapter must declare.
const ARCHITECTURE: &str = "qwen4exp";

/// Canonical base projections an adapter may modify: the name found in an adapter, the
/// canonical base projection it modifies, and the rows of that projection's output it
/// writes. `attn_qkv` and `attn_gate` are the `[qkv, z]` spans of the fused GDN
/// `attn_qkv_gate` projection that the pinned converter emits unmerged.
const TARGETS: [(&str, &str, Rows); 11] = [
    ("attn_q", "attn_q", Rows::All),
    ("attn_k", "attn_k", Rows::All),
    ("attn_v", "attn_v", Rows::All),
    ("attn_output", "attn_output", Rows::All),
    ("attn_qkv_gate", "attn_qkv_gate", Rows::All),
    ("attn_qkv", "attn_qkv_gate", Rows::Qkv),
    ("attn_gate", "attn_qkv_gate", Rows::Gate),
    ("ssm_out", "ssm_out", Rows::All),
    ("ffn_gate_shexp", "ffn_gate_shexp", Rows::All),
    ("ffn_up_shexp", "ffn_up_shexp", Rows::All),
    ("ffn_down_shexp", "ffn_down_shexp", Rows::All),
];

#[derive(Clone, Copy)]
enum Rows {
    All,
    /// The leading `[q, k, v]` rows of `attn_qkv_gate`.
    Qkv,
    /// The trailing `z` rows of `attn_qkv_gate`.
    Gate,
}

/// The canonical base projections of one verified base pack, with their `(in, out)`
/// widths. An adapter resolves against this inventory, so it can neither introduce a
/// projection nor resize one.
#[derive(Debug)]
pub struct Inventory {
    projections: BTreeMap<String, (usize, usize)>,
    /// The GDN value-head order from the base pack's `ssm` metadata. Absent when the index
    /// carries no such metadata; metadata that is present but inconsistent is an error.
    /// The PEFT V-head order this pack needs, when its `ssm` metadata describes one.
    v_layout: Option<peft::VLayout>,
}

impl Inventory {
    /// Read the canonical projections of one verified base index. `base_sha256` is the digest the
    /// caller verified for this very index; `expected` is the hash an adapter was configured
    /// against, refused when it names another pack, so a foreign adapter cannot be applied to a
    /// pack that merely shares its architecture. Other tensors (embeddings, norms, routed
    /// experts, HC tables) are not targets; a canonical name that is not a positive matrix is an
    /// error, not a skipped projection.
    pub fn from_index(
        index: &ShardIndex,
        base_sha256: &[u8; 32],
        expected: Option<&[u8; 32]>,
    ) -> Result<Self, String> {
        if expected.is_some_and(|expected| expected != base_sha256) {
            return Err("adapter names a different base pack hash than the verified one".into());
        }
        if text(&index.metadata, "general.architecture") != Some(ARCHITECTURE) {
            return Err(format!(
                "base pack general.architecture must be {ARCHITECTURE:?}"
            ));
        }
        let mut projections = BTreeMap::new();
        for tensor in &index.tensors {
            let Some((layer, projection)) = split_name(&tensor.name) else {
                continue;
            };
            match TARGETS.iter().find(|(name, _, _)| *name == projection) {
                Some((_, canonical, Rows::All)) => {
                    let dims = matrix(&tensor.name, &tensor.shape)?;
                    projections.insert(format!("blk.{layer}.{canonical}.weight"), dims);
                }
                _ => continue,
            }
        }
        if projections.is_empty() {
            return Err("base pack has no canonical projections".into());
        }
        Ok(Self {
            projections,
            v_layout: peft::layout(&index.metadata)?,
        })
    }

    /// Resolve one adapter pair onto its base projection and check both factors' widths
    /// before either is decoded. `a` is `(in, rank)` and `b` is `(rank, out)` in ggml
    /// reading order; the returned rank is the one the pair shares.
    fn checked(
        &self,
        name: &str,
        a: (usize, usize),
        b: (usize, usize),
    ) -> Result<(Target, usize), String> {
        let target = self.target(name)?;
        let (in_features, rank) = a;
        let (b_rank, out_features) = b;
        if rank != b_rank {
            return Err(format!(
                "adapter tensors for {name:?} disagree on the rank ({rank} against {b_rank})"
            ));
        }
        if (in_features, out_features) != (target.in_features, target.rows.len()) {
            return Err(format!(
                "adapter tensor {name:?} is {in_features}×{out_features}, but {} wants {}×{}",
                target.name,
                target.in_features,
                target.rows.len()
            ));
        }
        Ok((target, rank))
    }

    /// Resolve one adapter tensor's base name onto the canonical projection, its
    /// widths and the rows of that projection's output the contribution writes.
    fn target(&self, name: &str) -> Result<Target, String> {
        let Some((layer, projection)) = split_name(name) else {
            return Err(format!(
                "adapter target {name:?} is not blk.<layer>.<projection>.weight"
            ));
        };
        let Some(&(_, canonical, rows)) = TARGETS.iter().find(|(part, _, _)| *part == projection)
        else {
            return Err(format!(
                "adapter target {name:?}: {}",
                unsupported(projection)
            ));
        };
        let name = format!("blk.{layer}.{canonical}.weight");
        let Some(&(in_features, out_features)) = self.projections.get(&name) else {
            return Err(format!(
                "adapter target {name:?} is not a canonical projection of this base pack"
            ));
        };
        let rows = match rows {
            Rows::All => 0..out_features,
            Rows::Qkv | Rows::Gate => {
                // `z` is as wide as the layer's `ssm_out` input, the value dimension it
                // gates, so the fused split comes from the base pack.
                let Some(z) = self
                    .projections
                    .get(&format!("blk.{layer}.ssm_out.weight"))
                    .map(|&(width, _)| width)
                    .filter(|&z| z < out_features)
                else {
                    return Err(format!(
                        "adapter target {name:?} has no fused GDN split in this base pack"
                    ));
                };
                match rows {
                    Rows::Gate => out_features - z..out_features,
                    _ => 0..out_features - z,
                }
            }
        };
        Ok(Target {
            name,
            in_features,
            out_features,
            rows,
        })
    }
}

/// Where one adapter contribution writes inside its canonical base projection.
struct Target {
    name: String,
    in_features: usize,
    /// The base projection's full output width.
    out_features: usize,
    rows: Range<usize>,
}

/// One validated llama.cpp GGUF adapter, grouped by canonical base projection.
#[derive(Debug)]
pub struct Adapter {
    entries: BTreeMap<String, Entry>,
}

impl Adapter {
    /// Add every contribution for `name` to `w0x`, the base projection's full output.
    /// A projection with no contribution is a no-op once `weight` is finite.
    pub fn apply(&self, name: &str, weight: f32, x: &[f32], w0x: &mut [f32]) -> Result<(), String> {
        if !weight.is_finite() {
            return Err(format!("LoRA weight for {name:?} is not finite"));
        }
        let Some(entry) = self.entries.get(name) else {
            return Ok(());
        };
        if x.len() != entry.in_features {
            return Err(format!(
                "{name:?} reads {} inputs, got {}",
                entry.in_features,
                x.len()
            ));
        }
        if w0x.len() != entry.out_features {
            return Err(format!(
                "{name:?} writes {} rows, got {}",
                entry.out_features,
                w0x.len()
            ));
        }
        if weight == 0.0 {
            return Ok(());
        }
        for contribution in &entry.contributions {
            contribution.apply(weight, x, &mut w0x[contribution.rows.clone()]);
        }
        Ok(())
    }
}

/// One checked factor pair, ready to insert: `a` is `rank` rows of `in_features` and `b`
/// is `out_features` rows of `rank`, both finite and already in ggml order.
struct Pair {
    target: Target,
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

/// Insert one checked pair into the entries it contributes to. `alpha` scales it by
/// `alpha / rank`; `None` scales by 1, as an absent or zero alpha does in llama.cpp.
fn insert(entries: &mut BTreeMap<String, Entry>, pair: Pair, alpha: Option<f32>) {
    let Pair { target, rank, a, b } = pair;
    let contribution = Contribution {
        scale: alpha.map_or(1.0, |alpha| alpha / rank as f32),
        rows: target.rows,
        rank,
        a,
        b,
    };
    entries
        .entry(target.name.clone())
        .or_insert_with(|| Entry {
            in_features: target.in_features,
            out_features: target.out_features,
            contributions: Vec::new(),
        })
        .contributions
        .push(contribution);
}

/// Finish the entries into one adapter, refusing two contributions that claim the same
/// rows: the fused GDN projection and one of its halves must not both apply.
fn finish(entries: BTreeMap<String, Entry>) -> Result<Adapter, String> {
    for (name, entry) in &entries {
        let mut rows: Vec<&Range<usize>> = entry
            .contributions
            .iter()
            .map(|contribution| &contribution.rows)
            .collect();
        rows.sort_by_key(|rows| rows.start);
        if rows.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(format!(
                "adapter contributions to {name:?} write overlapping rows"
            ));
        }
    }
    Ok(Adapter { entries })
}

#[derive(Debug)]
struct Entry {
    in_features: usize,
    out_features: usize,
    contributions: Vec<Contribution>,
}

/// One factor pair and the rows of its base projection's output it adds to.
#[derive(Debug)]
struct Contribution {
    rows: Range<usize>,
    rank: usize,
    /// `A` is `rank × in`, `B` is `out × rank`.
    a: Vec<f32>,
    b: Vec<f32>,
    /// `alpha / rank`, or 1 without an alpha.
    scale: f32,
}

impl Contribution {
    /// Add `weight · scale · B(Ax)` to `y`, the contribution's rows, in `f64` with one
    /// final `f32` rounding per output row.
    fn apply(&self, weight: f32, x: &[f32], y: &mut [f32]) {
        let gain = f64::from(weight) * f64::from(self.scale);
        let mut inner = vec![0f64; self.rank];
        for (sum, row) in inner.iter_mut().zip(self.a.chunks_exact(x.len())) {
            *sum = row
                .iter()
                .zip(x)
                .map(|(&a, &x)| f64::from(a) * f64::from(x))
                .sum();
        }
        for (out, row) in y.iter_mut().zip(self.b.chunks_exact(self.rank)) {
            let delta: f64 = row
                .iter()
                .zip(&inner)
                .map(|(&b, &inner)| f64::from(b) * inner)
                .sum();
            *out = (f64::from(*out) + gain * delta) as f32;
        }
    }
}

/// Validate one llama.cpp GGUF adapter against the base pack's projections.
///
/// The file must declare `general.type = adapter`, `adapter.type = lora` and the
/// `qwen4exp` architecture, must carry no aLoRA invocation tokens, and every tensor
/// must be a `.lora_a`/`.lora_b` factor of a canonical projection: M1 fails closed
/// instead of ignoring an adapter feature it cannot apply. Factors stay `f32` and
/// `adapter.lora.alpha` scales them by `alpha / rank`; an absent or zero alpha scales
/// by 1, as in llama.cpp.
pub fn load_gguf(bytes: &[u8], inventory: &Inventory) -> Result<Adapter, String> {
    let index = parse_shard(bytes)?;
    require(&index.metadata, "general.type", "adapter")?;
    require(&index.metadata, "adapter.type", "lora")?;
    require(&index.metadata, "general.architecture", ARCHITECTURE)?;
    if index
        .metadata
        .contains_key("adapter.alora.invocation_tokens")
    {
        return Err("aLoRA invocation tokens are not supported".into());
    }
    let alpha = match index.metadata.get("adapter.lora.alpha") {
        None => None,
        // The scale is carried as `f32`, so a `f64` that overflows or underflows the cast
        // would silently change it: reject instead of scaling by 1 behind the caller's back.
        Some(Value::Float(value)) => {
            let alpha = *value as f32;
            if !value.is_finite() || !alpha.is_finite() || (*value != 0.0 && alpha == 0.0) {
                return Err("adapter.lora.alpha must be a finite f32".into());
            }
            Some(alpha).filter(|&alpha| alpha != 0.0)
        }
        _ => return Err("adapter.lora.alpha must be a finite f32".into()),
    };

    let mut pairs: BTreeMap<&str, [Option<&TensorInfo>; 2]> = BTreeMap::new();
    for tensor in &index.tensors {
        let (name, slot) = if let Some(name) = tensor.name.strip_suffix(".lora_a") {
            (name, 0)
        } else if let Some(name) = tensor.name.strip_suffix(".lora_b") {
            (name, 1)
        } else {
            return Err(format!(
                "adapter tensor {:?} is not a LoRA factor",
                tensor.name
            ));
        };
        pairs.entry(name).or_default()[slot] = Some(tensor);
    }
    if pairs.is_empty() {
        return Err("adapter has no LoRA factors".into());
    }

    let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
    for (name, factors) in pairs {
        let (a, b) = match factors {
            [Some(a), Some(b)] => (a, b),
            [a, _] => {
                let missing = if a.is_none() { "lora_a" } else { "lora_b" };
                return Err(format!("adapter tensor {name:?} is missing its {missing}"));
            }
        };
        // GGML dimension zero is contiguous, so `A` is `[in, rank]` and `B` is
        // `[rank, out]`; llama.cpp rejects a pair whose ranks disagree as untransposed.
        let (target, rank) =
            inventory.checked(name, matrix(&a.name, &a.shape)?, matrix(&b.name, &b.shape)?)?;
        insert(
            &mut entries,
            Pair {
                target,
                rank,
                a: decode(a, bytes)?,
                b: decode(b, bytes)?,
            },
            alpha,
        );
    }
    finish(entries)
}

/// PRO-02: reject a duplicate configured adapter name and a non-finite weight. A
/// weight of 0 is the no-op case and stays valid.
pub fn validate_weights<'a>(
    weights: impl IntoIterator<Item = (&'a str, f32)>,
) -> Result<(), String> {
    let mut names = BTreeSet::new();
    for (name, weight) in weights {
        if !names.insert(name) {
            return Err(format!("adapter {name:?} is configured twice"));
        }
        if !weight.is_finite() {
            return Err(format!("adapter {name:?} has a non-finite weight"));
        }
    }
    Ok(())
}

/// Split `blk.<layer>.<projection>.weight` into its layer and projection.
fn split_name(name: &str) -> Option<(u32, &str)> {
    let (layer, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    let projection = rest.strip_suffix(".weight")?;
    let canonical = layer.bytes().all(|byte| byte.is_ascii_digit())
        && (layer.len() == 1 || !layer.starts_with('0'));
    if !canonical || projection.is_empty() || projection.contains('.') {
        return None;
    }
    Some((layer.parse().ok()?, projection))
}

fn unsupported(projection: &str) -> String {
    if projection.ends_with("_exps") {
        "routed-expert adapters are not supported".into()
    } else if projection.contains("hc") {
        "HC adapters are not supported".into()
    } else {
        "not a canonical base projection of this architecture".into()
    }
}

/// A positive `(in, out)` matrix.
fn matrix(name: &str, shape: &[u64]) -> Result<(usize, usize), String> {
    let [in_features, out_features] = shape else {
        return Err(format!("{name:?} is not a matrix"));
    };
    match (
        usize::try_from(*in_features),
        usize::try_from(*out_features),
    ) {
        (Ok(in_features), Ok(out_features)) if in_features > 0 && out_features > 0 => {
            Ok((in_features, out_features))
        }
        _ => Err(format!("{name:?} has zero or unaddressable dimensions")),
    }
}

/// Decode one factor row-major into a finite `f32` buffer. Factors are dense `F32`, `F16` or
/// `BF16`, as llama.cpp and PEFT write them. The declared range must hold exactly the
/// tensor's rows, so a short or padded range cannot decode unnoticed.
fn decode(tensor: &TensorInfo, bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !matches!(tensor.dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Err(format!(
            "adapter tensor {:?} is {:?}, not F32, F16 or BF16",
            tensor.name, tensor.dtype
        ));
    }
    let (width, rows) = matrix(&tensor.name, &tensor.shape)?;
    let stride = tensor
        .dtype
        .row_bytes(tensor.shape[0])
        .ok_or_else(|| format!("adapter tensor {:?} has no row width", tensor.name))?;
    let packed = bytes
        .get(tensor.range.clone())
        .ok_or_else(|| format!("adapter tensor {:?} lies outside the file", tensor.name))?;
    let extent = stride
        .checked_mul(rows)
        .ok_or_else(|| format!("adapter tensor {:?} has an unaddressable size", tensor.name))?;
    if packed.len() != extent {
        return Err(format!(
            "adapter tensor {:?} occupies {} bytes, its {rows} rows need {extent}",
            tensor.name,
            packed.len()
        ));
    }
    let mut values = Vec::new();
    let mut row = vec![0f32; width];
    for packed in packed.chunks_exact(stride) {
        kernels::decode_row(tensor.dtype, packed, &mut row)
            .map_err(|error| format!("adapter tensor {:?}: {error}", tensor.name))?;
        if row.iter().any(|value| !value.is_finite()) {
            return Err(format!("adapter tensor {:?} is not finite", tensor.name));
        }
        values.extend_from_slice(&row);
    }
    Ok(values)
}

fn text<'a>(metadata: &'a Metadata, key: &str) -> Option<&'a str> {
    match metadata.get(key) {
        Some(Value::Text(value)) => Some(value),
        _ => None,
    }
}

fn require(metadata: &Metadata, key: &str, expected: &str) -> Result<(), String> {
    match metadata.get(key) {
        Some(Value::Text(value)) if value == expected => Ok(()),
        Some(Value::Text(value)) => Err(format!("{key} is {value:?}, expected {expected:?}")),
        Some(_) => Err(format!("{key} is not a string, expected {expected:?}")),
        None => Err(format!("{key} is missing, expected {expected:?}")),
    }
}

#[cfg(test)]
mod tests;
