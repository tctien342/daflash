//! PRO-02/PRO-03: PEFT safetensors adapters.
//!
//! The module names, the `base_model.model.` wrapper and the grouped→tiled V head
//! permutation port `convert_lora_to_gguf.py`, `gguf-py/gguf/tensor_mapping.py` and
//! `conversion/qwen.py`'s `_LinearAttentionVReorderBase` at
//! 74e7f44650e264c311e777cd894e24f9847dc050 (MIT, `LICENSE.ggml`). The file layout is
//! huggingface/safetensors' documented header.

use std::{collections::BTreeMap, fmt, marker::PhantomData, ops::Range};

use serde::{
    Deserialize, Deserializer,
    de::{self, MapAccess, Visitor},
};
use serde_json::Value as Json;

use super::{Adapter, Inventory, Pair, decode, finish, insert, matrix};
use crate::manifest::{DType, Metadata, TensorInfo, Value};

/// The PEFT module suffixes this slice applies, the canonical adapter projection each one
/// becomes and the part of the GDN value block the base pack's layout reorders. Ported from
/// the pinned tensor mapping; a module absent from this table is refused with its name.
const TARGETS: [(&str, &str, V); 10] = [
    ("self_attn.q_proj", "attn_q", V::None),
    ("self_attn.k_proj", "attn_k", V::None),
    ("self_attn.v_proj", "attn_v", V::None),
    ("self_attn.o_proj", "attn_output", V::None),
    ("linear_attn.in_proj_qkv", "attn_qkv", V::Qkv),
    ("linear_attn.in_proj_z", "attn_gate", V::Z),
    ("linear_attn.out_proj", "ssm_out", V::Out),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp", V::None),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp", V::None),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp", V::None),
];

/// The `adapter_config.json` fields that change what a factor pair means, each with the value of
/// its own type that means "not requested". PEFT switches a feature off with a boolean, a
/// selector with a string, a pattern or module list with an empty list or table, so any other
/// value is an unsupported setting and is refused by name. Fields not listed here do not change
/// the factors' meaning and are ignored, as is the safetensors `__metadata__` block.
const REFUSED: [(&str, Unused); 12] = [
    ("alora_invocation_tokens", Unused::List),
    ("alpha_pattern", Unused::Map),
    ("bias", Unused::None),
    ("fan_in_fan_out", Unused::Off),
    ("invocation_string", Unused::Null),
    ("layer_replication", Unused::List),
    ("modules_to_save", Unused::List),
    ("rank_pattern", Unused::Map),
    ("use_alora", Unused::Off),
    ("use_dora", Unused::Off),
    ("use_qalora", Unused::Off),
    ("use_rslora", Unused::Off),
];

/// The value a refused config field must hold for the feature to be off. `null` is no value at
/// all, so it is off for every field.
enum Unused {
    Off,
    None,
    List,
    Map,
    Null,
}

impl Unused {
    fn holds(&self, value: &Json) -> bool {
        match (self, value) {
            (_, Json::Null) => true,
            (Unused::Off, Json::Bool(set)) => !set,
            (Unused::None, Json::String(mode)) => mode == "none",
            (Unused::List, Json::Array(items)) => items.is_empty(),
            (Unused::Map, Json::Object(entries)) => entries.is_empty(),
            _ => false,
        }
    }
}

/// Validate one PEFT adapter against the base pack's projections.
///
/// `config` is `adapter_config.json` and `bytes` is `adapter_model.safetensors`. The
/// config's rank must be the rank every pair carries, so a per-module rank or alpha
/// pattern cannot slip through as a uniform scale, and its alpha must be a positive finite
/// number. Every factor must be a rank-2 `F32`, `F16` or `BF16` tensor of a base
/// projection, the entries must tile the data buffer with no overlap, hole or trailing
/// bytes, and each pair must be complete. Fused `in_proj_qkvz` adapters, norm vectors,
/// embeddings and mergekit extras are refused, not skipped.
pub fn load_peft(
    bytes: &[u8],
    adapter_config: &[u8],
    inventory: &Inventory,
) -> Result<Adapter, String> {
    let (declared_rank, alpha) = config(adapter_config)?;

    let mut pairs: BTreeMap<String, [Option<(TensorInfo, V)>; 2]> = BTreeMap::new();
    for (tensor, info) in parse(bytes)? {
        let (name, v) = target(&tensor)?;
        let slot = if tensor.ends_with(".lora_A.weight") {
            0
        } else {
            1
        };
        let holder = pairs.entry(name.clone()).or_default();
        if holder[slot].is_some() {
            let role = if slot == 0 { "lora_A" } else { "lora_B" };
            return Err(format!(
                "adapter targets {name:?} with more than one {role} factor"
            ));
        }
        holder[slot] = Some((info, v));
    }
    if pairs.is_empty() {
        return Err("adapter has no LoRA factors".into());
    }

    let mut entries = BTreeMap::new();
    for (name, factors) in pairs {
        let ((a, _), (b, v)) = match factors {
            [Some(a), Some(b)] => (a, b),
            [a, _] => {
                let missing = if a.is_none() { "lora_A" } else { "lora_B" };
                return Err(format!("adapter tensor {name:?} is missing its {missing}"));
            }
        };
        // `lora_A` is `[rank, in]` and `lora_B` `[out, rank]` in torch order, which the parser
        // already stores as `(in, rank)` and `(rank, out)` in ggml reading order.
        let (target, rank) = inventory.checked(
            &name,
            matrix(&a.name, &a.shape)?,
            matrix(&b.name, &b.shape)?,
        )?;
        if rank != declared_rank {
            return Err(format!(
                "adapter tensor {name:?} has rank {rank}, adapter_config.json declares r = {declared_rank}"
            ));
        }
        // The layout is checked before either factor is decoded, and its order is built after.
        let reorder = v.reorder(inventory, (target.in_features, target.rows.len()), &name)?;
        let (mut a_values, mut b_values) = (decode(&a, bytes)?, decode(&b, bytes)?);
        if let Some((layout, start)) = reorder {
            let order = layout.order();
            match start {
                Some(start) => follow_rows(&mut b_values, rank, start, &order),
                None => follow_columns(&mut a_values, layout.width(), &order),
            }
        }
        insert(
            &mut entries,
            Pair {
                target,
                rank,
                a: a_values,
                b: b_values,
            },
            Some(alpha),
        );
    }
    finish(entries)
}

/// Which part of a factor pair the grouped→tiled V permutation rewrites.
#[derive(Clone, Copy)]
enum V {
    /// No value heads: `q`, `k`, `v`, `o` and the shared expert.
    None,
    /// The `in_proj_qkv` output rows after its `q` and `k` halves.
    Qkv,
    /// Every `in_proj_z` output row: the gate multiplies the V output position by position.
    Z,
    /// The `out_proj` input columns.
    Out,
}

impl V {
    /// Check this factor's GDN part against the base projection's `(in, out)` widths. `Some(row)`
    /// is the first `B` output row to permute, `None` permutes `A`'s input columns; a pack that
    /// sets `prism.hadamard.gdn_v_grouped` has already tiled V, so its factors are refused.
    fn reorder(
        self,
        inventory: &Inventory,
        (in_features, out_features): (usize, usize),
        name: &str,
    ) -> Result<Option<(VLayout, Option<usize>)>, String> {
        if matches!(self, V::None) {
            return Ok(None);
        }
        let Some(layout) = inventory.v_layout else {
            return Err(format!(
                "adapter tensor {name:?} targets a GDN projection, but the base pack carries no ssm layout"
            ));
        };
        if layout.grouped {
            return Err(format!(
                "adapter tensor {name:?} targets a GDN projection of a pack that sets prism.hadamard.gdn_v_grouped"
            ));
        }
        let start = match self {
            V::None => unreachable!(),
            V::Qkv => {
                let qk = 2 * layout.group();
                if out_features != qk.saturating_add(layout.width()) {
                    return Err(format!(
                        "adapter tensor {name:?} writes {out_features} rows, the base pack's ssm layout expects {qk} q/k rows and {} V rows",
                        layout.width()
                    ));
                }
                Some(qk)
            }
            V::Z => {
                if out_features != layout.width() {
                    return Err(format!(
                        "adapter tensor {name:?} writes {out_features} rows, the base pack's ssm layout expects {} V rows",
                        layout.width()
                    ));
                }
                Some(0)
            }
            V::Out => {
                if in_features != layout.width() {
                    return Err(format!(
                        "adapter tensor {name:?} reads {in_features} columns, the base pack's ssm layout expects {} V columns",
                        layout.width()
                    ));
                }
                None
            }
        };
        Ok(Some((layout, start)))
    }
}

/// Read `adapter_config.json`: the plain-LoRA rank and alpha, or the reason the adapter
/// needs a feature this slice does not apply.
fn config(json: &[u8]) -> Result<(usize, f32), String> {
    let Unique(config): Unique<Json> =
        serde_json::from_slice(json).map_err(|error| format!("adapter_config.json: {error}"))?;
    if let Some(peft_type) = config
        .get("peft_type")
        .filter(|ty| ty.as_str() != Some("LORA"))
    {
        return Err(format!(
            "adapter_config.json peft_type = {peft_type} is not LORA"
        ));
    }
    for (key, unused) in REFUSED {
        let Some(value) = config.get(key).filter(|&value| !unused.holds(value)) else {
            continue;
        };
        return Err(format!(
            "adapter_config.json {key} = {value} is not supported"
        ));
    }
    let Some(rank) = config
        .get("r")
        .and_then(Json::as_u64)
        .and_then(|rank| usize::try_from(rank).ok())
        .filter(|&rank| rank > 0)
    else {
        return Err("adapter_config.json r must be a positive integer".into());
    };
    let Some(alpha) = config
        .get("lora_alpha")
        .and_then(Json::as_f64)
        .map(|alpha| alpha as f32)
    else {
        return Err("adapter_config.json lora_alpha must be a positive finite number".into());
    };
    // Also catches an `f64` that an `f32` cannot hold.
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err("adapter_config.json lora_alpha must be a positive finite number".into());
    }
    Ok((rank, alpha))
}

/// Resolve one safetensors tensor name onto the canonical adapter projection it modifies
/// and the V part its factors carry.
///
/// The wrapper is stripped only when it is exactly `base_model.model.`, as PEFT writes it,
/// and the module path must then be one of `layers`, `model.layers` or
/// `model.language_model.layers`, which cover a bare `AutoModel` and both wrapper depths of
/// the causal model. A tensor that is not a `.lora_A.weight` or `.lora_B.weight` factor is
/// refused with its name.
fn target(tensor: &str) -> Result<(String, V), String> {
    let path = tensor
        .strip_suffix(".lora_A.weight")
        .or_else(|| tensor.strip_suffix(".lora_B.weight"))
        .ok_or_else(|| format!("adapter tensor {tensor:?} is not a PEFT LoRA factor"))?;
    let path = path.strip_prefix("base_model.model.").unwrap_or(path);
    let path = path
        .strip_prefix("model.language_model.")
        .or_else(|| path.strip_prefix("model."))
        .unwrap_or(path);
    let Some((layer, module)) = path
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return Err(format!(
            "adapter tensor {tensor:?} is not layers.<N>.<module>.lora_A or .lora_B"
        ));
    };
    let canonical = layer.bytes().all(|byte| byte.is_ascii_digit())
        && (layer.len() == 1 || !layer.starts_with('0'));
    if !canonical {
        return Err(format!(
            "adapter tensor {tensor:?} has a non-canonical layer"
        ));
    }
    let layer = layer
        .parse::<u32>()
        .map_err(|_| format!("adapter tensor {tensor:?} has an unaddressable layer"))?;
    let Some(&(_, projection, v)) = TARGETS.iter().find(|(name, _, _)| *name == module) else {
        return Err(format!(
            "adapter tensor {tensor:?}: module {module:?} is not a LoRA projection this architecture applies"
        ));
    };
    Ok((format!("blk.{layer}.{projection}.weight"), v))
}

/// Derive the GDN value-head order from the base pack's `ssm` metadata. Missing keys leave no
/// layout; a set that is present but inconsistent is an error.
pub(super) fn layout(metadata: &Metadata) -> Result<Option<VLayout>, String> {
    let grouped = match metadata.get("prism.hadamard.gdn_v_grouped") {
        None => false,
        Some(Value::Bool(grouped)) => *grouped,
        Some(_) => return Err("prism.hadamard.gdn_v_grouped is not a bool".into()),
    };
    let number = |key: &str| match metadata.get(&format!("qwen4exp.ssm.{key}")) {
        None => Ok(None),
        Some(Value::Uint(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("qwen4exp.ssm.{key} is not a uint")),
    };
    let (Some(key_heads), Some(value_heads), Some(head_dim)) = (
        number("group_count")?,
        number("time_step_rank")?,
        number("state_size")?,
    ) else {
        return Ok(None);
    };
    let (key_heads, value_heads, head_dim) = (
        usize::try_from(key_heads).ok().filter(|&n| n > 0),
        usize::try_from(value_heads).ok().filter(|&n| n > 0),
        usize::try_from(head_dim).ok().filter(|&n| n > 0),
    );
    let (Some(key_heads), Some(value_heads), Some(head_dim)) = (key_heads, value_heads, head_dim)
    else {
        return Err("ssm group_count, time_step_rank and state_size must be positive".into());
    };
    let Some(per_key) = value_heads
        .checked_div(key_heads)
        .filter(|_| value_heads % key_heads == 0)
    else {
        return Err(format!(
            "ssm time_step_rank {value_heads} is not a multiple of group_count {key_heads}"
        ));
    };
    // Checked so `VLayout::width` cannot overflow.
    key_heads
        .checked_mul(per_key)
        .and_then(|heads| heads.checked_mul(head_dim))
        .ok_or("ssm group_count, time_step_rank and state_size overflow")?;
    Ok(Some(VLayout {
        key_heads,
        per_key,
        head_dim,
        grouped,
    }))
}

/// The GDN value-head order: `key_heads` groups of `per_key` value heads of `head_dim` values
/// each. HF and PEFT factors store the value heads grouped by key head
/// (`[G0_v0..v{r-1}, G1_v0..]`) while ggml broadcasts them tiled (`[G0_v0, G1_v0, ..]`).
#[derive(Debug, Clone, Copy)]
pub(super) struct VLayout {
    key_heads: usize,
    per_key: usize,
    head_dim: usize,
    /// The pack already stores the V heads grouped, so a tiled factor cannot be reordered into it.
    grouped: bool,
}

impl VLayout {
    /// Values one `q` (or `k`) projection carries: one head per group.
    fn group(&self) -> usize {
        self.key_heads * self.head_dim
    }

    /// Values in a V block: every value head of every group.
    fn width(&self) -> usize {
        self.key_heads * self.per_key * self.head_dim
    }

    /// Tiled element `t` reads grouped element `order()[t]`.
    fn order(&self) -> Vec<usize> {
        (0..self.width())
            .map(|tiled| {
                let (head, lane) = (tiled / self.head_dim, tiled % self.head_dim);
                let grouped = head % self.key_heads * self.per_key + head / self.key_heads;
                grouped * self.head_dim + lane
            })
            .collect()
    }
}

/// Replace the `order.len()` rows of `width` values that start at row `start` with the same rows
/// in the tiled order.
fn follow_rows(data: &mut [f32], width: usize, start: usize, order: &[usize]) {
    let source = data[start * width..(start + order.len()) * width].to_vec();
    let rows = data[start * width..].chunks_exact_mut(width);
    for (row, &from) in rows.zip(order) {
        row.copy_from_slice(&source[from * width..(from + 1) * width]);
    }
}

/// Apply the tiled order inside every `width`-wide row of `data`.
fn follow_columns(data: &mut [f32], width: usize, order: &[usize]) {
    let mut source = vec![0f32; width];
    for row in data.chunks_exact_mut(width) {
        source.copy_from_slice(row);
        for (value, &from) in row.iter_mut().zip(order) {
            *value = source[from];
        }
    }
}

/// The `dtype`/`shape`/`data_offsets` entry a safetensors header maps each tensor to, and the
/// writer's `__metadata__` string table. Nothing else is admitted: a header value that is
/// neither is refused, and a tensor entry that repeats or misses a field is a typed error.
#[derive(Deserialize)]
#[serde(untagged)]
enum HeaderEntry {
    Tensor(TensorEntry),
    /// The writer's own bookkeeping: the map is only here so serde checks that its values are
    /// strings, so nothing reads it.
    #[allow(dead_code)]
    Metadata(BTreeMap<String, String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// Parse a `.safetensors` file into its tensors, in ggml reading order: dimension zero is the
/// contiguous row width. The entries must tile the data buffer exactly, so a truncated file, a
/// hole and two tensors claiming one range are all errors.
fn parse(bytes: &[u8]) -> Result<Vec<(String, TensorInfo)>, String> {
    let head: [u8; 8] = bytes
        .get(..8)
        .and_then(|head| head.try_into().ok())
        .ok_or("safetensors file is shorter than its 8-byte header length")?;
    let data_start = usize::try_from(u64::from_le_bytes(head))
        .ok()
        .and_then(|length| length.checked_add(8))
        .ok_or("safetensors header length is unaddressable")?;
    let header = std::str::from_utf8(
        bytes
            .get(8..data_start)
            .ok_or("safetensors header length exceeds the file")?,
    )
    .map_err(|_| "safetensors header is not UTF-8")?;
    let Unique(header): Unique<HeaderEntry> =
        serde_json::from_str(header).map_err(|error| format!("safetensors header: {error}"))?;
    let data = bytes[data_start..].len();

    let mut tensors = Vec::with_capacity(header.len());
    for (name, entry) in header {
        let TensorEntry {
            dtype,
            shape,
            data_offsets: [begin, end],
        } = match entry {
            HeaderEntry::Tensor(entry) => entry,
            HeaderEntry::Metadata(_) if name == "__metadata__" => continue,
            HeaderEntry::Metadata(_) => {
                return Err(format!("safetensors entry {name:?} is not a tensor"));
            }
        };
        let Ok([rows, width]) = <[u64; 2]>::try_from(shape) else {
            return Err(format!("safetensors tensor {name:?} is not rank 2"));
        };
        let (Some(rows), Some(width)) = (
            usize::try_from(rows).ok().filter(|&dim| dim > 0),
            usize::try_from(width).ok().filter(|&dim| dim > 0),
        ) else {
            return Err(format!(
                "safetensors tensor {name:?} has a zero or unaddressable dimension"
            ));
        };
        let dtype = match dtype.as_str() {
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            other => {
                return Err(format!(
                    "safetensors tensor {name:?} is {other}, not F32, F16 or BF16"
                ));
            }
        };
        let (Ok(begin), Ok(end)) = (usize::try_from(begin), usize::try_from(end)) else {
            return Err(format!(
                "safetensors tensor {name:?} has unaddressable offsets"
            ));
        };
        let size = width
            .checked_mul(dtype.block().1)
            .and_then(|row| row.checked_mul(rows))
            .ok_or_else(|| format!("safetensors tensor {name:?} has an unaddressable size"))?;
        if end < begin || end - begin != size {
            return Err(format!(
                "safetensors tensor {name:?} occupies {} bytes, its {rows}×{width} rows need {size}",
                end.saturating_sub(begin)
            ));
        }
        if end > data {
            return Err(format!(
                "safetensors tensor {name:?} lies outside the data buffer"
            ));
        }
        tensors.push((
            name.clone(),
            TensorInfo {
                name,
                shape: vec![width as u64, rows as u64],
                dtype,
                range: data_start + begin..data_start + end,
            },
        ));
    }

    let mut tiled: Vec<Range<usize>> = tensors
        .iter()
        .map(|(_, info)| info.range.start - data_start..info.range.end - data_start)
        .collect();
    tiled.sort_by_key(|range| range.start);
    let mut cursor = 0usize;
    for range in &tiled {
        if range.start != cursor {
            return Err(format!(
                "safetensors entries do not tile the data buffer at offset {cursor}"
            ));
        }
        cursor = range.end;
    }
    if cursor != data {
        return Err(format!(
            "safetensors data buffer holds {data} bytes, its entries tile {cursor}"
        ));
    }
    Ok(tensors)
}

/// A JSON object that keeps every key once: `serde_json::Value` and a plain map silently keep the
/// last of duplicate keys, which would let a second tensor name replace the first.
struct Unique<V>(BTreeMap<String, V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for Unique<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(UniqueVisitor(PhantomData))
    }
}

struct UniqueVisitor<V>(PhantomData<V>);

impl<'de, V: Deserialize<'de>> Visitor<'de> for UniqueVisitor<V> {
    type Value = Unique<V>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object with unique keys")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut entries = BTreeMap::new();
        while let Some((key, value)) = map.next_entry::<String, V>()? {
            if entries.insert(key.clone(), value).is_some() {
                return Err(de::Error::custom(format!("duplicate key {key:?}")));
            }
        }
        Ok(Unique(entries))
    }
}
