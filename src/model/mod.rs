//! MOD-01/02/05: inspect checked tensor descriptors for the pinned QFN target and select
//! the `qwen4exp` variant a pack declares.

mod bpe;
mod chat;
mod config;
#[cfg(test)]
mod family;
#[cfg(test)]
mod fixture_qwen4;
mod output;
mod tensors;
mod tokenizer;
mod variants;

pub use bpe::QfnTokenizer;
#[cfg(test)]
pub(crate) use bpe::test_fixture::text_chat_tokenizer;
pub(crate) use chat::{
    ImagePart, ImagePrompt, render_image_chat, render_mini_chat, render_mini_continuation,
};
pub use chat::{
    Qwen4Chat, Qwen4Effort, Qwen4Part, Qwen4Turn, render_qwen4_chat, render_text_chat,
    render_tool_chat,
};
pub use config::{Attention, GdnConfig, MoeConfig, PleConfig, QfnConfig, QsaConfig};
#[cfg(test)]
pub(crate) use family::{
    FamilyKind, FamilyValidationError, MandatoryOp, OpKind, OpLayout, PositionEncoding,
    SchemaValidatedFamilyPlan, validate_family,
};
pub use output::{
    END_OF_TEXT_ID, EOT_ID, OutputToken, THINK_END_ID, THINK_START_ID, TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID, TOOL_RESPONSE_CLOSE_ID, TOOL_RESPONSE_OPEN_ID, ToolFrame,
};
pub(crate) use tensors::each as visit_weight_descriptors;
pub use variants::{Qwen4Config, Variant};

use std::collections::BTreeMap;

use crate::manifest::{ShardIndex, TensorInfo, Value};

pub const NATIVE_PLE_NAME: &str = "per_layer_token_embd.weight";

/// A matching model schema, not a model lease or a readiness result.
#[derive(Debug)]
pub struct QfnSchema {
    pub config: QfnConfig,
    /// Index into the slice supplied to [`validate`].
    pub native_ple_shard: usize,
    /// Checked, shard-local descriptor. Borrow the associated loader mapping to read bytes.
    pub native_ple: TensorInfo,
}

/// What the supplied splits certify about the pack inventory.
#[derive(Debug, Clone, PartialEq)]
pub enum Inventory {
    /// Only the first split was supplied and checked. The pack declares `declared` tensors
    /// and split 1 carries `checked` of them, so nothing here certifies a later split: the
    /// native PLE table ships in split 2 and this result does not check it.
    FirstSplitOnly { declared: u64, checked: u64 },
    /// Every split the pack declares was supplied, and the native PLE table was checked in
    /// split 2.
    Complete {
        native_ple_shard: usize,
        native_ple: TensorInfo,
    },
}

/// A matching Qwen4-35B-A3B schema. Descriptors only: no graph, no draft run.
#[derive(Debug)]
pub struct Qwen4Schema {
    pub config: Qwen4Config,
    pub inventory: Inventory,
}

/// The variant the checked metadata selects.
#[derive(Debug)]
pub enum VariantSchema {
    Qfn(Box<QfnSchema>),
    Qwen4(Box<Qwen4Schema>),
}

/// Select the `qwen4exp` variant from checked metadata and validate that variant.
pub fn inspect(shards: &[&ShardIndex]) -> Result<VariantSchema, String> {
    let primary = shards.first().ok_or("missing shard index")?;
    match variants::select(&primary.metadata)? {
        Variant::Qfn => Ok(VariantSchema::Qfn(Box::new(validate(shards)?))),
        Variant::Qwen4A3b => Ok(VariantSchema::Qwen4(Box::new(inspect_qwen4(shards)?))),
    }
}

/// Check QFN metadata and all tensor descriptors without reading tensor payloads.
///
/// The Qwen4 variants are rejected here by name; [`inspect`] is the variant entry point.
/// The loader owns file identity, split order, alignment and bounds checks. Pass
/// indexes from that path in split order; the first carries model metadata.
pub fn validate(shards: &[&ShardIndex]) -> Result<QfnSchema, String> {
    let primary = shards.first().ok_or("missing QFN index")?;
    match variants::select(&primary.metadata)? {
        Variant::Qfn => {}
        variant => {
            return Err(format!(
                "{} pack: model::validate checks only the pinned QFN variant",
                variant.name()
            ));
        }
    }
    let mut by_name = unique(shards, "QFN")?;

    let (native_ple_shard, native_ple) = by_name
        .get(NATIVE_PLE_NAME)
        .copied()
        .ok_or_else(|| format!("missing required native PLE tensor {NATIVE_PLE_NAME}"))?;

    tensors::each(|name, shape, ggml| {
        let (_, tensor) = by_name
            .remove(name)
            .ok_or_else(|| format!("missing required QFN tensor {name}"))?;
        expect_descriptor("QFN", name, tensor, shape, ggml)
    })?;
    if let Some((name, _)) = by_name.first_key_value() {
        return Err(format!("unexpected QFN tensor {name}"));
    }
    let config = config::validate(&primary.metadata)?;
    tokenizer::validate(&primary.metadata)?;

    Ok(QfnSchema {
        config,
        native_ple_shard,
        native_ple: native_ple.clone(),
    })
}

/// The public Qwen4 path: the checked tokenizer dialect first, then geometry and inventory.
fn inspect_qwen4(shards: &[&ShardIndex]) -> Result<Qwen4Schema, String> {
    let primary = shards.first().ok_or("missing Qwen4 index")?;
    tokenizer::validate_qwen4(&primary.metadata)?;
    inspect_qwen4_geometry(shards)
}

/// Geometry, descriptor and inventory checks. Separate from the tokenizer dialect so a
/// compact fixture can hold the inventory without a vocabulary or template.
fn inspect_qwen4_geometry(shards: &[&ShardIndex]) -> Result<Qwen4Schema, String> {
    let primary = shards.first().ok_or("missing Qwen4 index")?;
    let config = variants::validate(&primary.metadata)?;
    let splits = variants::QWEN4_SPLITS;
    if !matches!(shards.len(), 1 | 2) {
        return Err(format!(
            "Qwen4 pack: {} shards supplied, expected 1 (first split) or {} (complete pack)",
            shards.len(),
            splits.count
        ));
    }
    for (position, index) in shards.iter().enumerate() {
        match index.metadata.get("split.no") {
            Some(Value::Uint(no)) if *no == position as u64 => {}
            Some(no) => {
                return Err(format!(
                    "Qwen4 shard {position}: split.no = {no:?}, expected {position}"
                ));
            }
            None => return Err(format!("Qwen4 shard {position}: missing split.no")),
        }
        match index.metadata.get("split.count") {
            Some(Value::Uint(count)) if *count == splits.count => {}
            Some(count) => {
                return Err(format!(
                    "Qwen4 shard {position}: split.count = {count:?}, expected {}",
                    splits.count
                ));
            }
            None => return Err(format!("Qwen4 shard {position}: missing split.count")),
        }
        match index.metadata.get("split.tensors.count") {
            Some(Value::Int(declared)) if *declared == splits.pack_tensors as i64 => {}
            Some(declared) => {
                return Err(format!(
                    "Qwen4 shard {position}: split.tensors.count = {declared:?}, expected {}",
                    splits.pack_tensors
                ));
            }
            None => {
                return Err(format!(
                    "Qwen4 shard {position}: missing split.tensors.count"
                ));
            }
        }
    }

    let mut by_name = unique(shards, "Qwen4")?;
    tensors::each_qwen4(&config, |name, shape, ggml| {
        let (shard, tensor) = by_name
            .remove(name)
            .ok_or_else(|| format!("missing Qwen4 tensor {name}"))?;
        if shard != 0 {
            return Err(format!(
                "Qwen4 tensor {name}: split {shard}, expected the first split"
            ));
        }
        expect_descriptor("Qwen4", name, tensor, shape, ggml)
    })?;

    // A name the variant does not declare is named before the inventory counts, so a wrong
    // or extra tensor is reported as itself.
    let first = shards[0].tensors.len() as u64;
    let inventory = match shards.len() {
        1 => {
            unexpected(&by_name)?;
            if first != splits.first_split_tensors {
                return Err(format!(
                    "Qwen4 first split: {first} descriptors, expected {}",
                    splits.first_split_tensors
                ));
            }
            Inventory::FirstSplitOnly {
                declared: splits.pack_tensors,
                checked: first,
            }
        }
        _ => {
            let (native_ple_shard, native_ple) = by_name
                .remove(NATIVE_PLE_NAME)
                .ok_or_else(|| format!("missing required native PLE tensor {NATIVE_PLE_NAME}"))?;
            if native_ple_shard != 1 {
                return Err(format!(
                    "Qwen4 native PLE tensor {NATIVE_PLE_NAME}: split {native_ple_shard}, expected the second split"
                ));
            }
            expect_descriptor(
                "Qwen4",
                NATIVE_PLE_NAME,
                native_ple,
                &[config.ple.head_width, tensors::QWEN4_NATIVE_PLE_ROWS],
                tensors::QWEN4_NATIVE_PLE_GGML,
            )?;
            unexpected(&by_name)?;
            let later = splits.pack_tensors - splits.first_split_tensors;
            if first != splits.first_split_tensors || shards[1].tensors.len() as u64 != later {
                return Err(format!(
                    "Qwen4 complete pack: {first} backbone descriptors in the first split and {} in the second, expected {} and {later}",
                    shards[1].tensors.len(),
                    splits.first_split_tensors
                ));
            }
            Inventory::Complete {
                native_ple_shard,
                native_ple: native_ple.clone(),
            }
        }
    };
    Ok(Qwen4Schema { config, inventory })
}

/// Reject a descriptor no variant declares, naming it.
fn unexpected(by_name: &BTreeMap<&str, (usize, &TensorInfo)>) -> Result<(), String> {
    match by_name.first_key_value() {
        Some((name, _)) => Err(format!("unexpected Qwen4 tensor {name}")),
        None => Ok(()),
    }
}

/// One writer per descriptor name: the pack must not repeat a tensor across splits.
fn unique<'a>(
    shards: &'a [&ShardIndex],
    variant: &str,
) -> Result<BTreeMap<&'a str, (usize, &'a TensorInfo)>, String> {
    let mut by_name = BTreeMap::new();
    for (shard, index) in shards.iter().enumerate() {
        for tensor in &index.tensors {
            if by_name
                .insert(tensor.name.as_str(), (shard, tensor))
                .is_some()
            {
                return Err(format!("duplicate {variant} tensor {}", tensor.name));
            }
        }
    }
    Ok(by_name)
}

fn expect_descriptor(
    variant: &str,
    name: &str,
    tensor: &TensorInfo,
    shape: &[u64],
    ggml: u32,
) -> Result<(), String> {
    if tensor.shape != shape {
        return Err(format!(
            "{variant} tensor {name}: shape {:?}, expected {shape:?}",
            tensor.shape
        ));
    }
    if tensor.dtype.ggml() != ggml {
        return Err(format!(
            "{variant} tensor {name}: GGML type {}, expected {ggml}",
            tensor.dtype.ggml()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
