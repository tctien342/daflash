//! MOD-01/02: inspect checked tensor descriptors for the pinned QFN target.

mod bpe;
mod chat;
mod config;
#[cfg(test)]
mod family;
mod output;
mod tensors;
mod tokenizer;

pub use bpe::QfnTokenizer;
#[cfg(test)]
pub(crate) use bpe::test_fixture::text_chat_tokenizer;
pub(crate) use chat::{
    ImagePart, ImagePrompt, render_image_chat, render_mini_chat, render_mini_continuation,
};
pub use chat::{render_text_chat, render_tool_chat};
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

use std::collections::BTreeMap;

use crate::manifest::{ShardIndex, TensorInfo};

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

/// Check QFN metadata and all tensor descriptors without reading tensor payloads.
///
/// The loader owns file identity, split order, alignment and bounds checks. Pass
/// indexes from that path in split order; the first carries model metadata.
pub fn validate(shards: &[&ShardIndex]) -> Result<QfnSchema, String> {
    let primary = shards.first().ok_or("missing QFN index")?;
    let mut by_name = BTreeMap::new();
    for (shard, index) in shards.iter().enumerate() {
        for tensor in &index.tensors {
            if by_name
                .insert(tensor.name.as_str(), (shard, tensor))
                .is_some()
            {
                return Err(format!("duplicate QFN tensor {}", tensor.name));
            }
        }
    }

    let (native_ple_shard, native_ple) = by_name
        .get(NATIVE_PLE_NAME)
        .copied()
        .ok_or_else(|| format!("missing required native PLE tensor {NATIVE_PLE_NAME}"))?;

    tensors::each(|name, shape, ggml| {
        let (_, tensor) = by_name
            .remove(name)
            .ok_or_else(|| format!("missing required QFN tensor {name}"))?;
        if tensor.shape != shape {
            return Err(format!(
                "QFN tensor {name}: shape {:?}, expected {shape:?}",
                tensor.shape
            ));
        }
        if tensor.dtype.ggml() != ggml {
            return Err(format!(
                "QFN tensor {name}: GGML type {}, expected {ggml}",
                tensor.dtype.ggml()
            ));
        }
        Ok(())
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

#[cfg(test)]
mod tests;
