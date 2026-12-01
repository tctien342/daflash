//! MOD-04 Cut A: validate a family schema on the same authenticated revision lease.
//!
//! This module does not bind CPU operators or confer readiness. The fixture
//! family is not QFN or a catalog entry for any named production model.

use std::fmt;

use crate::{
    loader::{
        VerifiedRevision,
        verified_revision::{RevisionTensor, TensorLookupError},
    },
    manifest::{DType, Metadata, ShardIndex, Value},
    request::{Message, Role},
};

use super::{OutputToken, QfnSchema};

const ARCH_KEY: &str = "general.architecture";
const QFN_ARCH: &str = "qwen4exp";
const FIXTURE_ARCH: &str = "daflash_mod04_moe";

// Ordered revision digests (one 2672-byte shard apiece), not labels or paths.
// Raw pins from fixture-spec-v1: A cbd19c101d..., B c257307ba3....
const FIXTURE_REVISIONS: [&str; 2] = [
    "4f19eb6698164d5eed012fdf92dab859d1fe0ae517b58f8745431830c709f4ef",
    "eedfcc586a37b68f7dec06db0e23fe85c79b246b945e7b6f643279e55c04cbc6",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FamilyKind {
    Qfn,
    SyntheticMoeV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpKind {
    CausalAttention,
    RoutedMoe,
    TokenEmbedding,
    OutputProjection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PositionEncoding {
    Identity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpLayout {
    CausalAttention {
        hidden_width: u64,
        query_heads: u64,
        kv_heads: u64,
        key_width: u64,
        value_width: u64,
        position: PositionEncoding,
    },
    RoutedMoe {
        hidden_width: u64,
        expert_width: u64,
        experts: u64,
        selected: u64,
    },
    TokenMatrix {
        hidden_width: u64,
        vocabulary: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MandatoryOp {
    pub(crate) kind: OpKind,
    pub(crate) dtype: DType,
    pub(crate) layout: OpLayout,
}

// Binding-check order (first diagnose causal attention), not execution order.
const MOE_REQUIREMENTS: &[MandatoryOp] = &[
    MandatoryOp {
        kind: OpKind::CausalAttention,
        dtype: DType::F32,
        layout: OpLayout::CausalAttention {
            hidden_width: 4,
            query_heads: 1,
            kv_heads: 1,
            key_width: 2,
            value_width: 2,
            position: PositionEncoding::Identity,
        },
    },
    MandatoryOp {
        kind: OpKind::RoutedMoe,
        dtype: DType::F32,
        layout: OpLayout::RoutedMoe {
            hidden_width: 4,
            expert_width: 2,
            experts: 3,
            selected: 2,
        },
    },
    MandatoryOp {
        kind: OpKind::TokenEmbedding,
        dtype: DType::F32,
        layout: OpLayout::TokenMatrix {
            hidden_width: 4,
            vocabulary: 5,
        },
    },
    MandatoryOp {
        kind: OpKind::OutputProjection,
        dtype: DType::F32,
        layout: OpLayout::TokenMatrix {
            hidden_width: 4,
            vocabulary: 5,
        },
    },
];

enum ValidatedSchema {
    Qfn { _schema: Box<QfnSchema> },
    SyntheticMoeV1,
}

/// Nonconstructible outside this module. Validation consumes the exact loader
/// lease; callers cannot combine a valid schema with a different revision.
pub(crate) struct SchemaValidatedFamilyPlan {
    revision: VerifiedRevision,
    revision_id: String,
    schema: ValidatedSchema,
}

impl SchemaValidatedFamilyPlan {
    pub(crate) fn revision_id(&self) -> &str {
        &self.revision_id
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<RevisionTensor<'_>, TensorLookupError> {
        self.revision.tensor(name)
    }

    pub(crate) fn family(&self) -> FamilyKind {
        match &self.schema {
            ValidatedSchema::Qfn { .. } => FamilyKind::Qfn,
            ValidatedSchema::SyntheticMoeV1 => FamilyKind::SyntheticMoeV1,
        }
    }

    /// Only the second-family binding check is represented in Cut A. An empty
    /// list for QFN is not a statement of CPU completeness or eligibility.
    pub(crate) fn required_ops(&self) -> &[MandatoryOp] {
        match &self.schema {
            ValidatedSchema::Qfn { .. } => &[],
            ValidatedSchema::SyntheticMoeV1 => MOE_REQUIREMENTS,
        }
    }
}

impl fmt::Debug for SchemaValidatedFamilyPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SchemaValidatedFamilyPlan")
            .field("family", &self.family())
            .field("revision", &self.revision_id())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FamilyValidationError {
    InvalidArchitectureField {
        revision: String,
        detail: &'static str,
    },
    UnknownArchitecture {
        revision: String,
        architecture: String,
    },
    InvalidSchema {
        revision: String,
        architecture: &'static str,
        subject: String,
        detail: String,
    },
    UnsupportedOperator {
        revision: String,
        key: &'static str,
        operator: String,
    },
    UnqualifiedFixtureRevision {
        revision: String,
    },
}

impl fmt::Display for FamilyValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArchitectureField { revision, detail } => {
                write!(f, "revision {revision}: {ARCH_KEY}: {detail}")
            }
            Self::UnknownArchitecture {
                revision,
                architecture,
            } => {
                write!(
                    f,
                    "revision {revision}: unknown {ARCH_KEY} {architecture:?}"
                )
            }
            Self::InvalidSchema {
                revision,
                architecture,
                subject,
                detail,
            } => {
                write!(f, "revision {revision}: {architecture} {subject}: {detail}")
            }
            Self::UnsupportedOperator {
                revision,
                key,
                operator,
            } => {
                write!(
                    f,
                    "revision {revision}: unsupported operator {operator:?} at {key}"
                )
            }
            Self::UnqualifiedFixtureRevision { revision } => {
                write!(
                    f,
                    "revision {revision}: not a pinned {FIXTURE_ARCH} v1 fixture"
                )
            }
        }
    }
}

pub(crate) fn validate_family(
    revision: VerifiedRevision,
) -> Result<SchemaValidatedFamilyPlan, FamilyValidationError> {
    let revision_id = lower_hex(revision.revision());
    let schema = match revision.primary_index().metadata.get(ARCH_KEY) {
        Some(Value::Text(arch)) if arch == QFN_ARCH => {
            let indexes: Vec<_> = revision.indexes().collect();
            let schema = super::validate(&indexes).map_err(|detail| {
                FamilyValidationError::InvalidSchema {
                    revision: revision_id.clone(),
                    architecture: QFN_ARCH,
                    subject: "pinned schema".into(),
                    detail,
                }
            })?;
            ValidatedSchema::Qfn {
                _schema: Box::new(schema),
            }
        }
        Some(Value::Text(arch)) if arch == FIXTURE_ARCH => {
            validate_moe_v1(&revision_id, &revision)?;
            ValidatedSchema::SyntheticMoeV1
        }
        Some(Value::Text(architecture)) => {
            return Err(FamilyValidationError::UnknownArchitecture {
                revision: revision_id,
                architecture: architecture.clone(),
            });
        }
        field => {
            return Err(FamilyValidationError::InvalidArchitectureField {
                revision: revision_id,
                detail: if field.is_none() {
                    "missing value"
                } else {
                    "expected GGUF string"
                },
            });
        }
    };
    Ok(SchemaValidatedFamilyPlan {
        revision,
        revision_id,
        schema,
    })
}

/// Text contract for the authenticated MOD-04 v1 development family only.
impl SchemaValidatedFamilyPlan {
    pub(crate) const MOE_V1_CONTEXT: usize = 8;
    pub(crate) const MOE_V1_VOCABULARY: usize = 5;
    const MOE_V1_BOS: u32 = 0;
    const MOE_V1_ASSISTANT: u32 = 3;
    const MOE_V1_EOS: u32 = 4;

    pub(crate) const MOE_V1_CANARY: u32 = Self::MOE_V1_BOS;

    pub(crate) fn moe_v1_render(messages: &[Message]) -> Result<Vec<u32>, &'static str> {
        let [message] = messages else {
            return Err("MoE v1 requires exactly one user message");
        };
        let text = message.content.as_bytes();
        if message.role != Role::User
            || text.is_empty()
            || !text.iter().all(|&b| matches!(b, b'a' | b'b'))
        {
            return Err("MoE v1 user text must be nonempty and contain only ASCII a or b");
        }
        let rendered = text
            .len()
            .checked_add(2)
            .ok_or("MoE v1 prompt length overflow")?;
        if rendered > Self::MOE_V1_CONTEXT {
            return Err("MoE v1 rendered prompt exceeds native context");
        }
        let mut ids = Vec::new();
        ids.try_reserve_exact(rendered)
            .map_err(|_| "MoE v1 prompt allocation failed")?;
        ids.push(Self::MOE_V1_BOS);
        ids.extend(text.iter().map(|&byte| u32::from(byte - b'a') + 1));
        ids.push(Self::MOE_V1_ASSISTANT);
        Ok(ids)
    }

    pub(crate) fn moe_v1_select(logits: &[f32]) -> Option<u32> {
        if logits.len() != Self::MOE_V1_VOCABULARY || !logits.iter().all(|x| x.is_finite()) {
            return None;
        }
        let mut best = 1;
        for id in [2, Self::MOE_V1_EOS] {
            if logits[id as usize] > logits[best as usize] {
                best = id;
            }
        }
        Some(best)
    }

    pub(crate) fn moe_v1_classify(id: u32) -> Option<OutputToken> {
        match id {
            1 | 2 => Some(OutputToken::Text),
            Self::MOE_V1_EOS => Some(OutputToken::Stop),
            _ => None,
        }
    }

    pub(crate) fn moe_v1_text_bytes(id: u32) -> Option<&'static [u8]> {
        match id {
            1 => Some(b"a"),
            2 => Some(b"b"),
            _ => None,
        }
    }

    pub(crate) fn moe_v1_consumable(id: u32) -> bool {
        id <= Self::MOE_V1_ASSISTANT
    }
}

fn lower_hex(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(64);
    for byte in digest {
        text.push(char::from(HEX[usize::from(byte >> 4)]));
        text.push(char::from(HEX[usize::from(byte & 15)]));
    }
    text
}

fn schema_error(revision: &str, subject: &str, detail: impl Into<String>) -> FamilyValidationError {
    FamilyValidationError::InvalidSchema {
        revision: revision.into(),
        architecture: FIXTURE_ARCH,
        subject: subject.into(),
        detail: detail.into(),
    }
}

fn expect(
    revision: &str,
    metadata: &Metadata,
    key: &str,
    expected: Value,
) -> Result<(), FamilyValidationError> {
    let actual = metadata.get(key);
    if actual != Some(&expected) {
        return Err(schema_error(
            revision,
            key,
            format!("expected {expected:?}, got {actual:?}"),
        ));
    }
    Ok(())
}

fn validate_moe_v1(id: &str, revision: &VerifiedRevision) -> Result<(), FamilyValidationError> {
    let index = revision.primary_index();
    if revision.indexes().len() != 1
        || ["split.no", "split.count", "split.tensors.count"]
            .iter()
            .any(|key| index.metadata.contains_key(*key))
    {
        return Err(schema_error(
            id,
            "GGUF split layout",
            "expected one unsplit fixture",
        ));
    }
    let m = &index.metadata;
    for (key, n) in [
        ("general.alignment", 32),
        ("daflash_mod04_moe.schema_version", 1),
        ("daflash_mod04_moe.block_count", 1),
        ("daflash_mod04_moe.context_length", 8),
        ("daflash_mod04_moe.embedding_length", 4),
        ("daflash_mod04_moe.attention.head_count", 1),
        ("daflash_mod04_moe.attention.head_count_kv", 1),
        ("daflash_mod04_moe.attention.key_length", 2),
        ("daflash_mod04_moe.attention.value_length", 2),
        ("daflash_mod04_moe.expert_count", 3),
        ("daflash_mod04_moe.expert_used_count", 2),
        ("daflash_mod04_moe.expert_feed_forward_length", 2),
        ("tokenizer.ggml.bos_token_id", 0),
        ("tokenizer.ggml.eos_token_id", 4),
    ] {
        expect(id, m, key, Value::Uint(n))?;
    }
    for (key, name) in [
        (
            "daflash_mod04_moe.attention.operator",
            "causal_scaled_dot_softmax",
        ),
        ("daflash_mod04_moe.position.operator", "identity"),
        (
            "daflash_mod04_moe.router.operator",
            "linear_topk_selected_softmax",
        ),
        ("daflash_mod04_moe.expert.activation", "relu"),
    ] {
        match m.get(key) {
            Some(Value::Text(op)) if op == name => {}
            Some(Value::Text(op)) => {
                return Err(FamilyValidationError::UnsupportedOperator {
                    revision: id.into(),
                    key,
                    operator: op.clone(),
                });
            }
            _ => return Err(schema_error(id, key, "expected operator name string")),
        }
    }
    expect(id, m, "daflash_mod04_moe.router.scale", Value::Float(0.75))?;
    expect(
        id,
        m,
        "tokenizer.ggml.model",
        Value::Text("daflash_ascii_ab_v1".into()),
    )?;
    expect(
        id,
        m,
        "tokenizer.chat_template",
        Value::Text("<bos>{{user}}<asst>".into()),
    )?;
    for key in [
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
    ] {
        expect(id, m, key, Value::Bool(false))?;
    }
    expect(
        id,
        m,
        "tokenizer.ggml.tokens",
        Value::Array(
            ["<bos>", "a", "b", "<asst>", "<eos>"]
                .map(|s| Value::Text(s.into()))
                .into(),
        ),
    )?;
    expect(
        id,
        m,
        "tokenizer.ggml.token_type",
        Value::Array([3, 1, 1, 3, 3].map(Value::Int).into()),
    )?;
    validate_moe_tensors(id, index)?;

    // Validate semantics first so a correctly authenticated structural negative
    // names the offending operator or tensor, rather than only an unknown digest.
    if !FIXTURE_REVISIONS.contains(&id) {
        return Err(FamilyValidationError::UnqualifiedFixtureRevision {
            revision: id.into(),
        });
    }
    Ok(())
}

fn validate_moe_tensors(id: &str, index: &ShardIndex) -> Result<(), FamilyValidationError> {
    const TENSORS: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[4, 5]),
        ("blk.0.attn_q.weight", &[4, 2]),
        ("blk.0.attn_k.weight", &[4, 2]),
        ("blk.0.attn_v.weight", &[4, 2]),
        ("blk.0.attn_output.weight", &[2, 4]),
        ("blk.0.ffn_gate_inp.weight", &[4, 3]),
        ("blk.0.ffn_up_exps.weight", &[4, 2, 3]),
        ("blk.0.ffn_down_exps.weight", &[2, 4, 3]),
        ("output.weight", &[4, 5]),
    ];
    for &(name, shape) in TENSORS {
        let found = index
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .ok_or_else(|| schema_error(id, name, "missing required tensor"))?;
        if found.shape.as_slice() != shape {
            return Err(schema_error(
                id,
                name,
                format!("expected shape {shape:?}, got {:?}", found.shape),
            ));
        }
        if found.dtype != DType::F32 {
            return Err(schema_error(
                id,
                name,
                format!("expected F32, got {:?}", found.dtype),
            ));
        }
    }
    for tensor in &index.tensors {
        if !TENSORS.iter().any(|&(name, _)| tensor.name == name) {
            return Err(schema_error(id, &tensor.name, "unexpected tensor"));
        }
    }
    Ok(())
}
