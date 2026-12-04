//! MOD-01/02/05: tokenizer and chat-template descriptors for QFN and Qwen4.
//!
//! Checks the metadata shape and the token spellings and roles that the
//! renderer and PLE lookup depend on. It does not build a merge table, render a
//! template or read tensor payloads.

use sha2::{Digest, Sha256};

use crate::manifest::{Metadata, Value};

const MODEL_KEY: &str = "tokenizer.ggml.model";
const PRE_KEY: &str = "tokenizer.ggml.pre";
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
const TYPES_KEY: &str = "tokenizer.ggml.token_type";
const MERGES_KEY: &str = "tokenizer.ggml.merges";
const TEMPLATE_KEY: &str = "tokenizer.chat_template";
const BOS_KEY: &str = "tokenizer.ggml.bos_token_id";
const PAD_KEY: &str = "tokenizer.ggml.padding_token_id";
const EOS_KEY: &str = "tokenizer.ggml.eos_token_id";
const ADD_BOS_KEY: &str = "tokenizer.ggml.add_bos_token";
const ADD_EOS_KEY: &str = "tokenizer.ggml.add_eos_token";
const CLEAN_SPACES_KEY: &str = "tokenizer.ggml.clean_spaces";

/// Matches the tokenizer arrays and the token embedding/output tensor width.
pub(super) const VOCAB_SIZE: usize = 248_320;
const MERGE_COUNT: usize = 247_587;

const MODEL: &str = "gpt2";
const PRE: &str = "qwen35";
const QWEN4_PRE: &str = "qwen4";

// SHA-256 of tokenizer.chat_template in split 1 of the pinned UD-Q4_K_XL pack.
const QWEN4_TEMPLATE_SHA256: [u8; 32] = [
    0x50, 0x38, 0x38, 0x41, 0xda, 0x44, 0xf2, 0x07, 0xc2, 0x96, 0x3a, 0x78, 0x51, 0x71, 0xaf, 0x04,
    0x35, 0x76, 0xcd, 0x16, 0x0e, 0x90, 0x51, 0x40, 0x87, 0x85, 0x37, 0xcf, 0x72, 0xdd, 0x4e, 0x78,
];

pub(super) const EOS_ID: u64 = 248_046;
pub(super) const BOS_ID: u64 = 248_044;
pub(super) const PAD_ID: u64 = 248_044;
pub(super) const VISION_START_ID: u32 = 248_053;
pub(super) const VISION_END_ID: u32 = 248_054;
pub(super) const IMAGE_PAD_ID: u32 = 248_056;

/// GGUF `tokenizer.ggml.token_type` wire roles, stored as INT32.
pub(super) const NORMAL: i64 = 1;
pub(super) const UNKNOWN: i64 = 2;
pub(super) const CONTROL: i64 = 3;
pub(super) const USER_DEFINED: i64 = 4;
pub(super) const UNUSED: i64 = 5;

/// Roles the pinned reference parses as special-token literals.
pub(super) const fn is_reserved_role(role: i64) -> bool {
    matches!(role, UNKNOWN | CONTROL | USER_DEFINED)
}

/// Tokens the renderer and PLE lookup name directly.
///
/// The pinned header marks dialogue and media markers CONTROL and the two
/// thinking markers USER_DEFINED.
struct PinnedToken {
    id: u64,
    text: &'static str,
    role: i64,
}

const PINNED_TOKENS: &[PinnedToken] = &[
    PinnedToken {
        id: BOS_ID,
        text: "<|endoftext|>",
        role: CONTROL,
    },
    PinnedToken {
        id: 248_045,
        text: "<|im_start|>",
        role: CONTROL,
    },
    PinnedToken {
        id: EOS_ID,
        text: "<|im_end|>",
        role: CONTROL,
    },
    PinnedToken {
        id: VISION_START_ID as u64,
        text: "<|vision_start|>",
        role: CONTROL,
    },
    PinnedToken {
        id: VISION_END_ID as u64,
        text: "<|vision_end|>",
        role: CONTROL,
    },
    PinnedToken {
        id: 248_055,
        text: "<|vision_pad|>",
        role: CONTROL,
    },
    PinnedToken {
        id: IMAGE_PAD_ID as u64,
        text: "<|image_pad|>",
        role: CONTROL,
    },
    PinnedToken {
        id: 248_057,
        text: "<|video_pad|>",
        role: CONTROL,
    },
    PinnedToken {
        id: 248_068,
        text: "<think>",
        role: USER_DEFINED,
    },
    PinnedToken {
        id: 248_069,
        text: "</think>",
        role: USER_DEFINED,
    },
];

// The Qwen4 renderer also names tool and audio markers, all CONTROL.
const QWEN4_EXTRA_CONTROLS: &[(u64, &str)] = &[
    (248_058, "<tool_call>"),
    (248_059, "</tool_call>"),
    (248_066, "<tool_response>"),
    (248_067, "</tool_response>"),
    (248_070, "<|audio_start|>"),
    (248_071, "<|audio_end|>"),
    (248_076, "<|audio_pad|>"),
];

/// Literal markers the renderer depends on. The template also uses tool
/// markers; tool rendering is not part of this contract.
const TEMPLATE_MARKERS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
];

/// Validated tokenizer arrays, borrowed from the manifest.
pub(super) struct Tables<'a> {
    pub tokens: &'a [Value],
    pub types: &'a [Value],
    pub merges: &'a [Value],
    pub qwen4: bool,
}

pub(super) fn validate(metadata: &Metadata) -> Result<(), String> {
    expect_text(metadata, MODEL_KEY, MODEL)?;
    expect_text(metadata, PRE_KEY, PRE)?;
    check_tables(metadata, false).map(|_| ())
}

pub(super) fn validate_qwen4(metadata: &Metadata) -> Result<(), String> {
    expect_text(metadata, MODEL_KEY, MODEL)?;
    expect_text(metadata, PRE_KEY, QWEN4_PRE)?;
    check_tables(metadata, true)?;
    if !matches_qwen4_template(metadata) {
        return Err(format!(
            "tokenizer metadata {TEMPLATE_KEY}: expected the pinned Qwen4 template"
        ));
    }
    Ok(())
}

pub(super) fn matches_qwen4_template(metadata: &Metadata) -> bool {
    text(metadata, TEMPLATE_KEY).is_ok_and(|template| {
        let digest: [u8; 32] = Sha256::digest(template.as_bytes()).into();
        digest == QWEN4_TEMPLATE_SHA256
    })
}

/// Check the tokenizer dialect and return the arrays BPE consumes.
pub(super) fn checked_tables(metadata: &Metadata) -> Result<Tables<'_>, String> {
    expect_text(metadata, MODEL_KEY, MODEL)?;
    match text(metadata, PRE_KEY)? {
        PRE => check_tables(metadata, false),
        QWEN4_PRE => check_tables(metadata, true),
        pre => Err(format!(
            "tokenizer metadata {PRE_KEY}: expected {PRE:?} or {QWEN4_PRE:?}, got {pre:?}"
        )),
    }
}

fn check_tables(metadata: &Metadata, qwen4: bool) -> Result<Tables<'_>, String> {
    let tokens = expect_array(metadata, TOKENS_KEY)?;
    expect_len(TOKENS_KEY, tokens.len(), VOCAB_SIZE)?;
    for (id, token) in tokens.iter().enumerate() {
        if !matches!(token, Value::Text(_)) {
            return Err(format!(
                "tokenizer metadata {TOKENS_KEY}[{id}]: expected string, got {}",
                kind(token)
            ));
        }
    }

    let types = expect_array(metadata, TYPES_KEY)?;
    expect_len(TYPES_KEY, types.len(), VOCAB_SIZE)?;
    for (id, role) in types.iter().enumerate() {
        if !matches!(role, Value::Int(_)) {
            return Err(format!(
                "tokenizer metadata {TYPES_KEY}[{id}]: expected int, got {}",
                kind(role)
            ));
        }
        if qwen4 && !matches!(role, Value::Int(NORMAL | CONTROL | UNUSED)) {
            return Err(format!(
                "tokenizer metadata {TYPES_KEY}[{id}]: expected NORMAL, CONTROL or UNUSED, got {role:?}"
            ));
        }
    }

    let merges = expect_array(metadata, MERGES_KEY)?;
    expect_len(MERGES_KEY, merges.len(), MERGE_COUNT)?;
    for (index, merge) in merges.iter().enumerate() {
        if !matches!(merge, Value::Text(_)) {
            return Err(format!(
                "tokenizer metadata {MERGES_KEY}[{index}]: expected string, got {}",
                kind(merge)
            ));
        }
    }

    if !qwen4 || metadata.contains_key(BOS_KEY) {
        expect_uint(metadata, BOS_KEY, BOS_ID)?;
    }
    expect_uint(metadata, PAD_KEY, PAD_ID)?;
    expect_uint(metadata, EOS_KEY, EOS_ID)?;
    expect_bool(metadata, ADD_BOS_KEY, false)?;

    for pinned in PINNED_TOKENS {
        // Qwen4 marks even <think> and </think> CONTROL.
        let role = if qwen4 { CONTROL } else { pinned.role };
        check_token(tokens, types, pinned.id, pinned.text, role)?;
    }

    if qwen4 {
        expect_bool(metadata, ADD_EOS_KEY, false)?;
        expect_bool(metadata, CLEAN_SPACES_KEY, false)?;
        for &(id, spelling) in QWEN4_EXTRA_CONTROLS {
            check_token(tokens, types, id, spelling, CONTROL)?;
        }
    } else {
        let template = text(metadata, TEMPLATE_KEY)?;
        for marker in TEMPLATE_MARKERS {
            if !template.contains(marker) {
                return Err(format!(
                    "tokenizer metadata {TEMPLATE_KEY}: missing marker {marker:?}"
                ));
            }
        }
    }
    Ok(Tables {
        tokens,
        types,
        merges,
        qwen4,
    })
}

fn check_token(
    tokens: &[Value],
    types: &[Value],
    expected_id: u64,
    spelling: &str,
    expected_role: i64,
) -> Result<(), String> {
    let id = find_token(tokens, spelling)?;
    if id != expected_id as usize {
        return Err(format!(
            "tokenizer metadata {TOKENS_KEY}: token {spelling:?} is ID {id}, expected {expected_id}"
        ));
    }
    let Value::Int(role) = types[id] else {
        return Err(format!(
            "tokenizer metadata {TYPES_KEY}[{id}]: expected int"
        ));
    };
    if role != expected_role {
        return Err(format!(
            "tokenizer metadata {TYPES_KEY}: ID {id} has role {role}, expected {expected_role}"
        ));
    }
    Ok(())
}

fn text<'a>(metadata: &'a Metadata, key: &str) -> Result<&'a str, String> {
    match metadata.get(key) {
        None => Err(format!("missing tokenizer metadata key {key}")),
        Some(Value::Text(value)) => Ok(value),
        Some(other) => Err(format!(
            "tokenizer metadata {key}: expected string, got {}",
            kind(other)
        )),
    }
}

fn expect_text(metadata: &Metadata, key: &str, expected: &str) -> Result<(), String> {
    let actual = text(metadata, key)?;
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "tokenizer metadata {key}: expected {expected:?}, got {actual:?}"
        ))
    }
}

fn expect_array<'a>(metadata: &'a Metadata, key: &str) -> Result<&'a [Value], String> {
    match metadata.get(key) {
        None => Err(format!("missing tokenizer metadata key {key}")),
        Some(Value::Array(items)) => Ok(items),
        Some(other) => Err(format!(
            "tokenizer metadata {key}: expected array, got {}",
            kind(other)
        )),
    }
}

fn expect_len(key: &str, actual: usize, expected: usize) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "tokenizer metadata {key}: expected {expected} entries, got {actual}"
        ))
    }
}

fn expect_uint(metadata: &Metadata, key: &str, expected: u64) -> Result<(), String> {
    match metadata.get(key) {
        None => Err(format!("missing tokenizer metadata key {key}")),
        Some(Value::Uint(actual)) if *actual == expected => Ok(()),
        Some(Value::Uint(actual)) => Err(format!(
            "tokenizer metadata {key}: expected {expected}, got {actual}"
        )),
        Some(other) => Err(format!(
            "tokenizer metadata {key}: expected uint, got {}",
            kind(other)
        )),
    }
}

fn expect_bool(metadata: &Metadata, key: &str, expected: bool) -> Result<(), String> {
    match metadata.get(key) {
        None => Err(format!("missing tokenizer metadata key {key}")),
        Some(Value::Bool(actual)) if *actual == expected => Ok(()),
        Some(Value::Bool(actual)) => Err(format!(
            "tokenizer metadata {key}: expected {expected}, got {actual}"
        )),
        Some(other) => Err(format!(
            "tokenizer metadata {key}: expected bool, got {}",
            kind(other)
        )),
    }
}

fn find_token(tokens: &[Value], text: &str) -> Result<usize, String> {
    let mut found = None;
    for (id, token) in tokens.iter().enumerate() {
        if let Value::Text(actual) = token
            && actual == text
        {
            if found.is_some() {
                return Err(format!(
                    "tokenizer metadata {TOKENS_KEY}: duplicate token {text:?}"
                ));
            }
            found = Some(id);
        }
    }
    found.ok_or_else(|| format!("tokenizer metadata {TOKENS_KEY}: missing token {text:?}"))
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::Uint(_) => "uint",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Bool(_) => "bool",
        Value::Text(_) => "string",
        Value::Array(_) => "array",
    }
}

#[cfg(test)]
const FIXTURE_TEMPLATE: &str = "<|im_start|>system\n<think>guidance</think>\n\
<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|video_pad|><|im_end|>\n\
<|im_start|>assistant\n<think>";

#[cfg(test)]
pub(super) fn fixture(metadata: &mut Metadata) {
    let mut tokens = vec![Value::Text(String::new()); VOCAB_SIZE];
    let mut types = vec![Value::Int(NORMAL); VOCAB_SIZE];
    for pinned in PINNED_TOKENS {
        let id = pinned.id as usize;
        tokens[id] = Value::Text(pinned.text.to_owned());
        types[id] = Value::Int(pinned.role);
    }
    metadata.insert(TOKENS_KEY.into(), Value::Array(tokens));
    metadata.insert(TYPES_KEY.into(), Value::Array(types));
    metadata.insert(
        MERGES_KEY.into(),
        Value::Array(vec![Value::Text(String::new()); MERGE_COUNT]),
    );
    for (key, value) in [
        (MODEL_KEY, Value::Text(MODEL.into())),
        (PRE_KEY, Value::Text(PRE.into())),
        (BOS_KEY, Value::Uint(BOS_ID)),
        (PAD_KEY, Value::Uint(PAD_ID)),
        (EOS_KEY, Value::Uint(EOS_ID)),
        (ADD_BOS_KEY, Value::Bool(false)),
        (TEMPLATE_KEY, Value::Text(FIXTURE_TEMPLATE.into())),
    ] {
        metadata.insert(key.into(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Metadata {
        let mut metadata = Metadata::default();
        fixture(&mut metadata);
        metadata
    }

    fn array<'a>(metadata: &'a mut Metadata, key: &str) -> &'a mut Vec<Value> {
        let Some(Value::Array(items)) = metadata.get_mut(key) else {
            unreachable!("fixture stores {key} as an array")
        };
        items
    }

    #[test]
    fn accepts_pinned_tokenizer_descriptors() {
        validate(&sample()).unwrap();
    }

    #[test]
    fn qwen4_checks_control_roles_and_separates_schema_from_raw_tables() {
        let mut metadata = sample();
        metadata.insert(PRE_KEY.into(), Value::Text(QWEN4_PRE.into()));
        metadata.remove(BOS_KEY);
        metadata.insert(ADD_EOS_KEY.into(), Value::Bool(false));
        metadata.insert(CLEAN_SPACES_KEY.into(), Value::Bool(false));
        for &(id, spelling) in QWEN4_EXTRA_CONTROLS {
            array(&mut metadata, TOKENS_KEY)[id as usize] = Value::Text(spelling.into());
            array(&mut metadata, TYPES_KEY)[id as usize] = Value::Int(CONTROL);
        }
        array(&mut metadata, TYPES_KEY)[248_068] = Value::Int(CONTROL);
        array(&mut metadata, TYPES_KEY)[248_069] = Value::Int(CONTROL);
        assert!(checked_tables(&metadata).is_ok_and(|tables| tables.qwen4));
        assert!(
            validate_qwen4(&metadata)
                .unwrap_err()
                .contains(TEMPLATE_KEY)
        );
        metadata.remove(TEMPLATE_KEY);
        assert!(checked_tables(&metadata).is_ok());
        assert!(validate(&metadata).unwrap_err().contains(PRE_KEY));

        array(&mut metadata, TYPES_KEY)[248_068] = Value::Int(UNUSED);
        let Err(error) = checked_tables(&metadata) else {
            panic!("accepted an UNUSED Qwen4 think marker");
        };
        assert!(error.contains(TYPES_KEY) && error.contains("248068"));
    }

    #[test]
    fn rejects_wrong_special_id_and_role() {
        let mut metadata = sample();
        metadata.insert(EOS_KEY.into(), Value::Uint(248_045));
        assert!(validate(&metadata).unwrap_err().contains(EOS_KEY));

        let mut metadata = sample();
        array(&mut metadata, TYPES_KEY)[248_068] = Value::Int(CONTROL);
        let error = validate(&metadata).unwrap_err();
        assert!(error.contains(TYPES_KEY) && error.contains("248068"));
    }

    #[test]
    fn rejects_wrong_token_spelling() {
        let mut metadata = sample();
        array(&mut metadata, TOKENS_KEY)[EOS_ID as usize] = Value::Text("<|eot_id|>".into());
        let error = validate(&metadata).unwrap_err();
        assert!(error.contains(TOKENS_KEY) && error.contains("<|im_end|>"));
    }

    #[test]
    fn rejects_short_arrays_and_wrong_element_type() {
        let mut metadata = sample();
        array(&mut metadata, TOKENS_KEY).pop();
        assert!(validate(&metadata).unwrap_err().contains(TOKENS_KEY));

        let mut metadata = sample();
        array(&mut metadata, MERGES_KEY)[0] = Value::Uint(0);
        assert!(validate(&metadata).unwrap_err().contains(MERGES_KEY));
    }

    #[test]
    fn rejects_wrong_template_marker() {
        let mut metadata = sample();
        let Some(Value::Text(template)) = metadata.get_mut(TEMPLATE_KEY) else {
            unreachable!("fixture stores a template")
        };
        *template = template.replace("<|video_pad|>", "");
        let error = validate(&metadata).unwrap_err();
        assert!(error.contains(TEMPLATE_KEY) && error.contains("<|video_pad|>"));
    }

    #[test]
    fn rejects_wrong_model_and_missing_bos_flag() {
        let mut metadata = sample();
        metadata.insert(PRE_KEY.into(), Value::Text("qwen2".into()));
        assert!(validate(&metadata).unwrap_err().contains(PRE_KEY));

        let mut metadata = sample();
        metadata.remove(ADD_BOS_KEY);
        assert!(validate(&metadata).unwrap_err().contains(ADD_BOS_KEY));
    }
}
