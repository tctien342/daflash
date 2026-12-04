//! Synthetic input for fixtures that exercise the real text prompt renderer.
use super::{NORMAL, QfnTokenizer, UNUSED, byte_alphabet, from_parts};
use crate::model::{
    EOT_ID, THINK_START_ID,
    output::IM_START_ID,
    tokenizer::{CONTROL, USER_DEFINED},
};

pub(crate) fn text_chat_tokenizer() -> QfnTokenizer {
    let mut tokens: Vec<_> = byte_alphabet().map(String::from).into();
    // The fixture gives ASCII bytes their byte IDs and allows two real merges
    // in "aaa". Control IDs match the renderer's constants for byte round-trips.
    tokens.extend(["aa".into(), "aaa".into()]);
    let mut roles = vec![NORMAL as u8; tokens.len()];
    tokens.resize(THINK_START_ID as usize + 1, String::new());
    roles.resize(tokens.len(), UNUSED as u8);
    for (id, spelling, role) in [
        (IM_START_ID, "<|im_start|>", CONTROL),
        (EOT_ID, "<|im_end|>", CONTROL),
        (THINK_START_ID, "<think>", USER_DEFINED),
    ] {
        tokens[id as usize] = spelling.into();
        roles[id as usize] = role as u8;
    }
    // Exercise the pinned branch under a synthetic assumption, not a template
    // digest result.
    from_parts(
        tokens,
        roles,
        vec!["a a".into(), "aa a".into()],
        false,
        true,
    )
    .unwrap()
}

/// Build a Qwen4 renderer fixture with explicit IDs, including all 256 byte
/// tokens and any merge operands/results the fixture uses. Gaps are UNUSED.
/// Assumes a pinned template match rather than checking the digest.
pub(in crate::model) fn qwen4_from_parts(
    vocab: &[(u32, &str, u8)],
    merges: &[&str],
) -> Result<QfnTokenizer, String> {
    let len = vocab
        .iter()
        .map(|&(id, _, _)| id as usize + 1)
        .max()
        .unwrap_or(0);
    let mut tokens = vec![String::new(); len];
    let mut roles = vec![UNUSED as u8; len];
    for &(id, spelling, role) in vocab {
        tokens[id as usize] = spelling.into();
        roles[id as usize] = role;
    }
    from_parts(
        tokens,
        roles,
        merges.iter().copied().map(String::from).collect(),
        true,
        true,
    )
}
