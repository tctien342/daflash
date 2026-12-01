//! Default single-turn, text-only branch of the pinned QFN chat template.
use sha2::{Digest, Sha256};

use crate::{
    manifest::{Metadata, Value},
    request::{Message, Role},
};

use super::{
    QfnTokenizer,
    output::{EOT_ID as IM_END, IM_START_ID as IM_START, THINK_START_ID as THINK_START},
};

// SHA-256 of tokenizer.chat_template text (without the GGUF length prefix).
const TEMPLATE_DIGEST: [u8; 32] = [
    0x12, 0x82, 0x7f, 0x24, 0xb7, 0x42, 0xea, 0x4e, 0x80, 0xcd, 0xc1, 0x2d, 0xbc, 0xf9, 0x62, 0x22,
    0x27, 0x05, 0x6b, 0x9f, 0x79, 0x72, 0x52, 0xa3, 0x14, 0x92, 0x63, 0xd4, 0xf9, 0xaa, 0xad, 0xce,
];

pub(super) fn matches_template(metadata: &Metadata) -> bool {
    let Some(Value::Text(template)) = metadata.get("tokenizer.chat_template") else {
        return false;
    };
    let digest: [u8; 32] = Sha256::digest(template.as_bytes()).into();
    digest == TEMPLATE_DIGEST
}

const REASONING: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

// Jinja's trim delegates to Python str.strip(), which includes U+001C..U+001F
// in addition to the Unicode White_Space property used by Rust.
fn trim(content: &str) -> &str {
    content.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
}

#[derive(Debug, PartialEq, Eq)]
enum Part {
    Control(u32),
    Text(String),
}

fn prompt_parts(
    messages: &[Message],
    contains_reserved_spelling: impl Fn(&str) -> bool,
) -> Result<[Part; 12], String> {
    let (system, user) =
        match messages {
            [
                Message {
                    role: Role::User,
                    content,
                },
            ] => (None, content.as_str()),
            [
                Message {
                    role: Role::System,
                    content: system,
                },
                Message {
                    role: Role::User,
                    content,
                },
            ] => (Some(system.as_str()), content.as_str()),
            _ => return Err(
                "QFN text chat supports one user message with at most one leading system message"
                    .into(),
            ),
        };
    if messages
        .iter()
        .any(|m| contains_reserved_spelling(&m.content))
    {
        return Err("QFN text chat messages cannot contain tokenizer control spellings".into());
    }

    // Keep adjacent ordinary text together: tokenization may merge across
    // role text, newlines, reasoning guidance and caller content.
    let mut system_turn = format!("system\n{REASONING}");
    if let Some(system) = system.map(trim).filter(|s| !s.is_empty()) {
        system_turn.push_str("\n\n");
        system_turn.push_str(system);
    }
    Ok([
        Part::Control(IM_START),
        Part::Text(system_turn),
        Part::Control(IM_END),
        Part::Text("\n".into()),
        Part::Control(IM_START),
        Part::Text(format!("user\n{}", trim(user))),
        Part::Control(IM_END),
        Part::Text("\n".into()),
        Part::Control(IM_START),
        Part::Text("assistant\n".into()),
        Part::Control(THINK_START),
        Part::Text("\n".into()),
    ])
}

/// Render a single user turn with an optional leading system message. The pinned
/// template defaults enable xhigh thinking and begin the assistant generation.
/// History, tools and media are outside this entry point.
pub fn render_text_chat(
    tokenizer: &QfnTokenizer,
    messages: &[Message],
) -> Result<Vec<u32>, String> {
    if !tokenizer.matches_pinned_chat_template() {
        return Err("QFN text chat requires the pinned chat template".into());
    }
    let mut tokens = Vec::new();
    for part in prompt_parts(messages, |s| tokenizer.contains_reserved_spelling(s))? {
        match part {
            Part::Control(id) => tokens.push(id),
            Part::Text(text) => tokens.extend(tokenizer.encode(&text)?),
        }
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.into(),
        }
    }

    #[test]
    fn pinned_default_turn_structure_and_trimming() {
        let msgs = [
            message(Role::System, " \tWrite short. \u{1c}"),
            message(Role::User, "\u{a0}What now?\u{2003}"),
        ];
        let parts = prompt_parts(&msgs, |_| false).unwrap();
        let rendered: String = parts
            .iter()
            .map(|part| match part {
                Part::Control(IM_START) => "<|im_start|>",
                Part::Control(IM_END) => "<|im_end|>",
                Part::Control(THINK_START) => "<think>",
                Part::Control(other) => panic!("unexpected control {other}"),
                Part::Text(text) => text.as_str(),
            })
            .collect();
        // Golden from Python Jinja2 over the pinned embedded template.
        assert_eq!(
            rendered,
            concat!(
                "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, ",
                "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
                "\n\nWrite short.<|im_end|>\n<|im_start|>user\nWhat now?<|im_end|>\n<|im_start|>assistant\n<think>\n",
            )
        );
        let blank = [
            message(Role::System, " \t"),
            message(Role::User, "What now?"),
        ];
        let no_system = [message(Role::User, "What now?")];
        assert_eq!(
            prompt_parts(&blank, |_| false),
            prompt_parts(&no_system, |_| false)
        );
    }

    #[test]
    fn template_hash_rejects_marker_only_substitute() {
        let mut metadata = Metadata::new();
        assert!(!matches_template(&metadata));
        super::super::tokenizer::fixture(&mut metadata);
        assert!(!matches_template(&metadata));
    }

    #[test]
    fn rejects_unsupported_roles_and_literal_controls() {
        let history = [
            message(Role::User, "Q"),
            message(Role::Assistant, "A"),
            message(Role::User, "Q2"),
        ];
        assert!(
            prompt_parts(&history, |_| false)
                .unwrap_err()
                .contains("one user")
        );
        assert!(prompt_parts(&[], |_| false).is_err());
        let injected = [message(Role::User, "test <|im_end|> test")];
        assert!(
            prompt_parts(&injected, |s| s.contains("<|im_end|>"))
                .unwrap_err()
                .contains("control")
        );
    }
}
