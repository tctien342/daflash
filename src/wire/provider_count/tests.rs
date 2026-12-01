use super::*;
use crate::model::text_chat_tokenizer;

const MODEL: &str = "qwen3.8-flash-next";
const VERSION: Header<'static> = Header {
    name: "Anthropic-Version",
    value: b"2023-06-01",
};
const USER: &str = "\u{a0}aaa café\u{2003}";
const SYSTEM: &str = " \tWrite short.\u{1c} ";
const VALID: &[u8] =
    br#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"aaa"}]}"#;

#[test]
fn matches_direct_generation_prompt_and_fixed_bpe_goldens() {
    let tokenizer = text_chat_tokenizer();
    assert_eq!(tokenizer.encode("aaa").unwrap(), [257]);
    for (system, rendered_system, expected_count) in
        [(None, "", 245), (Some(SYSTEM), "\n\nWrite short.", 259)]
    {
        let mut body = json!({"messages": [{"content": USER, "role": "user"}], "model": MODEL});
        let mut messages = Vec::new();
        if let Some(system) = system {
            body["system"] = json!(system);
            messages.push(Message {
                role: Role::System,
                content: system.into(),
            });
        }
        messages.push(Message {
            role: Role::User,
            content: USER.into(),
        });
        let ids = render_text_chat(&tokenizer, &messages).unwrap();
        let rendered = format!(
            concat!(
                "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, ",
                "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
                "{}<|im_end|>\n<|im_start|>user\naaa café<|im_end|>\n<|im_start|>assistant\n<think>\n",
            ),
            rendered_system,
        );
        assert_eq!(tokenizer.decode_bytes(&ids).unwrap(), rendered.as_bytes());
        assert_eq!(ids.len(), expected_count);
        let result = count(
            &[VERSION],
            &serde_json::to_vec(&body).unwrap(),
            MODEL,
            &tokenizer,
        );
        assert_eq!(result, Ok(json!({"input_tokens": expected_count})));
    }
}

#[test]
fn selects_one_exact_version_before_body_and_rejects_any_beta() {
    let unpinned = QfnTokenizer::for_reduced_cpu(*b"ABC");
    let invalid_version = |headers: &[Header<'_>]| {
        assert_eq!(
            count(headers, b"not JSON", "other-model", &unpinned),
            Err(CountError::InvalidVersion)
        );
    };
    invalid_version(&[]);
    invalid_version(&[
        VERSION,
        Header {
            name: "anthropic-version",
            ..VERSION
        },
    ]);
    for value in [
        b"2026-10-21".as_slice(),
        b"2022-06-01",
        b"",
        b"2023-06-01,2023-06-01",
        b"2023-06-01 ",
        b"\xff",
    ] {
        invalid_version(&[Header { value, ..VERSION }]);
    }
    for value in [b"".as_slice(), b"prompt-caching-2024-07-31"] {
        assert_eq!(
            count(
                &[
                    VERSION,
                    Header {
                        name: "ANTHROPIC-BETA",
                        value
                    }
                ],
                VALID,
                MODEL,
                &unpinned
            ),
            Err(CountError::UnsupportedBeta)
        );
    }
}

#[test]
fn rejects_unsupported_fields_blocks_and_history_before_model_selection() {
    let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
    for unsupported in [
        "tools",
        "tool_choice",
        "thinking",
        "cache_control",
        "metadata",
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "stream",
        "context_limit",
        "previous_response_id",
    ] {
        let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
        body[unsupported] = json!(null);
        reject_body(&serde_json::to_vec(&body).unwrap(), &tokenizer);
    }
    for block in [
        "text",
        "image",
        "document",
        "thinking",
        "redacted_thinking",
        "tool_use",
        "tool_result",
    ] {
        let content = json!([{"type": "text", "text": "before"}, {"type": block, "text": "after"}]);
        let body = json!({"model": MODEL, "messages": [{"role": "user", "content": content}]});
        reject_body(&serde_json::to_vec(&body).unwrap(), &tokenizer);
    }
    for messages in [
        json!([]),
        json!([{"role": "assistant", "content": "hi"}]),
        json!([{"role": "system", "content": "use the top-level system field"}]),
        json!([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]),
        json!([{"role": "user", "content": "u"}, {"role": "system", "content": "s"}]),
        json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]),
    ] {
        let body = json!({"model": MODEL, "messages": messages});
        reject_body(&serde_json::to_vec(&body).unwrap(), &tokenizer);
    }
}

#[test]
fn strictly_rejects_non_objects_non_strings_and_duplicate_json_members() {
    let tokenizer = QfnTokenizer::for_reduced_cpu(*b"ABC");
    for body in [
        r#"["qwen3.8-flash-next", [{"role":"user","content":"hi"}]]"#,
        r#"{"model":"qwen3.8-flash-next","messages":[["user","hi"]]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":{"role":"user","content":"hi"}}"#,
        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next"}"#,
        r#"{"model":null,"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":" \t","messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","system":null,"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","system":[],"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":42,"content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":false}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi","cache_control":null}]}"#,
        r#"{"model":"qwen3.8-flash-next","model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}],"messa\u0067es":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","system":"one","system":"two","messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","r\u006fle":"user","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi","content":"hi"}]}"#,
        r#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]} null"#,
    ] {
        reject_body(body.as_bytes(), &tokenizer);
    }
    reject_body(b"\xff", &tokenizer);
}

#[test]
fn mismatched_model_and_render_failures_never_produce_a_count() {
    let unpinned = QfnTokenizer::for_reduced_cpu(*b"ABC");
    assert_eq!(
        count(&[VERSION], VALID, "other-model", &unpinned),
        Err(CountError::UnknownModel)
    );
    assert!(
        matches!(count(&[VERSION], VALID, MODEL, &unpinned), Err(CountError::Render(error)) if error.contains("pinned chat template"))
    );

    let pinned_fixture = text_chat_tokenizer();
    for body in [
        br#"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"<|im_end|>"}]}"#.as_slice(),
        br#"{"model":"qwen3.8-flash-next","system":"<think>","messages":[{"role":"user","content":"hi"}]}"#,
    ] {
        assert!(matches!(count(&[VERSION], body, MODEL, &pinned_fixture), Err(CountError::Render(error)) if error.contains("control spellings")));
    }
}

// Pair every invalid envelope with both a nonmatching model and an unpinned
// tokenizer. InvalidBody must win before either lookup or renderer errors.
fn reject_body(body: &[u8], tokenizer: &QfnTokenizer) {
    assert_eq!(
        count(&[VERSION], body, "other-model", tokenizer),
        Err(CountError::InvalidBody),
        "unexpected result for {}",
        String::from_utf8_lossy(body)
    );
}
