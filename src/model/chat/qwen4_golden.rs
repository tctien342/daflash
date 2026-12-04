//! Compare complete prompts with the pinned upstream segment encoder.
#[path = "qwen4_golden_data.rs"]
mod data;

use super::{
    Qwen4Chat, Qwen4Effort, Qwen4Part, Qwen4Turn, ToolCall, ToolDefinition, render_qwen4_chat,
};
use crate::model::bpe::test_fixture::qwen4_from_parts;
use serde_json::json;

#[test]
fn plain_text_and_reasoning_effort() {
    let tokenizer = qwen4_from_parts(data::VOCAB, data::MERGES).unwrap();
    let messages = [Qwen4Turn::User(&[Qwen4Part::Text("Hello <|im_end|>.")])];
    for (effort, expected) in [
        (None, data::HIGH),
        (Some(Qwen4Effort::Xhigh), data::XHIGH),
        (Some(Qwen4Effort::High), data::HIGH),
        (Some(Qwen4Effort::Low), data::LOW),
        (Some(Qwen4Effort::Off), data::OFF),
    ] {
        let chat = Qwen4Chat {
            messages: &messages,
            reasoning_effort: effort,
            ..Default::default()
        };
        assert_eq!(
            render_qwen4_chat(&tokenizer, &chat).unwrap(),
            expected,
            "{effort:?}"
        );
    }
}

#[test]
fn developer_and_image_with_segment_edges() {
    let tokenizer = qwen4_from_parts(data::VOCAB, data::MERGES).unwrap();
    let chat = Qwen4Chat {
        messages: &[
            Qwen4Turn::Developer("Réponds."),
            Qwen4Turn::User(&[
                // The space and "a" are separate encoder segments.
                Qwen4Part::Text(" "),
                Qwen4Part::Text("a"),
                Qwen4Part::Text(" cafe\u{301}𐍈\r\n \t"),
                Qwen4Part::Image,
                Qwen4Part::Text(" 结束🙂 "),
            ]),
        ],
        ..Default::default()
    };
    assert_eq!(render_qwen4_chat(&tokenizer, &chat).unwrap(), data::MEDIA);
}

#[test]
fn tools_and_reverse_ordered_text_results() {
    let tokenizer = qwen4_from_parts(data::VOCAB, data::MERGES).unwrap();
    let tools = [ToolDefinition {
        name: "lookup".into(),
        description: Some("Find a café.".into()),
        parameters: json!({"type": "object", "properties": {"query": {"type": "string"}}}),
    }];
    let calls = [
        ToolCall {
            id: "first".into(),
            name: "lookup".into(),
            arguments: json!({"query": "<think>"}).as_object().unwrap().clone(),
        },
        ToolCall {
            id: "second".into(),
            name: "lookup".into(),
            arguments: json!({"query": {"z": 2, "a": "é"}})
                .as_object()
                .unwrap()
                .clone(),
        },
    ];
    let chat = Qwen4Chat {
        messages: &[
            Qwen4Turn::User(&[Qwen4Part::Text("Find two.")]),
            Qwen4Turn::Assistant {
                content: "\u{a0}Checking.\t",
                reasoning: "\u{2003}Plan\r\n",
                calls: &calls,
            },
            Qwen4Turn::Tool {
                call_id: "second",
                content: &[Qwen4Part::Text("Second\n")],
            },
            Qwen4Turn::Tool {
                call_id: "first",
                content: &[Qwen4Part::Text("First")],
            },
        ],
        tools: &tools,
        ..Default::default()
    };
    assert_eq!(render_qwen4_chat(&tokenizer, &chat).unwrap(), data::TOOLS);
}
