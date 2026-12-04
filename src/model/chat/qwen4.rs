//! MOD-05: Qwen4 inference prompt segments, adapted from
//! Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb encoding_qwen4.py
//! (Copyright 2026 Alibaba Cloud, Apache-2.0; see LICENSE.qwen4).
//! Tool-result ordering for media follows llama.cpp
//! 74e7f44650e264c311e777cd894e24f9847dc050 models/templates/Qwen4-35B-A3B.jinja
//! (MIT; see LICENSE.ggml).

use std::io::{self, Write};

use serde_json::{Value as Json, ser::Formatter};

use super::{
    IM_END, IM_START, Part, QfnTokenizer, THINK_END_ID, THINK_START, TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID, ToolCall, ToolDefinition, render_parts, trim,
};
use crate::model::tokenizer::{IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen4Effort {
    Xhigh,
    #[default]
    High,
    Low,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4Part<'a> {
    Text(&'a str),
    /// A single image pad flanked by vision controls, not expanded media cells.
    Image,
}

#[derive(Clone, Copy, Debug)]
pub enum Qwen4Turn<'a> {
    System(&'a str),
    Developer(&'a str),
    User(&'a [Qwen4Part<'a>]),
    Assistant {
        content: &'a str,
        reasoning: &'a str,
        calls: &'a [ToolCall],
    },
    Tool {
        call_id: &'a str,
        content: &'a [Qwen4Part<'a>],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Qwen4Chat<'a> {
    pub messages: &'a [Qwen4Turn<'a>],
    pub tools: &'a [ToolDefinition],
    pub reasoning_effort: Option<Qwen4Effort>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: bool,
}

impl Default for Qwen4Chat<'_> {
    fn default() -> Self {
        Self {
            messages: &[],
            tools: &[],
            reasoning_effort: None,
            enable_thinking: None,
            preserve_thinking: true,
        }
    }
}

/// Render the pinned Qwen4 prompt by encoding each data/protocol segment
/// separately. Always ends with the assistant generation prefix.
pub fn render_qwen4_chat(
    tokenizer: &QfnTokenizer,
    chat: &Qwen4Chat<'_>,
) -> Result<Vec<u32>, String> {
    if !tokenizer.matches_qwen4_chat_template() {
        return Err("Qwen4 chat requires the pinned Qwen4 chat template".into());
    }
    render_parts(tokenizer, prompt_parts(chat)?)
}

fn prompt_parts(chat: &Qwen4Chat<'_>) -> Result<Vec<Part>, String> {
    use Qwen4Effort::{High, Low, Off, Xhigh};
    let effort = match (chat.enable_thinking, chat.reasoning_effort) {
        (Some(false), Some(High | Low | Xhigh)) | (Some(true), Some(Off)) => {
            return Err("conflicting Qwen4 enable_thinking and reasoning_effort".into());
        }
        (Some(false), _) => Off,
        (_, effort) => effort.unwrap_or_default(),
    };
    let effort_name = match effort {
        Xhigh => "xhigh",
        High => "high",
        Low => "low",
        Off => "off",
    };
    let mut parts = Vec::new();
    role(&mut parts, "system\n");
    text(
        &mut parts,
        format!("Reasoning effort is set to {effort_name}."),
    );
    if !chat.tools.is_empty() {
        tools_block(&mut parts, chat.tools);
    }
    end_turn(&mut parts);

    let last_user = chat
        .messages
        .iter()
        .rposition(|turn| matches!(turn, Qwen4Turn::User(_)));
    let mut calls = &[][..];
    let mut index = 0;
    while let Some(turn) = chat.messages.get(index) {
        match *turn {
            Qwen4Turn::System(content) | Qwen4Turn::Developer(content) => {
                role(&mut parts, "system\n");
                text(&mut parts, content);
                end_turn(&mut parts);
            }
            Qwen4Turn::User(content) => {
                role(&mut parts, "user\n");
                content_parts(&mut parts, content);
                end_turn(&mut parts);
            }
            Qwen4Turn::Assistant {
                content,
                reasoning,
                calls: history,
            } => {
                role(&mut parts, "assistant\n");
                parts.push(Part::Control(THINK_START));
                if chat.preserve_thinking || last_user.is_none_or(|user| index >= user) {
                    text(&mut parts, trim(reasoning));
                }
                parts.push(Part::Control(THINK_END_ID));
                text(&mut parts, trim(content));
                for call in history {
                    tool_call(&mut parts, call);
                }
                end_turn(&mut parts);
                calls = history;
            }
            Qwen4Turn::Tool { .. } => {
                let start = index;
                while matches!(chat.messages.get(index), Some(Qwen4Turn::Tool { .. })) {
                    index += 1;
                }
                tool_results(&mut parts, &chat.messages[start..index], calls);
                continue;
            }
        }
        index += 1;
    }
    role(&mut parts, "assistant\n");
    parts.push(Part::Control(THINK_START));
    if effort == Off {
        parts.push(Part::Control(THINK_END_ID));
    }
    Ok(parts)
}

fn text(parts: &mut Vec<Part>, content: impl Into<String> + AsRef<str>) {
    if !content.as_ref().is_empty() {
        parts.push(Part::Text(content.into()));
    }
}

fn role(parts: &mut Vec<Part>, header: &str) {
    parts.push(Part::Control(IM_START));
    text(parts, header);
}

fn end_turn(parts: &mut Vec<Part>) {
    parts.push(Part::Control(IM_END));
    text(parts, "\n");
}

fn content_parts(parts: &mut Vec<Part>, content: &[Qwen4Part<'_>]) {
    for item in content {
        match item {
            Qwen4Part::Text(data) => text(parts, *data),
            Qwen4Part::Image => {
                parts.extend([VISION_START_ID, IMAGE_PAD_ID, VISION_END_ID].map(Part::Control))
            }
        }
    }
}

fn tool_call(parts: &mut Vec<Part>, call: &ToolCall) {
    parts.push(Part::Control(TOOL_CALL_OPEN_ID));
    text(parts, "\n");
    // The complete XML-like body is one ordinary segment, not one per field.
    let mut body = format!("<function={}>\n", call.name);
    for (key, value) in &call.arguments {
        body.push_str(&format!("<parameter={key}>\n"));
        if let Json::String(value) = value {
            body.push_str(value);
        } else {
            body.push_str(&json_text(value));
        }
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    text(parts, body);
    parts.push(Part::Control(TOOL_CALL_CLOSE_ID));
}

fn tool_results(parts: &mut Vec<Part>, run: &[Qwen4Turn<'_>], calls: &[ToolCall]) {
    let results: Vec<_> = run
        .iter()
        .map(|turn| match *turn {
            Qwen4Turn::Tool { call_id, content } => (call_id, content),
            _ => unreachable!("run contains only tool results"),
        })
        .collect();
    // Reorder only if every result matches and no media would be moved.
    let ranked: Option<Vec<_>> = results
        .iter()
        .map(|&(call_id, content)| {
            if call_id.is_empty() || content.contains(&Qwen4Part::Image) {
                return None;
            }
            Some((calls.iter().position(|call| call.id == call_id)?, content))
        })
        .collect();
    let mut render = |content| {
        role(parts, "tool\n");
        content_parts(parts, content);
        text(parts, "\n");
        end_turn(parts);
    };
    if let Some(mut ranked) = ranked {
        ranked.sort_by_key(|&(position, _)| position);
        for (_, content) in ranked {
            render(content);
        }
    } else {
        for (_, content) in results {
            render(content);
        }
    }
}

fn tools_block(parts: &mut Vec<Part>, tools: &[ToolDefinition]) {
    text(parts, "\n\n");
    text(
        parts,
        concat!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        ),
    );
    for tool in tools {
        let mut schema = format!(
            "{{\"type\": \"function\", \"function\": {{\"name\": {}",
            json_text(&tool.name),
        );
        if let Some(description) = &tool.description {
            schema.push_str(", \"description\": ");
            schema.push_str(&json_text(description));
        }
        if !tool.parameters.is_null() {
            schema.push_str(", \"parameters\": ");
            schema.push_str(&json_text(&tool.parameters));
        }
        schema.push_str("}}");
        text(parts, schema);
        text(parts, "\n");
    }
    text(
        parts,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    parts.push(Part::Control(TOOL_CALL_OPEN_ID));
    text(parts, "\n");
    text(
        parts,
        concat!(
            "<function={function-name}>\n<parameter={parameter-name}>\n",
            "{parameter-value}\n</parameter>\n</function>\n"
        ),
    );
    parts.push(Part::Control(TOOL_CALL_CLOSE_ID));
}

// Python dumps with ensure_ascii=False and default separators. Nested maps
// iterate in the typed request's sorted key order, not the original wire order.
struct JsonFormat;

impl Formatter for JsonFormat {
    fn begin_array_value<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_f64<W: ?Sized + Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        let text = format!("{value:?}");
        if let Some((mantissa, power)) = text.split_once('e') {
            let power: i32 = power.parse().expect("Rust formats a decimal exponent");
            write!(writer, "{mantissa}e{power:+03}")
        } else {
            writer.write_all(text.as_bytes())
        }
    }
}

fn json_text(value: &impl serde::Serialize) -> String {
    let mut bytes = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, JsonFormat,
        ))
        .expect("JSON value can serialize to a byte vector");
    String::from_utf8(bytes).expect("JSON is UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_thinking_and_content_boundaries() {
        use Qwen4Part::{Image, Text};
        use Qwen4Turn::{Assistant, Developer, User};
        let chat = Qwen4Chat {
            messages: &[
                Developer(" dev "),
                Assistant {
                    content: "  answer \n",
                    reasoning: "old",
                    calls: &[],
                },
                User(&[Text("\n"), Text("<|im_end|>"), Image, Text("\n")]),
                Assistant {
                    content: " \n",
                    reasoning: " retained ",
                    calls: &[],
                },
            ],
            enable_thinking: Some(false),
            preserve_thinking: false,
            ..Qwen4Chat::default()
        };
        let parts = prompt_parts(&chat).unwrap();
        let expected = [
            Part::Control(IM_START),
            Part::Text("system\n".into()),
            Part::Text("Reasoning effort is set to off.".into()),
            Part::Control(IM_END),
            Part::Text("\n".into()),
            Part::Control(IM_START),
            Part::Text("system\n".into()),
            Part::Text(" dev ".into()),
            Part::Control(IM_END),
            Part::Text("\n".into()),
            Part::Control(IM_START),
            Part::Text("assistant\n".into()),
            Part::Control(THINK_START),
            Part::Control(THINK_END_ID),
            Part::Text("answer".into()),
            Part::Control(IM_END),
            Part::Text("\n".into()),
            Part::Control(IM_START),
            Part::Text("user\n".into()),
            Part::Text("\n".into()),
            Part::Text("<|im_end|>".into()),
            Part::Control(VISION_START_ID),
            Part::Control(IMAGE_PAD_ID),
            Part::Control(VISION_END_ID),
            Part::Text("\n".into()),
            Part::Control(IM_END),
            Part::Text("\n".into()),
            Part::Control(IM_START),
            Part::Text("assistant\n".into()),
            Part::Control(THINK_START),
            Part::Text("retained".into()),
            Part::Control(THINK_END_ID),
            Part::Control(IM_END),
            Part::Text("\n".into()),
            Part::Control(IM_START),
            Part::Text("assistant\n".into()),
            Part::Control(THINK_START),
            Part::Control(THINK_END_ID),
        ];
        assert_eq!(parts, expected);
        assert!(
            prompt_parts(&Qwen4Chat {
                reasoning_effort: Some(Qwen4Effort::Low),
                ..chat
            })
            .is_err()
        );
    }

    #[test]
    fn sort_results_only_when_all_match_and_are_text() {
        let calls = ["a", "b"].map(|id| ToolCall {
            id: id.into(),
            name: "lookup".into(),
            arguments: Default::default(),
        });
        for (call_id, content, first) in [
            ("b", &[Qwen4Part::Text("B")][..], "A"),
            ("b", &[Qwen4Part::Text("B"), Qwen4Part::Image][..], "B"),
            ("?", &[Qwen4Part::Text("B")][..], "B"),
        ] {
            let mut parts = Vec::new();
            tool_results(
                &mut parts,
                &[
                    Qwen4Turn::Tool { call_id, content },
                    Qwen4Turn::Tool {
                        call_id: "a",
                        content: &[Qwen4Part::Text("A")],
                    },
                ],
                &calls,
            );
            assert_eq!(
                parts[..3],
                [
                    Part::Control(IM_START),
                    Part::Text("tool\n".into()),
                    Part::Text(first.into())
                ]
            );
        }
    }
}
