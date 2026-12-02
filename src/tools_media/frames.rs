//! AUX-01: the client tool-call frame grammar over one generation's bytes.
//!
//! A frame starts only at the reserved `<tool_call>` marker the slot classified;
//! nothing here scans public text for one. The bytes between the markers are
//! collected under one bound and parsed once against the definitions the request
//! advertised.
use super::text::{Bounds, Collector};
use crate::request::ToolDefinition;
use serde_json::{Map, Value};

/// One call is written whole; 8 KiB is far past any advertised signature and
/// bounds what a single frame can cost.
pub(crate) const MAX_FRAME_BYTES: usize = 8 * 1024;

/// The spellings that separate the whole-call grammar. A value that carries one
/// would move a boundary, so the parser and the renderer both refuse it instead
/// of guessing which boundary the model meant.
pub(crate) const BOUNDARY_TAGS: [&str; 4] =
    ["</parameter>", "<parameter=", "</function>", "<function="];

/// A bounded reader for one generated call frame.
pub(crate) struct ToolCallFrame {
    text: Collector,
}

impl Default for ToolCallFrame {
    fn default() -> Self {
        Self {
            text: Collector::new(MAX_FRAME_BYTES),
        }
    }
}

impl ToolCallFrame {
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Result<(), Bounds> {
        self.text.push(chunk)
    }

    /// Parse the closed frame against the advertised definitions: the name must
    /// be one of them, every parameter must be declared, and every value is
    /// decoded by its declared type.
    pub(crate) fn finish(
        self,
        tools: &[ToolDefinition],
    ) -> Result<(String, Map<String, Value>), String> {
        let bytes = self
            .text
            .finish()
            .map_err(|_| "tool-call frame is not valid UTF-8")?;
        let body = String::from_utf8(bytes).map_err(|_| "tool-call frame is not valid UTF-8")?;
        parse(&body, tools)
    }
}

fn parse(body: &str, tools: &[ToolDefinition]) -> Result<(String, Map<String, Value>), String> {
    let body = body
        .strip_prefix("\n<function=")
        .ok_or("tool-call frame must open with <function=")?;
    let (name, mut rest) = body
        .split_once(">\n")
        .ok_or("tool-call function name must close with >")?;
    let tool = tools
        .iter()
        .find(|tool| tool.name == name)
        .ok_or_else(|| format!("function {name:?} was not advertised"))?;
    let mut arguments = Map::new();
    while let Some(parameter) = rest.strip_prefix("<parameter=") {
        let (key, value_and_rest) = parameter
            .split_once(">\n")
            .ok_or("tool-call parameter key must close with >")?;
        let (text, after) = value_and_rest
            .split_once("\n</parameter>")
            .ok_or("tool-call parameter did not close")?;
        if let Some(tag) = BOUNDARY_TAGS.iter().find(|tag| text.contains(**tag)) {
            return Err(format!("tool-call parameter {key:?} contains {tag}"));
        }
        if arguments
            .insert(key.to_string(), decode(tool, key, text)?)
            .is_some()
        {
            return Err(format!("tool-call parameter {key:?} repeats"));
        }
        rest = after.strip_prefix('\n').unwrap_or(after);
    }
    let rest = rest
        .strip_prefix("</function>")
        .ok_or("tool-call frame must close with </function>")?;
    if !rest.is_empty() && rest != "\n" {
        return Err("tool-call frame has trailing bytes".into());
    }
    if let Some(required) = tool.parameters.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if !arguments.contains_key(key) {
                return Err(format!("tool-call parameter {key:?} is required"));
            }
        }
    }
    Ok((name.to_string(), arguments))
}

/// Decode one parameter by its declared type. A string keeps the exact text the
/// model wrote; every other declared type must be that JSON value.
fn decode(tool: &ToolDefinition, key: &str, text: &str) -> Result<Value, String> {
    let declared = tool
        .parameters
        .get("properties")
        .and_then(|properties| properties.get(key))
        .ok_or_else(|| format!("tool-call parameter {key:?} is not declared"))?;
    let Some(kind) = declared.get("type").and_then(Value::as_str) else {
        return Ok(Value::String(text.to_string()));
    };
    if kind == "string" {
        return Ok(Value::String(text.to_string()));
    }
    let value: Value = serde_json::from_str(text)
        .map_err(|_| format!("tool-call parameter {key:?} is not valid JSON"))?;
    let accepted = match kind {
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        // A type this vocabulary does not define keeps the JSON value the model
        // wrote rather than guessing a second meaning for it.
        _ => true,
    };
    if !accepted {
        return Err(format!("tool-call parameter {key:?} is not a {kind}"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BODY: &str = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
<parameter=days>\n2\n</parameter>\n</function>\n";

    fn tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            }),
        }
    }

    fn parse_body(body: &str) -> Result<(String, Map<String, Value>), String> {
        let mut frame = ToolCallFrame::default();
        frame
            .push(body.as_bytes())
            .map_err(|bounds| format!("{bounds:?}"))?;
        frame.finish(&[tool()])
    }

    #[test]
    fn split_frame_decodes_typed_arguments() {
        let mut frame = ToolCallFrame::default();
        for chunk in BODY.as_bytes().chunks(7) {
            frame.push(chunk).unwrap();
        }
        let (name, arguments) = frame.finish(&[tool()]).unwrap();
        assert_eq!(name, "get_weather");
        assert_eq!(arguments["city"], Value::String("Paris".into()));
        assert_eq!(arguments["days"], Value::from(2));
    }

    #[test]
    fn malformed_frames_fail_closed() {
        assert_eq!(parse_body(BODY).unwrap().0, "get_weather");
        // A declared integer that is not JSON, or the wrong JSON type.
        assert!(parse_body(&BODY.replace(">\n2\n<", ">\ntwo\n<")).is_err());
        assert!(parse_body(&BODY.replace(">\n2\n<", ">\n2.5\n<")).is_err());
        // An undeclared parameter, a missing required one, an unclosed frame and
        // a body that never opened a function are all refused.
        assert!(parse_body(&BODY.replace("city", "town")).is_err());
        assert!(parse_body(&BODY.replace("<parameter=city>\nParis\n</parameter>\n", "")).is_err());
        assert!(parse_body(&BODY.replace("</function>", "")).is_err());
        assert!(parse_body("<tool_call>\n<function=get_weather>\n").is_err());
    }

    #[test]
    fn a_value_carrying_a_boundary_is_refused() {
        // A generated value that spells a boundary would move the grammar, so it
        // is refused rather than silently truncated at the first boundary.
        for tag in BOUNDARY_TAGS {
            let body = BODY.replace("Paris", &format!("Pa{tag}ris"));
            let error = parse_body(&body).unwrap_err();
            assert!(error.contains("contains"), "{error}");
        }
    }

    #[test]
    fn oversized_and_non_utf8_frames_fail_closed() {
        let mut frame = ToolCallFrame::default();
        assert_eq!(frame.push(&[b'x'; MAX_FRAME_BYTES]), Ok(()));
        assert_eq!(frame.push(b"x"), Err(Bounds::TooLarge));
        // A lead byte that can never stand is refused as it arrives; a truncated
        // sequence is refused when the frame ends.
        let mut frame = ToolCallFrame::default();
        assert_eq!(frame.push(&[0xff]), Err(Bounds::InvalidUtf8));
        let mut frame = ToolCallFrame::default();
        frame.push(&[0xe2]).unwrap();
        assert!(frame.finish(&[tool()]).is_err());
    }
}
