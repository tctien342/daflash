//! AUX-01: the client tool-call frame grammar over one generation's bytes.
//!
//! A frame starts only at the reserved `<tool_call>` marker the slot classified;
//! nothing here scans public text for one. The bytes between the markers are
//! collected under one bound and parsed once against the definitions the request
//! advertised.
use super::text::{Bounds, Collector};
use crate::request::ToolDefinition;
use serde_json::{Map, Value};
use std::collections::BTreeSet;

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

/// Why the whole-call grammar refused a frame. It names positions inside the
/// frame, never a copy of a value, so a caller can map it to its own stable
/// error without carrying model bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Syntax<'a> {
    MissingOpen,
    UnterminatedName,
    UnterminatedParameterKey,
    UnterminatedParameter,
    BoundaryTag { key: &'a str, tag: &'static str },
    DuplicateParameter { key: &'a str },
    MissingClose,
    TrailingBytes,
}

impl ToolCallFrame {
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Result<(), Bounds> {
        self.text.push(chunk)
    }

    /// The closed frame body, validated as UTF-8 under the byte cap. A caller
    /// reading another grammar inside the reserved markers uses this instead of
    /// duplicating the collector.
    pub(super) fn into_body(self) -> Result<String, Bounds> {
        let bytes = self.text.finish()?;
        String::from_utf8(bytes).map_err(|_| Bounds::InvalidUtf8)
    }

    /// Parse the closed frame against the advertised definitions: the name must
    /// be one of them, every parameter must be declared, and every value is
    /// decoded by its declared type.
    pub(crate) fn finish(
        self,
        tools: &[ToolDefinition],
    ) -> Result<(String, Map<String, Value>), String> {
        let body = self
            .into_body()
            .map_err(|_| "tool-call frame is not valid UTF-8")?;
        parse(&body, tools)
    }
}

/// Read the function name of one whole-call frame and the bytes after it. The
/// name is checked before any parameter is read, so an unknown function is
/// reported as such rather than as a malformed field.
pub(super) fn scan_function(body: &str) -> Result<(&str, &str), Syntax<'_>> {
    let body = body
        .strip_prefix("\n<function=")
        .ok_or(Syntax::MissingOpen)?;
    body.split_once(">\n").ok_or(Syntax::UnterminatedName)
}

/// The parameters of one opened function, in arrival order. Both grammars walk
/// this one reader: it enforces the shared boundary and duplicate rules and
/// leaves what a value means to its caller.
pub(super) struct Parameters<'a> {
    rest: &'a str,
    seen: BTreeSet<&'a str>,
}

impl<'a> Parameters<'a> {
    pub(super) fn new(rest: &'a str) -> Self {
        Self {
            rest,
            seen: BTreeSet::new(),
        }
    }

    pub(super) fn read(&mut self) -> Option<Result<(&'a str, &'a str), Syntax<'a>>> {
        let parameter = self.rest.strip_prefix("<parameter=")?;
        let Some((key, value_and_rest)) = parameter.split_once(">\n") else {
            return Some(Err(Syntax::UnterminatedParameterKey));
        };
        let Some((text, after)) = value_and_rest.split_once("\n</parameter>") else {
            return Some(Err(Syntax::UnterminatedParameter));
        };
        if let Some(tag) = BOUNDARY_TAGS.iter().find(|tag| text.contains(**tag)) {
            return Some(Err(Syntax::BoundaryTag { key, tag }));
        }
        if !self.seen.insert(key) {
            return Some(Err(Syntax::DuplicateParameter { key }));
        }
        self.rest = after.strip_prefix('\n').unwrap_or(after);
        Some(Ok((key, text)))
    }

    /// The close and trailing bytes, once every parameter has been read.
    pub(super) fn finish(self) -> Result<(), Syntax<'a>> {
        let rest = self
            .rest
            .strip_prefix("</function>")
            .ok_or(Syntax::MissingClose)?;
        if !rest.is_empty() && rest != "\n" {
            return Err(Syntax::TrailingBytes);
        }
        Ok(())
    }
}

fn parse(body: &str, tools: &[ToolDefinition]) -> Result<(String, Map<String, Value>), String> {
    let (name, rest) = scan_function(body).map_err(syntax_message)?;
    let tool = tools
        .iter()
        .find(|tool| tool.name == name)
        .ok_or_else(|| format!("function {name:?} was not advertised"))?;
    let mut arguments = Map::new();
    let mut parameters = Parameters::new(rest);
    while let Some(parameter) = parameters.read() {
        let (key, text) = parameter.map_err(syntax_message)?;
        // Registry-specific decoding stays in arrival order.
        arguments.insert(key.to_string(), decode(tool, key, text)?);
    }
    parameters.finish().map_err(syntax_message)?;
    if let Some(required) = tool.parameters.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if !arguments.contains_key(key) {
                return Err(format!("tool-call parameter {key:?} is required"));
            }
        }
    }
    Ok((name.to_string(), arguments))
}

/// The client parser's diagnostics for one refused frame.
fn syntax_message(syntax: Syntax<'_>) -> String {
    match syntax {
        Syntax::MissingOpen => "tool-call frame must open with <function=".into(),
        Syntax::UnterminatedName => "tool-call function name must close with >".into(),
        Syntax::UnterminatedParameterKey => "tool-call parameter key must close with >".into(),
        Syntax::UnterminatedParameter => "tool-call parameter did not close".into(),
        Syntax::BoundaryTag { key, tag } => {
            format!("tool-call parameter {key:?} contains {tag}")
        }
        Syntax::DuplicateParameter { key } => {
            format!("tool-call parameter {key:?} repeats")
        }
        Syntax::MissingClose => "tool-call frame must close with </function>".into(),
        Syntax::TrailingBytes => "tool-call frame has trailing bytes".into(),
    }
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
