//! API-01/API-03: strict field helpers shared by the text-only request decoders.
use super::http::HttpError;
use serde_json::{Map, Value};

pub(super) fn take_string(map: &mut Map<String, Value>, key: &str) -> Result<String, HttpError> {
    match map.remove(key) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(HttpError::invalid(format!("{key} must be a string"))),
    }
}

pub(super) fn take_bool(map: &mut Map<String, Value>, key: &str) -> Result<bool, HttpError> {
    match map.remove(key) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(value),
        _ => Err(HttpError::invalid(format!("{key} must be a boolean"))),
    }
}

pub(super) fn reject_extra(map: &Map<String, Value>, context: &str) -> Result<(), HttpError> {
    if let Some(key) = map.keys().next() {
        // Do not echo arbitrarily large client-provided field names into a response.
        let key: String = key.chars().take(64).collect();
        return Err(HttpError::invalid(format!(
            "unsupported {context} field {key:?}"
        )));
    }
    Ok(())
}

/// A string or ordered blocks of `kind` concatenated without separators. The
/// wire never forwards block structure to the renderer.
pub(super) fn text_content(value: Value, field: &str, kind: &str) -> Result<String, HttpError> {
    match value {
        Value::String(text) => Ok(text),
        Value::Array(blocks) if !blocks.is_empty() => {
            let mut text = String::new();
            for block in blocks {
                let Value::Object(mut block) = block else {
                    return Err(HttpError::invalid("each content block must be an object"));
                };
                if take_string(&mut block, "type")? != kind {
                    return Err(HttpError::invalid(format!(
                        "only {kind} content blocks are supported"
                    )));
                }
                text.push_str(&take_string(&mut block, "text")?);
                reject_extra(&block, "content block")?;
            }
            Ok(text)
        }
        _ => Err(HttpError::invalid(format!(
            "{field} must be a string or a nonempty array of {kind} blocks"
        ))),
    }
}
