//! Inline PNG parts shared by Chat and Messages. No URL is fetched.
use serde_json::Value;

use super::{
    body::{reject_extra, take_string},
    http::HttpError,
};
use crate::request::ImagePart;

const DATA_URI: &str = "data:image/png;base64,";
const MAX_IMAGES: usize = 4;

#[derive(Clone, Copy)]
pub(super) enum Format {
    Chat,
    Messages,
}

impl Format {
    fn image_type(self) -> &'static str {
        match self {
            Self::Chat => "image_url",
            Self::Messages => "image",
        }
    }
}

pub(super) fn has_image(content: &Value, format: Format) -> bool {
    content.as_array().is_some_and(|parts| {
        parts
            .iter()
            .any(|part| part.get("type").and_then(Value::as_str) == Some(format.image_type()))
    })
}

pub(super) fn message(
    value: Value,
    role: &str,
) -> Result<serde_json::Map<String, Value>, HttpError> {
    let Value::Object(mut fields) = value else {
        return Err(HttpError::invalid("each message must be an object"));
    };
    if take_string(&mut fields, "role")? != role {
        return Err(HttpError::invalid(
            "invalid role for single-turn image input",
        ));
    }
    Ok(fields)
}

pub(super) fn parts(content: Value, format: Format) -> Result<Vec<ImagePart>, HttpError> {
    let Value::Array(parts) = content else {
        return Err(HttpError::invalid("image content must be an array"));
    };
    let mut images = 0;
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let Value::Object(mut fields) = part else {
            return Err(HttpError::invalid("each content block must be an object"));
        };
        let kind = take_string(&mut fields, "type")?;
        let decoded = if kind == "text" {
            ImagePart::Text(take_string(&mut fields, "text")?)
        } else if kind == format.image_type() {
            images += 1;
            if images > MAX_IMAGES {
                return Err(HttpError::invalid(
                    "at most four images per prompt are supported",
                ));
            }
            let bytes = match format {
                Format::Chat => {
                    let Some(Value::Object(mut image_url)) = fields.remove("image_url") else {
                        return Err(HttpError::invalid("image_url must be an object"));
                    };
                    let url = take_string(&mut image_url, "url")?;
                    match image_url.remove("detail") {
                        None => (),
                        Some(Value::String(detail)) if detail == "auto" => (),
                        _ => return Err(HttpError::invalid("only image detail=auto is supported")),
                    }
                    reject_extra(&image_url, "image_url")?;
                    let payload = url.strip_prefix(DATA_URI).ok_or_else(|| {
                        HttpError::invalid("image_url must be an inline PNG data URI")
                    })?;
                    decode_base64(payload)?
                }
                Format::Messages => {
                    let Some(Value::Object(mut source)) = fields.remove("source") else {
                        return Err(HttpError::invalid("image source must be an object"));
                    };
                    if take_string(&mut source, "type")? != "base64"
                        || take_string(&mut source, "media_type")? != "image/png"
                    {
                        return Err(HttpError::invalid("image source must be inline base64 PNG"));
                    }
                    let payload = take_string(&mut source, "data")?;
                    reject_extra(&source, "image source")?;
                    decode_base64(&payload)?
                }
            };
            ImagePart::Png(bytes)
        } else {
            return Err(HttpError::invalid(
                "image content supports only text and inline PNG",
            ));
        };
        reject_extra(&fields, "content block")?;
        out.push(decoded);
    }
    if images == 0 {
        return Err(HttpError::invalid(
            "image content requires at least one inline PNG",
        ));
    }
    Ok(out)
}

// The HTTP body cap bounds the input and a quartet makes at most three bytes.
// Accept only canonical padded RFC 4648 Base64, without whitespace or aliases.
fn decode_base64(input: &str) -> Result<Vec<u8>, HttpError> {
    fn digit(b: u8) -> Option<u8> {
        Some(match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    fn invalid() -> HttpError {
        HttpError::invalid("inline image data must be padded base64")
    }

    if input.is_empty() || !input.len().is_multiple_of(4) {
        return Err(invalid());
    }
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut groups = input.as_bytes().chunks_exact(4).peekable();
    while let Some(group) = groups.next() {
        let [a, b, c, d] = <[u8; 4]>::try_from(group).expect("a quartet");
        let a = digit(a).ok_or_else(invalid)?;
        let b = digit(b).ok_or_else(invalid)?;
        out.push(a << 2 | b >> 4);
        match (c, d) {
            (b'=', b'=') if groups.peek().is_none() && b & 15 == 0 => (),
            (c, b'=') if groups.peek().is_none() => {
                let c = digit(c).filter(|x| x & 3 == 0).ok_or_else(invalid)?;
                out.push(b << 4 | c >> 2);
            }
            (c, d) => {
                let c = digit(c).ok_or_else(invalid)?;
                let d = digit(d).ok_or_else(invalid)?;
                out.extend([b << 4 | c >> 2, c << 6 | d]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strict_base64_lengths_and_padding() {
        for (encoded, data) in [
            ("Zg==", "f"),
            ("Zm8=", "fo"),
            ("Zm9v", "foo"),
            ("Zm9vZg==", "foof"),
        ] {
            assert_eq!(decode_base64(encoded).unwrap(), data.as_bytes());
        }
        for bad in [
            "", "Zg", "Zg=", "Zm_6", "Zm9=", "Zh==", "Zg==Zg==", "Z===", "Zg\n=",
        ] {
            assert!(decode_base64(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn providers_keep_text_order_and_refuse_remote_media() {
        let chat = json!([
            {"type":"text","text":"left"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,eA==","detail":"auto"}},
            {"type":"text","text":"right"}
        ]);
        let messages = json!([
            {"type":"text","text":"left"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"eA=="}},
            {"type":"text","text":"right"}
        ]);
        assert!(has_image(&chat, Format::Chat));
        assert!(has_image(&messages, Format::Messages));
        assert!(parts(chat, Format::Chat).unwrap() == parts(messages, Format::Messages).unwrap());
        assert!(parts(json!([{"type":"image_url","image_url":{"url":"https://example.invalid/image.png"}}]), Format::Chat).is_err());
        assert!(parts(json!([{"type":"image","source":{"type":"url","url":"https://example.invalid/image.png"}}]), Format::Messages).is_err());
    }
}
