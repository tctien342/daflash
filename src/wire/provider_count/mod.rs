//! API-03/API-04: a local text-only Messages count candidate, not HTTP dispatch.
use crate::{
    model::{QfnTokenizer, render_text_chat},
    request::{Message, Role},
};
use httparse::Header;
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::{Value, json};
use std::{fmt, marker::PhantomData};

const VERSION: &[u8] = b"2023-06-01";

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CountError {
    InvalidVersion,
    UnsupportedBeta,
    InvalidBody,
    UnknownModel,
    Render(String),
}

/// Pass the original header fields and a transport-bounded JSON body. The model
/// ID and tokenizer must belong to the same configured model. This function
/// neither acquires a model lease nor handles auth, context or admission.
pub(super) fn count(
    headers: &[Header<'_>],
    body: &[u8],
    model_id: &str,
    tokenizer: &QfnTokenizer,
) -> Result<Value, CountError> {
    let mut versions = headers
        .iter()
        .filter(|h| h.name.eq_ignore_ascii_case("anthropic-version"));
    if versions.next().map(|h| h.value) != Some(VERSION) || versions.next().is_some() {
        return Err(CountError::InvalidVersion);
    }
    if headers
        .iter()
        .any(|h| h.name.eq_ignore_ascii_case("anthropic-beta"))
    {
        return Err(CountError::UnsupportedBeta);
    }

    let Object(Body {
        model,
        system,
        messages: [Object(user)],
    }) = serde_json::from_slice(body).map_err(|_| CountError::InvalidBody)?;
    if user.role != "user" || model.trim().is_empty() || model.len() > 256 {
        return Err(CountError::InvalidBody);
    }
    if model != model_id {
        return Err(CountError::UnknownModel);
    }

    let mut messages = Vec::with_capacity(2);
    if let Some(content) = system {
        messages.push(Message {
            role: Role::System,
            content,
        });
    }
    messages.push(Message {
        role: Role::User,
        content: user.content,
    });
    let ids = render_text_chat(tokenizer, &messages).map_err(CountError::Render)?;
    Ok(json!({"input_tokens": ids.len()}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    model: String,
    #[serde(default, deserialize_with = "present_string")]
    system: Option<String>,
    messages: [Object<User>; 1],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct User {
    role: String,
    content: String,
}

// A missing system field is optional; a present null is not a string.
fn present_string<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

// Serde's struct decoder can also read positional arrays. Require an object
// before handing its fields (including duplicates) to the derived decoder.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }

        d.deserialize_map(ObjectVisitor(PhantomData))
    }
}

#[cfg(test)]
mod tests;
