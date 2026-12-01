//! API-02/API-04: text-only Responses count on the exclusive test binding.
use super::http::{Connection, HttpError};
use crate::{
    model::{QfnTokenizer, render_text_chat},
    request::{Message, Role},
};
use serde::{Deserialize, Serialize};
use std::{
    io,
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextCountRequest {
    model: Option<String>,
    input: serde_json::Value,
}

#[derive(Debug, PartialEq, Eq)]
enum CountError {
    InvalidEnvelope,
    UnsupportedInput,
    ModelMismatch,
    Render(String),
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct TokenCount {
    object: &'static str,
    input_tokens: usize,
}

fn normalize(body: &[u8], selected_model: &str) -> Result<Message, CountError> {
    // Serde structs can accept positional arrays. Require an object and then
    // decode the original bytes so duplicate members are still rejected.
    let first = body
        .iter()
        .copied()
        .find(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
    if first != Some(b'{') {
        return Err(CountError::InvalidEnvelope);
    }
    let request: TextCountRequest =
        serde_json::from_slice(body).map_err(|_| CountError::InvalidEnvelope)?;
    let serde_json::Value::String(content) = request.input else {
        return Err(CountError::UnsupportedInput);
    };
    if request
        .model
        .as_deref()
        .is_some_and(|id| id != selected_model)
    {
        return Err(CountError::ModelMismatch);
    }
    Ok(Message {
        role: Role::User,
        content,
    })
}

/// The test listener borrows a single selected identity and tokenizer. It
/// cannot look up a different model or acquire execution state.
pub(super) struct SelectedTextCount {
    model: &'static str,
    tokenizer: QfnTokenizer,
    entries: AtomicUsize,
    renders: AtomicUsize,
}

impl SelectedTextCount {
    pub(super) fn new(model: &'static str, tokenizer: QfnTokenizer) -> Self {
        Self {
            model,
            tokenizer,
            entries: AtomicUsize::new(0),
            renders: AtomicUsize::new(0),
        }
    }

    pub(super) fn counts(&self) -> (usize, usize) {
        (
            self.entries.load(Ordering::SeqCst),
            self.renders.load(Ordering::SeqCst),
        )
    }

    fn render_input(&self, body: &[u8]) -> Result<Vec<u32>, CountError> {
        let user = normalize(body, self.model)?;
        self.renders.fetch_add(1, Ordering::SeqCst);
        render_text_chat(&self.tokenizer, &[user]).map_err(CountError::Render)
    }

    fn count(&self, body: &[u8]) -> Result<TokenCount, CountError> {
        self.entries.fetch_add(1, Ordering::SeqCst);
        let ids = self.render_input(body)?;
        Ok(TokenCount {
            object: "response.input_tokens",
            input_tokens: ids.len(),
        })
    }

    pub(super) fn complete(&self, conn: &mut Connection<'_>, body: &[u8]) -> io::Result<()> {
        if !conn.is_live() {
            return Ok(());
        }
        let result = self.count(body);
        if !conn.is_live() {
            return Ok(());
        }
        match result {
            Ok(count) => {
                let json = serde_json::to_string(&count).map_err(io::Error::other)?;
                conn.write_json(200, &json)
            }
            Err(error) => conn.error(&match error {
                CountError::InvalidEnvelope => HttpError::invalid("expected a text count object"),
                CountError::UnsupportedInput => HttpError::invalid("input must be a string"),
                CountError::ModelMismatch => HttpError::new(404, "unknown model", "model_not_found"),
                CountError::Render(message) => HttpError::invalid(message),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::text_chat_tokenizer;

    const MODEL: &str = "qwen3.8-flash-next";

    // Independent fixture oracle: ordinary ASCII text uses byte IDs, "aaa"
    // merges to 257, and the five turn markers and one think marker use fixed IDs.
    fn expected_ids() -> Vec<u32> {
        let reasoning = concat!(
            "system\nReasoning effort is set to xhigh. Please think carefully through the task, ",
            "validate key assumptions, consider plausible alternatives, and prioritize ",
            "correctness, consistency, and clarity in the final answer."
        );
        let mut ids = vec![248_045];
        ids.extend(reasoning.bytes().map(u32::from));
        ids.extend([248_046, 10, 248_045]);
        ids.extend(b"user\n".iter().copied().map(u32::from));
        ids.extend([257, 248_046, 10, 248_045]);
        ids.extend(b"assistant\n".iter().copied().map(u32::from));
        ids.extend([248_068, 10]);
        ids
    }

    #[test]
    fn text_count_uses_the_existing_renderer_and_independent_ids() {
        let selected = SelectedTextCount::new(MODEL, text_chat_tokenizer());
        let user = Message {
            role: Role::User,
            content: " \taaa\n".into(),
        };
        let golden = expected_ids();
        assert_eq!(golden.len(), 239);
        assert_eq!(
            render_text_chat(&selected.tokenizer, std::slice::from_ref(&user)).unwrap(),
            golden
        );

        for body in [
            br#"{"input":" \taaa\n"}"#.as_slice(),
            br#"{"model":null,"input":" \taaa\n"}"#,
            br#"{"model":"qwen3.8-flash-next","input":" \taaa\n"}"#,
        ] {
            assert_eq!(normalize(body, MODEL), Ok(user.clone()));
            assert_eq!(selected.render_input(body), Ok(golden.clone()));
            assert_eq!(
                serde_json::to_string(&selected.count(body).unwrap()).unwrap(),
                r#"{"object":"response.input_tokens","input_tokens":239}"#
            );
        }
    }

    #[test]
    fn typed_input_and_wrong_model_are_rejected_before_rendering() {
        // This tokenizer cannot render the pinned template. A Render error on
        // otherwise supported text makes the early-rejection assertions meaningful.
        let unpinned = SelectedTextCount::new(MODEL, QfnTokenizer::for_reduced_cpu(*b"ABC"));
        assert_eq!(
            unpinned.count(
                br#"{"input":[{"role":"user","content":[{"type":"input_text","text":"aaa"}]}]}"#,
            ),
            Err(CountError::UnsupportedInput)
        );
        assert_eq!(
            unpinned.count(br#"{"model":"other","input":"aaa"}"#),
            Err(CountError::ModelMismatch)
        );
        assert!(matches!(
            unpinned.count(br#"{"input":"aaa"}"#),
            Err(CountError::Render(_))
        ));
    }
}
