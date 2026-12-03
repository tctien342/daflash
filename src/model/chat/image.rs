//! Image parts of the default single-user QFN template (no picture labels).
use std::{num::NonZeroUsize, ops::Range};

use super::{Part, QfnTokenizer, render_parts, template_space, turn_edges};
use crate::model::tokenizer::{IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID};

pub(crate) enum ImagePart<'a> {
    Text(&'a str),
    Image(NonZeroUsize),
}

/// The full rendered cell count, with each image range reserved for projected
/// rows instead of a vocabulary lookup. Vision delimiters remain text tokens.
pub(crate) struct ImagePrompt {
    pub(crate) ids: Vec<u32>,
    pub(crate) images: Vec<Range<usize>>,
}

pub(crate) fn render_image_chat(
    tokenizer: &QfnTokenizer,
    system: Option<&str>,
    parts: &[ImagePart<'_>],
) -> Result<ImagePrompt, String> {
    if !tokenizer.matches_pinned_chat_template() {
        return Err("QFN image chat requires the pinned chat template".into());
    }
    let (head, tail) = turn_edges(system);
    let check = |s: &str| tokenizer.contains_reserved_spelling(s);
    let user = user_parts(parts, check)?;
    if system.is_some_and(check) {
        return Err("QFN image chat text cannot contain tokenizer control spellings".into());
    }
    let mut ids = render_parts(tokenizer, head)?;
    let mut images = Vec::new();
    for part in user {
        match part {
            UserPart::Text(text) => ids.extend(tokenizer.encode(&text)?),
            UserPart::Image(tokens) => {
                ids.push(VISION_START_ID);
                let start = ids.len();
                let end = start
                    .checked_add(tokens.get())
                    .ok_or("image prompt too large")?;
                ids.try_reserve(tokens.get())
                    .map_err(|_| "image prompt too large")?;
                ids.resize(end, IMAGE_PAD_ID);
                images.push(start..end);
                ids.push(VISION_END_ID);
            }
        }
    }
    ids.extend(render_parts(tokenizer, tail)?);
    Ok(ImagePrompt { ids, images })
}

#[derive(Debug, PartialEq, Eq)]
enum UserPart {
    Text(String),
    Image(NonZeroUsize),
}

fn user_parts(
    parts: &[ImagePart<'_>],
    check: impl Fn(&str) -> bool,
) -> Result<Vec<UserPart>, String> {
    let mut text = String::new();
    let mut out = Vec::new();
    for part in parts {
        match part {
            ImagePart::Text(s) => text.push_str(s),
            ImagePart::Image(tokens) => {
                if check(&text) {
                    return Err(
                        "QFN image chat text cannot contain tokenizer control spellings".into(),
                    );
                }
                if out.is_empty() {
                    // Jinja trims after joining all content. The first image
                    // marker stops leading trim, even if it follows no text.
                    text = format!("user\n{}", text.trim_start_matches(template_space));
                }
                if !text.is_empty() {
                    out.push(UserPart::Text(std::mem::take(&mut text)));
                }
                out.push(UserPart::Image(*tokens));
            }
        }
    }
    if out.is_empty() {
        return Err("QFN image chat requires at least one image".into());
    }
    if check(&text) {
        return Err("QFN image chat text cannot contain tokenizer control spellings".into());
    }
    text.truncate(text.trim_end_matches(template_space).len());
    if !text.is_empty() {
        out.push(UserPart::Text(text));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(n: usize) -> ImagePart<'static> {
        ImagePart::Image(NonZeroUsize::new(n).unwrap())
    }

    #[test]
    fn trims_only_at_outer_edges_and_joins_adjacent_text() {
        let parts = [
            ImagePart::Text(" \u{1c}say"),
            ImagePart::Text(" this  "),
            image(6),
            image(2),
            ImagePart::Text(" next  "),
            image(1),
            ImagePart::Text(" end\u{a0}"),
        ];
        assert_eq!(
            user_parts(&parts, |_| false).unwrap(),
            [
                UserPart::Text("user\nsay this  ".into()),
                UserPart::Image(NonZeroUsize::new(6).unwrap()),
                UserPart::Image(NonZeroUsize::new(2).unwrap()),
                UserPart::Text(" next  ".into()),
                UserPart::Image(NonZeroUsize::new(1).unwrap()),
                UserPart::Text(" end".into()),
            ]
        );
    }

    #[test]
    fn split_reserved_token_cannot_create_an_image() {
        let parts = [
            ImagePart::Text("<|image"),
            ImagePart::Text("_pad|>"),
            image(1),
        ];
        let check = |s: &str| s.contains("<|image_pad|>");
        assert!(user_parts(&parts, check).is_err());
        assert!(user_parts(&[ImagePart::Text("no image")], check).is_err());
    }

    #[test]
    fn expands_exact_image_cells_and_keeps_the_delimiters() {
        let tokenizer = crate::model::text_chat_tokenizer();
        let prompt = render_image_chat(&tokenizer, None, &[image(6), image(2)]).unwrap();
        assert_eq!(prompt.images.len(), 2);
        let a = prompt.images[0].clone();
        let b = prompt.images[1].clone();
        assert_eq!(a.len(), 6);
        assert_eq!(b.len(), 2);
        assert_eq!(b.start, a.end + 2);
        for range in [a, b] {
            assert_eq!(prompt.ids[range.start - 1], VISION_START_ID);
            assert_eq!(prompt.ids[range.end], VISION_END_ID);
            assert!(prompt.ids[range].iter().all(|&id| id == IMAGE_PAD_ID));
        }
    }
}
