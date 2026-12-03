//! Transport-neutral, opt-in parts for a single QFN image turn.

#[derive(Clone, PartialEq, Eq)]
pub enum ImagePart {
    Text(String),
    /// Compressed inline PNG. Rendering and generation validate it with the
    /// same decoded-pixel and image-token budget.
    Png(Vec<u8>),
}

#[derive(Clone, PartialEq, Eq)]
pub struct ImagePrompt {
    pub model: String,
    pub system: Option<String>,
    pub user: Vec<ImagePart>,
}

#[derive(Clone, PartialEq, Eq)]
pub struct ImageChat {
    pub prompt: ImagePrompt,
    pub max_tokens: usize,
    pub context_limit: Option<usize>,
}
