//! The fixture's strict JSON-object argument grammar.
use super::Rejection;
use super::text::{Bounds, Collector};
use sha2::{Digest, Sha256};

pub(super) const MAX_ARGUMENT_BYTES: usize = 4096;

pub(super) struct Arguments {
    text: Collector,
    seen_object_start: bool,
}

impl Default for Arguments {
    fn default() -> Self {
        Self {
            text: Collector::new(MAX_ARGUMENT_BYTES),
            seen_object_start: false,
        }
    }
}

impl Arguments {
    pub(super) fn push(&mut self, chunk: &[u8]) -> Result<(), Rejection> {
        self.text.push(chunk).map_err(|bounds| match bounds {
            Bounds::TooLarge => Rejection::ArgumentLimit,
            Bounds::InvalidUtf8 => Rejection::InvalidUtf8,
        })?;
        // JSON-object validation stays here: frame syntax never shares this shape.
        if !self.seen_object_start
            && let Some(first) = chunk
                .iter()
                .find(|&&byte| !matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
        {
            if *first != b'{' {
                return Err(Rejection::InvalidJson);
            }
            self.seen_object_start = true;
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<[u8; 32], Rejection> {
        let bytes = self.text.finish().map_err(|_| Rejection::InvalidUtf8)?;
        // Parse once, after the explicit end marker. The byte cap and serde_json's
        // default recursion limit bound this work. No parsed values escape.
        serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&bytes)
            .map_err(|_| Rejection::InvalidJson)?;
        Ok(Sha256::digest(&bytes).into())
    }
}
