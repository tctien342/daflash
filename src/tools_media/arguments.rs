use super::Rejection;
use sha2::{Digest, Sha256};

pub(super) const MAX_ARGUMENT_BYTES: usize = 4096;

#[derive(Default)]
pub(super) struct Arguments {
    bytes: Vec<u8>,
    valid_utf8_len: usize,
    seen_object_start: bool,
}

impl Arguments {
    pub(super) fn push(&mut self, chunk: &[u8]) -> Result<(), Rejection> {
        if chunk.len() > MAX_ARGUMENT_BYTES - self.bytes.len() {
            return Err(Rejection::ArgumentLimit);
        }
        self.bytes.extend_from_slice(chunk);
        // Only recheck the incomplete UTF-8 tail (at most 3 bytes) and new bytes.
        match std::str::from_utf8(&self.bytes[self.valid_utf8_len..]) {
            Ok(_) => self.valid_utf8_len = self.bytes.len(),
            Err(error) if error.error_len().is_none() => {
                self.valid_utf8_len += error.valid_up_to();
            }
            Err(_) => return Err(Rejection::InvalidUtf8),
        }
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
        if self.valid_utf8_len != self.bytes.len() {
            return Err(Rejection::InvalidUtf8);
        }
        // Parse once, after the explicit end marker. The byte cap and serde_json's
        // default recursion limit bound this work. No parsed values escape.
        serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&self.bytes)
            .map_err(|_| Rejection::InvalidJson)?;
        Ok(Sha256::digest(&self.bytes).into())
    }
}
