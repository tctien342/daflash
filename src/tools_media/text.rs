//! Bounded byte collection with incremental UTF-8 validation.

/// Why a bounded collector refused its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bounds {
    TooLarge,
    InvalidUtf8,
}

/// A bounded byte sink that validates UTF-8 as it grows: only the incomplete
/// tail and the new bytes are examined, so a long frame costs one pass.
pub(super) struct Collector {
    bytes: Vec<u8>,
    valid: usize,
    limit: usize,
}

impl Collector {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            valid: 0,
            limit,
        }
    }

    pub(super) fn push(&mut self, chunk: &[u8]) -> Result<(), Bounds> {
        if chunk.len() > self.limit - self.bytes.len() {
            return Err(Bounds::TooLarge);
        }
        self.bytes.extend_from_slice(chunk);
        match std::str::from_utf8(&self.bytes[self.valid..]) {
            Ok(_) => self.valid = self.bytes.len(),
            Err(error) if error.error_len().is_none() => self.valid += error.valid_up_to(),
            Err(_) => return Err(Bounds::InvalidUtf8),
        }
        Ok(())
    }

    /// The collected bytes, or a refusal if they ended inside a UTF-8 sequence.
    pub(super) fn finish(self) -> Result<Vec<u8>, Bounds> {
        if self.valid != self.bytes.len() {
            return Err(Bounds::InvalidUtf8);
        }
        Ok(self.bytes)
    }
}
