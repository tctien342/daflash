//! Immutable destinations and final-consumer prefetch accounting.
use super::{Source, Span, budget::Buffer, count};
use std::sync::{Arc, Mutex};

pub(super) struct Resident<S: Source> {
    pub(super) span: Span,
    pub(super) bytes: Buffer,
    pub(super) coverage: Option<Mutex<Coverage>>,
    pub(super) _generation: Arc<S>,
}

#[derive(Default)]
pub(super) struct Usage {
    pub(super) useful: u64,
    pub(super) unused: u64,
}

pub(super) struct Coverage {
    pub(super) bits: Buffer,
    pub(super) useful: usize,
    pub(super) usage: Arc<Mutex<Usage>>,
}

impl<S: Source> Resident<S> {
    pub(super) fn deliver(&self, span: Span) {
        let Some(coverage) = &self.coverage else {
            return;
        };
        let mut c = coverage.lock().unwrap();
        let start = (span.offset - self.span.offset) as usize;
        let end = start + span.len;
        let mut added = 0;
        for i in start / 8..=(end - 1) / 8 {
            let lo = start.saturating_sub(i * 8);
            let hi = (end - i * 8).min(8);
            let mask = ((1u16 << hi) - (1u16 << lo)) as u8;
            let byte = &mut c.bits.bytes_mut()[i];
            added += (mask & !*byte).count_ones() as usize;
            *byte |= mask;
        }
        c.useful += added;
        count(&mut c.usage.lock().unwrap().useful, added as u64);
    }
}

impl<S: Source> Drop for Resident<S> {
    fn drop(&mut self) {
        if let Some(c) = self.coverage.as_mut() {
            let c = c.get_mut().unwrap();
            count(
                &mut c.usage.lock().unwrap().unused,
                (self.span.len - c.useful) as u64,
            );
        }
    }
}

pub struct RangeLease<S: Source> {
    pub(super) resident: Arc<Resident<S>>,
    pub(super) span: Span,
}

impl<S: Source> RangeLease<S> {
    pub fn bytes(&self) -> &[u8] {
        let start = (self.span.offset - self.resident.span.offset) as usize;
        &self.resident.bytes.bytes()[start..start + self.span.len]
    }

    /// Give a completion owner a hold on the *same* destination. Keep the hold
    /// until the consumer fence signals; not a second allocation or OS pin call.
    pub fn retain_for_completion(&self) -> CompletionHold<S> {
        CompletionHold {
            _resident: Arc::clone(&self.resident),
        }
    }
}

#[must_use = "keep the hold until the final consumer completes"]
pub struct CompletionHold<S: Source> {
    _resident: Arc<Resident<S>>,
}
