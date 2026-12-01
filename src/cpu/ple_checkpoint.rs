//! Validate the chronological PLE ring and both predecessor IDs at the committed boundary.
use crate::model::QfnConfig;

use super::PleState;
use crate::cpu::checkpoint::{CopyBuffers, CpuCheckpointError};

impl PleState {
    pub(in crate::cpu) fn checkpoint_shape(&self, cfg: &QfnConfig, prefix: &[u32]) -> bool {
        let Some(channels) = cfg.embedding_width.checked_mul(cfg.hc_count) else {
            return false;
        };
        let Some(ring_rows) = cfg
            .ple
            .conv_kernel
            .checked_sub(1)
            .and_then(|taps| taps.checked_mul(cfg.ple.ngram_size))
        else {
            return false;
        };
        let expected_next = (prefix.len() as u64).checked_rem(ring_rows).unwrap_or(0);
        let Ok(eos) = u32::try_from(cfg.ple.eos_token_id) else {
            return false;
        };
        let mut previous = prefix.iter().rev().copied().chain([eos; 2]);
        channels != 0
            && self.channels as u64 == channels
            && channels.checked_mul(ring_rows) == Some(self.normalized.len() as u64)
            && self.next as u64 == expected_next
            && Some(self.previous[0]) == previous.next()
            && Some(self.previous[1]) == previous.next()
    }

    pub(in crate::cpu) fn copy_checkpoint(
        &self,
        copy: &mut CopyBuffers,
    ) -> Result<Self, CpuCheckpointError> {
        Ok(Self {
            previous: self.previous,
            normalized: copy.buffer(&self.normalized)?,
            next: self.next,
            channels: self.channels,
        })
    }
}
