//! Shape validation and direct copy for the GDN component of an internal checkpoint.
use crate::model::GdnConfig;

use super::GdnState;
use crate::cpu::checkpoint::{CopyBuffers, CpuCheckpointError};

impl GdnState {
    pub(in crate::cpu) fn checkpoint_shape(&self, cfg: &GdnConfig) -> bool {
        let g = self.geometry;
        g.width as u64 == cfg.state_size
            && g.key_heads as u64 == cfg.group_count
            && g.value_heads as u64 == cfg.time_step_rank
            && g.kernel as u64 == cfg.conv_kernel
            && g.kernel != 0
            && g.buffer_lens() == Some((self.state.len(), self.conv.len()))
    }

    pub(in crate::cpu) fn copy_checkpoint(
        &self,
        copy: &mut CopyBuffers,
    ) -> Result<Self, CpuCheckpointError> {
        Ok(Self {
            geometry: self.geometry,
            state: copy.buffer(&self.state)?,
            conv: copy.buffer(&self.conv)?,
        })
    }
}
