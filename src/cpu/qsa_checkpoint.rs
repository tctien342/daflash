//! The QSA checkpoint retains all K/V rows, complete pools and the ordered raw tail.
use crate::model::QsaConfig;

use super::QsaState;
use crate::cpu::checkpoint::{CopyBuffers, CpuCheckpointError};

impl QsaState {
    pub(in crate::cpu) fn checkpoint_shape(
        &self,
        cfg: &QsaConfig,
        position: u64,
        pool: u64,
    ) -> bool {
        let Some(kv) = cfg.key_width.checked_mul(cfg.kv_head_count) else {
            return false;
        };
        if pool < 2
            || kv == 0
            || cfg.indexer_key_width == 0
            || cfg.key_width != cfg.value_width
            || self.len as u64 != position
        {
            return false;
        }
        let kv = position.checked_mul(kv);
        let pooled = (position / pool).checked_mul(cfg.indexer_key_width);
        let tail = (position % pool).checked_mul(cfg.indexer_key_width);
        [kv, kv, pooled, tail] == self.logical_f32_lengths().map(|len| Some(len as u64))
    }

    pub(in crate::cpu) fn copy_checkpoint(
        &self,
        copy: &mut CopyBuffers,
    ) -> Result<Self, CpuCheckpointError> {
        Ok(Self {
            len: self.len,
            keys: copy.buffer(&self.keys)?,
            values: copy.buffer(&self.values)?,
            pooled: copy.buffer(&self.pooled)?,
            tail: copy.buffer(&self.tail)?,
            tail_first: None,
        })
    }
}
