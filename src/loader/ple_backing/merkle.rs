//! Bounded binary SHA-256 tree over original GGUF bytes.

use std::{fs::File, os::unix::fs::FileExt};

use sha2::{Digest, Sha256};

use super::{Error, FOOTER_BYTES, Hash};

pub(super) const BLOCK_BYTES: usize = 4096;
pub(super) const HASH_BYTES: usize = 32;
const LEVELS: usize = 64;

#[derive(Clone, Copy, Default)]
pub(super) struct Level {
    pub(super) count: u64,
    start: u64,
}

impl Level {
    pub(super) fn offset(self, node: u64) -> u64 {
        self.start + node * HASH_BYTES as u64
    }
}

pub(super) struct Layout {
    shard_len: u64,
    levels: [Level; LEVELS],
    depth: usize,
    footer: u64,
}

impl Layout {
    pub(super) fn new(shard_len: u64) -> Result<Self, Error> {
        if !(24..=isize::MAX as u64).contains(&shard_len) {
            return Err(Error::Length);
        }
        let mut count = shard_len.div_ceil(BLOCK_BYTES as u64);
        let mut levels = [Level::default(); LEVELS];
        let mut depth = 0;
        let mut footer = shard_len;
        // Store non-root levels only. Root is committed separately in the footer.
        while count > 1 {
            levels[depth] = Level {
                start: footer,
                count,
            };
            depth += 1;
            footer = footer
                .checked_add(count.checked_mul(HASH_BYTES as u64).ok_or(Error::Length)?)
                .ok_or(Error::Length)?;
            count = count.div_ceil(2);
        }
        if footer
            .checked_add(FOOTER_BYTES as u64)
            .is_none_or(|n| n > isize::MAX as u64)
        {
            return Err(Error::Length);
        }
        Ok(Self {
            shard_len,
            levels,
            depth,
            footer,
        })
    }

    pub(super) fn footer_offset(&self) -> u64 {
        self.footer
    }
    pub(super) fn object_end(&self) -> u64 {
        self.footer + FOOTER_BYTES as u64
    }
    pub(super) fn nonroot_levels(&self) -> &[Level] {
        &self.levels[..self.depth]
    }
    pub(super) fn block_len(&self, node: u64) -> usize {
        (self.shard_len - node * BLOCK_BYTES as u64).min(BLOCK_BYTES as u64) as usize
    }
}

pub(super) fn leaf(node: u64, data: &[u8]) -> Hash {
    let mut ctx = Sha256::new();
    ctx.update([0]);
    ctx.update(node.to_le_bytes());
    ctx.update(data);
    ctx.finalize().into()
}

pub(super) fn branch(left: &Hash, right: &Hash) -> Hash {
    let mut ctx = Sha256::new();
    ctx.update([1]);
    ctx.update(left);
    ctx.update(right);
    ctx.finalize().into()
}

/// Only in-memory hashes from the original stream can enter a trusted root.
/// Do not reconstruct it by reading the partially written object.
pub(super) struct Builder {
    frontier: [Hash; LEVELS],
}

impl Builder {
    pub(super) fn new() -> Self {
        Self {
            frontier: [[0; HASH_BYTES]; LEVELS],
        }
    }

    pub(super) fn push(
        &mut self,
        layout: &Layout,
        file: &File,
        mut node: u64,
        mut hash: Hash,
    ) -> Result<Option<Hash>, Error> {
        for (i, level) in layout.nonroot_levels().iter().copied().enumerate() {
            file.write_all_at(&hash, level.offset(node))?;
            if node.is_multiple_of(2) {
                if node + 1 < level.count {
                    self.frontier[i] = hash;
                    return Ok(None);
                }
                hash = branch(&hash, &hash);
            } else {
                hash = branch(&self.frontier[i], &hash);
            }
            node /= 2;
        }
        Ok(Some(hash))
    }
}
