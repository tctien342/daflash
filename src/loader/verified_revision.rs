//! LOD-02 / MOD-04: authenticate one ordered snapshot set and lend its checked tensors.
use std::path::Path;

use sha2::{Digest, Sha256};

use super::{VerifiedShard, validate_splits};
use crate::manifest::{ShardIndex, TensorInfo};

/// One entry from the caller's trusted catalog, in expected split order.
/// Neither the path nor any GGUF field is authority for the expected bytes.
pub(crate) struct ShardPin<'a> {
    pub(crate) path: &'a Path,
    pub(crate) len: u64,
    pub(crate) sha256: [u8; 32],
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum OpenError {
    Empty,
    ShardLength { index: usize, len: u64 },
    WeightOverflow,
    WeightBudget { needed: u64, limit: u64 },
    Shard { index: usize, cause: String },
    Splits(String),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TensorLookupError {
    MissingTensor { name: String },
}

/// A descriptor and bytes borrowed together from the same verified shard.
/// `info().range` is shard-local; `revision()` and `shard_ordinal()` identify
/// the snapshot containing it. No backing handle can escape the revision lease.
pub(crate) struct RevisionTensor<'a> {
    info: &'a TensorInfo,
    bytes: &'a [u8],
    shard_ordinal: usize,
    revision: [u8; 32],
}

impl<'a> RevisionTensor<'a> {
    pub(crate) fn info(&self) -> &'a TensorInfo {
        self.info
    }

    pub(crate) fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub(crate) fn shard_ordinal(&self) -> usize {
        self.shard_ordinal
    }

    pub(crate) fn revision(&self) -> [u8; 32] {
        self.revision
    }
}

/// Opaque lease on authenticated, split-validated snapshots. This proves no
/// model schema, graph capability or readiness. It lends indexes and tensors,
/// not backing owners; a model plan must keep this same lease.
pub(crate) struct VerifiedRevision {
    shards: Vec<VerifiedShard>,
    revision: [u8; 32],
}

impl std::fmt::Debug for VerifiedRevision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifiedRevision")
            .field("revision", &self.revision)
            .field("shard_count", &self.shards.len())
            .finish()
    }
}

impl VerifiedRevision {
    pub(crate) fn open(pins: &[ShardPin<'_>], snapshot_limit: u64) -> Result<Self, OpenError> {
        if pins.is_empty() {
            return Err(OpenError::Empty);
        }

        // Same ordered identity encoding as loader::generation::Manifest. The
        // trusted lengths bound all snapshots before the first file is opened.
        let mut revision = Sha256::new();
        revision.update(b"daflash ordered GGUF revision v1\0");
        revision.update((pins.len() as u64).to_le_bytes());
        let mut needed = 0u64;
        for (index, pin) in pins.iter().enumerate() {
            if !(24..=isize::MAX as u64).contains(&pin.len) {
                return Err(OpenError::ShardLength {
                    index,
                    len: pin.len,
                });
            }
            needed = needed
                .checked_add(pin.len)
                .ok_or(OpenError::WeightOverflow)?;
            revision.update(pin.len.to_le_bytes());
            revision.update(pin.sha256);
        }
        if needed > snapshot_limit {
            return Err(OpenError::WeightBudget {
                needed,
                limit: snapshot_limit,
            });
        }

        // Each shard hashes and indexes its own read-only snapshot. Dropping a
        // partial vector on failure releases every successfully opened shard.
        let shards = pins
            .iter()
            .enumerate()
            .map(|(index, pin)| {
                VerifiedShard::open(pin.path, pin.len, pin.sha256)
                    .map_err(|cause| OpenError::Shard { index, cause })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let indexes: Vec<_> = shards.iter().map(VerifiedShard::index).collect();
        validate_splits(&indexes).map_err(OpenError::Splits)?;

        Ok(Self {
            shards,
            revision: revision.finalize().into(),
        })
    }

    pub(crate) fn revision(&self) -> [u8; 32] {
        self.revision
    }

    pub(crate) fn primary_index(&self) -> &ShardIndex {
        self.shards[0].index()
    }

    pub(crate) fn indexes(&self) -> impl ExactSizeIterator<Item = &ShardIndex> + '_ {
        self.shards.iter().map(VerifiedShard::index)
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<RevisionTensor<'_>, TensorLookupError> {
        // Split validation guarantees that a name is unique across the shards.
        for (shard_ordinal, shard) in self.shards.iter().enumerate() {
            if let Some((info, bytes)) = shard.tensor_ref(name) {
                return Ok(RevisionTensor {
                    info,
                    bytes,
                    shard_ordinal,
                    revision: self.revision,
                });
            }
        }
        Err(TensorLookupError::MissingTensor { name: name.into() })
    }
}
