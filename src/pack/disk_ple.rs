//! LOD-02/04 and CAC-01 candidate. No public acquisition or route change.

use std::{path::Path, sync::Arc};

use sha2::{Digest, Sha256};

use crate::{
    cache::ple_ranges::{Budget, Config, RangeCache},
    cpu::{CpuError, PackedPleRows, QfnCpu},
    loader::{
        TensorView, VerifiedShard,
        ple_backing::{Backing, BackingPin, SplitPin},
        ple_io::VerifiedPleSource,
        validate_splits,
    },
    manifest::{DType, ShardIndex},
    model::{NATIVE_PLE_NAME, QfnSchema},
};

pub(crate) enum ShardSource<'a> {
    Snapshot(&'a Path),
    Ple { path: &'a Path, pin: BackingPin },
}

/// Passed by a trusted caller, not synthesized from the backing's sidecar.
pub(crate) struct ShardPin<'a> {
    pub(crate) length: u64,
    pub(crate) sha256: [u8; 32],
    pub(crate) source: ShardSource<'a>,
}

/// Same encoding as the W1 authenticated-generation candidate. Paths and route
/// choices are not part of the original content identity.
pub(crate) fn ordered_revision(shards: impl ExactSizeIterator<Item = (u64, [u8; 32])>) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"daflash ordered GGUF revision v1\0");
    hash.update((shards.len() as u64).to_le_bytes());
    for (len, digest) in shards {
        hash.update(len.to_le_bytes());
        hash.update(digest);
    }
    hash.finalize().into()
}

pub(crate) struct DiskPlePack {
    snapshots: Vec<VerifiedShard>,
    schema: QfnSchema,
    backing: Backing,
    footer_bytes: u64,
    snapshot_bytes: u64,
}

impl DiskPlePack {
    /// Determine which source opens each shard before any snapshot allocation.
    /// The private schema callback is `model::validate` for the native pack;
    /// this candidate also accepts the dedicated pinned reduced schema check.
    pub(crate) fn open(
        shards: &[ShardPin<'_>],
        snapshot_budget: u64,
        validate_schema: impl FnOnce(&[&ShardIndex]) -> Result<QfnSchema, String>,
    ) -> Result<Self, String> {
        let mut snapshot_bytes = 0_u64;
        let mut selected = None;
        for (ordinal, shard) in shards.iter().enumerate() {
            if !(24..=isize::MAX as u64).contains(&shard.length) {
                return Err(format!("invalid shard {ordinal} length"));
            }
            match &shard.source {
                ShardSource::Snapshot(_) => {
                    snapshot_bytes = snapshot_bytes
                        .checked_add(shard.length)
                        .ok_or("snapshot length overflow")?;
                }
                ShardSource::Ple { path, pin } => {
                    if selected.replace((ordinal, shard, path, pin)).is_some() {
                        return Err("multiple PLE-only splits in trusted manifest".into());
                    }
                }
            }
        }
        let (ordinal, selected, path, pin) =
            selected.ok_or("missing PLE-only split in manifest")?;
        if snapshot_bytes > snapshot_budget {
            return Err(format!(
                "non-PLE snapshots need {snapshot_bytes} bytes, budget is {snapshot_budget}"
            ));
        }
        let (backing, footer_bytes) = Backing::reopen(path, *pin)
            .map_err(|err| format!("reopen authenticated PLE-only split: {err:?}"))?;
        let actual = backing.source_pin();
        let layout = match actual.topology {
            SplitPin::Standalone => shards.len() == 1 && ordinal == 0,
            SplitPin::Split {
                ordinal: i, count, ..
            } => usize::from(i) == ordinal && usize::from(count) == shards.len(),
        };
        if !layout
            || actual.shard_len != selected.length
            || actual.shard_sha256 != selected.sha256
            || actual.revision != ordered_revision(shards.iter().map(|s| (s.length, s.sha256)))
        {
            return Err("PLE backing does not belong to this ordered generation".into());
        }
        let verified_index = backing.index();
        let [native] = verified_index.tensors.as_slice() else {
            return Err("unsupported mixed PLE shard; no snapshot fallback".into());
        };
        let d = backing.descriptor();
        let expected = d
            .row_bytes
            .checked_mul(
                usize::try_from(d.row_count)
                    .map_err(|_| "PLE row count overflows this platform")?,
            )
            .ok_or("PLE tensor byte length overflow")?;
        if native.name != NATIVE_PLE_NAME
            || native.shape != [d.width, d.row_count]
            || native.dtype != DType::IQ4NL
            || d.dtype != native.dtype
            || native.dtype.row_bytes(d.width) != Some(d.row_bytes)
            || d.row_count == 0
            || native.range.start as u64 != d.offset
            || native.range.end.checked_sub(native.range.start) != Some(expected)
            || native.range.end as u64 > selected.length
        {
            return Err("invalid authenticated native PLE layout".into());
        }

        let snapshots = shards
            .iter()
            .filter_map(|shard| match &shard.source {
                ShardSource::Snapshot(path) => {
                    Some(VerifiedShard::open(path, shard.length, shard.sha256))
                }
                ShardSource::Ple { .. } => None,
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut indexes: Vec<_> = snapshots.iter().map(VerifiedShard::index).collect();
        indexes.insert(ordinal, &verified_index);
        validate_splits(&indexes)?;
        let schema = validate_schema(&indexes)?;
        if schema.native_ple_shard != ordinal || schema.native_ple != *native {
            return Err("validated graph selected a different PLE split or descriptor".into());
        }
        Ok(Self {
            snapshots,
            schema,
            backing,
            footer_bytes,
            snapshot_bytes,
        })
    }

    pub(crate) fn footer_bytes(&self) -> u64 {
        self.footer_bytes
    }

    /// Exact bytes in successfully copied and verified companion snapshots.
    /// This is not an OS counter or a measurement of file/device residency.
    pub(crate) fn snapshot_bytes(&self) -> u64 {
        self.snapshot_bytes
    }

    /// Consume the authenticated acquisition exactly once to install its shared
    /// cache. The caller owns the dispatcher and must wake it after submission.
    pub(crate) fn with_cache(
        self,
        budget: Budget,
        config: Config,
        wake: impl Fn() -> Result<(), String> + Send + Sync + 'static,
    ) -> CachedDiskPlePack {
        let Self {
            snapshots,
            schema,
            backing,
            ..
        } = self;
        let source = Arc::new(VerifiedPleSource::new(backing));
        let cache = RangeCache::new(Arc::clone(&source), budget, config);
        CachedDiskPlePack {
            snapshots,
            schema,
            rows: Arc::new(CachedRows {
                source,
                cache,
                wake: Box::new(wake),
            }),
        }
    }
}

struct CachedRows {
    source: Arc<VerifiedPleSource>,
    cache: RangeCache<VerifiedPleSource>,
    wake: Box<dyn Fn() -> Result<(), String> + Send + Sync>,
}

impl PackedPleRows for CachedRows {
    fn with_row(
        &self,
        row: usize,
        decode: &mut dyn FnMut(&[u8]) -> Result<(), CpuError>,
    ) -> Result<(), CpuError> {
        let error = |detail| CpuError::Tensor {
            name: NATIVE_PLE_NAME.into(),
            detail,
        };
        let range = self
            .source
            .backing()
            .rows(row as u64, 1)
            .map_err(|e| error(format!("plan PLE row: {e:?}")))?;
        let waiter = self
            .cache
            .demand(range)
            .map_err(|e| error(format!("submit PLE row: {e:?}")))?;
        (self.wake)().map_err(error)?;
        let lease = waiter
            .wait()
            .map_err(|e| error(format!("read PLE row: {e:?}")))?;
        decode(lease.bytes())
    }
}

pub(crate) struct CachedDiskPlePack {
    snapshots: Vec<VerifiedShard>,
    schema: QfnSchema,
    rows: Arc<CachedRows>,
}

impl CachedDiskPlePack {
    pub(crate) fn bind(&self) -> Result<QfnCpu<'_>, CpuError> {
        QfnCpu::bind_with_ple_rows(
            &self.schema.config,
            &self.schema.native_ple,
            self.rows.clone(),
            &|name| self.tensor(name),
        )
    }

    pub(crate) fn cache(&self) -> &RangeCache<VerifiedPleSource> {
        &self.rows.cache
    }

    pub(crate) fn config(&self) -> &crate::model::QfnConfig {
        &self.schema.config
    }

    pub(crate) fn with_row(
        &self,
        row: usize,
        decode: &mut dyn FnMut(&[u8]) -> Result<(), CpuError>,
    ) -> Result<(), CpuError> {
        self.rows.with_row(row, decode)
    }

    fn tensor(&self, name: &str) -> Option<TensorView> {
        if name == NATIVE_PLE_NAME {
            return None;
        }
        self.snapshots.iter().find_map(|s| s.tensor(name))
    }
}
