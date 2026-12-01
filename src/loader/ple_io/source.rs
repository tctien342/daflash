//! CAC-01/XFR-04: bind the cache's single-flight source to one verified backing.
use sha2::{Digest, Sha256};

use crate::{
    cache::ple_ranges::{BackingId, FillPlan, ReadOutcome, Source, Span},
    loader::ple_backing::{BackedRange, Backing, Error, ReadTraffic},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SourceError {
    Backing(Error),
    CounterOverflow,
}

/// Only authenticated buffered positional I/O is wired to this source.
/// Construction does not select a route or grant another byte budget.
pub(crate) struct VerifiedPleSource {
    backing: Backing,
    identity: BackingId,
}

impl VerifiedPleSource {
    pub(crate) fn new(backing: Backing) -> Self {
        let pin = backing.identity();
        let ple = backing.descriptor();

        let mut digest = Sha256::new();
        digest.update(b"DaFlash/PLE/verified-generation/v1\0");
        digest.update(pin.revision);
        digest.update(pin.shard_sha256);
        digest.update(pin.footer_sha256);

        let mut layout = Sha256::new();
        layout.update(b"DaFlash/PLE/packed-rows-layout/v1\0");
        layout.update(ple.offset.to_le_bytes());
        layout.update(ple.dtype.ggml().to_le_bytes());
        layout.update(ple.width.to_le_bytes());
        layout.update(ple.row_count.to_le_bytes());
        layout.update((ple.row_bytes as u64).to_le_bytes());

        let identity = BackingId {
            digest: digest.finalize().into(),
            layout: layout.finalize().into(),
        };
        Self { backing, identity }
    }

    pub(crate) fn backing(&self) -> &Backing {
        &self.backing
    }

    /// Keep data and proof traffic available for diagnostics, including failed
    /// reads. The cache aggregates only returned bytes, not device traffic.
    #[allow(dead_code)] // A caller with an event sink may keep the per-fill detail.
    pub(crate) fn read_reported(
        &self,
        range: &BackedRange,
        dst: &mut [u8],
        workspace: &mut [u8],
    ) -> (ReadOutcome<SourceError>, ReadTraffic) {
        let (result, traffic) = match self.backing.read_into(range, dst, workspace) {
            Ok(traffic) => (Ok(()), traffic),
            Err(failure) => (Err(SourceError::Backing(failure.error)), failure.traffic),
        };
        let Some(explicit_fetched) = traffic.data_bytes.checked_add(traffic.proof_bytes) else {
            dst.fill(0);
            return (
                ReadOutcome {
                    result: Err(SourceError::CounterOverflow),
                    explicit_fetched: 0,
                },
                traffic,
            );
        };
        (
            ReadOutcome {
                result,
                explicit_fetched,
            },
            traffic,
        )
    }
}

impl Source for VerifiedPleSource {
    type Range = BackedRange;
    type Error = SourceError;

    fn identity(&self) -> BackingId {
        self.identity
    }

    fn plan(&self, range: &BackedRange) -> Result<(Span, FillPlan), SourceError> {
        // Validate provenance and geometry before even a cache hit or flight join.
        let plan = self.backing.plan(range).map_err(SourceError::Backing)?;
        Ok((
            Span {
                offset: range.offset(),
                len: range.len(),
            },
            FillPlan {
                destination_alignment: 1,
                workspace_len: plan.workspace_len,
                workspace_alignment: plan.workspace_align,
            },
        ))
    }

    fn read(
        &self,
        range: &BackedRange,
        dst: &mut [u8],
        workspace: &mut [u8],
    ) -> ReadOutcome<SourceError> {
        self.read_reported(range, dst, workspace).0
    }
}
