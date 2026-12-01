//! A pinned and schema-checked CPU weight generation. Acquisition is all-or-error.
//! Model inspection is deliberately separate from a canary that can publish text readiness.
use crate::{
    assets::{self, SHARDS},
    kernels,
    loader::{TensorView, VerifiedShard, validate_splits},
    manifest::Metadata,
    model::{self, QfnSchema},
};
use std::path::Path;

#[cfg(test)]
pub(crate) mod disk_ple;

pub struct QfnPack {
    shards: Vec<VerifiedShard>,
    schema: QfnSchema,
}

impl QfnPack {
    /// `weight_budget` covers immutable weight snapshots only, not process RSS or KV.
    /// Release earlier snapshots if any later verification fails.
    pub fn open(dir: &Path, weight_budget: u64) -> Result<Self, String> {
        let paths = assets::preflight(dir, weight_budget)?;
        let shards = SHARDS
            .iter()
            .zip(paths)
            .map(|(asset, path)| {
                VerifiedShard::open(&path, asset.size, asset.sha256)
                    .map_err(|e| format!("{}: {e}", asset.filename))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let indexes: Vec<_> = shards.iter().map(VerifiedShard::index).collect();
        validate_splits(&indexes)?;
        let schema = model::validate(&indexes)?;
        Ok(Self { shards, schema })
    }

    pub fn schema(&self) -> &QfnSchema {
        &self.schema
    }

    /// Shard zero holds the pinned tokenizer and model configuration.
    pub fn metadata(&self) -> &Metadata {
        &self.shards[0].index().metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.shards.iter().map(|s| s.index().tensors.len()).sum()
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView> {
        self.shards.iter().find_map(|s| s.tensor(name))
    }

    /// Decode one *physical* PLE row for inspection. This is not token-to-Engram lookup.
    pub fn inspect_ple_row(&self, row: usize) -> Result<Vec<f32>, String> {
        let ple = &self.schema.native_ple;
        let view = self.shards[self.schema.native_ple_shard]
            .tensor(&ple.name)
            .ok_or("missing validated PLE mapping")?;
        decode_row(&view, row)
    }
}

pub fn decode_row(view: &TensorView, row: usize) -> Result<Vec<f32>, String> {
    let info = view.info();
    let width = *info.shape.first().ok_or("tensor has no dimensions")?;
    let stride = info.dtype.row_bytes(width).ok_or("invalid row width")?;
    let start = row.checked_mul(stride).ok_or("row offset overflow")?;
    let end = start.checked_add(stride).ok_or("row end overflow")?;
    let bytes = view.bytes().get(start..end).ok_or("row out of bounds")?;
    let mut values = vec![0.; usize::try_from(width).map_err(|_| "row width overflow")?];
    kernels::decode_row(info.dtype, bytes, &mut values).map_err(|e| e.to_string())?;
    Ok(values)
}
