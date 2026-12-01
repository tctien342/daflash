use std::collections::BTreeSet;

use crate::manifest::{Metadata, ShardIndex, Value};

const SPLIT_NO: &str = "split.no";
const SPLIT_COUNT: &str = "split.count";
const TENSOR_COUNT: &str = "split.tensors.count";

/// Check a pack's shard indices in caller-supplied order. Ranges remain local to
/// their original shard and are not revalidated here. A shard can be metadata-only.
pub fn validate_splits(shards: &[&ShardIndex]) -> Result<(), String> {
    let first = shards.first().ok_or("no GGUF shards supplied")?;
    let unsplit = shards.len() == 1
        && ![SPLIT_NO, SPLIT_COUNT, TENSOR_COUNT]
            .iter()
            .any(|key| first.metadata.contains_key(*key));
    let mut names = BTreeSet::new();
    let mut advertised = None;
    for (i, shard) in shards.iter().enumerate() {
        if !unsplit {
            let no = split_uint(&shard.metadata, SPLIT_NO, i)?;
            if no != i {
                return Err(format!(
                    "shard {i} has split.no {no}; expected {i} (shards missing, duplicated or out of order)"
                ));
            }
            let count = split_uint(&shard.metadata, SPLIT_COUNT, i)?;
            if count != shards.len() {
                return Err(format!(
                    "shard {i} advertises {count} splits, but {} supplied",
                    shards.len()
                ));
            }
            let count = split_uint(&shard.metadata, TENSOR_COUNT, i)?;
            if *advertised.get_or_insert(count) != count {
                return Err(format!(
                    "shard {i} has inconsistent split.tensors.count {count}"
                ));
            }
        }
        for t in &shard.tensors {
            if !names.insert(t.name.as_str()) {
                return Err(format!(
                    "duplicate GGUF tensor name {:?} in shard {i}",
                    t.name
                ));
            }
        }
    }
    if let Some(count) = advertised
        && count != names.len()
    {
        return Err(format!(
            "pack advertises {count} tensors, but {} indexed",
            names.len()
        ));
    }
    Ok(())
}

pub(super) fn split_uint(metadata: &Metadata, key: &str, shard: usize) -> Result<usize, String> {
    // Upstream writes split.no and split.count as uint16, and the total as
    // int32. Shared metadata preserves signedness, not the exact width.
    let n = match (key, metadata.get(key)) {
        (_, Some(Value::Uint(n))) => Some(*n),
        (TENSOR_COUNT, Some(Value::Int(n))) => u64::try_from(*n).ok(),
        _ => None,
    };
    n.and_then(|n| usize::try_from(n).ok())
        .filter(|&n| {
            if key == TENSOR_COUNT {
                i32::try_from(n).is_ok()
            } else {
                u16::try_from(n).is_ok()
            }
        })
        .ok_or_else(|| format!("shard {shard} has missing or invalid {key}"))
}
