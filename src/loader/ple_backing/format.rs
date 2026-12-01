//! Fixed, externally pinned footer. This is not a production disk ABI.

use crate::{
    loader::splits::split_uint,
    manifest::{DType, ShardIndex, TensorInfo, Value},
    model::NATIVE_PLE_NAME,
};

use super::{BLOCK_BYTES, Error, Hash, PleDescriptor, SourcePin, SplitPin};

const MAGIC: &[u8; 8] = b"DFPLEv1\0";
pub(super) const FOOTER_BYTES: usize = 152;
const SPLIT_KEYS: [&str; 3] = ["split.no", "split.count", "split.tensors.count"];

pub(super) struct Footer {
    pub(super) source: SourcePin,
    pub(super) ple: PleDescriptor,
    pub(super) root: Hash,
}

impl Footer {
    pub(super) fn from_header(
        source: SourcePin,
        index: &ShardIndex,
        root: Hash,
    ) -> Result<Self, Error> {
        let [tensor] = index.tensors.as_slice() else {
            return Err(Error::Descriptor);
        };
        let [width, rows] = tensor.shape.as_slice() else {
            return Err(Error::Descriptor);
        };
        if tensor.name != NATIVE_PLE_NAME {
            return Err(Error::Descriptor);
        }
        let actual = if SPLIT_KEYS
            .iter()
            .all(|key| !index.metadata.contains_key(*key))
        {
            SplitPin::Standalone
        } else {
            let value = |key| split_uint(&index.metadata, key, 0).map_err(|_| Error::Topology);
            SplitPin::Split {
                ordinal: u16::try_from(value(SPLIT_KEYS[0])?).map_err(|_| Error::Topology)?,
                count: u16::try_from(value(SPLIT_KEYS[1])?).map_err(|_| Error::Topology)?,
                total_tensors: u32::try_from(value(SPLIT_KEYS[2])?).map_err(|_| Error::Topology)?,
            }
        };
        if actual != source.topology {
            return Err(Error::Topology);
        }
        let footer = Self::new(
            source,
            tensor.range.start as u64,
            tensor.dtype,
            *width,
            *rows,
            root,
        )?;
        if footer.index().tensors[0].range != tensor.range {
            return Err(Error::Descriptor);
        }
        Ok(footer)
    }

    fn new(
        source: SourcePin,
        offset: u64,
        dtype: DType,
        width: u64,
        row_count: u64,
        root: Hash,
    ) -> Result<Self, Error> {
        if let SplitPin::Split {
            ordinal,
            count,
            total_tensors,
        } = source.topology
            && (count == 0
                || ordinal >= count
                || total_tensors == 0
                || total_tensors > i32::MAX as u32
                || (count == 1 && total_tensors != 1))
        {
            return Err(Error::Topology);
        }
        let row_bytes = dtype.row_bytes(width).ok_or(Error::Descriptor)?;
        let end = row_count
            .checked_mul(row_bytes as u64)
            .and_then(|n| offset.checked_add(n));
        if row_count == 0 || offset < 24 || end.is_none_or(|n| n > source.shard_len) {
            return Err(Error::Descriptor);
        }
        Ok(Self {
            source,
            ple: PleDescriptor {
                offset,
                dtype,
                width,
                row_count,
                row_bytes,
            },
            root,
        })
    }

    pub(super) fn index(&self) -> ShardIndex {
        let mut metadata = std::collections::BTreeMap::new();
        if let SplitPin::Split {
            ordinal,
            count,
            total_tensors,
        } = self.source.topology
        {
            for (key, value) in SPLIT_KEYS.into_iter().zip([
                u64::from(ordinal),
                u64::from(count),
                u64::from(total_tensors),
            ]) {
                metadata.insert(key.into(), Value::Uint(value));
            }
        }
        let ple = self.ple;
        let end = ple.offset + ple.row_count * ple.row_bytes as u64;
        ShardIndex {
            metadata,
            tensors: vec![TensorInfo {
                name: NATIVE_PLE_NAME.into(),
                shape: vec![ple.width, ple.row_count],
                dtype: ple.dtype,
                range: ple.offset as usize..end as usize,
            }],
        }
    }

    pub(super) fn encode(&self) -> [u8; FOOTER_BYTES] {
        let mut out = [0; FOOTER_BYTES];
        out[..8].copy_from_slice(MAGIC);
        out[8..16].copy_from_slice(&self.source.shard_len.to_le_bytes());
        out[16..48].copy_from_slice(&self.source.revision);
        out[48..80].copy_from_slice(&self.source.shard_sha256);
        out[80..112].copy_from_slice(&self.root);
        out[112..120].copy_from_slice(&self.ple.offset.to_le_bytes());
        out[120..128].copy_from_slice(&self.ple.width.to_le_bytes());
        out[128..136].copy_from_slice(&self.ple.row_count.to_le_bytes());
        out[136..140].copy_from_slice(&self.ple.dtype.ggml().to_le_bytes());
        if let SplitPin::Split {
            ordinal,
            count,
            total_tensors,
        } = self.source.topology
        {
            out[140..142].copy_from_slice(&ordinal.to_le_bytes());
            out[142..144].copy_from_slice(&count.to_le_bytes());
            out[144..148].copy_from_slice(&total_tensors.to_le_bytes());
        }
        out[148..152].copy_from_slice(&(BLOCK_BYTES as u32).to_le_bytes());
        out
    }

    pub(super) fn decode(bytes: &[u8; FOOTER_BYTES], shard_len: u64) -> Result<Self, Error> {
        let u64_at = |at| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let u32_at = |at| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u16_at = |at| u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap());
        if &bytes[..8] != MAGIC || u64_at(8) != shard_len || u32_at(148) != BLOCK_BYTES as u32 {
            return Err(Error::Pin);
        }
        let (ordinal, count, total_tensors) = (u16_at(140), u16_at(142), u32_at(144));
        let topology = if (ordinal, count, total_tensors) == (0, 0, 0) {
            SplitPin::Standalone
        } else {
            SplitPin::Split {
                ordinal,
                count,
                total_tensors,
            }
        };
        Self::new(
            SourcePin {
                revision: bytes[16..48].try_into().unwrap(),
                shard_sha256: bytes[48..80].try_into().unwrap(),
                shard_len,
                topology,
            },
            u64_at(112),
            DType::from_ggml(u32_at(136)).ok_or(Error::Descriptor)?,
            u64_at(120),
            u64_at(128),
            bytes[80..112].try_into().unwrap(),
        )
    }
}
