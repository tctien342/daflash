//! Shared GGUF descriptors. Ranges are absolute byte offsets in one shard, not pack offsets.
use std::{collections::BTreeMap, ops::Range};

pub type Metadata = BTreeMap<String, Value>;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Array(Vec<Value>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// GGML order: dimension zero is the contiguous row width.
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub range: Range<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShardIndex {
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
}

/// File layout, independent of kernel eligibility. GGML codes are stable wire values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ3XXS = 18,
    IQ4NL = 20,
    IQ2S = 22,
    IQ4XS = 23,
    BF16 = 30,
    Q2_0 = 42,
}

impl DType {
    pub fn from_ggml(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::F32,
            1 => Self::F16,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            18 => Self::IQ3XXS,
            20 => Self::IQ4NL,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            42 => Self::Q2_0,
            _ => return None,
        })
    }

    pub const fn ggml(self) -> u32 {
        self as u32
    }

    /// (Number of values, encoded bytes) per GGML block.
    pub const fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q5_0 => (32, 22),
            Self::Q2_0 => (64, 18),
            Self::IQ2S => (256, 82),
            Self::IQ3XXS => (256, 98),
            Self::IQ4NL => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::IQ4XS => (256, 136),
        }
    }

    pub fn row_bytes(self, width: u64) -> Option<usize> {
        let (block, bytes) = self.block();
        let width = usize::try_from(width).ok()?;
        if width == 0 || !width.is_multiple_of(block) {
            return None;
        }
        (width / block).checked_mul(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_lengths_follow_tensor_type_not_pack_name() {
        for (code, width, size) in [(0, 1, 4), (8, 32, 34), (14, 512, 420), (23, 512, 272)] {
            let dtype = DType::from_ggml(code).unwrap();
            assert_eq!(dtype.ggml(), code);
            assert_eq!(dtype.row_bytes(width), Some(size));
        }
        assert!(DType::from_ggml(u32::MAX).is_none());
        assert_eq!(DType::IQ4XS.row_bytes(128), None);
        assert_eq!(DType::F32.row_bytes(u64::MAX), None);
        assert_eq!(DType::Q8_0.row_bytes(0), None);
    }
}
