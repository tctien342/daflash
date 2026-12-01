//! The release identity is compiled in, never supplied by an untrusted GGUF header.
use std::path::{Path, PathBuf};

pub const REVISION: &str = "f5d175de2cf7f720d45d6064019a81fcf056e986";

pub struct Asset {
    pub filename: &'static str,
    pub size: u64,
    pub sha256: [u8; 32],
}

const fn digest(hex: &[u8; 64]) -> [u8; 32] {
    const fn nibble(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("invalid pinned SHA-256"),
        }
    }
    let mut out = [0; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = nibble(hex[2 * i]) << 4 | nibble(hex[2 * i + 1]);
        i += 1;
    }
    out
}

pub const SHARDS: [Asset; 4] = [
    Asset {
        filename: "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf",
        size: 10_946_618,
        sha256: digest(b"93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef"),
    },
    Asset {
        filename: "Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf",
        size: 49_604_491_008,
        sha256: digest(b"13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb"),
    },
    Asset {
        filename: "Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf",
        size: 15_256_783_680,
        sha256: digest(b"f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87"),
    },
    Asset {
        filename: "Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf",
        size: 28_800_138_432,
        sha256: digest(b"5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36"),
    },
];

pub fn weight_bytes() -> u64 {
    SHARDS.iter().map(|asset| asset.size).sum()
}

/// Fail before touching any payload if the operator's weight snapshot ceiling is
/// insufficient or a later shard is missing. The loader rechecks the *open*
/// file's length and verifies its snapshot digest; a stat is not authentication.
pub(crate) fn preflight(dir: &Path, weight_budget: u64) -> Result<Vec<PathBuf>, String> {
    let bytes = weight_bytes();
    if weight_budget < bytes {
        return Err(format!(
            "weight snapshots need {bytes} bytes, budget is {weight_budget}"
        ));
    }
    SHARDS
        .iter()
        .map(|asset| {
            let path = dir.join(asset.filename);
            let meta = path
                .metadata()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if !meta.is_file() || meta.len() != asset.size {
                return Err(format!(
                    "{}: expected a regular file of {} bytes, found {} bytes",
                    path.display(),
                    asset.size,
                    meta.len()
                ));
            }
            Ok(path)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_identity_matches_the_release_manifest() {
        let document = include_str!("../docs/model-assets.md");
        assert!(document.contains(REVISION));
        for shard in SHARDS {
            let digest: String = shard.sha256.iter().map(|b| format!("{b:02x}")).collect();
            assert!(document.contains(&digest));
        }
        assert_eq!(weight_bytes(), 93672359738);
    }

    #[test]
    fn preflight_checks_budget_before_open() {
        let error = preflight(Path::new("not-a-model-directory"), weight_bytes() - 1).unwrap_err();
        assert!(error.contains("budget"));
    }
}
