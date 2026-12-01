//! The AUX-05 image embedding cache key.
//!
//! The key is a digest over everything that can change the embedding: the media
//! bytes, the preprocessing parameters, the resolved pixel grid, the token cap
//! and the projector identity. A hit therefore reuses an embedding only for the
//! same image under the same limits and the same projector.

use sha2::{Digest, Sha256};

use super::Grid;
use super::gguf;
use super::image::Limits;

/// Projector identity that scopes the key.
#[derive(Clone, Copy)]
pub(crate) struct Identity {
    pub revision: &'static str,
    pub sha256: [u8; 32],
}

impl Identity {
    pub(crate) fn pinned() -> Self {
        Self {
            revision: gguf::REVISION,
            sha256: gguf::SHA256,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Key([u8; 32]);

impl Key {
    pub(crate) fn hex(&self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// SHA-256 of the RGB8 media exactly as supplied.
pub(crate) fn media_digest(rgb: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"daflash.vision.media.rgb8\0");
    hasher.update(rgb);
    hasher.finalize().into()
}

pub(crate) fn derive(
    identity: Identity,
    media: [u8; 32],
    width: usize,
    height: usize,
    limits: Limits,
    grid: Grid,
) -> Key {
    let mut hasher = Sha256::new();
    hasher.update(b"daflash.vision.embedding.v1\0");
    hasher.update(media);
    for value in [
        width,
        height,
        grid.width,
        grid.height,
        limits.min_tokens as usize,
        limits.max_tokens as usize,
        gguf::PATCH,
        gguf::MERGE,
    ] {
        hasher.update((value as u64).to_le_bytes());
    }
    // The pinned processor normalizes by a fixed mean and std.
    for value in [0.5f32, 0.5, 0.5, 0.5] {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.update(identity.revision.as_bytes());
    hasher.update(identity.sha256);
    Key(hasher.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        min_tokens: 64,
        max_tokens: 96,
    };

    fn key(media: &[u8], limits: Limits, grid: Grid) -> String {
        derive(
            Identity::pinned(),
            media_digest(media),
            397,
            277,
            limits,
            grid,
        )
        .hex()
    }

    fn grid() -> Grid {
        Grid {
            width: 352,
            height: 256,
        }
    }

    #[test]
    fn same_image_same_parameters_same_key() {
        let image = vec![7u8; 397 * 277 * 3];
        assert_eq!(key(&image, LIMITS, grid()), key(&image, LIMITS, grid()));
        assert_eq!(key(&image, LIMITS, grid()).len(), 64);
    }

    /// AUX-05 acceptance: identical dimensions with different content.
    #[test]
    fn content_changes_the_key() {
        let mut image = vec![7u8; 397 * 277 * 3];
        let base = key(&image, LIMITS, grid());
        assert_eq!(base, key(&image, LIMITS, grid()));
        image[397 * 277 * 3 - 1] = 8;
        assert_ne!(base, key(&image, LIMITS, grid()));
    }

    /// AUX-05 acceptance: changing the cap invalidates the entry.
    #[test]
    fn cap_grid_and_projector_change_the_key() {
        let image = vec![3u8; 397 * 277 * 3];
        let base = key(&image, LIMITS, grid());
        assert_ne!(
            base,
            key(
                &image,
                Limits {
                    min_tokens: 64,
                    max_tokens: 97
                },
                grid()
            )
        );
        assert_ne!(
            base,
            key(
                &image,
                Limits {
                    min_tokens: 63,
                    max_tokens: 96
                },
                grid()
            )
        );
        assert_ne!(
            base,
            key(
                &image,
                LIMITS,
                Grid {
                    width: 384,
                    height: 256
                }
            )
        );
        let other_revision = Identity {
            revision: "0000000000000000000000000000000000000000",
            sha256: gguf::SHA256,
        };
        let mut other_digest = Identity::pinned();
        other_digest.sha256[0] ^= 0xff;
        assert_ne!(
            base,
            derive(
                other_revision,
                media_digest(&image),
                397,
                277,
                LIMITS,
                grid()
            )
            .hex()
        );
        assert_ne!(
            base,
            derive(other_digest, media_digest(&image), 397, 277, LIMITS, grid()).hex()
        );
        // Source dimensions are part of the key even at an equal grid.
        assert_ne!(
            base,
            derive(
                Identity::pinned(),
                media_digest(&image),
                398,
                277,
                LIMITS,
                grid()
            )
            .hex()
        );
    }
}
