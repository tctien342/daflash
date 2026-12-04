//! AUX-05: the private CPU vision encoder for the pinned Qwen3-VL projector.
//!
//! The module turns one RGB8 image into image-token embeddings with the
//! `mmproj-F16.gguf` tower of `unsloth/Qwen3.8-Flash-Next-GGUF`: preprocessing
//! (`image`), the pinned graph (`graph`) over packed F16 tensors
//! (`gguf`), the embedding cache key (`key`) and the verification checkpoints
//! (`tap`). Client PNG bytes become that RGB8 buffer in `png_input`, under the
//! caller's pixel cap. The opt-in CPU serving route uses `service`; there is
//! no GPU serving path and no video path. `device` is the candidate one-card
//! CUDA encoder the release graph does not call. Asset-dependent probes are
//! ignored tests in `reference`.
//!
//! Numerical contract: F16 operands are decoded exactly and accumulated in
//! `f32`. Where the pinned CPU reference narrows to F16 — the patch
//! convolution input and both tanh GELUs — this module narrows the same way,
//! because the reference's own graph does.
//!
//! A dedicated [`Pool`] owns the immutable projector and a fixed team of
//! pinned workers. Each encode carries its own cooperative cancellation token;
//! the kernel team lends request buffers only until the next join.

// Some internal entry points are only used by reference probes or future
// backend composition. No embedding cache is used by serving.
#![allow(dead_code)]

pub(crate) mod budget;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod device;
mod gguf;
mod graph;
mod half;
mod image;
mod kernels;
mod key;
pub(crate) mod png_input;
mod pool;
pub(crate) mod service;
mod tap;

#[cfg(test)]
mod reference;

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) use key::Key;
pub(crate) use tap::{NoTap, Tap};

/// The pinned projector of the release identity.
pub(crate) use gguf::Projector;
/// Image token budget of one request, in image tokens.
pub(crate) use image::Limits;
pub(crate) use pool::{Pool, PoolConfig};

#[derive(Debug)]
pub(crate) enum VisionError {
    /// The projector file could not be read or does not match the required layout.
    Asset(String),
    /// A tensor operand could not be decoded.
    Tensor(String),
    /// The request itself is unusable.
    Image(&'static str),
    /// The isolated execution team could not start or finish.
    Pool(String),
    /// Admission failed because all waiting slots are occupied.
    QueueFull,
    /// The caller cancelled the request.
    Cancelled,
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Asset(detail) => write!(f, "vision projector: {detail}"),
            Self::Tensor(detail) => write!(f, "vision tensor: {detail}"),
            Self::Image(detail) => write!(f, "vision image: {detail}"),
            Self::Pool(detail) => write!(f, "vision pool: {detail}"),
            Self::QueueFull => f.write_str("vision queue is full"),
            Self::Cancelled => f.write_str("vision encoder cancelled"),
        }
    }
}

impl std::error::Error for VisionError {}

/// Cooperative cancellation shared with the request that owns this encode.
#[derive(Default)]
pub(crate) struct CancelToken(AtomicBool);

impl CancelToken {
    pub(crate) fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    pub(crate) fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub(crate) fn check(&self) -> Result<(), VisionError> {
        if self.is_cancelled() {
            return Err(VisionError::Cancelled);
        }
        Ok(())
    }
}

/// Explicit execution context of one encode.
pub(crate) struct Exec<'a> {
    team: &'a pool::Team,
    cancel: &'a CancelToken,
    shutdown: Option<&'a CancelToken>,
}

impl Exec<'_> {
    fn check(&self) -> Result<(), VisionError> {
        if let Some(shutdown) = self.shutdown {
            shutdown.check()?;
        }
        self.cancel.check()
    }
}

/// Pixel grid of a prepared image; both sides are multiples of `ALIGN`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Grid {
    pub width: usize,
    pub height: usize,
}

impl Grid {
    pub(crate) fn patches_x(&self) -> usize {
        self.width / gguf::PATCH
    }

    pub(crate) fn patches_y(&self) -> usize {
        self.height / gguf::PATCH
    }

    pub(crate) fn patches(&self) -> usize {
        self.patches_x() * self.patches_y()
    }

    pub(crate) fn tokens(&self) -> usize {
        self.patches() / (gguf::MERGE * gguf::MERGE)
    }
}

/// What a cache lookup needs: the resolved grid and its key, without encoding.
#[derive(Clone, Copy)]
pub(crate) struct Plan {
    pub key: Key,
    pub grid: Grid,
}

/// One image's embeddings, `PROJ_DIM` values per image token in token order.
pub(crate) struct Embedding {
    pub key: Key,
    pub grid: Grid,
    pub values: Vec<f32>,
}

/// Resolve the grid and cache key of an image without preprocessing it.
pub(crate) fn plan(
    image: &[u8],
    width: usize,
    height: usize,
    limits: Limits,
) -> Result<Plan, VisionError> {
    let rgb = image::Rgb {
        data: image,
        width,
        height,
    };
    let grid = image::grid(&rgb, limits)?;
    let key = key::derive(
        key::Identity::pinned(),
        key::media_digest(image),
        width,
        height,
        limits,
        grid,
    );
    Ok(Plan { key, grid })
}

/// Preprocess and encode one image on the calling thread.
pub(crate) fn encode(
    projector: &Projector,
    image: &[u8],
    width: usize,
    height: usize,
    limits: Limits,
    exec: &Exec<'_>,
) -> Result<Embedding, VisionError> {
    encode_with(projector, image, width, height, limits, exec, &mut NoTap)
}

/// The same encode with a verification tap. Private: the release path always
/// passes `NoTap`, and the asset-dependent replay in `reference` is the only
/// caller that substitutes reference values.
fn encode_with(
    projector: &Projector,
    image: &[u8],
    width: usize,
    height: usize,
    limits: Limits,
    exec: &Exec<'_>,
    tap: &mut dyn Tap,
) -> Result<Embedding, VisionError> {
    exec.check()?;
    let prepared = image::prepare(
        &image::Rgb {
            data: image,
            width,
            height,
        },
        limits,
    )?;
    let plan = plan(image, width, height, limits)?;
    debug_assert_eq!(plan.grid, prepared.grid);
    let output = graph::encode(projector, &prepared, exec, tap)?;
    exec.check()?;
    Ok(Embedding {
        key: plan.key,
        grid: prepared.grid,
        values: output.values,
    })
}
