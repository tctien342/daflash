//! T2 CPU capture and replay. These archives are eval artifacts, not serving checkpoints.
mod archive;
mod replay;

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use self::archive::{ArchiveWriter, Identity};
use super::{CpuError, Pending, QfnCpu};

pub use replay::{SliceSource, replay};

/// Archive identity is the ordered, compiled-in GGUF shard digests, not a
/// hash of the directory name and not a new authentication of a trusted mmap.
fn pack_digest() -> String {
    let mut hash = Sha256::new();
    for shard in crate::assets::SHARDS {
        hash.update(shard.sha256);
    }
    format!("{:x}", hash.finalize())
}

/// Producer revision embedded when the binary was compiled.
fn commit() -> &'static str {
    env!("DAFLASH_SOURCE_COMMIT")
}

/// A failed or partial run has no completion manifest and cannot be replayed.
pub struct Capture {
    writer: ArchiveWriter,
    tokens: Vec<u32>,
    next: usize,
    started: bool,
    failed: bool,
}

impl Capture {
    /// `pack_dir` must name the pinned pack already opened by the eval caller.
    pub fn create(
        path: &Path,
        pack_dir: PathBuf,
        threads: usize,
        tokens: &[u32],
    ) -> Result<Self, String> {
        let identity = Identity {
            pack_sha256: pack_digest(),
            commit: commit().into(),
            threads,
            tokens: tokens.to_vec(),
            pack_dir,
        };
        Ok(Self {
            writer: ArchiveWriter::create(path, identity)?,
            tokens: tokens.to_vec(),
            next: 0,
            started: false,
            failed: false,
        })
    }

    /// Consume exactly the declared IDs on a fresh CPU frontier, in order.
    pub fn step(&mut self, cpu: &mut QfnCpu<'_>, token: u32) -> Result<Vec<f32>, CpuError> {
        if self.failed
            || cpu.position() != self.next as u64
            || self.tokens.get(self.next) != Some(&token)
        {
            self.failed = true;
            return Err(CpuError::Graph("slice capture token/frontier mismatch"));
        }
        // Mark the capture unusable until both prepare and CPU commit complete.
        self.failed = true;
        let logits = cpu.step_inner(
            token,
            Some(self),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            None,
        )?;
        self.next += 1;
        self.started = true;
        self.failed = false;
        Ok(logits)
    }

    pub fn finish(self) -> Result<(), String> {
        if self.failed || !self.started || self.next != self.tokens.len() {
            return Err("cannot publish an incomplete CPU slice capture".into());
        }
        self.writer.finish()
    }

    pub(super) fn record(
        &mut self,
        pos: usize,
        site: &str,
        parts: &[&[f32]],
    ) -> Result<(), CpuError> {
        self.writer
            .write(site, pos, parts)
            .map_err(|detail| CpuError::Tensor {
                name: format!("slice {site} at {pos}"),
                detail,
            })
    }

    pub(super) fn layer(&mut self, index: usize, pos: usize) -> LayerCapture<'_> {
        LayerCapture {
            capture: self,
            index,
            pos,
        }
    }
}

pub(super) struct LayerCapture<'a> {
    capture: &'a mut Capture,
    index: usize,
    pos: usize,
}

fn site(index: usize, kind: &str) -> String {
    format!("{kind}-{index}")
}

impl LayerCapture<'_> {
    pub(super) fn record(&mut self, kind: &str, parts: &[&[f32]]) -> Result<(), CpuError> {
        self.capture
            .record(self.pos, &site(self.index, kind), parts)
    }

    pub(super) fn mixer(
        &mut self,
        input: &[f32],
        output: &[f32],
        pending: &Pending,
    ) -> Result<(), CpuError> {
        match pending {
            Pending::Gdn(next) => {
                let [matrix, conv] = next.slice_parts();
                self.record("gdn", &[input, output])?;
                self.record("gdn-state", &[matrix, conv])
            }
            Pending::Qsa(next) => {
                self.record("qsa", &[input, output])?;
                self.record("qsa-state", &next.slice_parts())
            }
            #[allow(unreachable_patterns)]
            _ => Err(CpuError::Graph("slice capture requires CPU state")),
        }
    }
}
