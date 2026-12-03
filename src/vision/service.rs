//! Opt-in CPU projector and its serving resource policy (AUX-05).
use std::{path::PathBuf, time::Instant};

use super::{Embedding, Grid, Limits, Plan, Pool, PoolConfig, VisionError, gguf, plan, png_input};

pub(crate) const EMBEDDING_WIDTH: usize = gguf::PROJ_DIM;

impl Grid {
    pub(crate) fn token_shape(self) -> [usize; 2] {
        [self.width / gguf::ALIGN, self.height / gguf::ALIGN]
    }
}

/// Bound both compressed and decoded data across one request, including callers
/// that use the engine trait directly without the wire's body limit.
pub(crate) const MAX_IMAGES: usize = 4;
pub(crate) const MAX_COMPRESSED_BYTES: usize = 768 * 1024;
pub(crate) const MAX_DECODED_PIXELS: usize = 1024 * 1024;

/// Startup inputs for the optional CPU image route. The operator must supply
/// the pinned `mmproj-F16.gguf`, held unchanged for the life of the process.
pub struct VisionConfig {
    pub projector: PathBuf,
    /// Ordered logical CPU IDs. The first core runs the lead.
    pub cores: Vec<usize>,
    /// Maximum image cells in one request (default 88 on the CLI).
    pub max_image_tokens: u32,
}

/// Checked CPU partition for one serve process. The caller must create its
/// text and listener threads on the mask installed by `partition_text_cpus`.
pub struct VisionPlacement {
    config: VisionConfig,
    text_cores: Vec<usize>,
}

impl VisionConfig {
    /// Reserve projector cores out of the caller's initial Linux affinity.
    /// Only the calling thread changes affinity; future text threads inherit it.
    #[cfg(target_os = "linux")]
    pub fn partition_text_cpus(self) -> Result<VisionPlacement, String> {
        use crate::cpu::numa::topology::{Host, LiveHost};

        if !(1..=256).contains(&self.max_image_tokens) {
            return Err("vision image token limit must be between 1 and 256".into());
        }
        let allowed = LiveHost.affinity().map_err(|e| e.to_string())?;
        let text_cores = text_cores(&allowed, &self.cores)?;
        self.pool_config(text_cores.clone())
            .validate()
            .map_err(|e| e.to_string())?;
        // SAFETY: The mask starts empty; every ID came from one cpu_set_t and
        // is below CPU_SETSIZE. PID 0 changes only the current caller.
        let result = unsafe {
            let mut mask: libc::cpu_set_t = std::mem::zeroed();
            for &cpu in &text_cores {
                libc::CPU_SET(cpu, &mut mask);
            }
            libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &mask)
        };
        if result != 0 {
            return Err(format!(
                "cannot set text CPU affinity: {}",
                std::io::Error::last_os_error()
            ));
        }
        if LiveHost.affinity().map_err(|e| e.to_string())? != text_cores {
            return Err("text CPU affinity changed during vision partition".into());
        }
        Ok(VisionPlacement {
            config: self,
            text_cores,
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn partition_text_cpus(self) -> Result<VisionPlacement, String> {
        Err("the isolated CPU projector requires Linux".into())
    }

    fn pool_config(&self, decode_cores: Vec<usize>) -> PoolConfig {
        PoolConfig {
            threads: self.cores.len(),
            cores: self.cores.clone(),
            decode_cores,
            queue_depth: 1,
        }
    }
}

#[cfg(any(test, target_os = "linux"))]
fn text_cores(allowed: &[usize], vision: &[usize]) -> Result<Vec<usize>, String> {
    if vision.is_empty() || vision.iter().any(|cpu| !allowed.contains(cpu)) {
        return Err("vision cores must be nonempty and within the initial CPU affinity".into());
    }
    let text: Vec<_> = allowed
        .iter()
        .copied()
        .filter(|cpu| !vision.contains(cpu))
        .collect();
    if text.is_empty() {
        return Err("vision must leave at least one CPU for text".into());
    }
    Ok(text)
}

#[cfg(test)]
mod placement_tests {
    use super::text_cores;

    #[test]
    fn partition_uses_only_initial_affinity_and_keeps_a_text_cpu() {
        let mask = [4, 9, 17];
        assert_eq!(text_cores(&mask, &[17, 4]).unwrap(), [9]);
        assert!(text_cores(&mask, &[16]).is_err());
        assert!(text_cores(&mask, &mask).is_err());
        assert!(text_cores(&mask, &[]).is_err());
    }
}

pub(crate) struct VisionService {
    pool: Pool,
    limits: Limits,
}

pub(crate) struct PreparedImage {
    pub(crate) plan: Plan,
    decoded: png_input::Decoded,
}

impl PreparedImage {
    pub(crate) fn pixels(&self) -> usize {
        self.decoded.width * self.decoded.height
    }
}

impl VisionService {
    pub(crate) fn open(placement: VisionPlacement) -> Result<Self, String> {
        let VisionPlacement { config, text_cores } = placement;
        let pool_config = config.pool_config(text_cores);
        let pool = Pool::open(config.projector, pool_config).map_err(|e| e.to_string())?;
        Ok(Self {
            pool,
            limits: Limits {
                min_tokens: 1,
                max_tokens: config.max_image_tokens,
            },
        })
    }

    pub(crate) fn max_image_tokens(&self) -> usize {
        self.limits.max_tokens as usize
    }

    pub(crate) fn prepare_png(
        &self,
        png: &[u8],
        remaining_pixels: usize,
    ) -> Result<PreparedImage, VisionError> {
        let decoded = png_input::decode(png, remaining_pixels.min(MAX_DECODED_PIXELS))?;
        let plan = plan(&decoded.rgb, decoded.width, decoded.height, self.limits)?;
        Ok(PreparedImage { plan, decoded })
    }

    pub(crate) fn encode(
        &self,
        image: PreparedImage,
        deadline: Option<Instant>,
    ) -> Result<Embedding, VisionError> {
        if deadline.is_some_and(|end| end <= Instant::now()) {
            return Err(VisionError::Cancelled);
        }
        let d = image.decoded;
        let ticket = self.pool.submit(d.rgb, d.width, d.height, self.limits)?;
        let embedding = ticket.wait_until(deadline)?;
        if embedding.key.as_bytes() != image.plan.key.as_bytes()
            || embedding.grid != image.plan.grid
        {
            return Err(VisionError::Pool(
                "image plan changed during encoding".into(),
            ));
        }
        Ok(embedding)
    }
}
