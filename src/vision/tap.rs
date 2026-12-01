//! Checkpoint taps: the boundaries where a verifier can compare and substitute
//! values produced by the pinned reference graph.
//!
//! Names follow the pinned `cb()` labels in `tools/mtmd/models/qwen3vl.cpp`;
//! a block-scoped site is reported as `<name>-<il>`, exactly as the reference
//! formats it. Shapes are GGML dimensions: dimension zero is contiguous.

/// One observable boundary of the encoder graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Site {
    pub name: &'static str,
    pub block: Option<usize>,
}

impl Site {
    pub(crate) const fn top(name: &'static str) -> Self {
        Self { name, block: None }
    }

    pub(crate) const fn block(name: &'static str, index: usize) -> Self {
        Self {
            name,
            block: Some(index),
        }
    }

    /// `name` or `name-<il>`, matching the reference `cb(cur, name, il)`.
    pub(crate) fn label(&self) -> String {
        match self.block {
            Some(index) => format!("{}-{index}", self.name),
            None => self.name.to_owned(),
        }
    }
}

/// Receives each produced value. Returning `Some` replaces the value with the
/// returned one, so a verifier can teacher-force every downstream operand from
/// reference data while still recording this site's own error.
pub(crate) trait Tap {
    /// Whether this verifier compares whole attention tensors. The release path
    /// never materializes `kq`/`kq_softmax`, whose size grows with the square of
    /// the patch count; a fixture-sized replay may.
    fn materializes(&self) -> bool {
        false
    }

    fn observe(&mut self, site: Site, shape: &[usize], data: &[f32]) -> Option<Vec<f32>>;
}

/// The release behaviour: no comparison, no substitution, no allocation.
pub(crate) struct NoTap;

impl Tap for NoTap {
    fn observe(&mut self, _: Site, _: &[usize], _: &[f32]) -> Option<Vec<f32>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_match_the_reference_format() {
        assert_eq!(Site::top("patch_bias").label(), "patch_bias");
        assert_eq!(Site::block("ln1", 7).label(), "ln1-7");
        assert_eq!(Site::block("ffn_up", 0).label(), "ffn_up-0");
    }

    #[test]
    fn no_tap_never_substitutes() {
        let mut tap = NoTap;
        assert!(
            tap.observe(Site::top("inp_raw"), &[3, 2, 3], &[0.0; 18])
                .is_none()
        );
    }
}
