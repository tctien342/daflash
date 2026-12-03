//! CPU prefill inputs for the pinned QFN/mtmd position convention.
//!
//! The graph counts every committed cell. The rotary cursor is separate:
//! an image occupies a row-major grid at one temporal position, then advances
//! text by the larger grid dimension. The cursor also records image history,
//! which text-only batch and checkpoint paths must not discard.

use super::CpuError;

pub(crate) struct ImageRow<'a> {
    pub(crate) values: &'a [f32],
    /// Width and height in merged image tokens, not pixels or raw patches.
    pub(crate) grid: [u32; 2],
    /// Zero-based row in the flattened image grid.
    pub(crate) index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cursor {
    Image {
        base: u32,
        grid: [u32; 2],
        index: u32,
    },
    Text {
        next: u32,
    },
}

impl Cursor {
    pub(super) fn text(self) -> Result<([u32; 3], Self), CpuError> {
        let Self::Text { next } = self else {
            return Err(CpuError::Graph("text cannot interrupt an image grid"));
        };
        Ok((
            [next; 3],
            Self::Text {
                next: add(next, 1)?,
            },
        ))
    }

    pub(super) fn image(
        cursor: Option<Self>,
        cell: u64,
        row: &ImageRow<'_>,
        context: u64,
    ) -> Result<([u32; 3], Self), CpuError> {
        let [w, h] = row.grid;
        let count = w
            .checked_mul(h)
            .filter(|&n| n > row.index)
            .ok_or(CpuError::Graph("invalid QFN image grid or row index"))?;
        let remaining = u64::from(count - row.index);
        if cell.checked_add(remaining).is_none_or(|end| end > context) {
            return Err(CpuError::ContextFull { limit: context });
        }
        let base = match cursor {
            Some(Self::Image { base, grid, index }) if grid == row.grid && index == row.index => {
                base
            }
            Some(Self::Text { next }) if row.index == 0 => next,
            None if row.index == 0 => {
                u32::try_from(cell).map_err(|_| CpuError::Graph("QFN rotary position overflow"))?
            }
            _ => {
                return Err(CpuError::Graph(
                    "QFN image rows must fill one grid in order",
                ));
            }
        };
        let axes = [base, add(base, row.index / w)?, add(base, row.index % w)?];
        let after = add(base, w.max(h))?;
        let index = row.index + 1;
        let next = if index == count {
            Self::Text { next: after }
        } else {
            Self::Image {
                base,
                grid: row.grid,
                index,
            }
        };
        Ok((axes, next))
    }
}

fn add(pos: u32, delta: u32) -> Result<u32, CpuError> {
    pos.checked_add(delta)
        .ok_or(CpuError::Graph("QFN rotary position overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_square_image_crosses_pool_boundary_and_compresses_suffix() {
        let mut cursor = None;
        let mut row = ImageRow {
            values: &[],
            grid: [3, 2],
            index: 0,
        };
        for (i, expected) in [
            [3, 3, 3],
            [3, 3, 4],
            [3, 3, 5],
            [3, 4, 3],
            [3, 4, 4],
            [3, 4, 5],
        ]
        .into_iter()
        .enumerate()
        {
            row.index = i as u32;
            let (pos, next) = Cursor::image(cursor, 3 + i as u64, &row, 32).unwrap();
            assert_eq!(pos, expected);
            assert_eq!(next.text().is_ok(), i == 5);
            cursor = Some(next);
        }
        let (pos, next) = cursor.unwrap().text().unwrap();
        assert_eq!(pos, [6; 3]);
        assert_eq!(next, Cursor::Text { next: 7 });
    }

    #[test]
    fn failed_image_head_does_not_publish_a_cursor_or_prepared_pool() {
        use crate::cpu::{LayerState, Packed, QfnCpu, tests};
        use crate::model::Attention;

        let mut cfg = tests::fixture_config();
        cfg.context_length = 16;
        cfg.layers[3] = Attention::Qsa {
            compression_ratio: 2,
        };
        let shard = tests::fixture_weights(&cfg);
        let source = |name: &str| shard.tensor(name);
        let native = source("per_layer_token_embd.weight").unwrap();
        let mut clean = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
        let mut retry = QfnCpu::bind(&cfg, native.info(), &source).unwrap();
        let mut bad_output = Packed::load(&source, "test_bad_output.weight", &[16, 3]).unwrap();
        for id in [0, 2, 0] {
            assert_eq!(retry.step(id).unwrap(), clean.step(id).unwrap());
        }
        assert!(retry.is_text_wave_eligible());
        let mut row = ImageRow {
            values: &[0.25; 16],
            grid: [3, 2],
            index: 0,
        };
        let state_lengths = |cpu: &QfnCpu<'_>| match &cpu.frontier.layers[3] {
            LayerState::Qsa(qsa) => qsa.logical_f32_lengths(),
            _ => unreachable!(),
        };
        for i in 0..6 {
            row.index = i;
            if i == 0 || i == 2 {
                // Both failed steps would complete a QSA pool; at the first
                // failure the route must still be eligible for text waves.
                let before = (
                    retry.position(),
                    retry.frontier.media,
                    state_lengths(&retry),
                );
                retry.swap_test_output(&mut bad_output);
                assert!(matches!(
                    retry.step_image(ImageRow { ..row }),
                    Err(CpuError::NonFinite("output logits"))
                ));
                assert_eq!(
                    (
                        retry.position(),
                        retry.frontier.media,
                        state_lengths(&retry)
                    ),
                    before
                );
                retry.swap_test_output(&mut bad_output);
            }
            assert_eq!(
                retry.step_image(ImageRow { ..row }).unwrap(),
                clean.step_image(ImageRow { ..row }).unwrap()
            );
            assert!(!retry.is_text_wave_eligible());
            if i == 0 {
                assert!(retry.step(0).is_err());
                assert_eq!(retry.position(), 4);
            }
        }
        assert_eq!(retry.position(), 9);
        assert_eq!(retry.frontier.media, Some(Cursor::Text { next: 6 }));
        assert_eq!(retry.step(1).unwrap(), clean.step(1).unwrap());
        assert!(!retry.is_text_wave_eligible());
        assert!(retry.into_owned().checkpoint_layout().is_err());
    }

    #[test]
    fn validates_whole_grid_before_the_first_row() {
        let mut row = ImageRow {
            values: &[],
            grid: [3, 2],
            index: 0,
        };
        assert!(Cursor::image(None, 3, &row, 8).is_err());
        let (_, next) = Cursor::image(None, 3, &row, 9).unwrap();
        assert!(Cursor::image(Some(next), 4, &row, 9).is_err());
        row.index = 1;
        assert!(Cursor::image(None, 4, &row, 9).is_err());
        row.grid = [2, 3];
        assert!(Cursor::image(Some(next), 4, &row, 9).is_err());
        row.grid = [0, 3];
        assert!(Cursor::image(Some(next), 4, &row, 9).is_err());
    }
}
