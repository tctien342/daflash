//! Validated replacements for the image cells of one fresh QFN prompt.
use std::ops::Range;

use crate::{
    cpu::ImageRow,
    vision::{Embedding, service::EMBEDDING_WIDTH},
};

use super::super::{
    ChargedTarget,
    session::{OwnedCpuSession, SessionError},
};

/// A single-row target for image prompts. It cannot go through the plain-text
/// batch dispatcher. Once prefill finishes, its image buffers are released.
pub(in crate::serving) struct MediaTarget {
    cpu: OwnedCpuSession,
    media: Media,
}

impl MediaTarget {
    pub(in crate::serving) fn new(cpu: OwnedCpuSession, media: Media) -> Self {
        Self { cpu, media }
    }
}

impl ChargedTarget for MediaTarget {
    type Error = SessionError;

    fn position(&self) -> u64 {
        self.cpu.position()
    }

    fn step(&mut self, id: u32) -> Result<Vec<f32>, Self::Error> {
        let cell = self.cpu.position() as usize;
        let Some(row) = self.media.row(cell) else {
            return self.cpu.step(id);
        };
        let logits = self.cpu.step_image(row)?;
        if self
            .media
            .spans
            .last()
            .is_some_and(|span| span.cells.end == cell + 1)
        {
            self.media.spans.clear();
        }
        Ok(logits)
    }
}

pub(in crate::serving) struct Media {
    spans: Vec<Span>,
}

struct Span {
    cells: Range<usize>,
    grid: [u32; 2],
    rows: Vec<f32>,
}

impl Media {
    pub(in crate::serving) fn new(
        total_cells: usize,
        ranges: Vec<Range<usize>>,
        images: Vec<Embedding>,
    ) -> Result<Self, String> {
        if ranges.len() != images.len() || images.is_empty() {
            return Err("image prefill needs exactly one embedding per image range".into());
        }
        let mut previous = 0;
        let mut spans = Vec::with_capacity(images.len());
        for (cells, image) in ranges.into_iter().zip(images) {
            let grid = image.grid.token_shape();
            let tokens = image.grid.tokens();
            if grid[0].checked_mul(grid[1]) != Some(tokens)
                || cells.start < previous
                || cells.end >= total_cells
                || cells.is_empty()
                || cells.len() != tokens
                || tokens.checked_mul(EMBEDDING_WIDTH) != Some(image.values.len())
                || !image.values.iter().all(|value| value.is_finite())
            {
                return Err("image prefill rows do not match the rendered prompt".into());
            }
            previous = cells.end;
            spans.push(Span {
                cells,
                grid: [
                    u32::try_from(grid[0]).map_err(|_| "image grid width overflow")?,
                    u32::try_from(grid[1]).map_err(|_| "image grid height overflow")?,
                ],
                rows: image.values,
            });
        }
        Ok(Self { spans })
    }

    fn row(&self, cell: usize) -> Option<ImageRow<'_>> {
        let span = self.spans.iter().find(|span| span.cells.contains(&cell))?;
        let index = cell - span.cells.start;
        let offset = index * EMBEDDING_WIDTH;
        Some(ImageRow {
            values: &span.rows[offset..offset + EMBEDDING_WIDTH],
            index: index as u32,
            grid: span.grid,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{Limits, plan};

    fn embedding() -> Embedding {
        let plan = plan(
            &vec![0; 96 * 64 * 3],
            96,
            64,
            Limits {
                min_tokens: 1,
                max_tokens: 6,
            },
        )
        .unwrap();
        Embedding {
            key: plan.key,
            grid: plan.grid,
            values: (0..6)
                .flat_map(|row| std::iter::repeat_n(row as f32, EMBEDDING_WIDTH))
                .collect(),
        }
    }

    #[test]
    fn substitutes_each_projected_row_in_order_and_only_within_the_image() {
        let media = Media::new(11, std::iter::once(2..8).collect(), vec![embedding()]).unwrap();
        assert!(media.row(1).is_none());
        for cell in 2..8 {
            let row = media.row(cell).unwrap();
            assert_eq!(row.grid, [3, 2]);
            assert_eq!(row.index, cell as u32 - 2);
            assert_eq!(row.values.len(), EMBEDDING_WIDTH);
            assert!(row.values.iter().all(|&v| v == row.index as f32));
        }
        assert!(media.row(8).is_none());
        let mut corrupt = embedding();
        corrupt.values[0] = f32::NAN;
        assert!(Media::new(11, std::iter::once(2..8).collect(), vec![corrupt]).is_err());
        assert!(Media::new(8, std::iter::once(2..8).collect(), vec![embedding()]).is_err());
    }
}
