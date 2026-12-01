//! Qwen3-VL image preprocessing for the pinned projector.
//!
//! `smart_resize` and the two-pass Pillow-compatible bicubic filter reproduce
//! `tools/mtmd/mtmd-image.cpp` of the pinned llama.cpp, because the encoder
//! expects the exact `inp_raw` values that the reference processor produces:
//! uint8 pixels, resized, then scaled to f32 and normalized by the fixed
//! mean/std of the mmproj.

use super::Grid;
use super::VisionError;
use super::gguf::ALIGN;

pub(crate) struct Rgb<'a> {
    pub data: &'a [u8],
    /// Row-major RGB8 rows of `width * 3` bytes.
    pub width: usize,
    pub height: usize,
}

/// Largest image-token budget accepted by the encoder's resize contract.
pub(super) const MAX_IMAGE_TOKENS: u32 = 16_384;

/// Image token budget. The pinned asset declares no limits, so the caller
/// supplies the effective ones; token = `ALIGN * ALIGN` pixels.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub min_tokens: u32,
    pub max_tokens: u32,
}

impl Limits {
    pub(crate) fn pixels(&self) -> (u64, u64) {
        let area = (ALIGN * ALIGN) as u64;
        (
            u64::from(self.min_tokens) * area,
            u64::from(self.max_tokens) * area,
        )
    }
}

pub(crate) struct Prepared {
    /// Resolved grid; both sides are multiples of `ALIGN`.
    pub grid: Grid,
    /// Normalized RGB in the pinned `inp_raw` order: `x` fastest, then `y`, then channel.
    pub input: Vec<f32>,
}

/// Validate one request and resolve its pixel grid.
pub(crate) fn grid(image: &Rgb<'_>, limits: Limits) -> Result<Grid, VisionError> {
    if image.width == 0 || image.height == 0 {
        return Err(VisionError::Image("image has an empty side"));
    }
    let expected = image
        .width
        .checked_mul(image.height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or(VisionError::Image("image dimensions overflow"))?;
    if image.data.len() != expected {
        return Err(VisionError::Image(
            "RGB8 buffer does not match its dimensions",
        ));
    }
    if limits.min_tokens == 0
        || limits.min_tokens > limits.max_tokens
        || limits.max_tokens > MAX_IMAGE_TOKENS
    {
        return Err(VisionError::Image("image token budget is invalid"));
    }
    let (width, height) = smart_resize(image.width, image.height, limits);
    let grid = Grid { width, height };
    if grid.tokens() < limits.min_tokens as usize || grid.tokens() > limits.max_tokens as usize {
        return Err(VisionError::Image("resized image leaves the token budget"));
    }
    Ok(grid)
}

pub(crate) fn prepare(image: &Rgb<'_>, limits: Limits) -> Result<Prepared, VisionError> {
    let grid = grid(image, limits)?;
    let resized = bicubic(
        image.data,
        image.width,
        image.height,
        grid.width,
        grid.height,
    );
    let area = grid.width * grid.height;
    let mut input = vec![0.0; resized.len()];
    for (index, rgb) in resized.chunks_exact(3).enumerate() {
        for channel in 0..3 {
            input[channel * area + index] = normalize(rgb[channel]);
        }
    }
    Ok(Prepared { grid, input })
}

/// `0.5` mean and `0.5` std of the pinned mmproj: `(pixel / 255 - 0.5) / 0.5`.
fn normalize(pixel: u8) -> f32 {
    (f32::from(pixel) / 255.0 - 0.5) / 0.5
}

/// transformers `smart_resize`: preserve the aspect ratio inside the pixel
/// budget, rounding half to even first, in double precision.
fn smart_resize(width: usize, height: usize, limits: Limits) -> (usize, usize) {
    let factor = ALIGN as f64;
    let (min_pixels, max_pixels) = limits.pixels();
    let h = height as f64;
    let w = width as f64;
    let round = |v: f64| (v / factor).round_ties_even() * factor;
    let mut h_bar = round(h).max(factor);
    let mut w_bar = round(w).max(factor);
    let area = h_bar * w_bar;
    if area > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = (h / beta / factor).floor() * factor;
        w_bar = (w / beta / factor).floor() * factor;
    } else if area < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / factor).ceil() * factor;
        w_bar = (w * beta / factor).ceil() * factor;
    }
    ((w_bar.max(factor)) as usize, (h_bar.max(factor)) as usize)
}

/// Pillow-compatible bicubic resize, as `img_tool::resize_pillow` with
/// `PAD_NONE`: separable horizontal then vertical passes over 22-bit
/// fixed-point weights, quantizing to uint8 after each pass.
fn bicubic(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let horizontal = (sw != dw).then(|| Coefficients::new(sw, dw));
    let vertical = (sh != dh).then(|| Coefficients::new(sh, dh));
    let (staged, staged_w, staged_h) = match &horizontal {
        Some(coeffs) => (resample_rows(src, sw, sh, dw, coeffs), dw, sh),
        None => (src.to_vec(), sw, sh),
    };
    match &vertical {
        Some(coeffs) => resample_columns(&staged, staged_w, staged_h, dh, coeffs),
        None => {
            debug_assert_eq!((staged_w, staged_h), (dw, dh));
            staged
        }
    }
}

const PRECISION_BITS: u32 = 22;

/// Filter support, bounds and 22-bit fixed-point weights for one axis.
struct Coefficients {
    /// `(first input index, contributing input count)` per output index.
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
    kernel: usize,
}

impl Coefficients {
    fn new(input: usize, output: usize) -> Self {
        const SUPPORT: f64 = 2.0;
        let scale = input as f64 / output as f64;
        let filter_scale = scale.max(1.0);
        let support = SUPPORT * filter_scale;
        let kernel = (support.ceil() as usize) * 2 + 1;
        let step = 1.0 / filter_scale;
        let mut bounds = Vec::with_capacity(output);
        let mut pre = vec![0.0f64; output * kernel];
        for index in 0..output {
            let center = (index as f64 + 0.5) * scale;
            let mut first = (center - support + 0.5) as i64;
            if first < 0 {
                first = 0;
            }
            let mut last = (center + support + 0.5) as i64;
            if last > input as i64 {
                last = input as i64;
            }
            let count = (last - first).max(0) as usize;
            let slot = &mut pre[index * kernel..][..kernel];
            let mut total = 0.0;
            for (offset, weight) in slot.iter_mut().take(count).enumerate() {
                *weight = filter((offset as f64 + first as f64 - center + 0.5) * step);
                total += *weight;
            }
            if total != 0.0 {
                for weight in slot.iter_mut().take(count) {
                    *weight /= total;
                }
            }
            bounds.push((first as usize, count));
        }
        let scale = (1u64 << PRECISION_BITS) as f64;
        let weights = pre
            .into_iter()
            .map(|weight| {
                let biased = weight * scale + if weight < 0.0 { -0.5 } else { 0.5 };
                biased as i32
            })
            .collect();
        Self {
            bounds,
            weights,
            kernel,
        }
    }

    fn row(&self, index: usize) -> (usize, &[i32]) {
        let (first, count) = self.bounds[index];
        (first, &self.weights[index * self.kernel..][..count])
    }
}

/// Pillow bicubic filter with `a = -0.5`.
fn filter(distance: f64) -> f64 {
    const A: f64 = -0.5;
    let x = distance.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn clip8(accumulator: i32) -> u8 {
    (accumulator >> PRECISION_BITS).clamp(0, 255) as u8
}

const ROUNDING: i32 = 1 << (PRECISION_BITS - 1);

fn resample_rows(src: &[u8], sw: usize, sh: usize, dw: usize, coeffs: &Coefficients) -> Vec<u8> {
    let mut out = vec![0u8; dw * sh * 3];
    for y in 0..sh {
        let source = &src[y * sw * 3..][..sw * 3];
        let target = &mut out[y * dw * 3..][..dw * 3];
        for (index, pixel) in target.chunks_exact_mut(3).enumerate() {
            let (first, weights) = coeffs.row(index);
            let mut sums = [ROUNDING; 3];
            for (offset, &weight) in weights.iter().enumerate() {
                let source = &source[(first + offset) * 3..][..3];
                sums[0] += i32::from(source[0]) * weight;
                sums[1] += i32::from(source[1]) * weight;
                sums[2] += i32::from(source[2]) * weight;
            }
            for (channel, sum) in sums.into_iter().enumerate() {
                pixel[channel] = clip8(sum);
            }
        }
    }
    out
}

fn resample_columns(
    src: &[u8],
    sw: usize,
    _sh: usize,
    dh: usize,
    coeffs: &Coefficients,
) -> Vec<u8> {
    let stride = sw * 3;
    let mut out = vec![0u8; stride * dh];
    let mut accumulator = vec![ROUNDING; stride];
    for index in 0..dh {
        let (first, weights) = coeffs.row(index);
        accumulator.fill(ROUNDING);
        for (offset, &weight) in weights.iter().enumerate() {
            let row = &src[(first + offset) * stride..][..stride];
            for (sum, &value) in accumulator.iter_mut().zip(row) {
                *sum += i32::from(value) * weight;
            }
        }
        let target = &mut out[index * stride..][..stride];
        for (pixel, &sum) in target.iter_mut().zip(accumulator.iter()) {
            *pixel = clip8(sum);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn image(width: usize, height: usize) -> Vec<u8> {
        let mut data = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let at = (y * width + x) * 3;
                data[at] = ((x * 7 + y * 13 + 11) & 255) as u8;
                data[at + 1] = ((x * 31 + y * 5 + 97) & 255) as u8;
                data[at + 2] = ((x * x + y * y * 3 + 41) & 255) as u8;
            }
        }
        data
    }

    fn digest(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// The pinned `resize_pillow` (llama.cpp `tools/mtmd/mtmd-image.cpp`,
    /// `RESIZE_ALGO_BICUBIC`, `PAD_NONE`) compiled standalone and run over the
    /// same synthetic image in `image()`.
    #[test]
    fn bicubic_matches_the_pinned_pillow_port() {
        let source = image(37, 29);
        let output = bicubic(&source, 37, 29, 32, 32);
        assert_eq!(
            digest(&output),
            "f5b7c5cacaa9b3bf52fcc7381c77cfc6ff15b4291423a57083bb16cb575071f3"
        );
        let source = image(397, 277);
        let output = bicubic(&source, 397, 277, 352, 256);
        assert_eq!(
            digest(&output),
            "0f627daaccd519cda7946a73b3d741f8c39bde02482ae9855f7ee85f313e6ec7"
        );
    }

    #[test]
    fn identity_resize_keeps_pixels() {
        let source = image(33, 17);
        assert_eq!(bicubic(&source, 33, 17, 33, 17), source);
    }

    /// `a.rgb`/`b.rgb` of the project fixture: 397x277, 64..96 tokens.
    #[test]
    fn smart_resize_honours_the_token_budget() {
        let limits = Limits {
            min_tokens: 64,
            max_tokens: 96,
        };
        assert_eq!(smart_resize(397, 277, limits), (352, 256));
        let prepared = prepare(
            &Rgb {
                data: &image(397, 277),
                width: 397,
                height: 277,
            },
            limits,
        )
        .unwrap();
        assert_eq!((prepared.grid.width, prepared.grid.height), (352, 256));
        assert_eq!(
            (prepared.grid.patches_x(), prepared.grid.patches_y()),
            (22, 16)
        );
        assert_eq!(prepared.grid.tokens(), 88);
        assert_eq!(prepared.input.len(), 352 * 256 * 3);
        // The pinned input order is x fastest, then y, then channel; the first
        // pixel of the reference resize of this synthetic image is 12/99/41.
        assert_eq!(prepared.input[0], (12.0 / 255.0 - 0.5) / 0.5);
        let area = prepared.grid.width * prepared.grid.height;
        assert_eq!(prepared.input[area], (99.0 / 255.0 - 0.5) / 0.5);
        assert_eq!(prepared.input[2 * area], (41.0 / 255.0 - 0.5) / 0.5);
        assert_eq!(prepared.input[1], (20.0 / 255.0 - 0.5) / 0.5);
    }

    #[test]
    fn caps_reject_impossible_and_malformed_requests() {
        let data = image(40, 40);
        let image = Rgb {
            data: &data,
            width: 40,
            height: 40,
        };
        assert!(
            prepare(
                &image,
                Limits {
                    min_tokens: 4,
                    max_tokens: 1
                }
            )
            .is_err()
        );
        assert!(
            prepare(
                &image,
                Limits {
                    min_tokens: 0,
                    max_tokens: 9
                }
            )
            .is_err()
        );
        // Below the floor the smart resize may not reach min_tokens.
        assert!(
            prepare(
                &image,
                Limits {
                    min_tokens: 64,
                    max_tokens: 64
                }
            )
            .is_ok()
        );
        assert!(
            prepare(
                &Rgb {
                    data: &data[..data.len() - 1],
                    width: 40,
                    height: 40
                },
                Limits {
                    min_tokens: 1,
                    max_tokens: 9
                }
            )
            .is_err()
        );
    }
}
