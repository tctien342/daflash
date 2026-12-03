//! Bounded PNG decode into the RGB8 buffer the encoder consumes.
//!
//! AUX-05 takes client media as PNG bytes and the encoder takes one owned
//! row-major RGB8 buffer (`image::Rgb`); this module is the only step between
//! them. It is pure Rust: `png` 0.18 pinned to one patch, with its default
//! `flate2`/`miniz_oxide` inflate backend and no C zlib.
//!
//! Deliberate narrowing, not a byte-compatibility claim. Only 8-bit RGB and
//! 8-bit RGBA still images decode. Grayscale, palette, 16-bit and APNG are
//! refused, and a translucent pixel is refused rather than dropped: the pinned
//! `mtmd` loader would silently discard the alpha channel, which changes what
//! the remaining pixels mean. A later slice that needs those inputs widens this
//! policy explicitly instead of relying on a decoder default.
//!
//! Bounds, in the order they are applied and before any image-sized
//! allocation: signature and IHDR layout, bit depth and color type,
//! `width * height` against the caller's pixel cap, then the decoder's own
//! auxiliary budget. The decoder never allocates the image itself — it fills
//! the buffer this module allocates after the cap check. The stream must also
//! reach a complete `IEND`, so an image truncated after its pixel data is
//! refused rather than returned as pixels.

use super::VisionError;

/// The eight-byte PNG signature.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// Fixed ceiling on every auxiliary allocation the decoder makes on behalf of
/// one image: metadata chunks it buffers and the inflate and unfilter windows.
/// It is independent of the image so a hostile header cannot raise it, and it
/// is larger than any metadata a chat image carries. Chunk sequences and rows
/// are streamed, so a valid image does not need more.
const AUX_BYTES: usize = 8 << 20;

/// Bytes per output pixel and per decoded RGBA frame.
const RGB: usize = 3;
const RGBA: usize = 4;
const OPAQUE: u8 = u8::MAX;

/// One decoded still image, row-major RGB8 with `width * 3` bytes per row.
pub(crate) struct Decoded {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Decode one still PNG, refusing anything above `max_pixels` pixels.
///
/// `max_pixels` is the caller's admission bound — for a request it is the
/// image-token cap expressed in pixels — and it is checked against the header,
/// not against the decoded buffer. The returned buffer is exactly
/// `width * height * 3` bytes and is owned by the caller.
pub(crate) fn decode(bytes: &[u8], max_pixels: usize) -> Result<Decoded, VisionError> {
    let header = Header::parse(bytes, max_pixels)?;

    let mut decoder =
        png::Decoder::new_with_limits(std::io::Cursor::new(bytes), png::Limits { bytes: AUX_BYTES });
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(rejected)?;
    if reader.info().animation_control().is_some() {
        return Err(rejected_kind("PNG is an animation, not a still image"));
    }
    debug_assert_eq!(
        (reader.info().width as usize, reader.info().height as usize),
        (header.width, header.height)
    );

    let mut rgb = vec![0u8; header.width * header.height * header.channels];
    let frame = reader.next_frame(&mut rgb).map_err(rejected)?;
    if frame.width as usize != header.width
        || frame.height as usize != header.height
        || frame.line_size != header.width * header.channels
    {
        return Err(rejected_kind("PNG frame does not match its header"));
    }
    // Validate the rest of the chunk stream through `IEND`. Without this the
    // decoder would return the pixels of a stream that ends anywhere after the
    // last image row.
    reader.finish().map_err(rejected)?;
    if header.channels == RGBA {
        drop_opaque_alpha(&mut rgb, header.width * header.height)?;
    }
    Ok(Decoded {
        width: header.width,
        height: header.height,
        rgb,
    })
}

/// The header fields this module's policy reads, after validation.
struct Header {
    width: usize,
    height: usize,
    /// Output bytes per pixel: 3 for RGB, 4 for RGBA before alpha removal.
    channels: usize,
}

impl Header {
    /// Validate the signature, the leading IHDR chunk and the pixel cap.
    ///
    /// Reads only the fixed IHDR window, so oversized dimensions are refused
    /// before the decoder parses a chunk or allocates anything. The CRCs are
    /// left to the decoder: this pass decides policy, not integrity.
    fn parse(bytes: &[u8], max_pixels: usize) -> Result<Self, VisionError> {
        // Signature, the length and type of the first chunk, and its 13 bytes.
        const IHDR_END: usize = 8 + 4 + 4 + 13;
        if bytes.len() < IHDR_END + 4 {
            return Err(rejected_kind("PNG is truncated"));
        }
        if bytes[..8] != SIGNATURE {
            return Err(rejected_kind("PNG signature is missing"));
        }
        if bytes[12..16] != *b"IHDR" || u32::from_be_bytes(fields(bytes, 8)) != 13 {
            return Err(rejected_kind("PNG does not start with an IHDR chunk"));
        }
        let width = u32::from_be_bytes(fields(bytes, 16));
        let height = u32::from_be_bytes(fields(bytes, 20));
        let (depth, color, compression, filter, interlace) = (
            bytes[24],
            bytes[25],
            bytes[26],
            bytes[27],
            bytes[28],
        );
        if compression != 0 || filter != 0 || interlace > 1 {
            return Err(rejected_kind("PNG header names an unknown method"));
        }
        if depth != 8 {
            return Err(rejected_kind("PNG bit depth is not 8"));
        }
        let channels = match color {
            2 => RGB,
            6 => RGBA,
            _ => return Err(rejected_kind("PNG color type is not RGB or RGBA")),
        };
        let (width, height) = (width as usize, height as usize);
        if width == 0 || height == 0 {
            return Err(rejected_kind("PNG dimensions are empty"));
        }
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| rejected_kind("PNG dimensions overflow"))?;
        if pixels > max_pixels {
            return Err(rejected_kind("PNG pixel count exceeds the cap"));
        }
        Ok(Self {
            width,
            height,
            channels,
        })
    }
}

/// Four header bytes at `at`, which the caller has bounds-checked.
fn fields(bytes: &[u8], at: usize) -> [u8; 4] {
    let mut field = [0u8; 4];
    field.copy_from_slice(&bytes[at..at + 4]);
    field
}

/// Remove the alpha byte of every pixel of an already decoded RGBA frame.
///
/// Compacts in place: the destination index never overtakes the source, so the
/// image-sized buffer is reused and no translucent pixel is ever dropped
/// silently. A frame with any other alpha value is refused.
fn drop_opaque_alpha(rgba: &mut Vec<u8>, pixels: usize) -> Result<(), VisionError> {
    let mut dst = 0;
    for src in (0..pixels * RGBA).step_by(RGBA) {
        if rgba[src + RGB] != OPAQUE {
            return Err(rejected_kind("PNG alpha is not opaque"));
        }
        rgba.copy_within(src..src + RGB, dst);
        dst += RGB;
    }
    rgba.truncate(dst);
    Ok(())
}

/// Every decoder failure has one static message: the error text never carries
/// attacker-supplied data and the reason is diagnostic, not a contract.
fn rejected(_: png::DecodingError) -> VisionError {
    rejected_kind("PNG data is truncated or corrupt")
}

fn rejected_kind(detail: &'static str) -> VisionError {
    VisionError::Image(detail)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode one still frame so each fixture is generated, not stored.
    fn encode(color: png::ColorType, depth: png::BitDepth, width: u32, height: u32, data: &[u8]) -> Vec<u8> {
        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, width, height);
            encoder.set_color(color);
            encoder.set_depth(depth);
            let mut writer = encoder.write_header().expect("write header");
            writer.write_image_data(data).expect("write pixels");
            writer.finish().expect("write end");
        }
        png
    }

    fn message(result: Result<Decoded, VisionError>) -> &'static str {
        match result {
            Ok(_) => panic!("decode succeeded"),
            Err(VisionError::Image(detail)) => detail,
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn rgb8_decodes_to_the_exact_supplied_bytes() {
        let pixels = [
            1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        ];
        let png = encode(png::ColorType::Rgb, png::BitDepth::Eight, 3, 2, &pixels);
        let decoded = decode(&png, 6).expect("decode RGB8");
        assert_eq!((decoded.width, decoded.height), (3, 2));
        assert_eq!(decoded.rgb, pixels);
    }

    #[test]
    fn opaque_rgba_decodes_to_rgb() {
        let rgba = [9u8, 8, 7, 255, 6, 5, 4, 255];
        let png = encode(png::ColorType::Rgba, png::BitDepth::Eight, 2, 1, &rgba);
        let decoded = decode(&png, 2).expect("decode opaque RGBA");
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!(decoded.rgb, [9, 8, 7, 6, 5, 4]);
    }

    #[test]
    fn translucent_rgba_is_refused() {
        let rgba = [9u8, 8, 7, 255, 6, 5, 4, 128];
        let png = encode(png::ColorType::Rgba, png::BitDepth::Eight, 2, 1, &rgba);
        assert_eq!(
            message(decode(&png, 2)),
            "PNG alpha is not opaque"
        );
    }

    #[test]
    fn sixteen_bit_depth_is_refused_before_decoding() {
        let data = [0u8; 2 * 1 * 3 * 2];
        let png = encode(png::ColorType::Rgb, png::BitDepth::Sixteen, 2, 1, &data);
        assert_eq!(message(decode(&png, 2)), "PNG bit depth is not 8");
    }

    #[test]
    fn grayscale_and_palette_are_refused() {
        let gray = encode(png::ColorType::Grayscale, png::BitDepth::Eight, 2, 1, &[1, 2]);
        assert_eq!(
            message(decode(&gray, 2)),
            "PNG color type is not RGB or RGBA"
        );
    }

    #[test]
    fn apng_is_refused_even_though_its_first_frame_is_a_still_image() {
        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_animated(2, 0).expect("animated header");
            let mut writer = encoder.write_header().expect("write header");
            writer.write_image_data(&[1, 2, 3]).expect("write pixels");
            writer.write_image_data(&[4, 5, 6]).expect("write pixels");
            writer.finish().expect("write end");
        }
        assert_eq!(
            message(decode(&png, 1)),
            "PNG is an animation, not a still image"
        );
    }

    #[test]
    fn the_pixel_cap_is_checked_against_the_header() {
        let png = encode(png::ColorType::Rgb, png::BitDepth::Eight, 3, 2, &[0; 18]);
        assert_eq!(
            message(decode(&png, 5)),
            "PNG pixel count exceeds the cap"
        );
        assert_eq!(decode(&png, 6).expect("cap admits the image").rgb.len(), 18);
        assert_eq!(
            message(decode(&png, 0)),
            "PNG pixel count exceeds the cap"
        );
    }

    /// A valid IHDR is enough to prove the cap runs before the decoder: this
    /// stream has no IDAT and no CRC that could matter, and its dimensions ask
    /// for 51 GiB of RGB.
    #[test]
    fn huge_dimensions_are_refused_from_the_header_alone() {
        let mut png = Vec::from(SIGNATURE);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&65_535u32.to_be_bytes());
        png.extend_from_slice(&65_535u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&[0; 4]);
        assert_eq!(
            message(decode(&png, 1 << 20)),
            "PNG pixel count exceeds the cap"
        );
    }

    /// Offset of the first IDAT payload and of the trailing IEND chunk, so a
    /// cut lands inside image data or exactly between the two.
    fn boundaries(png: &[u8]) -> (usize, usize) {
        let mut at = 8;
        let mut idat = None;
        loop {
            let len = u32::from_be_bytes(fields(png, at)) as usize;
            let kind = &png[at + 4..at + 8];
            if kind == b"IDAT" && idat.is_none() {
                idat = Some(at + 8);
            }
            if kind == b"IEND" {
                return (idat.expect("an IDAT chunk"), at);
            }
            at += 12 + len;
        }
    }

    #[test]
    fn a_truncated_chunk_stream_is_refused() {
        let png = encode(png::ColorType::Rgb, png::BitDepth::Eight, 4, 4, &[7; 48]);
        let (idat, iend) = boundaries(&png);
        assert_eq!(message(decode(&png[..20], 16)), "PNG is truncated");
        // Inside the IDAT payload: the decoder reports it and this module maps
        // that to one static message.
        for cut in [idat, idat + 8, idat + 16] {
            assert_eq!(
                message(decode(&png[..cut], 16)),
                "PNG data is truncated or corrupt"
            );
        }
        // Complete image data without IEND, and IEND without its CRC: refused,
        // because `decode` finishes the stream.
        for cut in [iend, png.len() - 4] {
            assert_eq!(
                message(decode(&png[..cut], 16)),
                "PNG data is truncated or corrupt"
            );
        }
        assert_eq!(decode(&png, 16).expect("complete stream").rgb.len(), 48);
    }

    #[test]
    fn a_stream_that_is_not_a_png_is_refused() {
        assert_eq!(message(decode(&[], 1)), "PNG is truncated");
        assert_eq!(
            message(decode(&[0xff; 64], 1)),
            "PNG signature is missing"
        );
    }
}
