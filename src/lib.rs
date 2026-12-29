//! # smol-epub
//!
//! Minimal `no_std` EPUB parser with streaming decompression, HTML
//! stripping, CSS resolution, and optional 1-bit image decoders.
//!
//! Designed for memory-constrained embedded targets (≥ 140 KB heap),
//! but works anywhere `alloc` is available.
//!
//! ## Modules
//!
//! | Module | Purpose |
//! |--------|---------|
//! | [`zip`] | ZIP central-directory parser, streaming DEFLATE extraction |
//! | [`xml`] | Minimal XML tag / attribute scanner (EPUB metadata) |
//! | [`css`] | CSS property parser for EPUB stylesheets |
//! | [`epub`] | EPUB structure: `container.xml` → OPF → spine / metadata / TOC |
//! | [`html_strip`] | Single-pass, streaming HTML-to-styled-text converter |
//! | [`cache`] | Chapter decompress-and-strip pipeline with cache metadata |
//! | [`png`] | PNG decoder → 1-bit Floyd–Steinberg dithered bitmap *(feature `images`)* |
//! | [`jpeg`] | JPEG decoder → 1-bit Floyd–Steinberg dithered bitmap *(feature `images`)* |
//! | [`gif`] | First-frame GIF decoder → fitted 1-bit bitmap *(feature `images`)* |
//!
//! ## Feature flags
//!
//! | Flag | Default | Description |
//! |------|---------|-------------|
//! | `images` | ✓ | Enable [`png`], [`jpeg`], and [`gif`] image decoders |
//!
//! ## Streaming I/O model
//!
//! Functions that read from an external byte source accept a generic
//! closure with signature:
//!
//! ```text
//! FnMut(offset: u32, buf: &mut [u8]) -> Result<usize, E>
//! ```
//!
//! This works with SD cards, flash, `std::fs::File`, in-memory
//! buffers, or any other random-access byte store.
//!
//! ## Quick start
//!
//! ```rust,ignore
//! use smol_epub::zip::ZipIndex;
//! use smol_epub::epub::{self, EpubMeta, EpubSpine, EpubToc};
//!
//! // 1. Build ZIP index from the file's central directory
//! let mut zip = ZipIndex::new();
//! // ... parse_eocd, read CD, parse_central_directory ...
//!
//! // 2. Parse EPUB structure
//! let container = smol_epub::zip::extract_entry(/* ... */)?;
//! let mut opf_path = [0u8; epub::OPF_PATH_CAP];
//! let opf_len = epub::parse_container(&container, &mut opf_path)?;
//!
//! // 3. Extract metadata and reading-order spine
//! let mut meta = EpubMeta::new();
//! let mut spine = EpubSpine::new();
//! epub::parse_opf(&opf_data, opf_dir, &zip, &mut meta, &mut spine)?;
//!
//! // 4. Optionally parse the table of contents
//! let mut toc = EpubToc::new();
//! if let Some(src) = epub::find_toc_source(&opf_data, opf_dir, &zip) {
//!     epub::parse_toc(src, &toc_data, toc_dir, &spine, &zip, &mut toc);
//! }
//!
//! // 5. Stream-decompress + HTML-strip chapters via cache module
//! let bytes_written = smol_epub::cache::stream_strip_entry(
//!     &entry, local_offset, read_fn, output_fn,
//! )?;
//! ```

#![no_std]
#![warn(missing_docs)]

extern crate alloc;

use alloc::vec::Vec;

// ── public modules ──────────────────────────────────────────────────

pub mod cache;
pub mod css;
pub mod epub;
pub mod html_strip;
pub mod xml;
pub mod zip;

#[cfg(feature = "images")]
pub mod gif;
#[cfg(feature = "images")]
pub mod jpeg;
#[cfg(feature = "images")]
pub mod png;

#[cfg(feature = "async")]
pub mod async_io;

/// Supported book-image formats.
#[cfg(feature = "images")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// JPEG.
    Jpeg,
    /// PNG.
    Png,
    /// GIF87a or GIF89a (first frame).
    Gif,
}

#[cfg(feature = "images")]
impl ImageFormat {
    /// Detect a supported image by its signature, not its filename.
    pub fn from_signature(data: &[u8]) -> Option<Self> {
        if data.starts_with(&[0xff, 0xd8]) {
            Some(Self::Jpeg)
        } else if data.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
            Some(Self::Png)
        } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
            Some(Self::Gif)
        } else {
            None
        }
    }

    /// Detect a supported format by a case-insensitive path extension.
    pub fn from_path(path: &str) -> Option<Self> {
        let (_, extension) = path.rsplit_once('.')?;
        if extension.eq_ignore_ascii_case("jpg") || extension.eq_ignore_ascii_case("jpeg") {
            Some(Self::Jpeg)
        } else if extension.eq_ignore_ascii_case("png") {
            Some(Self::Png)
        } else if extension.eq_ignore_ascii_case("gif") {
            Some(Self::Gif)
        } else {
            None
        }
    }
}

/// Decode a supported image to 1-bit monochrome, detecting its format from the bytes.
#[cfg(feature = "images")]
pub fn decode_image_fit(data: &[u8], max_w: u16, max_h: u16) -> Result<DecodedImage, &'static str> {
    match ImageFormat::from_signature(data) {
        Some(ImageFormat::Jpeg) => jpeg::decode_jpeg_fit(data, max_w, max_h),
        Some(ImageFormat::Png) => png::decode_png_fit(data, max_w, max_h),
        Some(ImageFormat::Gif) => gif::decode_gif_fit(data, max_w, max_h),
        None => Err("image: unsupported format"),
    }
}

/// Decode a supported image directly to calibrated 2-bpp 4-level grayscale.
#[cfg(feature = "images")]
pub fn decode_image_fit_2bpp(
    data: &[u8],
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str> {
    match ImageFormat::from_signature(data) {
        Some(ImageFormat::Jpeg) => jpeg::decode_jpeg_fit_2bpp(data, max_w, max_h),
        Some(ImageFormat::Png) => png::decode_png_fit_2bpp(data, max_w, max_h),
        Some(ImageFormat::Gif) => gif::decode_gif_fit_2bpp(data, max_w, max_h),
        None => Err("image: unsupported format"),
    }
}

/// Quantize a darkness value (`0 = white ..= 255 = black`) into 4 calibrated
/// e-ink grayscale levels (`0 = white`, `1 = light gray`, `2 = dark gray`,
/// `3 = black`), returning `(level, quantized_darkness)`.
#[cfg(feature = "images")]
#[inline]
pub(crate) fn quantize_4gray(darkness: i16) -> (u8, i16) {
    if darkness < 72 {
        (0, 0)
    } else if darkness < 175 {
        (1, 145)
    } else if darkness < 230 {
        (2, 205)
    } else {
        (3, 255)
    }
}

/// Convert 8-bit luma (`0 = black ..= 255 = white`) to lifted darkness
/// (`0 = white ..= 255 = black`) preserving shadow detail on dark e-ink panels.
#[cfg(feature = "images")]
#[inline]
pub(crate) fn luma_to_darkness(luma: u8) -> i16 {
    let raw = (255 - luma) as i32;
    (raw - ((raw * (255 - raw)) >> 10)).clamp(0, 255) as i16
}

/// Read an image signature from a stored or raw-DEFLATE ZIP entry.
///
/// `data_size` is the entry's compressed size when `deflated` is true.
#[cfg(feature = "images")]
pub fn detect_image_format_sd<F>(
    mut read: F,
    data_offset: u32,
    data_size: u32,
    deflated: bool,
) -> Result<ImageFormat, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    let mut signature = [0u8; 8];
    if deflated {
        use png::ReadExact;
        png::DeflateSource::new(read, data_offset, data_size)?.read_exact(&mut signature)?;
    } else {
        let end = data_offset
            .checked_add(data_size)
            .ok_or("image: entry range overflow")?;
        let mut done = 0;
        while done < signature.len() {
            let offset = data_offset + done as u32;
            let count = (end.saturating_sub(offset) as usize).min(signature.len() - done);
            if count == 0 {
                return Err("image: truncated signature");
            }
            let n = read(offset, &mut signature[done..done + count])?;
            if n == 0 {
                return Err("image: truncated signature");
            }
            done += n;
        }
    }
    ImageFormat::from_signature(&signature).ok_or("image: unsupported format")
}

// ── shared types ────────────────────────────────────────────────────

/// A decoded 1-bit monochrome image, packed MSB-first, row-major.
///
/// A **set** bit (1) represents black (ink); a **clear** bit (0) represents
/// white (paper). This convention matches most e-ink controllers directly.
///
/// Produced by the [`png`] and [`jpeg`] decoders when the `images`
/// feature is enabled.
///
/// # Layout
///
/// ```text
/// stride = ceil(width / 8)   bytes per row
/// data.len() == stride * height
/// ```
///
/// Pixel (x, y) is bit `(7 - x % 8)` of byte `data[y * stride + x / 8]`.
#[derive(Clone)]
pub struct DecodedImage {
    /// Image width in pixels.
    pub width: u16,
    /// Image height in pixels.
    pub height: u16,
    /// Packed pixel data (`stride * height` bytes; 1-bit or 2-bit MSB-first).
    pub data: Vec<u8>,
    /// Bytes per row (`ceil(width / 8)` for 1-bpp, `ceil(width / 4)` for 2-bpp).
    pub stride: usize,
    /// `true` when `data` holds 2-bpp 4-level grayscale (`0=white..3=black`).
    pub is_2bpp: bool,
}

impl core::fmt::Debug for DecodedImage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DecodedImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("is_2bpp", &self.is_2bpp)
            .field("data_len", &self.data.len())
            .finish()
    }
}
