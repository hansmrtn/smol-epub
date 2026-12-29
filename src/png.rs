//! Minimal PNG decoder producing 1-bit Floyd–Steinberg dithered bitmaps.
//!
//! Streams row-by-row through `miniz_oxide`; peak RAM ≈ 90 KB
//! (32 KB dictionary + 11 KB decompressor + output bitmap).
//!
//! Supported colour types: greyscale, RGB, palette, grey+alpha, RGBA.
//! Interlaced (Adam7) images are rejected (rare in EPUB content and
//! would double code complexity).
//!
//! Output is packed 1-bit MSB-first, row-major — see [`DecodedImage`](crate::DecodedImage).

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::DecodedImage;

// PNG constants

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

const CHUNK_IHDR: [u8; 4] = *b"IHDR";
const CHUNK_PLTE: [u8; 4] = *b"PLTE";
const CHUNK_IDAT: [u8; 4] = *b"IDAT";
const CHUNK_IEND: [u8; 4] = *b"IEND";

const COLOR_GREYSCALE: u8 = 0;
const COLOR_RGB: u8 = 2;
const COLOR_PALETTE: u8 = 3;
const COLOR_GREY_ALPHA: u8 = 4;
const COLOR_RGBA: u8 = 6;

const FILTER_NONE: u8 = 0;
const FILTER_SUB: u8 = 1;
const FILTER_UP: u8 = 2;
const FILTER_AVERAGE: u8 = 3;
const FILTER_PAETH: u8 = 4;

// max total pixels we are willing to decode (memory guard)
const MAX_PIXELS: u32 = 800 * 800;

// miniz_oxide LZ dictionary size; must be a power of two >= 32768
const DICT_SIZE: usize = 32_768;

/// Backward-compatible alias for [`DecodedImage`](crate::DecodedImage).
pub type PngImage = DecodedImage;

/// Decode a PNG from an in-memory buffer to a 1-bit dithered bitmap.
///
/// The image is integer-downscaled so the result fits within
/// `max_w` × `max_h` pixels.
/// Decode a PNG from an in-memory buffer into a fitted 1-bit monochrome bitmap.
pub fn decode_png_fit(data: &[u8], max_w: u16, max_h: u16) -> Result<DecodedImage, &'static str> {
    decode_png_fit_mode(data, max_w, max_h, false)
}

/// Decode a PNG from an in-memory buffer directly into a calibrated 2-bpp 4-gray bitmap.
pub fn decode_png_fit_2bpp(
    data: &[u8],
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str> {
    decode_png_fit_mode(data, max_w, max_h, true)
}

fn decode_png_fit_mode(
    data: &[u8],
    max_w: u16,
    max_h: u16,
    use_2bpp: bool,
) -> Result<DecodedImage, &'static str> {
    validate_max_dimensions(max_w, max_h)?;
    let header = parse_ihdr(data)?;
    let idat = collect_idat(data)?;
    let plte = collect_plte(data)?;

    if header.width.saturating_mul(header.height) > MAX_PIXELS {
        return Err("png: image exceeds pixel limit");
    }

    // integer down-scale factor (1 = no scaling)
    let scale = {
        let sw = header
            .width
            .checked_add(max_w as u32 - 1)
            .ok_or("png: scale arithmetic overflow")?
            / max_w as u32;
        let sh = header
            .height
            .checked_add(max_h as u32 - 1)
            .ok_or("png: scale arithmetic overflow")?
            / max_h as u32;
        usize::try_from(sw.max(sh).max(1)).map_err(|_| "png: scale does not fit target")?
    };

    let src_w = usize::try_from(header.width).map_err(|_| "png: width does not fit target")?;
    let src_h = usize::try_from(header.height).map_err(|_| "png: height does not fit target")?;
    let out_w = (src_w / scale).max(1);
    let out_h = (src_h / scale).max(1);
    let out_w_u16 = u16::try_from(out_w).map_err(|_| "png: output width exceeds u16")?;
    let out_stride = if use_2bpp {
        out_w.checked_add(3).ok_or("png: output stride overflow")? / 4
    } else {
        out_w.checked_add(7).ok_or("png: output stride overflow")? / 8
    };

    // palette -> greyscale LUT (only used for colour type 3)
    let palette_grey = build_palette_lut(header.color_type, &plte)?;

    let scanline_bytes = header.scanline_bytes()?;
    let bpp = header.bytes_per_pixel();
    // allocate working buffers

    let output_len = out_stride
        .checked_mul(out_h)
        .ok_or("png: output size overflow")?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_len)
        .map_err(|_| "png: OOM for output bitmap")?;
    output.resize(output_len, 0u8);

    let mut prev_row = Vec::new();
    prev_row
        .try_reserve_exact(scanline_bytes)
        .map_err(|_| "png: OOM for row buffer")?;
    prev_row.resize(scanline_bytes, 0u8);
    let mut curr_row = Vec::new();
    curr_row
        .try_reserve_exact(scanline_bytes)
        .map_err(|_| "png: OOM for row buffer")?;
    curr_row.resize(scanline_bytes, 0u8);

    // Floyd-Steinberg error buffers (+2 for left/right sentinels)
    let err_len = out_w
        .checked_add(2)
        .ok_or("png: dither buffer size overflow")?;
    let mut err_cur = Vec::new();
    err_cur
        .try_reserve_exact(err_len)
        .map_err(|_| "png: OOM for dither")?;
    err_cur.resize(err_len, 0i16);
    let mut err_nxt = Vec::new();
    err_nxt
        .try_reserve_exact(err_len)
        .map_err(|_| "png: OOM for dither")?;
    err_nxt.resize(err_len, 0i16);

    // streaming scanline accumulator: 1 filter byte + scanline_bytes
    let row_total = scanline_bytes
        .checked_add(1)
        .ok_or("png: scanline buffer size overflow")?;
    let mut row_buf = Vec::new();
    row_buf
        .try_reserve_exact(row_total)
        .map_err(|_| "png: OOM for scanline buffer")?;
    row_buf.resize(row_total, 0u8);
    let mut row_pos: usize = 0;

    // streaming decompressor (~11KB heap-allocated)

    let decomp_layout = core::alloc::Layout::new::<miniz_oxide::inflate::core::DecompressorOxide>();
    let decomp_ptr = unsafe { alloc::alloc::alloc_zeroed(decomp_layout) };
    if decomp_ptr.is_null() {
        return Err("png: OOM for decompressor");
    }
    let mut decomp =
        unsafe { Box::from_raw(decomp_ptr as *mut miniz_oxide::inflate::core::DecompressorOxide) };

    // 32KB circular dictionary for wrapping-mode inflate
    let mut dict = Vec::new();
    dict.try_reserve_exact(DICT_SIZE)
        .map_err(|_| "png: OOM for dictionary")?;
    dict.resize(DICT_SIZE, 0u8);

    let mut in_pos: usize = 0;
    let mut dict_pos: usize = 0; // cumulative output pos
    let mut src_y: usize = 0; // source row counter
    let mut out_y: usize = 0; // output row counter

    loop {
        let has_more = in_pos < idat.len();

        let flags = miniz_oxide::inflate::core::inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER
            | if has_more {
                miniz_oxide::inflate::core::inflate_flags::TINFL_FLAG_HAS_MORE_INPUT
            } else {
                0
            };

        let write_pos = dict_pos & (DICT_SIZE - 1);
        let (status, consumed, produced) = miniz_oxide::inflate::core::decompress(
            &mut decomp,
            &idat[in_pos..],
            &mut dict,
            write_pos,
            flags,
        );

        if consumed > idat.len().saturating_sub(in_pos) {
            return Err("png: decompressor consumed too much input");
        }
        in_pos = in_pos
            .checked_add(consumed)
            .ok_or("png: input position overflow")?;

        // feed decompressed bytes into the scanline accumulator
        for i in 0..produced {
            let dict_idx = write_pos
                .checked_add(i)
                .ok_or("png: dictionary position overflow")?
                & (DICT_SIZE - 1);
            if row_pos >= row_total {
                return Err("png: scanline accumulator overflow");
            }
            row_buf[row_pos] = dict[dict_idx];
            row_pos += 1;

            if row_pos == row_total {
                let filter = row_buf[0];
                curr_row.copy_from_slice(&row_buf[1..]);

                unfilter_row(filter, &mut curr_row, &prev_row, bpp);

                // only dither + output rows that map to an output pixel row
                if src_y.is_multiple_of(scale) && out_y < out_h {
                    dither_row(
                        &curr_row,
                        &header,
                        &palette_grey,
                        scale,
                        out_w,
                        out_y,
                        use_2bpp,
                        &mut err_cur,
                        &mut err_nxt,
                        &mut output[out_y * out_stride..(out_y + 1) * out_stride],
                    )?;
                    out_y = out_y
                        .checked_add(1)
                        .ok_or("png: output row counter overflow")?;

                    // swap error-diffusion buffers
                    core::mem::swap(&mut err_cur, &mut err_nxt);
                    err_nxt.fill(0);
                }

                core::mem::swap(&mut prev_row, &mut curr_row);
                curr_row.fill(0);
                row_pos = 0;
                src_y = src_y
                    .checked_add(1)
                    .ok_or("png: source row counter overflow")?;
            }
        }

        dict_pos = dict_pos
            .checked_add(produced)
            .ok_or("png: dictionary position overflow")?;

        match status {
            miniz_oxide::inflate::TINFLStatus::Done => break,
            miniz_oxide::inflate::TINFLStatus::NeedsMoreInput => {
                if !has_more {
                    return Err("png: truncated IDAT stream");
                }
                if consumed == 0 && produced == 0 {
                    return Err("png: IDAT decompression stuck");
                }
            }
            miniz_oxide::inflate::TINFLStatus::HasMoreOutput => {
                // dictionary full; circular buffer recycles automatically
                if produced == 0 && consumed == 0 {
                    return Err("png: decompression stalled (output)");
                }
            }
            _ => return Err("png: IDAT decompression error"),
        }
    }

    if src_y != src_h || row_pos != 0 {
        return Err("png: truncated or oversized scanline data");
    }

    Ok(DecodedImage {
        width: out_w_u16,
        height: u16::try_from(out_y).map_err(|_| "png: output height exceeds u16")?,
        data: output,
        stride: out_stride,
        is_2bpp: use_2bpp,
    })
}

// ── streaming PNG decoders ──────────────────────────────────────────
// Decode PNG images from ZIP entries without extracting to a contiguous
// buffer; IDAT data is fed directly into zlib row-by-row.

/// Read-chunk size used by the streaming decoders (bytes).
const STREAMING_READ_BUF: usize = 4096;

/// DEFLATE sliding-window for outer ZIP decompression (bytes).
const ZIP_DEFLATE_WINDOW: usize = 32_768;

// sequential byte source for streaming PNG decoder
pub(crate) trait ReadExact {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), &'static str>;

    fn skip(&mut self, mut n: usize) -> Result<(), &'static str> {
        let mut trash = [0u8; 64];
        while n > 0 {
            let chunk = n.min(64);
            self.read_exact(&mut trash[..chunk])?;
            n -= chunk;
        }
        Ok(())
    }
}

// reads sequentially from a STORED ZIP entry via a user-supplied closure
struct StoredSource<F> {
    read_fn: F,
    offset: u32,
    end: u32,
}

impl<F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>> ReadExact for StoredSource<F> {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), &'static str> {
        let mut done = 0usize;
        while done < buf.len() {
            if self.offset >= self.end {
                return Err("png: unexpected EOF in stored entry");
            }
            let remaining = usize::try_from(self.end - self.offset)
                .map_err(|_| "png: stored-entry size does not fit target")?;
            let want = (buf.len() - done).min(remaining);
            let n = (self.read_fn)(self.offset, &mut buf[done..done + want])?;
            if n == 0 {
                return Err("png: unexpected EOF in stored entry");
            }
            if n > want {
                return Err("png: read callback returned too many bytes");
            }
            self.offset = self
                .offset
                .checked_add(n as u32)
                .ok_or("png: stored-entry offset overflow")?;
            done += n;
        }
        Ok(())
    }

    fn skip(&mut self, n: usize) -> Result<(), &'static str> {
        let n32 = u32::try_from(n).map_err(|_| "png: skip size overflow")?;
        let new_offset = self
            .offset
            .checked_add(n32)
            .ok_or("png: stored-entry offset overflow")?;
        if new_offset > self.end {
            return Err("png: skip past end of stored entry");
        }
        self.offset = new_offset;
        Ok(())
    }
}

// reads sequentially from a DEFLATE-compressed ZIP entry via a user-supplied closure
pub(crate) struct DeflateSource<F> {
    read_fn: F,
    file_pos: u32,
    comp_left: usize,
    rbuf: Vec<u8>,
    in_avail: usize,
    decomp: Box<miniz_oxide::inflate::core::DecompressorOxide>,
    window: Vec<u8>,
    dict_pos: usize,
    read_pos: usize,
    avail: usize,
    done: bool,
}

impl<F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>> DeflateSource<F> {
    pub(crate) fn new(read_fn: F, data_offset: u32, comp_size: u32) -> Result<Self, &'static str> {
        use miniz_oxide::inflate::core::DecompressorOxide;

        data_offset
            .checked_add(comp_size)
            .ok_or("png: DEFLATE entry range overflow")?;
        let comp_size = usize::try_from(comp_size).map_err(|_| "png: compressed size too large")?;
        let decomp_ptr =
            unsafe { alloc::alloc::alloc_zeroed(core::alloc::Layout::new::<DecompressorOxide>()) };
        if decomp_ptr.is_null() {
            return Err("png: OOM for DEFLATE decompressor");
        }
        let decomp = unsafe { Box::from_raw(decomp_ptr as *mut DecompressorOxide) };

        let mut window = Vec::new();
        window
            .try_reserve_exact(ZIP_DEFLATE_WINDOW)
            .map_err(|_| "png: OOM for DEFLATE window")?;
        window.resize(ZIP_DEFLATE_WINDOW, 0);

        let mut rbuf = Vec::new();
        rbuf.try_reserve_exact(STREAMING_READ_BUF)
            .map_err(|_| "png: OOM for DEFLATE read buffer")?;
        rbuf.resize(STREAMING_READ_BUF, 0);

        Ok(Self {
            read_fn,
            file_pos: data_offset,
            comp_left: comp_size,
            rbuf,
            in_avail: 0,
            decomp,
            window,
            dict_pos: 0,
            read_pos: 0,
            avail: 0,
            done: false,
        })
    }

    fn pump(&mut self) -> Result<(), &'static str> {
        use miniz_oxide::inflate::TINFLStatus;
        use miniz_oxide::inflate::core::{decompress, inflate_flags};

        if self.done {
            return Ok(());
        }

        if self.in_avail < STREAMING_READ_BUF && self.comp_left > 0 {
            let space = STREAMING_READ_BUF - self.in_avail;
            let want = space.min(self.comp_left);
            match (self.read_fn)(
                self.file_pos,
                &mut self.rbuf[self.in_avail..self.in_avail + want],
            ) {
                Ok(n) if n > 0 => {
                    if n > want {
                        return Err("png: read callback returned too many bytes");
                    }
                    self.file_pos = self
                        .file_pos
                        .checked_add(n as u32)
                        .ok_or("png: DEFLATE offset overflow")?;
                    self.comp_left -= n;
                    self.in_avail += n;
                }
                Ok(_) => {
                    self.comp_left = 0;
                }
                Err(_) => return Err("png: read failed during DEFLATE"),
            }
        }

        let flags = if self.comp_left > 0 {
            inflate_flags::TINFL_FLAG_HAS_MORE_INPUT
        } else {
            0
        };

        let write_pos = self.dict_pos & (ZIP_DEFLATE_WINDOW - 1);
        let (status, consumed, produced) = decompress(
            &mut self.decomp,
            &self.rbuf[..self.in_avail],
            &mut self.window,
            write_pos,
            flags,
        );

        if consumed > self.in_avail {
            return Err("png: DEFLATE consumed too much input");
        }
        if produced > self.window.len().saturating_sub(write_pos) {
            return Err("png: DEFLATE output exceeds window");
        }
        if consumed > 0 && consumed < self.in_avail {
            self.rbuf.copy_within(consumed..self.in_avail, 0);
        }
        self.in_avail -= consumed;
        self.dict_pos = self
            .dict_pos
            .checked_add(produced)
            .ok_or("png: DEFLATE output position overflow")?;
        self.avail = self
            .avail
            .checked_add(produced)
            .ok_or("png: DEFLATE output size overflow")?;

        if consumed == 0
            && produced == 0
            && (self.comp_left == 0 || self.in_avail == STREAMING_READ_BUF)
        {
            return Err("png: DEFLATE stream made no progress");
        }

        match status {
            TINFLStatus::Done => {
                self.done = true;
            }
            TINFLStatus::HasMoreOutput | TINFLStatus::NeedsMoreInput => {}
            _ => return Err("png: DEFLATE decompression error"),
        }

        Ok(())
    }
}

impl<F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>> ReadExact for DeflateSource<F> {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), &'static str> {
        let mut total = 0usize;
        while total < buf.len() {
            while self.avail == 0 {
                if self.done {
                    return Err("png: unexpected end of DEFLATE stream");
                }
                self.pump()?;
            }
            let rp = self.read_pos & (ZIP_DEFLATE_WINDOW - 1);
            let contiguous = (ZIP_DEFLATE_WINDOW - rp).min(self.avail);
            let n = contiguous.min(buf.len() - total);
            buf[total..total + n].copy_from_slice(&self.window[rp..rp + n]);
            self.read_pos = self
                .read_pos
                .checked_add(n)
                .ok_or("png: DEFLATE read position overflow")?;
            self.avail -= n;
            total += n;
        }
        Ok(())
    }
}

// decode a PNG from a STORED ZIP entry by streaming from SD
/// Decode a PNG from a **stored** (uncompressed) ZIP entry by streaming
/// reads through `read_fn`.
///
/// `read_fn(offset, buf)` reads bytes at the given absolute offset and
/// returns the number of bytes actually read.
pub fn decode_png_streaming<F>(
    read_fn: F,
    data_offset: u32,
    data_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_png_streaming_mode(read_fn, data_offset, data_size, max_w, max_h, false)
}

fn decode_png_streaming_mode<F>(
    read_fn: F,
    data_offset: u32,
    data_size: u32,
    max_w: u16,
    max_h: u16,
    use_2bpp: bool,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    validate_max_dimensions(max_w, max_h)?;
    let end = data_offset
        .checked_add(data_size)
        .ok_or("png: stored-entry range overflow")?;
    let mut src = StoredSource {
        read_fn,
        offset: data_offset,
        end,
    };
    decode_png_from(&mut src, max_w, max_h, use_2bpp)
}

/// Backward-compatible alias for [`decode_png_streaming`].
pub fn decode_png_sd<F>(
    read_fn: F,
    data_offset: u32,
    data_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_png_streaming_mode(read_fn, data_offset, data_size, max_w, max_h, false)
}

/// Decode a stored ZIP PNG directly into a calibrated 2-bpp 4-gray bitmap.
pub fn decode_png_sd_2bpp<F>(
    read_fn: F,
    data_offset: u32,
    data_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_png_streaming_mode(read_fn, data_offset, data_size, max_w, max_h, true)
}

fn decode_png_deflate_mode<F>(
    read_fn: F,
    data_offset: u32,
    comp_size: u32,
    max_w: u16,
    max_h: u16,
    use_2bpp: bool,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    validate_max_dimensions(max_w, max_h)?;
    let mut src = DeflateSource::new(read_fn, data_offset, comp_size)?;
    decode_png_from(&mut src, max_w, max_h, use_2bpp)
}

/// Decode a PNG from a **DEFLATE-compressed** ZIP entry by streaming
/// reads through `read_fn`.
///
/// Both ZIP decompression and PNG IDAT inflation are streamed
/// concurrently, so the full entry is never held in memory.
pub fn decode_png_deflate_streaming<F>(
    read_fn: F,
    data_offset: u32,
    comp_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_png_deflate_mode(read_fn, data_offset, comp_size, max_w, max_h, false)
}

/// Backward-compatible alias for [`decode_png_deflate_streaming`].
pub fn decode_png_deflate_sd<F>(
    read_fn: F,
    data_offset: u32,
    comp_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_png_deflate_mode(read_fn, data_offset, comp_size, max_w, max_h, false)
}

/// Decode a DEFLATE-compressed ZIP PNG directly into a calibrated 2-bpp 4-gray bitmap.
pub fn decode_png_deflate_sd_2bpp<F>(
    read_fn: F,
    data_offset: u32,
    comp_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_png_deflate_mode(read_fn, data_offset, comp_size, max_w, max_h, true)
}

// ── dimension peek (no decode) ─────────────────────────────────────

/// Read the dimensions of a PNG from an in-memory buffer without decoding.
///
/// Returns `(width, height)` in source pixels.  Zero allocations.
pub fn peek_png_dimensions(data: &[u8]) -> Result<(u32, u32), &'static str> {
    let header = parse_ihdr(data)?;
    Ok((header.width, header.height))
}

/// Read the dimensions of a PNG from a **stored** (uncompressed) ZIP entry
/// by reading 29 bytes via `read_fn`.
///
/// Returns `(width, height)` in source pixels.  Zero heap allocations —
/// only 29 bytes of stack are needed (8-byte signature + 8-byte chunk
/// header + 13-byte IHDR data).
pub fn peek_png_dimensions_streaming<F>(
    mut read_fn: F,
    data_offset: u32,
    data_size: u32,
) -> Result<(u32, u32), &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    if data_size < 29 {
        return Err("png: too few bytes for IHDR");
    }
    data_offset
        .checked_add(data_size)
        .ok_or("png: stored-entry range overflow")?;
    // PNG structure: 8-byte signature, then IHDR chunk:
    //   4-byte length (must be 13) + 4-byte "IHDR" + 13-byte data + 4-byte CRC
    // We need bytes 0..29 to extract width (bytes 16..20) and height (bytes 20..24).
    let mut buf = [0u8; 29];
    let n = read_fn(data_offset, &mut buf)?;
    if n > buf.len() {
        return Err("png: read callback returned too many bytes");
    }
    if n < 29 {
        return Err("png: too few bytes for IHDR");
    }
    if buf[..8] != PNG_SIG {
        return Err("png: invalid signature");
    }
    // chunk header at offset 8: length (4) + type (4)
    let ihdr_len =
        usize::try_from(be_u32(&buf, 8)).map_err(|_| "png: IHDR size does not fit target")?;
    if ihdr_len < 13 || buf[12..16] != CHUNK_IHDR {
        return Err("png: missing or invalid IHDR");
    }
    // IHDR data starts at offset 16
    let width = be_u32(&buf, 16);
    let height = be_u32(&buf, 20);
    if width == 0 || height == 0 {
        return Err("png: zero dimensions");
    }
    Ok((width, height))
}

// ── internal streaming decoder ─────────────────────────────────────

/// Core streaming PNG decoder; generic over byte source.
/// Reads chunks sequentially, feeds IDAT into zlib row-by-row;
/// never holds the full PNG in RAM.
fn decode_png_from<R: ReadExact>(
    src: &mut R,
    max_w: u16,
    max_h: u16,
    use_2bpp: bool,
) -> Result<DecodedImage, &'static str> {
    validate_max_dimensions(max_w, max_h)?;
    // PNG signature
    let mut sig = [0u8; 8];
    src.read_exact(&mut sig)?;
    if sig != PNG_SIG {
        return Err("png: invalid signature");
    }

    // IHDR (must be first chunk)
    let mut chunk_hdr = [0u8; 8]; // 4-byte length + 4-byte type
    src.read_exact(&mut chunk_hdr)?;
    let ihdr_len =
        usize::try_from(be_u32(&chunk_hdr, 0)).map_err(|_| "png: IHDR size does not fit target")?;
    if [chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]] != CHUNK_IHDR || ihdr_len != 13 {
        return Err("png: missing or invalid IHDR");
    }
    let mut ihdr_raw = [0u8; 13];
    src.read_exact(&mut ihdr_raw)?;
    if ihdr_len > 13 {
        src.skip(ihdr_len - 13)?;
    }
    src.skip(4)?; // skip CRC

    let header = PngHeader {
        width: be_u32(&ihdr_raw, 0),
        height: be_u32(&ihdr_raw, 4),
        bit_depth: ihdr_raw[8],
        color_type: ihdr_raw[9],
    };
    if header.width == 0 || header.height == 0 {
        return Err("png: zero dimensions");
    }
    if ihdr_raw[12] != 0 {
        return Err("png: interlaced PNGs not supported");
    }
    match (header.color_type, header.bit_depth) {
        (COLOR_GREYSCALE, 1 | 2 | 4 | 8 | 16) => {}
        (COLOR_RGB, 8 | 16) => {}
        (COLOR_PALETTE, 1 | 2 | 4 | 8) => {}
        (COLOR_GREY_ALPHA, 8 | 16) => {}
        (COLOR_RGBA, 8 | 16) => {}
        _ => return Err("png: unsupported colour type / bit depth"),
    }
    if header.width.saturating_mul(header.height) > MAX_PIXELS {
        return Err("png: image exceeds pixel limit");
    }

    // scan for PLTE, skip to first IDAT
    let mut plte: Option<Vec<u8>> = None;
    let first_idat_len: usize;
    loop {
        src.read_exact(&mut chunk_hdr)?;
        let clen = usize::try_from(be_u32(&chunk_hdr, 0))
            .map_err(|_| "png: chunk size does not fit target")?;
        let ctype = [chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]];
        if ctype == CHUNK_IDAT {
            first_idat_len = clen;
            break;
        } else if ctype == CHUNK_PLTE {
            if clen > 768 || clen % 3 != 0 {
                return Err("png: invalid PLTE");
            }
            let mut p = Vec::new();
            p.try_reserve_exact(clen).map_err(|_| "png: OOM for PLTE")?;
            p.resize(clen, 0);
            src.read_exact(&mut p)?;
            src.skip(4)?; // CRC
            plte = Some(p);
        } else {
            let skip = clen.checked_add(4).ok_or("png: chunk size overflow")?;
            src.skip(skip)?; // skip data + CRC
        }
    }

    let palette_grey = build_palette_lut(header.color_type, &plte)?;
    drop(plte);

    // output dimensions
    let scale = {
        let sw = header
            .width
            .checked_add(max_w as u32 - 1)
            .ok_or("png: scale arithmetic overflow")?
            / max_w as u32;
        let sh = header
            .height
            .checked_add(max_h as u32 - 1)
            .ok_or("png: scale arithmetic overflow")?
            / max_h as u32;
        usize::try_from(sw.max(sh).max(1)).map_err(|_| "png: scale does not fit target")?
    };
    let src_w = usize::try_from(header.width).map_err(|_| "png: width does not fit target")?;
    let src_h = usize::try_from(header.height).map_err(|_| "png: height does not fit target")?;
    let out_w = (src_w / scale).max(1);
    let out_h = (src_h / scale).max(1);
    let out_w_u16 = u16::try_from(out_w).map_err(|_| "png: output width exceeds u16")?;
    let out_stride = if use_2bpp {
        out_w.checked_add(3).ok_or("png: output stride overflow")? / 4
    } else {
        out_w.checked_add(7).ok_or("png: output stride overflow")? / 8
    };
    let scanline_bytes = header.scanline_bytes()?;
    let bpp = header.bytes_per_pixel();
    log::info!(
        "png: streaming {}x{} -> {}x{} (scale {})",
        header.width,
        header.height,
        out_w,
        out_h,
        scale
    );

    // allocate working buffers
    let output_len = out_stride
        .checked_mul(out_h)
        .ok_or("png: output size overflow")?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_len)
        .map_err(|_| "png: OOM for output bitmap")?;
    output.resize(output_len, 0u8);

    let mut prev_row = Vec::new();
    prev_row
        .try_reserve_exact(scanline_bytes)
        .map_err(|_| "png: OOM for row buffer")?;
    prev_row.resize(scanline_bytes, 0u8);
    let mut curr_row = Vec::new();
    curr_row
        .try_reserve_exact(scanline_bytes)
        .map_err(|_| "png: OOM for row buffer")?;
    curr_row.resize(scanline_bytes, 0u8);
    let err_len = out_w
        .checked_add(2)
        .ok_or("png: dither buffer size overflow")?;
    let mut err_cur = Vec::new();
    err_cur
        .try_reserve_exact(err_len)
        .map_err(|_| "png: OOM for dither")?;
    err_cur.resize(err_len, 0i16);
    let mut err_nxt = Vec::new();
    err_nxt
        .try_reserve_exact(err_len)
        .map_err(|_| "png: OOM for dither")?;
    err_nxt.resize(err_len, 0i16);
    let row_total = scanline_bytes
        .checked_add(1)
        .ok_or("png: scanline buffer size overflow")?;
    let mut row_buf = Vec::new();
    row_buf
        .try_reserve_exact(row_total)
        .map_err(|_| "png: OOM for scanline buffer")?;
    row_buf.resize(row_total, 0u8);
    let mut row_pos: usize = 0;

    // streaming zlib decompressor for IDAT data
    let decomp_layout = core::alloc::Layout::new::<miniz_oxide::inflate::core::DecompressorOxide>();
    let decomp_ptr = unsafe { alloc::alloc::alloc_zeroed(decomp_layout) };
    if decomp_ptr.is_null() {
        return Err("png: OOM for decompressor");
    }
    let mut decomp =
        unsafe { Box::from_raw(decomp_ptr as *mut miniz_oxide::inflate::core::DecompressorOxide) };
    let mut dict = Vec::new();
    dict.try_reserve_exact(DICT_SIZE)
        .map_err(|_| "png: OOM for dictionary")?;
    dict.resize(DICT_SIZE, 0u8);
    let mut dict_pos: usize = 0;
    let mut src_y: usize = 0;
    let mut out_y: usize = 0;

    // feed IDAT chunks into zlib row-by-row
    let mut idat_buf = [0u8; STREAMING_READ_BUF];
    let mut in_avail: usize = 0;
    let mut idat_chunk_left = first_idat_len;
    let mut more_idat = true;
    let mut pending_chunk: Option<([u8; 4], usize)> = None;

    loop {
        // top up input buffer from the IDAT stream
        while in_avail < STREAMING_READ_BUF {
            if idat_chunk_left > 0 {
                let space = STREAMING_READ_BUF - in_avail;
                let want = idat_chunk_left.min(space);
                src.read_exact(&mut idat_buf[in_avail..in_avail + want])?;
                in_avail += want;
                idat_chunk_left -= want;
            } else if more_idat {
                src.skip(4)?; // CRC
                src.read_exact(&mut chunk_hdr)?;
                let clen = usize::try_from(be_u32(&chunk_hdr, 0))
                    .map_err(|_| "png: chunk size does not fit target")?;
                let ctype = [chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]];
                if ctype == CHUNK_IDAT {
                    idat_chunk_left = clen;
                } else {
                    more_idat = false;
                    pending_chunk = Some((ctype, clen));
                    break;
                }
            } else {
                break;
            }
        }

        let has_more = idat_chunk_left > 0 || more_idat;
        let flags = miniz_oxide::inflate::core::inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER
            | if has_more {
                miniz_oxide::inflate::core::inflate_flags::TINFL_FLAG_HAS_MORE_INPUT
            } else {
                0
            };

        let write_pos = dict_pos & (DICT_SIZE - 1);
        let (status, consumed, produced) = miniz_oxide::inflate::core::decompress(
            &mut decomp,
            &idat_buf[..in_avail],
            &mut dict,
            write_pos,
            flags,
        );

        if consumed > in_avail {
            return Err("png: decompressor consumed too much input");
        }
        if consumed > 0 && consumed < in_avail {
            idat_buf.copy_within(consumed..in_avail, 0);
        }
        in_avail -= consumed;

        // feed decompressed bytes into the scanline accumulator
        for i in 0..produced {
            let dict_idx = write_pos
                .checked_add(i)
                .ok_or("png: dictionary position overflow")?
                & (DICT_SIZE - 1);
            if row_pos >= row_total {
                return Err("png: scanline accumulator overflow");
            }
            row_buf[row_pos] = dict[dict_idx];
            row_pos += 1;

            if row_pos == row_total {
                let filter = row_buf[0];
                curr_row.copy_from_slice(&row_buf[1..]);

                unfilter_row(filter, &mut curr_row, &prev_row, bpp);

                if src_y.is_multiple_of(scale) && out_y < out_h {
                    dither_row(
                        &curr_row,
                        &header,
                        &palette_grey,
                        scale,
                        out_w,
                        out_y,
                        use_2bpp,
                        &mut err_cur,
                        &mut err_nxt,
                        &mut output[out_y * out_stride..(out_y + 1) * out_stride],
                    )?;
                    out_y = out_y
                        .checked_add(1)
                        .ok_or("png: output row counter overflow")?;
                    core::mem::swap(&mut err_cur, &mut err_nxt);
                    err_nxt.fill(0);
                }

                core::mem::swap(&mut prev_row, &mut curr_row);
                curr_row.fill(0);
                row_pos = 0;
                src_y = src_y
                    .checked_add(1)
                    .ok_or("png: source row counter overflow")?;
            }
        }

        dict_pos = dict_pos
            .checked_add(produced)
            .ok_or("png: dictionary position overflow")?;

        match status {
            miniz_oxide::inflate::TINFLStatus::Done => break,
            miniz_oxide::inflate::TINFLStatus::NeedsMoreInput => {
                if !has_more && in_avail == 0 {
                    return Err("png: truncated IDAT stream");
                }
                if consumed == 0 && produced == 0 && in_avail >= STREAMING_READ_BUF {
                    return Err("png: IDAT decompression stuck");
                }
            }
            miniz_oxide::inflate::TINFLStatus::HasMoreOutput => {
                if produced == 0 && consumed == 0 {
                    return Err("png: decompression stalled (output)");
                }
            }
            _ => return Err("png: IDAT decompression error"),
        }
    }

    if src_y != src_h || row_pos != 0 {
        return Err("png: truncated or oversized scanline data");
    }

    // Consume any compressed bytes that were read ahead, the current IDAT
    // trailer, and all following chunks through IEND.  This keeps streaming
    // parsing from treating a truncated PNG as a successful decode.
    if more_idat {
        if idat_chunk_left > 0 {
            src.skip(idat_chunk_left)?;
        }
        src.skip(4)?; // current IDAT CRC
        loop {
            src.read_exact(&mut chunk_hdr)?;
            let clen = usize::try_from(be_u32(&chunk_hdr, 0))
                .map_err(|_| "png: chunk size does not fit target")?;
            let ctype = [chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]];
            if ctype == CHUNK_IDAT {
                src.skip(clen)?;
                src.skip(4)?;
            } else {
                pending_chunk = Some((ctype, clen));
                break;
            }
        }
    }

    let (mut ctype, mut clen) = pending_chunk.ok_or("png: missing IEND")?;
    loop {
        if ctype == CHUNK_IDAT {
            return Err("png: IDAT follows a non-IDAT chunk");
        }
        src.skip(clen.checked_add(4).ok_or("png: chunk size overflow")?)?;
        if ctype == CHUNK_IEND {
            if clen != 0 {
                return Err("png: invalid IEND");
            }
            break;
        }
        src.read_exact(&mut chunk_hdr)?;
        clen = usize::try_from(be_u32(&chunk_hdr, 0))
            .map_err(|_| "png: chunk size does not fit target")?;
        ctype = [chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]];
    }

    Ok(DecodedImage {
        width: out_w_u16,
        height: u16::try_from(out_y).map_err(|_| "png: output height exceeds u16")?,
        data: output,
        stride: out_stride,
        is_2bpp: use_2bpp,
    })
}

// IHDR / chunk parsing

struct PngHeader {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
}

impl PngHeader {
    // bytes per complete pixel; filter stride for Sub/Paeth; 1 for sub-byte depths
    fn bytes_per_pixel(&self) -> usize {
        let channels: usize = match self.color_type {
            COLOR_GREYSCALE => 1,
            COLOR_RGB => 3,
            COLOR_PALETTE => 1,
            COLOR_GREY_ALPHA => 2,
            COLOR_RGBA => 4,
            _ => 1,
        };
        if self.bit_depth >= 8 {
            channels * (self.bit_depth as usize / 8)
        } else {
            1 // sub-byte packed
        }
    }

    // byte length of one unfiltered row (without the leading filter byte)
    fn scanline_bytes(&self) -> Result<usize, &'static str> {
        let bits_per_pixel: usize = match self.color_type {
            COLOR_GREYSCALE => self.bit_depth as usize,
            COLOR_RGB => 3 * self.bit_depth as usize,
            COLOR_PALETTE => self.bit_depth as usize,
            COLOR_GREY_ALPHA => 2 * self.bit_depth as usize,
            COLOR_RGBA => 4 * self.bit_depth as usize,
            _ => self.bit_depth as usize,
        };
        usize::try_from(self.width)
            .map_err(|_| "png: width does not fit target")?
            .checked_mul(bits_per_pixel)
            .and_then(|bits| bits.checked_add(7))
            .map(|bits| bits / 8)
            .ok_or("png: scanline size overflow")
    }
}

#[inline]
fn validate_max_dimensions(max_w: u16, max_h: u16) -> Result<(), &'static str> {
    if max_w == 0 || max_h == 0 {
        return Err("png: max_w and max_h must be non-zero");
    }
    Ok(())
}

// big-endian u32 (PNG uses network byte order)
#[inline]
fn be_u32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

// iterator over PNG chunks; yields (type, data) pairs
struct ChunkIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ChunkIter<'a> {
    fn new(data: &'a [u8]) -> Result<Self, &'static str> {
        if data.len() < 8 || data[..8] != PNG_SIG {
            return Err("png: invalid signature");
        }

        let mut pos = 8usize;
        let mut saw_iend = false;
        while pos < data.len() {
            if data.len() - pos < 12 {
                return Err("png: truncated chunk header");
            }
            let len = usize::try_from(be_u32(data, pos))
                .map_err(|_| "png: chunk size does not fit target")?;
            let data_start = pos.checked_add(8).ok_or("png: chunk offset overflow")?;
            let data_end = data_start
                .checked_add(len)
                .ok_or("png: chunk size overflow")?;
            let next = data_end.checked_add(4).ok_or("png: chunk size overflow")?;
            if next > data.len() {
                return Err("png: chunk extends past buffer");
            }
            let ctype = &data[pos + 4..pos + 8];
            if saw_iend {
                return Err("png: data follows IEND");
            }
            if ctype == CHUNK_IEND {
                if len != 0 {
                    return Err("png: invalid IEND");
                }
                saw_iend = true;
            }
            pos = next;
        }
        if !saw_iend {
            return Err("png: missing IEND");
        }

        Ok(Self { data, pos: 8 })
    }
}

impl<'a> Iterator for ChunkIter<'a> {
    type Item = ([u8; 4], &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.data.len().saturating_sub(self.pos) < 12 {
            return None;
        }
        let len = usize::try_from(be_u32(self.data, self.pos)).ok()?;
        let data_start = self.pos.checked_add(8)?;
        let data_end = data_start.checked_add(len)?;
        let next = data_end.checked_add(4)?;
        if next > self.data.len() {
            return None;
        }
        let ctype: [u8; 4] = self.data[self.pos + 4..self.pos + 8].try_into().ok()?;
        self.pos = next; // CRC
        Some((ctype, &self.data[data_start..data_end]))
    }
}

fn parse_ihdr(data: &[u8]) -> Result<PngHeader, &'static str> {
    let mut chunks = ChunkIter::new(data)?;
    let (ctype, cdata) = chunks.next().ok_or("png: missing IHDR")?;
    if ctype != CHUNK_IHDR || cdata.len() != 13 {
        return Err("png: invalid IHDR");
    }

    let header = PngHeader {
        width: be_u32(cdata, 0),
        height: be_u32(cdata, 4),
        bit_depth: cdata[8],
        color_type: cdata[9],
    };

    if header.width == 0 || header.height == 0 {
        return Err("png: zero dimensions");
    }
    if cdata[12] != 0 {
        return Err("png: interlaced PNGs not supported");
    }

    match (header.color_type, header.bit_depth) {
        (COLOR_GREYSCALE, 1 | 2 | 4 | 8 | 16) => {}
        (COLOR_RGB, 8 | 16) => {}
        (COLOR_PALETTE, 1 | 2 | 4 | 8) => {}
        (COLOR_GREY_ALPHA, 8 | 16) => {}
        (COLOR_RGBA, 8 | 16) => {}
        _ => return Err("png: unsupported colour type / bit depth"),
    }

    Ok(header)
}

// concatenate all IDAT chunk payloads into a single buffer
fn collect_idat(data: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut total = 0usize;
    for (ctype, cdata) in ChunkIter::new(data)? {
        if ctype == CHUNK_IDAT {
            total = total
                .checked_add(cdata.len())
                .ok_or("png: IDAT size overflow")?;
        }
    }
    if total == 0 {
        return Err("png: no IDAT data");
    }

    let mut idat = Vec::new();
    idat.try_reserve_exact(total)
        .map_err(|_| "png: IDAT too large for memory")?;
    for (ctype, cdata) in ChunkIter::new(data)? {
        if ctype == CHUNK_IDAT {
            idat.extend_from_slice(cdata);
        }
    }
    Ok(idat)
}

// read PLTE chunk if present; up to 768 bytes (256 x RGB)
fn collect_plte(data: &[u8]) -> Result<Option<Vec<u8>>, &'static str> {
    for (ctype, cdata) in ChunkIter::new(data)? {
        if ctype == CHUNK_PLTE {
            if cdata.len() % 3 != 0 || cdata.len() > 768 {
                return Err("png: invalid PLTE");
            }
            let mut plte = Vec::new();
            plte.try_reserve_exact(cdata.len())
                .map_err(|_| "png: OOM for PLTE")?;
            plte.extend_from_slice(cdata);
            return Ok(Some(plte));
        }
    }
    Ok(None)
}

// build a 256-entry greyscale LUT from the palette
fn build_palette_lut(color_type: u8, plte: &Option<Vec<u8>>) -> Result<[u8; 256], &'static str> {
    let mut lut = [0u8; 256];
    if color_type == COLOR_PALETTE {
        let plte_data = plte.as_ref().ok_or("png: palette image without PLTE")?;
        for i in 0..plte_data.len() / 3 {
            let r = plte_data[i * 3] as u16;
            let g = plte_data[i * 3 + 1] as u16;
            let b = plte_data[i * 3 + 2] as u16;
            // BT.601 luma: 0.299R + 0.587G + 0.114B
            lut[i] = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
        }
    }
    Ok(lut)
}

// unfiltering

// reconstruct one scanline in-place given the previous unfiltered row; bpp = byte stride
fn unfilter_row(filter: u8, row: &mut [u8], prev: &[u8], bpp: usize) {
    let len = row.len();
    match filter {
        FILTER_NONE => {}
        FILTER_SUB => {
            for i in bpp..len {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        FILTER_UP => {
            for i in 0..len {
                row[i] = row[i].wrapping_add(prev[i]);
            }
        }
        FILTER_AVERAGE => {
            for i in 0..len {
                let a = if i >= bpp { row[i - bpp] as u16 } else { 0 };
                let b = prev[i] as u16;
                row[i] = row[i].wrapping_add(((a + b) / 2) as u8);
            }
        }
        FILTER_PAETH => {
            for i in 0..len {
                let a = if i >= bpp { row[i - bpp] } else { 0 };
                let b = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                row[i] = row[i].wrapping_add(paeth(a, b, c));
            }
        }
        _ => {} // unknown filter; treat as None (best-effort)
    }
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i16;
    let b = b as i16;
    let c = c as i16;
    let p = a + b - c;
    let pa = (p - a).unsigned_abs();
    let pb = (p - b).unsigned_abs();
    let pc = (p - c).unsigned_abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

// pixel -> greyscale conversion

// sample one pixel from an unfiltered scanline; return 0-255 grey.
// alpha pre-blended against white (e-paper background).
#[inline]
fn pixel_to_grey(
    row: &[u8],
    x: usize,
    hdr: &PngHeader,
    pal: &[u8; 256],
) -> Result<u8, &'static str> {
    match (hdr.color_type, hdr.bit_depth) {
        // greyscale
        (COLOR_GREYSCALE, 8) => row
            .get(x)
            .copied()
            .ok_or("png: greyscale sample outside row"),
        (COLOR_GREYSCALE, 16) => {
            let offset = x
                .checked_mul(2)
                .ok_or("png: greyscale sample offset overflow")?;
            row.get(offset)
                .copied()
                .ok_or("png: greyscale sample outside row") // high byte only
        }
        (COLOR_GREYSCALE, bd) => unpack_sub_byte(row, x, bd),

        // RGB
        (COLOR_RGB, 8) => {
            let offset = x.checked_mul(3).ok_or("png: RGB sample offset overflow")?;
            let end = offset
                .checked_add(3)
                .ok_or("png: RGB sample offset overflow")?;
            let sample = row.get(offset..end).ok_or("png: RGB sample outside row")?;
            Ok(rgb_to_grey(sample[0], sample[1], sample[2]))
        }
        (COLOR_RGB, 16) => {
            let offset = x.checked_mul(6).ok_or("png: RGB sample offset overflow")?;
            let end = offset
                .checked_add(5)
                .ok_or("png: RGB sample offset overflow")?;
            let sample = row.get(offset..=end).ok_or("png: RGB sample outside row")?;
            Ok(rgb_to_grey(sample[0], sample[2], sample[4]))
        }

        // palette
        (COLOR_PALETTE, 8) => {
            let index = row
                .get(x)
                .copied()
                .ok_or("png: palette sample outside row")?;
            Ok(pal[index as usize])
        }
        (COLOR_PALETTE, bd) => {
            let idx = unpack_sub_byte_raw(row, x, bd)?;
            Ok(pal[idx as usize])
        }

        // greyscale + alpha
        (COLOR_GREY_ALPHA, 8) => {
            let offset = x
                .checked_mul(2)
                .ok_or("png: grey-alpha sample offset overflow")?;
            let end = offset
                .checked_add(2)
                .ok_or("png: grey-alpha sample offset overflow")?;
            let sample = row
                .get(offset..end)
                .ok_or("png: grey-alpha sample outside row")?;
            Ok(blend_white(sample[0], sample[1]))
        }
        (COLOR_GREY_ALPHA, 16) => {
            let offset = x
                .checked_mul(4)
                .ok_or("png: grey-alpha sample offset overflow")?;
            let end = offset
                .checked_add(4)
                .ok_or("png: grey-alpha sample offset overflow")?;
            let sample = row
                .get(offset..end)
                .ok_or("png: grey-alpha sample outside row")?;
            Ok(blend_white(sample[0], sample[2]))
        }

        // RGBA
        (COLOR_RGBA, 8) => {
            let offset = x.checked_mul(4).ok_or("png: RGBA sample offset overflow")?;
            let end = offset
                .checked_add(4)
                .ok_or("png: RGBA sample offset overflow")?;
            let sample = row.get(offset..end).ok_or("png: RGBA sample outside row")?;
            let g = rgb_to_grey(sample[0], sample[1], sample[2]);
            Ok(blend_white(g, sample[3]))
        }
        (COLOR_RGBA, 16) => {
            let offset = x.checked_mul(8).ok_or("png: RGBA sample offset overflow")?;
            let end = offset
                .checked_add(8)
                .ok_or("png: RGBA sample offset overflow")?;
            let sample = row.get(offset..end).ok_or("png: RGBA sample outside row")?;
            let g = rgb_to_grey(sample[0], sample[2], sample[4]);
            Ok(blend_white(g, sample[6]))
        }

        _ => Ok(128), // unreachable for validated header
    }
}

// BT.601 luma from 8-bit RGB channels
#[inline]
fn rgb_to_grey(r: u8, g: u8, b: u8) -> u8 {
    ((r as u16 * 77 + g as u16 * 150 + b as u16 * 29) >> 8) as u8
}

// alpha-blend grey against white: out = grey*a/255 + 255*(255-a)/255
#[inline]
fn blend_white(grey: u8, alpha: u8) -> u8 {
    let g = grey as u16;
    let a = alpha as u16;
    ((g * a + 255 * (255 - a)) / 255) as u8
}

// unpack a sub-byte greyscale sample (1/2/4 bit) and scale to 0-255
#[inline]
fn unpack_sub_byte(row: &[u8], x: usize, bit_depth: u8) -> Result<u8, &'static str> {
    let raw = unpack_sub_byte_raw(row, x, bit_depth)?;
    let max = (1u16 << bit_depth) - 1;
    Ok((raw as u16 * 255 / max) as u8)
}

// unpack a sub-byte sample without rescaling (for palette index)
#[inline]
fn unpack_sub_byte_raw(row: &[u8], x: usize, bit_depth: u8) -> Result<u8, &'static str> {
    let bpp = bit_depth as usize;
    let ppb = 8 / bpp; // pixels per byte
    let byte_idx = x / ppb;
    let bit_offset = (ppb - 1 - x % ppb) * bpp;
    let mask = (1u8 << bpp) - 1;
    Ok((row
        .get(byte_idx)
        .copied()
        .ok_or("png: packed sample outside row")?
        >> bit_offset)
        & mask)
}

// Floyd-Steinberg dithering

// dither one source row into 1-bit or 2-bit output; pick every scale-th pixel
#[allow(clippy::too_many_arguments)]
fn dither_row(
    src_row: &[u8],
    hdr: &PngHeader,
    pal: &[u8; 256],
    scale: usize,
    out_w: usize,
    out_y: usize,
    use_2bpp: bool,
    err_cur: &mut [i16],
    err_nxt: &mut [i16],
    out_row: &mut [u8],
) -> Result<(), &'static str> {
    let err_len = out_w
        .checked_add(2)
        .ok_or("png: dither buffer size overflow")?;
    let out_len = if use_2bpp {
        out_w
            .checked_add(3)
            .ok_or("png: dither output size overflow")?
            / 4
    } else {
        out_w
            .checked_add(7)
            .ok_or("png: dither output size overflow")?
            / 8
    };
    if err_cur.len() < err_len || err_nxt.len() < err_len || out_row.len() < out_len {
        return Err("png: dither buffer too short");
    }

    if use_2bpp {
        let rtl = (out_y & 1) == 1;
        for step in 0..out_w {
            let ox = if rtl { out_w - 1 - step } else { step };
            let sx = ox
                .checked_mul(scale)
                .ok_or("png: source pixel offset overflow")?;
            let grey = if scale > 1 {
                let mut sum = 0u32;
                let mut cnt = 0u32;
                for dx in 0..scale {
                    if let Ok(p) = pixel_to_grey(src_row, sx + dx, hdr, pal) {
                        sum += p as u32;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    return Err("png: source pixel out of range");
                }
                (sum / cnt) as u8
            } else {
                pixel_to_grey(src_row, sx, hdr, pal)?
            };
            let dark = crate::luma_to_darkness(grey);
            let val = dark.saturating_add(err_cur[ox + 1]).clamp(0, 255);
            let (level, quant) = crate::quantize_4gray(val);
            let err = (val - quant) * 7 / 8;
            if level != 0 {
                let shift = 6 - ((ox & 3) * 2);
                out_row[ox >> 2] |= level << shift;
            }
            if rtl {
                err_cur[ox] = err_cur[ox].saturating_add(err * 7 / 16);
                err_nxt[ox + 2] = err_nxt[ox + 2].saturating_add(err * 3 / 16);
                err_nxt[ox + 1] = err_nxt[ox + 1].saturating_add(err * 5 / 16);
                err_nxt[ox] = err_nxt[ox].saturating_add(err / 16);
            } else {
                err_cur[ox + 2] = err_cur[ox + 2].saturating_add(err * 7 / 16);
                err_nxt[ox] = err_nxt[ox].saturating_add(err * 3 / 16);
                err_nxt[ox + 1] = err_nxt[ox + 1].saturating_add(err * 5 / 16);
                err_nxt[ox + 2] = err_nxt[ox + 2].saturating_add(err / 16);
            }
        }
        return Ok(());
    }

    for ox in 0..out_w {
        let sx = ox
            .checked_mul(scale)
            .ok_or("png: source pixel offset overflow")?;
        let grey = pixel_to_grey(src_row, sx, hdr, pal)? as i16;
        // add accumulated error (offset by 1 for the left sentinel)
        let val = grey.saturating_add(err_cur[ox + 1]).clamp(0, 255);
        // val < 128 -> black (bit set), else white (bit clear)
        let black = val < 128;
        let quantised = if black { 0i16 } else { 255 };
        let err = val - quantised;

        if black {
            out_row[ox / 8] |= 1 << (7 - (ox & 7));
        }

        // distribute error to neighbours (Floyd-Steinberg weights)
        err_cur[ox + 2] = err_cur[ox + 2].saturating_add(err * 7 / 16); // right
        err_nxt[ox] = err_nxt[ox].saturating_add(err * 3 / 16); // below-left
        err_nxt[ox + 1] = err_nxt[ox + 1].saturating_add(err * 5 / 16); // below
        err_nxt[ox + 2] = err_nxt[ox + 2].saturating_add(err / 16); // below-right
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_fit_bounds_are_rejected_before_parsing() {
        assert_eq!(
            decode_png_fit(&[], 0, 1).unwrap_err(),
            "png: max_w and max_h must be non-zero"
        );
        assert_eq!(
            decode_png_fit(&[], 1, 0).unwrap_err(),
            "png: max_w and max_h must be non-zero"
        );
    }

    #[test]
    fn zero_streaming_bounds_do_not_call_reader() {
        let result = decode_png_streaming(
            |_, _| -> Result<usize, &'static str> {
                panic!("reader called before bounds validation")
            },
            0,
            0,
            0,
            1,
        );
        assert_eq!(result.unwrap_err(), "png: max_w and max_h must be non-zero");
    }

    #[test]
    fn malformed_chunk_is_rejected_during_iterator_creation() {
        let mut data = Vec::from(PNG_SIG);
        data.extend_from_slice(&[0, 0, 0, 1, b'I', b'D', b'A', b'T', 0]);
        assert!(ChunkIter::new(&data).is_err());
        assert_eq!(
            collect_idat(&data).unwrap_err(),
            "png: truncated chunk header"
        );
    }

    #[test]
    fn pixel_sampling_reports_short_rows() {
        let hdr = PngHeader {
            width: 1,
            height: 1,
            bit_depth: 8,
            color_type: COLOR_RGB,
        };
        assert_eq!(
            pixel_to_grey(&[0, 0], 0, &hdr, &[0; 256]).unwrap_err(),
            "png: RGB sample outside row"
        );
    }

    fn minimal_png(include_iend: bool) -> Vec<u8> {
        let mut png = Vec::from(PNG_SIG);
        let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 8, COLOR_GREYSCALE, 0, 0, 0];
        png.extend_from_slice(&(ihdr.len() as u32).to_be_bytes());
        png.extend_from_slice(&CHUNK_IHDR);
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&[0; 4]);

        // zlib stream for one unfiltered grayscale pixel with value zero.
        let idat = [0x78, 0x9C, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01];
        png.extend_from_slice(&(idat.len() as u32).to_be_bytes());
        png.extend_from_slice(&CHUNK_IDAT);
        png.extend_from_slice(&idat);
        png.extend_from_slice(&[0; 4]);

        if include_iend {
            png.extend_from_slice(&0u32.to_be_bytes());
            png.extend_from_slice(&CHUNK_IEND);
            png.extend_from_slice(&[0; 4]);
        }
        png
    }

    #[test]
    fn streaming_decode_requires_iend() {
        let png = minimal_png(true);
        let size = png.len() as u32;
        let image = decode_png_streaming(
            |offset, out| {
                let start = offset as usize;
                let n = out.len().min(png.len().saturating_sub(start));
                out[..n].copy_from_slice(&png[start..start + n]);
                Ok(n)
            },
            0,
            size,
            1,
            1,
        )
        .expect("minimal PNG should decode");
        assert_eq!((image.width, image.height), (1, 1));

        let png = minimal_png(false);
        let size = png.len() as u32;
        let result = decode_png_streaming(
            |offset, out| {
                let start = offset as usize;
                let n = out.len().min(png.len().saturating_sub(start));
                out[..n].copy_from_slice(&png[start..start + n]);
                Ok(n)
            },
            0,
            size,
            1,
            1,
        );
        assert_eq!(result.unwrap_err(), "png: unexpected EOF in stored entry");
    }
}
