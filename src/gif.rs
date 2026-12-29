//! First-frame GIF87a/GIF89a decoder for book illustrations.
//!
//! LZW uses a fixed 4096-entry dictionary. Pixels go directly into a
//! fitted 1-bit bitmap; no full-size colour framebuffer is allocated.
//! Local palettes, transparency, interlacing, and streamed ZIP entries
//! are supported. Animated GIFs display their first image.

use alloc::vec::Vec;

use crate::DecodedImage;
use crate::png::{DeflateSource, ReadExact};

const MAX_PIXELS: usize = 4 * 1024 * 1024;
const DICTIONARY_SIZE: usize = 4096;
const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

fn byte(source: &mut impl ReadExact) -> Result<u8, &'static str> {
    let mut value = [0];
    source.read_exact(&mut value)?;
    Ok(value[0])
}

fn allocated<T: Clone>(len: usize, value: T) -> Result<Vec<T>, &'static str> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| "gif: out of memory")?;
    buffer.resize(len, value);
    Ok(buffer)
}

struct SliceSource<'a>(&'a [u8]);

impl ReadExact for SliceSource<'_> {
    fn read_exact(&mut self, output: &mut [u8]) -> Result<(), &'static str> {
        let bytes = self.0.get(..output.len()).ok_or("gif: truncated image")?;
        output.copy_from_slice(bytes);
        self.0 = &self.0[output.len()..];
        Ok(())
    }
}

struct BufferedSource<F> {
    read: F,
    offset: u32,
    end: u32,
    buffer: [u8; 512],
    position: usize,
    length: usize,
}

impl<F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>> ReadExact for BufferedSource<F> {
    fn read_exact(&mut self, output: &mut [u8]) -> Result<(), &'static str> {
        let mut written = 0;
        while written < output.len() {
            if self.position == self.length {
                let want = self.buffer.len().min((self.end - self.offset) as usize);
                if want == 0 {
                    return Err("gif: truncated stored image");
                }
                self.length = (self.read)(self.offset, &mut self.buffer[..want])?;
                if self.length == 0 || self.length > want {
                    return Err("gif: invalid source read");
                }
                self.offset += self.length as u32;
                self.position = 0;
            }
            let count = (self.length - self.position).min(output.len() - written);
            output[written..written + count]
                .copy_from_slice(&self.buffer[self.position..self.position + count]);
            self.position += count;
            written += count;
        }
        Ok(())
    }
}

/// Read logical canvas dimensions without allocating or decoding pixels.
pub fn peek_gif_dimensions(data: &[u8]) -> Result<(u16, u16), &'static str> {
    if data.len() < 10 || (&data[..6] != b"GIF87a" && &data[..6] != b"GIF89a") {
        return Err("gif: invalid header");
    }
    let width = u16::from_le_bytes([data[6], data[7]]);
    let height = u16::from_le_bytes([data[8], data[9]]);
    if width == 0 || height == 0 {
        return Err("gif: zero dimensions");
    }
    Ok((width, height))
}

fn palette(source: &mut impl ReadExact, packed: u8) -> Result<([u8; 256], usize), &'static str> {
    let count = 1usize << ((packed & 7) + 1);
    let mut grey = [255; 256];
    for slot in &mut grey[..count] {
        let mut rgb = [0; 3];
        source.read_exact(&mut rgb)?;
        *slot = ((rgb[0] as u32 * 299 + rgb[1] as u32 * 587 + rgb[2] as u32 * 114) / 1000) as u8;
    }
    Ok((grey, count))
}

fn skip_blocks(source: &mut impl ReadExact) -> Result<(), &'static str> {
    loop {
        let count = byte(source)? as usize;
        if count == 0 {
            return Ok(());
        }
        source.skip(count)?;
    }
}

struct Codes<'a, R> {
    source: &'a mut R,
    block_left: u8,
    bits: u32,
    bit_count: u8,
}

impl<R: ReadExact> Codes<'_, R> {
    fn next(&mut self, width: u8) -> Result<u16, &'static str> {
        while self.bit_count < width {
            if self.block_left == 0 {
                self.block_left = byte(self.source)?;
                if self.block_left == 0 {
                    return Err("gif: missing LZW end code");
                }
            }
            self.bits |= (byte(self.source)? as u32) << self.bit_count;
            self.bit_count += 8;
            self.block_left -= 1;
        }
        let code = (self.bits & ((1 << width) - 1)) as u16;
        self.bits >>= width;
        self.bit_count -= width;
        Ok(code)
    }
}

fn interlaced_row(mut row: usize, height: usize) -> usize {
    for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
        let rows = height.saturating_sub(start).div_ceil(step);
        if row < rows {
            return start + row * step;
        }
        row -= rows;
    }
    height
}

fn decode(
    source: &mut impl ReadExact,
    max_w: u16,
    max_h: u16,
    use_2bpp: bool,
) -> Result<DecodedImage, &'static str> {
    if max_w == 0 || max_h == 0 {
        return Err("gif: zero fit bounds");
    }
    let mut header = [0; 13];
    source.read_exact(&mut header)?;
    let (canvas_w, canvas_h) = peek_gif_dimensions(&header)?;
    if canvas_w as usize * canvas_h as usize > MAX_PIXELS {
        return Err("gif: image exceeds pixel limit");
    }
    let (global, global_count) = if header[10] & 0x80 != 0 {
        palette(source, header[10])?
    } else {
        ([255; 256], 0)
    };
    let mut transparent = None;
    let descriptor = loop {
        match byte(source)? {
            0x2c => {
                let mut descriptor = [0; 9];
                source.read_exact(&mut descriptor)?;
                break descriptor;
            }
            0x21 => {
                if byte(source)? == 0xf9 {
                    if byte(source)? != 4 {
                        return Err("gif: invalid graphic control");
                    }
                    let mut control = [0; 4];
                    source.read_exact(&mut control)?;
                    transparent = (control[0] & 1 != 0).then_some(control[3]);
                    if byte(source)? != 0 {
                        return Err("gif: invalid graphic control terminator");
                    }
                } else {
                    skip_blocks(source)?;
                }
            }
            0x3b => return Err("gif: no image"),
            _ => return Err("gif: invalid block"),
        }
    };
    let left = u16::from_le_bytes([descriptor[0], descriptor[1]]) as usize;
    let top = u16::from_le_bytes([descriptor[2], descriptor[3]]) as usize;
    let frame_w = u16::from_le_bytes([descriptor[4], descriptor[5]]) as usize;
    let frame_h = u16::from_le_bytes([descriptor[6], descriptor[7]]) as usize;
    let pixels = frame_w * frame_h;
    if pixels == 0 || pixels > MAX_PIXELS {
        return Err("gif: invalid frame dimensions");
    }
    let interlaced = descriptor[8] & 0x40 != 0;
    let (grey, palette_count) = if descriptor[8] & 0x80 != 0 {
        palette(source, descriptor[8])?
    } else {
        (global, global_count)
    };
    if palette_count == 0 {
        return Err("gif: missing palette");
    }
    let scale = canvas_w
        .div_ceil(max_w)
        .max(canvas_h.div_ceil(max_h))
        .max(1) as usize;
    let width = (canvas_w as usize / scale).max(1);
    let height = (canvas_h as usize / scale).max(1);
    let stride = if use_2bpp {
        width.div_ceil(4)
    } else {
        width.div_ceil(8)
    };
    let mut output = allocated(stride * height, 0u8)?;
    let min_bits = byte(source)?;
    if !(2..=8).contains(&min_bits) {
        return Err("gif: invalid LZW minimum size");
    }
    let clear = 1u16 << min_bits;
    let end = clear + 1;
    let mut next = end + 1;
    let mut code_width = min_bits + 1;
    let mut prefixes = allocated(DICTIONARY_SIZE, 0u16)?;
    let mut suffixes = allocated(DICTIONARY_SIZE, 0u8)?;
    let mut stack = allocated(DICTIONARY_SIZE + 1, 0u8)?;
    let mut codes = Codes {
        source,
        block_left: 0,
        bits: 0,
        bit_count: 0,
    };
    let mut old = None;
    let mut first = 0;
    let mut position = 0usize;
    loop {
        let code = codes.next(code_width)?;
        if code == clear {
            next = end + 1;
            code_width = min_bits + 1;
            old = None;
            continue;
        }
        if code == end {
            if position != pixels {
                return Err("gif: incomplete frame");
            }
            break;
        }
        if code > next || code as usize >= DICTIONARY_SIZE || (old.is_none() && code >= clear) {
            return Err("gif: invalid LZW code");
        }
        let mut current = code;
        let mut count = 0;
        if code == next {
            stack[count] = first;
            count += 1;
            current = old.ok_or("gif: missing LZW prefix")?;
        }
        while current >= clear {
            if current >= next || count >= DICTIONARY_SIZE {
                return Err("gif: invalid LZW prefix");
            }
            stack[count] = suffixes[current as usize];
            count += 1;
            current = prefixes[current as usize];
        }
        first = current as u8;
        stack[count] = first;
        count += 1;
        while count > 0 {
            count -= 1;
            let index = stack[count];
            if position >= pixels {
                return Err("gif: frame exceeds dimensions");
            }
            let row = position / frame_w;
            let x = left + position % frame_w;
            let y = top
                + if interlaced {
                    interlaced_row(row, frame_h)
                } else {
                    row
                };
            position += 1;
            if Some(index) == transparent {
                continue;
            }
            if index as usize >= palette_count {
                return Err("gif: invalid palette index");
            }
            if x.is_multiple_of(scale)
                && y.is_multiple_of(scale)
                && x / scale < width
                && y / scale < height
            {
                let ox = x / scale;
                let oy = y / scale;
                if use_2bpp {
                    let bayer = BAYER[oy & 3][ox & 3] as i16 - 8;
                    let dark = (crate::luma_to_darkness(grey[index as usize]) + bayer * 3)
                        .clamp(0, 255);
                    let (level, _) = crate::quantize_4gray(dark);
                    if level != 0 {
                        let shift = 6 - ((ox & 3) * 2);
                        output[oy * stride + (ox >> 2)] |= level << shift;
                    }
                } else if (grey[index as usize] as u16) < BAYER[oy & 3][ox & 3] as u16 * 16 + 8 {
                    output[oy * stride + ox / 8] |= 1 << (7 - ox % 8);
                }
            }
        }
        if let Some(previous) = old
            && (next as usize) < DICTIONARY_SIZE
        {
            prefixes[next as usize] = previous;
            suffixes[next as usize] = first;
            next += 1;
            if next == 1 << code_width && code_width < 12 {
                code_width += 1;
            }
        }
        old = Some(code);
    }
    Ok(DecodedImage {
        width: width as u16,
        height: height as u16,
        data: output,
        stride,
        is_2bpp: use_2bpp,
    })
}

/// Decode the first GIF image to a fitted, ordered-dithered 1-bit bitmap.
pub fn decode_gif_fit(data: &[u8], max_w: u16, max_h: u16) -> Result<DecodedImage, &'static str> {
    decode(&mut SliceSource(data), max_w, max_h, false)
}

/// Decode the first GIF image directly to a calibrated 2-bpp 4-gray bitmap.
pub fn decode_gif_fit_2bpp(
    data: &[u8],
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str> {
    decode(&mut SliceSource(data), max_w, max_h, true)
}

fn decode_gif_sd_mode<F>(
    read: F,
    offset: u32,
    size: u32,
    max_w: u16,
    max_h: u16,
    use_2bpp: bool,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    let end = offset
        .checked_add(size)
        .ok_or("gif: source range overflow")?;
    decode(
        &mut BufferedSource {
            read,
            offset,
            end,
            buffer: [0; 512],
            position: 0,
            length: 0,
        },
        max_w,
        max_h,
        use_2bpp,
    )
}

/// Decode a stored ZIP image using buffered, bounded-memory reads.
pub fn decode_gif_sd<F>(
    read: F,
    offset: u32,
    size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_gif_sd_mode(read, offset, size, max_w, max_h, false)
}

/// Decode a stored ZIP GIF directly into a calibrated 2-bpp 4-gray bitmap.
pub fn decode_gif_sd_2bpp<F>(
    read: F,
    offset: u32,
    size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    decode_gif_sd_mode(read, offset, size, max_w, max_h, true)
}

/// Decode a DEFLATE-compressed ZIP image without extracting its full data.
pub fn decode_gif_deflate_sd<F>(
    read: F,
    offset: u32,
    compressed_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    if max_w == 0 || max_h == 0 {
        return Err("gif: zero fit bounds");
    }
    decode(
        &mut DeflateSource::new(read, offset, compressed_size)?,
        max_w,
        max_h,
        false,
    )
}

/// Decode a DEFLATE-compressed ZIP GIF directly into a calibrated 2-bpp 4-gray bitmap.
pub fn decode_gif_deflate_sd_2bpp<F>(
    read: F,
    offset: u32,
    compressed_size: u32,
    max_w: u16,
    max_h: u16,
) -> Result<DecodedImage, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, &'static str>,
{
    if max_w == 0 || max_h == 0 {
        return Err("gif: zero fit bounds");
    }
    decode(
        &mut DeflateSource::new(read, offset, compressed_size)?,
        max_w,
        max_h,
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn gif_2bpp_produces_packed_4gray_levels() {
        // 4-color palette: black (0), dark gray (70), light gray (150), white (255)
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&4u16.to_le_bytes());
        gif.extend_from_slice(&1u16.to_le_bytes());
        gif.extend_from_slice(&[0x81, 0, 0]); // global 4-entry palette
        gif.extend_from_slice(&[0, 0, 0, 70, 70, 70, 150, 150, 150, 255, 255, 255]);
        gif.push(0x2c);
        gif.extend_from_slice(&0u16.to_le_bytes());
        gif.extend_from_slice(&0u16.to_le_bytes());
        gif.extend_from_slice(&4u16.to_le_bytes());
        gif.extend_from_slice(&1u16.to_le_bytes());
        gif.push(0);
        gif.push(2); // min code size 2 -> clear=4, end=5
        // Pack LZW codes LSB-first: clear(4), 0, 1 (3-bit), 2 (3-bit -> width=4), 3 (4-bit), end(5) (4-bit)
        let mut bits: u32 = 0;
        let mut n = 0;
        for (code, w) in [(4u32, 3), (0, 3), (1, 3), (2, 3), (3, 4), (5, 4)] {
            bits |= code << n;
            n += w;
        }
        let bytes = bits.to_le_bytes();
        let len = (n + 7) / 8;
        gif.push(len as u8);
        gif.extend_from_slice(&bytes[..len]);
        gif.push(0);
        gif.push(0x3b);

        let img = decode_gif_fit_2bpp(&gif, 10, 10).unwrap();
        assert!(img.is_2bpp);
        assert_eq!((img.width, img.height, img.stride), (4, 1, 1));
        let p0 = (img.data[0] >> 6) & 3;
        let p3 = img.data[0] & 3;
        assert_eq!(p0, 3); // black
        assert_eq!(p3, 0); // white
    }

    fn fixture(w: u16, h: u16, interlaced: bool, transparent: bool, indices: &[u8]) -> Vec<u8> {
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&w.to_le_bytes());
        gif.extend_from_slice(&h.to_le_bytes());
        gif.extend_from_slice(&[0x80, 0, 0, 0, 0, 0, 255, 255, 255]);
        if transparent {
            gif.extend_from_slice(&[0x21, 0xf9, 4, 1, 0, 0, 1, 0]);
        }
        gif.extend_from_slice(&[0x2c, 0, 0, 0, 0]);
        gif.extend_from_slice(&w.to_le_bytes());
        gif.extend_from_slice(&h.to_le_bytes());
        gif.push(if interlaced { 0x40 } else { 0 });
        gif.push(2);
        let mut bits = 0u32;
        let mut count = 0;
        let mut encoded = Vec::new();
        let mut append = |code: u16, width: u8| {
            bits |= (code as u32) << count;
            count += width;
            while count >= 8 {
                encoded.push(bits as u8);
                bits >>= 8;
                count -= 8;
            }
        };
        append(4, 3);
        let mut width = 3;
        let mut next = 6;
        for (i, &index) in indices.iter().enumerate() {
            append(index as u16, width);
            if i > 0 && next < 4096 {
                next += 1;
                if next == 1 << width && width < 12 {
                    width += 1;
                }
            }
        }
        append(5, width);
        if count > 0 {
            encoded.push(bits as u8);
        }
        for chunk in encoded.chunks(255) {
            gif.push(chunk.len() as u8);
            gif.extend_from_slice(chunk);
        }
        gif.extend_from_slice(&[0, 0x3b]);
        gif
    }

    #[test]
    fn interlaced_transparency_preserves_row_order() {
        let indices = [vec![1; 4], vec![1; 4], vec![1; 4], vec![0; 4], vec![0; 4]].concat();
        let gif = fixture(4, 5, true, true, &indices);
        let image = decode_gif_fit(&gif, 4, 5).unwrap();
        assert_eq!(image.data, [0, 0xf0, 0, 0xf0, 0]);
    }

    #[test]
    fn dictionary_growth_subblocks_and_fit_bounds() {
        let indices: Vec<_> = (0..2048).map(|i| u8::from(i % 4 >= 2)).collect();
        let gif = fixture(64, 32, false, false, &indices);
        let image = decode_gif_fit(&gif, 32, 16).unwrap();
        assert_eq!((image.width, image.height, image.stride), (32, 16, 4));
        assert!(image.data.iter().all(|&byte| byte == 0xaa));
    }

    #[test]
    fn lzw_repeated_prefix_and_truncated_frames() {
        let mut gif = fixture(3, 1, false, false, &[0, 0, 0]);
        let blocks = gif.len() - 5;
        gif.truncate(blocks);
        gif.extend_from_slice(&[2, 0x84, 0x0b, 0, 0x3b]);
        assert_eq!(decode_gif_fit(&gif, 3, 1).unwrap().data, [0xe0]);
        assert!(decode_gif_fit(&gif[..gif.len() - 3], 3, 1).is_err());
        assert!(decode_gif_fit(&gif, 0, 1).is_err());
    }

    #[test]
    fn stored_and_deflated_sources_match_memory_with_short_reads() {
        let gif = fixture(16, 16, false, false, &vec![0; 256]);
        let expected = decode_gif_fit(&gif, 16, 16).unwrap();
        let read = |data: &[u8], off: u32, buf: &mut [u8]| {
            let n = buf
                .len()
                .min(3)
                .min(data.len().saturating_sub(off as usize));
            buf[..n].copy_from_slice(&data[off as usize..off as usize + n]);
            Ok(n)
        };
        let stored =
            decode_gif_sd(|off, buf| read(&gif, off, buf), 0, gif.len() as u32, 16, 16).unwrap();
        assert_eq!(stored.data, expected.data);
        assert_eq!(
            crate::detect_image_format_sd(
                |off, buf| read(&gif, off, buf),
                0,
                gif.len() as u32,
                false
            ),
            Ok(crate::ImageFormat::Gif),
        );
        let compressed = miniz_oxide::deflate::compress_to_vec(&gif, 6);
        let deflated = decode_gif_deflate_sd(
            |off, buf| read(&compressed, off, buf),
            0,
            compressed.len() as u32,
            16,
            16,
        )
        .unwrap();
        assert_eq!(deflated.data, expected.data);
        assert_eq!(
            crate::detect_image_format_sd(
                |off, buf| read(&compressed, off, buf),
                0,
                compressed.len() as u32,
                true,
            ),
            Ok(crate::ImageFormat::Gif),
        );
    }
}
