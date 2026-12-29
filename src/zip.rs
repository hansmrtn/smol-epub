//! ZIP central-directory parser and streaming entry extraction.
//!
//! [`ZipIndex`] dynamically stores up to [`MAX_ENTRIES`] entries on the heap
//! with `try_reserve` for graceful OOM handling. DEFLATE decompression streams
//! in 4 KB chunks.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

const MAX_ENTRY_SIZE: u32 = 1024 * 1024; // max uncompressed single-shot extract size (OOM guard)

const EOCD_SIG: u32 = 0x0605_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const LOCAL_SIG: u32 = 0x0403_4b50;

/// ZIP compression method: stored (no compression).
pub const METHOD_STORED: u16 = 0;
/// ZIP compression method: DEFLATE.
pub const METHOD_DEFLATE: u16 = 8;

// General-purpose bit flags.
const GPF_ENCRYPTED: u16 = 1 << 0; // traditional encryption
const GPF_DATA_DESCRIPTOR: u16 = 1 << 3; // sizes written after compressed data
const GPF_STRONG_ENCRYPT: u16 = 1 << 6; // AES / strong-encryption extension
const GPF_MASKED_LOCAL: u16 = 1 << 13; // central-directory-only metadata

/// Only reject flags that actually prevent reading the entry (encryption or
/// masked headers). Harmless advisory bits such as bit 1/2 compression hints,
/// bit 3 data descriptors, bit 4 enhanced-deflate (0x0010, common in real-world
/// EPUBs), and bit 11 UTF-8 are accepted.
const GPF_REJECTED: u16 = GPF_ENCRYPTED | GPF_STRONG_ENCRYPT | GPF_MASKED_LOCAL;
const LOCAL_GPF_REJECTED: u16 = GPF_ENCRYPTED | GPF_STRONG_ENCRYPT | GPF_MASKED_LOCAL;

/// Sentinel value in a 32-bit size/offset field that signals a ZIP64
/// extended-information block (extra field 0x0001).
const ZIP64_SENTINEL: u32 = 0xFFFF_FFFF;

#[inline]
fn le_u16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}

#[inline]
fn le_u32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[inline]
fn le_u64(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        d[o],
        d[o + 1],
        d[o + 2],
        d[o + 3],
        d[o + 4],
        d[o + 5],
        d[o + 6],
        d[o + 7],
    ])
}

/// A single entry in the ZIP central directory.
#[derive(Clone, Copy)]
pub struct ZipEntry {
    /// Byte offset into the name pool where this entry's name starts.
    pub name_start: u32,
    /// Length of the entry name in bytes.
    pub name_len: u16,
    /// Byte offset of the local file header in the ZIP file.
    pub local_offset: u32,
    /// Compressed size in bytes.
    pub comp_size: u32,
    /// Uncompressed size in bytes.
    pub uncomp_size: u32,
    /// Compression method ([`METHOD_STORED`] or [`METHOD_DEFLATE`]).
    pub method: u16,
}

/// Maximum number of entries the [`ZipIndex`] can hold.
pub const MAX_ENTRIES: usize = 4096;

/// In-memory index of a ZIP archive's central directory.
///
/// Entries and entry names are stored in compact heap-allocated `Vec`s so
/// small books use minimal RAM while large omnibus EPUBs (thousands of files)
/// parse cleanly.
pub struct ZipIndex {
    entries: Vec<ZipEntry>,
    names: Vec<u8>,
}

impl Default for ZipIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl ZipIndex {
    /// Create a new, empty index.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            names: Vec::new(),
        }
    }

    /// Remove all entries and free heap buffers.
    pub fn clear(&mut self) {
        self.entries = Vec::new();
        self.names = Vec::new();
    }

    /// Parse the End-of-Central-Directory record from the last bytes of a
    /// ZIP file. Returns `(cd_offset, cd_size)`.
    ///
    /// `tail` should be the final ≤ 65557 bytes of the file (22 bytes is
    /// the minimum for a ZIP with no comment).
    pub fn parse_eocd(tail: &[u8], file_size: u32) -> Result<(u32, u32), &'static str> {
        if tail.len() < 22 {
            return Err("zip: tail too short for EOCD");
        }
        if tail.len() as u64 > file_size as u64 {
            return Err("zip: tail exceeds file size");
        }

        let mut i = tail.len() - 22;
        loop {
            if le_u32(tail, i) == EOCD_SIG {
                break;
            }
            if i == 0 {
                return Err("zip: EOCD signature not found");
            }
            i -= 1;
        }

        // Only single-disk archives are supported.
        if le_u16(tail, i + 4) != 0 || le_u16(tail, i + 6) != 0 {
            return Err("zip: multi-disk archives not supported");
        }
        let entries_on_disk = le_u16(tail, i + 8);
        let total_entries = le_u16(tail, i + 10);
        if entries_on_disk != total_entries {
            return Err("zip: multi-disk archives not supported");
        }
        if total_entries == u16::MAX {
            return Err("zip: ZIP64 archives not supported");
        }

        let comment_len = le_u16(tail, i + 20) as usize;
        let eocd_end = i
            .checked_add(22)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or("zip: EOCD size overflow")?;
        if eocd_end > tail.len() {
            return Err("zip: truncated EOCD comment");
        }

        let cd_size = le_u32(tail, i + 12);
        let cd_offset = le_u32(tail, i + 16);
        if cd_size == ZIP64_SENTINEL || cd_offset == ZIP64_SENTINEL {
            return Err("zip: ZIP64 archives not supported");
        }

        let cd_end = cd_offset
            .checked_add(cd_size)
            .ok_or("zip: EOCD CD range overflows u32")?;

        if cd_end > file_size {
            return Err("zip: CD extends past EOF");
        }

        // The CD must end at or before the EOCD record in the file.
        // eocd_file_pos = file_size - tail.len() + i  (all u64 to avoid underflow).
        let eocd_file_pos = (file_size as u64)
            .saturating_sub(tail.len() as u64)
            .saturating_add(i as u64);
        if cd_end as u64 > eocd_file_pos {
            return Err("zip: CD overlaps EOCD record");
        }

        Ok((cd_offset, cd_size))
    }

    /// Parse a central-directory blob into this index, replacing any
    /// previously stored entries.
    pub fn parse_central_directory(&mut self, cd: &[u8]) -> Result<(), &'static str> {
        self.entries.clear();
        self.names.clear();
        self.names
            .try_reserve(cd.len().min(8192))
            .map_err(|_| "zip: out of memory for entry names")?;

        let mut pos = 0;
        let mut last_skip_err: Option<&'static str> = None;

        while pos < cd.len() {
            if cd.len() - pos < 46 {
                return Err("zip: truncated central-directory entry");
            }
            if le_u32(cd, pos) != CD_SIG {
                return Err("zip: unexpected signature in central directory");
            }

            let flags = le_u16(cd, pos + 8);
            let method = le_u16(cd, pos + 10);
            let mut comp_size = le_u32(cd, pos + 20);
            let mut uncomp_size = le_u32(cd, pos + 24);
            let name_len = le_u16(cd, pos + 28) as usize;
            let extra_len = le_u16(cd, pos + 30) as usize;
            let comment_len = le_u16(cd, pos + 32) as usize;
            let mut local_offset = le_u32(cd, pos + 42);

            let name_start_in_cd = pos.checked_add(46).ok_or("zip: CD offset overflow")?;
            let entry_end = name_start_in_cd
                .checked_add(name_len)
                .and_then(|v| v.checked_add(extra_len))
                .and_then(|v| v.checked_add(comment_len))
                .ok_or("zip: CD entry variable-field length overflows")?;

            if entry_end > cd.len() {
                return Err("zip: CD entry extends past buffer");
            }

            let extra_start = name_start_in_cd + name_len;
            let extra = &cd[extra_start..extra_start + extra_len];
            let entry_name = &cd[name_start_in_cd..name_start_in_cd + name_len];
            pos = entry_end;

            // Skip directory entries (nothing to extract).
            if entry_name.ends_with(b"/") {
                continue;
            }

            // Skip individual encrypted/masked or unsupported-method entries
            // instead of aborting the whole archive (only fail if 0 readable
            // entries remain).
            if flags & GPF_REJECTED != 0 {
                last_skip_err = Some("zip: unsupported entry (encrypted or masked)");
                continue;
            }
            if method != METHOD_STORED && method != METHOD_DEFLATE {
                last_skip_err = Some("zip: unsupported compression method");
                continue;
            }

            // Resolve ZIP64 sentinel fields when they fit in u32 (<4 GB EPUBs).
            if (comp_size == ZIP64_SENTINEL
                || uncomp_size == ZIP64_SENTINEL
                || local_offset == ZIP64_SENTINEL)
                && resolve_zip64_extra(extra, &mut uncomp_size, &mut comp_size, &mut local_offset)
                    .is_err()
            {
                last_skip_err = Some("zip: ZIP64 entries not supported");
                continue;
            }

            if self.entries.len() >= MAX_ENTRIES {
                log::warn!("zip: archive exceeds {} entries; truncating", MAX_ENTRIES);
                break;
            }

            let ns = self.names.len();
            let name_end = ns
                .checked_add(name_len)
                .ok_or("zip: entry name pool overflow")?;
            if name_end > u32::MAX as usize || name_len > u16::MAX as usize {
                return Err("zip: entry name pool overflow");
            }
            self.names
                .try_reserve(name_len)
                .map_err(|_| "zip: out of memory for entry names")?;
            self.entries
                .try_reserve(1)
                .map_err(|_| "zip: out of memory for entries")?;
            self.names.extend_from_slice(entry_name);

            self.entries.push(ZipEntry {
                name_start: ns as u32,
                name_len: name_len as u16,
                local_offset,
                comp_size,
                uncomp_size,
                method,
            });
        }

        if self.entries.is_empty() {
            return Err(last_skip_err.unwrap_or("zip: no entries in CD"));
        }

        Ok(())
    }

    /// Number of entries in the index.
    #[inline]
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// Return a reference to the entry at `idx`. Panics if out of range.
    #[inline]
    pub fn entry(&self, idx: usize) -> &ZipEntry {
        &self.entries[idx]
    }

    /// Return the filename of the entry at `idx` as a `&str`.
    pub fn entry_name(&self, idx: usize) -> &str {
        let e = self.entry(idx);
        let start = e.name_start as usize;
        let end = start + e.name_len as usize;
        core::str::from_utf8(&self.names[start..end]).unwrap_or("")
    }

    /// Find an entry by exact (case-sensitive) name. Returns its index.
    pub fn find(&self, name: &str) -> Option<usize> {
        let name_bytes = name.as_bytes();
        for (i, e) in self.entries.iter().enumerate() {
            let start = e.name_start as usize;
            let end = start + e.name_len as usize;
            if &self.names[start..end] == name_bytes {
                return Some(i);
            }
        }
        None
    }

    /// Find an entry by case-insensitive ASCII name. Returns its index.
    pub fn find_icase(&self, name: &str) -> Option<usize> {
        let target = name.as_bytes();
        for (i, e) in self.entries.iter().enumerate() {
            let start = e.name_start as usize;
            let end = start + e.name_len as usize;
            if self.names[start..end].eq_ignore_ascii_case(target) {
                return Some(i);
            }
        }
        None
    }

    /// Given the first 30+ bytes of a local file header, return the number
    /// of bytes to skip past the header to reach the entry's data.
    pub fn local_header_data_skip(header: &[u8]) -> Result<u32, &'static str> {
        if header.len() < 30 {
            return Err("zip: local header too short");
        }
        if le_u32(header, 0) != LOCAL_SIG {
            return Err("zip: bad local header signature");
        }
        let name_len = le_u16(header, 26) as u32;
        let extra_len = le_u16(header, 28) as u32;
        30u32
            .checked_add(name_len)
            .and_then(|v| v.checked_add(extra_len))
            .ok_or("zip: local header variable-field length overflows")
    }
}

fn resolve_zip64_extra(
    extra: &[u8],
    uncomp_size: &mut u32,
    comp_size: &mut u32,
    local_offset: &mut u32,
) -> Result<(), &'static str> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let kind = le_u16(extra, pos);
        let len = le_u16(extra, pos + 2) as usize;
        let data_start = pos + 4;
        let Some(data_end) = data_start.checked_add(len) else {
            break;
        };
        if data_end > extra.len() {
            break;
        }
        if kind == 0x0001 {
            let mut f = data_start;
            if *uncomp_size == ZIP64_SENTINEL {
                if f + 8 > data_end {
                    return Err("zip: truncated ZIP64 extra");
                }
                let v = le_u64(extra, f);
                *uncomp_size = u32::try_from(v).map_err(|_| "zip: ZIP64 entry > 4GB")?;
                f += 8;
            }
            if *comp_size == ZIP64_SENTINEL {
                if f + 8 > data_end {
                    return Err("zip: truncated ZIP64 extra");
                }
                let v = le_u64(extra, f);
                *comp_size = u32::try_from(v).map_err(|_| "zip: ZIP64 entry > 4GB")?;
                f += 8;
            }
            if *local_offset == ZIP64_SENTINEL {
                if f + 8 > data_end {
                    return Err("zip: truncated ZIP64 extra");
                }
                let v = le_u64(extra, f);
                *local_offset = u32::try_from(v).map_err(|_| "zip: ZIP64 offset > 4GB")?;
            }
            return Ok(());
        }
        pos = data_end;
    }
    Err("zip: missing ZIP64 extra field")
}

// ── entry extraction ────────────────────────────────────────────────

/// Validate a 30-byte local file header against a central-directory entry.
///
/// This additive helper is useful to streaming extraction callers that read
/// local headers themselves. The signature is checked by the caller so the
/// helper can remain focused on metadata consistency.
pub fn validate_local_header(header: &[u8], entry: &ZipEntry) -> Result<(), &'static str> {
    if header.len() < 30 {
        return Err("zip: local header too short");
    }
    if le_u32(header, 0) != LOCAL_SIG {
        return Err("zip: bad local header signature");
    }
    let local_flags = le_u16(header, 6);
    if local_flags & LOCAL_GPF_REJECTED != 0 {
        return Err("zip: local header has unsupported flags");
    }

    let local_method = le_u16(header, 8);
    if local_method != entry.method {
        return Err("zip: local/CD method mismatch");
    }

    let local_name_len = le_u16(header, 26);
    if local_name_len != entry.name_len {
        return Err("zip: local/CD name length mismatch");
    }

    // When the data-descriptor flag is set (or a writer left local sizes zeroed
    // or ZIP64-sentineled), trust the authoritative Central Directory sizes.
    if local_flags & GPF_DATA_DESCRIPTOR == 0 {
        let local_comp = le_u32(header, 18);
        let local_uncomp = le_u32(header, 22);
        if (local_comp != 0 || local_uncomp != 0)
            && local_comp != ZIP64_SENTINEL
            && local_uncomp != ZIP64_SENTINEL
        {
            if local_comp != entry.comp_size {
                return Err("zip: local/CD compressed size mismatch");
            }
            if local_uncomp != entry.uncomp_size {
                return Err("zip: local/CD uncompressed size mismatch");
            }
        }
    }

    Ok(())
}

/// Extract a complete ZIP entry into a heap-allocated `Vec<u8>`.
///
/// Supports both stored and DEFLATE-compressed entries. The `read_fn`
/// closure reads bytes at a given absolute offset.
pub fn extract_entry<E, F>(
    entry: &ZipEntry,
    local_offset: u32,
    mut read_fn: F,
) -> Result<Vec<u8>, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, E>,
{
    let mut header = [0u8; 30];
    read_all(local_offset, &mut header, &mut read_fn)?;

    if le_u32(&header, 0) != LOCAL_SIG {
        return Err("zip: bad local header signature");
    }
    validate_local_header(&header, entry)?;

    let skip = ZipIndex::local_header_data_skip(&header)?;
    let data_offset = local_offset
        .checked_add(skip)
        .ok_or("zip: local header data offset overflows u32")?;
    data_offset
        .checked_add(entry.comp_size)
        .ok_or("zip: entry data range overflows u32")?;

    if entry.uncomp_size > MAX_ENTRY_SIZE {
        return Err("zip: entry too large");
    }
    if entry.method == METHOD_STORED && entry.comp_size != entry.uncomp_size {
        return Err("zip: stored entry size mismatch");
    }

    match entry.method {
        METHOD_STORED => extract_stored(entry, data_offset, &mut read_fn),
        METHOD_DEFLATE => extract_deflate(entry, data_offset, &mut read_fn),
        _ => Err("zip: unsupported compression method"),
    }
}

fn extract_stored<E, F>(
    entry: &ZipEntry,
    data_offset: u32,
    read_fn: &mut F,
) -> Result<Vec<u8>, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, E>,
{
    let size =
        usize::try_from(entry.uncomp_size).map_err(|_| "zip: uncompressed size too large")?;
    log::info!("zip: stored entry ({} bytes)", size);

    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| "zip: chapter too large for memory")?;
    out.resize(size, 0);
    read_all(data_offset, &mut out, read_fn)?;
    Ok(out)
}

const DEFLATE_READ_BUF: usize = 4096;

fn extract_deflate<E, F>(
    entry: &ZipEntry,
    data_offset: u32,
    read_fn: &mut F,
) -> Result<Vec<u8>, &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, E>,
{
    use miniz_oxide::inflate::TINFLStatus;
    use miniz_oxide::inflate::core::DecompressorOxide;
    use miniz_oxide::inflate::core::decompress;
    use miniz_oxide::inflate::core::inflate_flags;

    let comp_size =
        usize::try_from(entry.comp_size).map_err(|_| "zip: compressed size too large")?;
    let uncomp_size =
        usize::try_from(entry.uncomp_size).map_err(|_| "zip: uncompressed size too large")?;

    log::info!("zip: deflate stream {} -> {} bytes", comp_size, uncomp_size);

    let mut output = Vec::new();
    output
        .try_reserve_exact(uncomp_size)
        .map_err(|_| "zip: chapter too large for memory")?;
    output.resize(uncomp_size, 0);

    // ~11KB DecompressorOxide; alloc zeroed directly (Box::new overflows stack)
    let decomp_ptr =
        unsafe { alloc::alloc::alloc_zeroed(core::alloc::Layout::new::<DecompressorOxide>()) };
    if decomp_ptr.is_null() {
        return Err("zip: out of memory for decompressor");
    }
    let mut decomp = unsafe { Box::from_raw(decomp_ptr as *mut DecompressorOxide) };
    let mut out_pos: usize = 0;

    let mut rbuf = vec![0u8; DEFLATE_READ_BUF];
    let mut in_avail: usize = 0;
    let mut file_pos = data_offset;
    let mut comp_left = comp_size;

    loop {
        // top up compressed read buffer
        if in_avail < DEFLATE_READ_BUF && comp_left > 0 {
            let space = DEFLATE_READ_BUF - in_avail;
            let want = space.min(comp_left);
            match read_fn(file_pos, &mut rbuf[in_avail..in_avail + want]) {
                Ok(n) if n > want => return Err("zip: read callback returned oversized count"),
                Ok(n) if n > 0 => {
                    file_pos = file_pos
                        .checked_add(n as u32)
                        .ok_or("zip: deflate read offset overflows u32")?;
                    comp_left -= n;
                    in_avail += n;
                }
                Ok(_) => {
                    comp_left = 0;
                }
                Err(_) => return Err("zip: read failed during deflate"),
            }
        }

        if in_avail == 0 && out_pos == 0 {
            return Err("zip: empty deflate stream");
        }

        let flags = inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
            | if comp_left > 0 {
                inflate_flags::TINFL_FLAG_HAS_MORE_INPUT
            } else {
                0
            };

        let (status, consumed, produced) =
            decompress(&mut decomp, &rbuf[..in_avail], &mut output, out_pos, flags);

        if consumed > in_avail {
            return Err("zip: decompressor consumed too much input");
        }
        if produced > output.len().saturating_sub(out_pos) {
            return Err("zip: deflate output exceeds declared size");
        }
        out_pos = out_pos
            .checked_add(produced)
            .ok_or("zip: deflate output position overflows")?;

        if consumed > 0 && consumed < in_avail {
            rbuf.copy_within(consumed..in_avail, 0);
        }
        in_avail -= consumed;

        match status {
            TINFLStatus::Done => break,
            TINFLStatus::NeedsMoreInput => {
                if comp_left == 0 && in_avail == 0 {
                    return Err("zip: truncated deflate stream");
                }
                if consumed == 0 && produced == 0 && in_avail >= DEFLATE_READ_BUF {
                    return Err("zip: deflate stream stuck");
                }
            }
            TINFLStatus::HasMoreOutput => {
                return Err("zip: deflate output exceeds declared size");
            }
            _ => return Err("zip: deflate decompression error"),
        }
    }

    output.truncate(out_pos);
    Ok(output)
}

fn read_all<E, F>(offset: u32, buf: &mut [u8], read_fn: &mut F) -> Result<(), &'static str>
where
    F: FnMut(u32, &mut [u8]) -> Result<usize, E>,
{
    let mut total = 0usize;
    while total < buf.len() {
        let read_offset = offset
            .checked_add(total as u32)
            .ok_or("zip: read offset overflows u32")?;
        let n = read_fn(read_offset, &mut buf[total..]).map_err(|_| "zip: read failed")?;
        if n > buf.len() - total {
            return Err("zip: read callback returned count exceeding buffer");
        }
        if n == 0 {
            return Err("zip: unexpected EOF");
        }
        total += n;
    }
    Ok(())
}

// ── unit tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    // ── helpers ──────────────────────────────────────────────────────────────

    /// Build a minimal 22-byte EOCD record.
    fn make_eocd(disk_num: u16, disk_cd: u16, cd_size: u32, cd_offset: u32) -> [u8; 22] {
        let mut b = [0u8; 22];
        b[0..4].copy_from_slice(&EOCD_SIG.to_le_bytes());
        b[4..6].copy_from_slice(&disk_num.to_le_bytes());
        b[6..8].copy_from_slice(&disk_cd.to_le_bytes());
        b[12..16].copy_from_slice(&cd_size.to_le_bytes());
        b[16..20].copy_from_slice(&cd_offset.to_le_bytes());
        b
    }

    /// Build a central-directory entry (46 + name.len() bytes).
    fn make_cd_entry(
        method: u16,
        flags: u16,
        comp_size: u32,
        uncomp_size: u32,
        local_offset: u32,
        name: &[u8],
    ) -> Vec<u8> {
        let nlen = name.len() as u16;
        let mut e = vec![0u8; 46 + name.len()];
        e[0..4].copy_from_slice(&CD_SIG.to_le_bytes());
        e[8..10].copy_from_slice(&flags.to_le_bytes());
        e[10..12].copy_from_slice(&method.to_le_bytes());
        e[20..24].copy_from_slice(&comp_size.to_le_bytes());
        e[24..28].copy_from_slice(&uncomp_size.to_le_bytes());
        e[28..30].copy_from_slice(&nlen.to_le_bytes());
        // extra_len = 0 at [30..32]; comment_len = 0 at [32..34]
        e[42..46].copy_from_slice(&local_offset.to_le_bytes());
        e[46..46 + name.len()].copy_from_slice(name);
        e
    }

    /// Build a 30-byte local file header.
    fn make_local_header(
        method: u16,
        flags: u16,
        comp_size: u32,
        uncomp_size: u32,
        name_len: u16,
        extra_len: u16,
    ) -> [u8; 30] {
        let mut h = [0u8; 30];
        h[0..4].copy_from_slice(&LOCAL_SIG.to_le_bytes());
        h[6..8].copy_from_slice(&flags.to_le_bytes());
        h[8..10].copy_from_slice(&method.to_le_bytes());
        h[18..22].copy_from_slice(&comp_size.to_le_bytes());
        h[22..26].copy_from_slice(&uncomp_size.to_le_bytes());
        h[26..28].copy_from_slice(&name_len.to_le_bytes());
        h[28..30].copy_from_slice(&extra_len.to_le_bytes());
        h
    }

    /// Return a read closure that reads from an in-memory `Vec<u8>`.
    fn make_reader(data: Vec<u8>) -> impl FnMut(u32, &mut [u8]) -> Result<usize, ()> {
        move |off: u32, buf: &mut [u8]| {
            let start = off as usize;
            if start >= data.len() {
                return Ok(0);
            }
            let n = buf.len().min(data.len() - start);
            buf[..n].copy_from_slice(&data[start..start + n]);
            Ok(n)
        }
    }

    /// Build a fake stored ZIP file (local header + name padding + data).
    fn make_stored_zip_file(entry: &ZipEntry, data: &[u8]) -> Vec<u8> {
        let local = make_local_header(
            entry.method,
            0,
            entry.comp_size,
            entry.uncomp_size,
            entry.name_len,
            0,
        );
        let total = 30 + entry.name_len as usize + data.len();
        let mut file = vec![0u8; total];
        file[..30].copy_from_slice(&local);
        // name bytes are zeroed (content is not checked during extraction)
        file[30 + entry.name_len as usize..].copy_from_slice(data);
        file
    }

    // ── parse_eocd ───────────────────────────────────────────────────────────

    #[test]
    fn eocd_tail_too_short() {
        assert!(ZipIndex::parse_eocd(&[0u8; 21], 21).is_err());
    }

    #[test]
    fn eocd_no_signature() {
        assert!(ZipIndex::parse_eocd(&[0u8; 22], 22).is_err());
    }

    #[test]
    fn eocd_multi_disk_rejected() {
        let tail = make_eocd(1, 0, 0, 0);
        assert!(ZipIndex::parse_eocd(&tail, 22).is_err());
    }

    #[test]
    fn eocd_cd_range_overflow() {
        // 0xFFFFFFFE + 3 overflows u32
        let tail = make_eocd(0, 0, 3, 0xFFFFFFFE);
        assert_eq!(
            ZipIndex::parse_eocd(&tail, 22).unwrap_err(),
            "zip: EOCD CD range overflows u32"
        );
    }

    #[test]
    fn eocd_cd_past_eof() {
        // cd_offset=100, cd_size=50 → cd_end=150 > file_size=122
        let tail = make_eocd(0, 0, 50, 100);
        assert!(ZipIndex::parse_eocd(&tail, 122).is_err());
    }

    #[test]
    fn eocd_cd_overlaps_eocd_record() {
        // file_size=22, tail=the whole file (i=0, eocd_file_pos=0).
        // cd_end = 0+1 = 1 > eocd_file_pos = 0 → overlap error.
        let tail = make_eocd(0, 0, 1, 0);
        assert_eq!(
            ZipIndex::parse_eocd(&tail, 22).unwrap_err(),
            "zip: CD overlaps EOCD record"
        );
    }

    #[test]
    fn eocd_valid() {
        // file: [10 bytes CD][22 bytes EOCD] = 32 bytes total
        // tail = last 22 bytes; eocd_file_pos = 10; cd_end = 0+10 = 10 ≤ 10 ✓
        let tail = make_eocd(0, 0, 10, 0);
        let (off, sz) = ZipIndex::parse_eocd(&tail, 32).unwrap();
        assert_eq!(off, 0);
        assert_eq!(sz, 10);
    }

    // ── parse_central_directory ──────────────────────────────────────────────

    #[test]
    fn cd_empty_input_rejected() {
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&[]).is_err());
    }

    #[test]
    fn cd_truncated_entry() {
        // name_len=20 but only 10 name bytes in the buffer → entry_end past buffer
        let mut entry = make_cd_entry(METHOD_STORED, 0, 10, 10, 0, &[0u8; 10]);
        entry[28..30].copy_from_slice(&20u16.to_le_bytes()); // inflate name_len
        let mut idx = ZipIndex::new();
        assert_eq!(
            idx.parse_central_directory(&entry).unwrap_err(),
            "zip: CD entry extends past buffer"
        );
    }

    #[test]
    fn cd_bad_signature_rejected() {
        let mut entry = make_cd_entry(METHOD_STORED, 0, 0, 0, 0, b"f");
        entry[0] = 0; // corrupt first byte of signature
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&entry).is_err());
    }

    #[test]
    fn cd_encrypted_flag_rejected() {
        let entry = make_cd_entry(METHOD_STORED, GPF_ENCRYPTED, 0, 0, 0, b"f");
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&entry).is_err());
    }

    #[test]
    fn cd_data_descriptor_flag_accepted() {
        let entry = make_cd_entry(METHOD_STORED, GPF_DATA_DESCRIPTOR, 10, 10, 0, b"f");
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&entry).is_ok());
    }

    #[test]
    fn cd_zip64_comp_sentinel_rejected() {
        let entry = make_cd_entry(METHOD_STORED, 0, ZIP64_SENTINEL, 10, 0, b"f");
        let mut idx = ZipIndex::new();
        assert_eq!(
            idx.parse_central_directory(&entry).unwrap_err(),
            "zip: ZIP64 entries not supported"
        );
    }

    #[test]
    fn cd_zip64_uncomp_sentinel_rejected() {
        let entry = make_cd_entry(METHOD_STORED, 0, 10, ZIP64_SENTINEL, 0, b"f");
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&entry).is_err());
    }

    #[test]
    fn cd_zip64_offset_sentinel_rejected() {
        let entry = make_cd_entry(METHOD_STORED, 0, 10, 10, ZIP64_SENTINEL, b"f");
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&entry).is_err());
    }

    #[test]
    fn cd_unsupported_method_rejected() {
        // method 6 = implode (not supported)
        let entry = make_cd_entry(6, 0, 10, 10, 0, b"f");
        let mut idx = ZipIndex::new();
        assert!(idx.parse_central_directory(&entry).is_err());
    }

    #[test]
    fn cd_single_valid_entry() {
        let entry = make_cd_entry(METHOD_STORED, 0, 5, 5, 0, b"hello");
        let mut idx = ZipIndex::new();
        idx.parse_central_directory(&entry).unwrap();
        assert_eq!(idx.count(), 1);
        assert_eq!(idx.entry_name(0), "hello");
        let e = idx.entry(0);
        assert_eq!(e.comp_size, 5);
        assert_eq!(e.uncomp_size, 5);
        assert_eq!(e.method, METHOD_STORED);
        assert_eq!(e.local_offset, 0);
    }

    // ── local_header_data_skip ───────────────────────────────────────────────

    #[test]
    fn local_skip_header_too_short() {
        assert!(ZipIndex::local_header_data_skip(&[0u8; 29]).is_err());
    }

    #[test]
    fn local_skip_bad_signature() {
        assert!(ZipIndex::local_header_data_skip(&[0u8; 30]).is_err());
    }

    #[test]
    fn local_skip_correct_offset() {
        // name_len=4, extra_len=2 → skip = 30+4+2 = 36
        let h = make_local_header(METHOD_STORED, 0, 0, 0, 4, 2);
        assert_eq!(ZipIndex::local_header_data_skip(&h).unwrap(), 36);
    }

    #[test]
    fn local_skip_max_fields_no_overflow() {
        // name_len=0xFFFF, extra_len=0xFFFF → 30+65535+65535=131100 fits in u32
        let h = make_local_header(METHOD_STORED, 0, 0, 0, 0xFFFF, 0xFFFF);
        assert_eq!(ZipIndex::local_header_data_skip(&h).unwrap(), 131_100);
    }

    // ── extract_entry / local header validation ──────────────────────────────

    #[test]
    fn extract_stored_roundtrip() {
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        let file = make_stored_zip_file(&entry, b"hello");
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap(),
            b"hello"
        );
    }

    #[test]
    fn extract_method_mismatch_rejected() {
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        // Local header claims METHOD_DEFLATE but CD entry says METHOD_STORED.
        let local = make_local_header(METHOD_DEFLATE, 0, 5, 5, 4, 0);
        let mut file = vec![0u8; 30 + 4 + 5];
        file[..30].copy_from_slice(&local);
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap_err(),
            "zip: local/CD method mismatch"
        );
    }

    #[test]
    fn extract_comp_size_mismatch_rejected() {
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        // Local header claims comp_size=6, but CD says 5.
        let local = make_local_header(METHOD_STORED, 0, 6, 5, 4, 0);
        let mut file = vec![0u8; 30 + 4 + 6];
        file[..30].copy_from_slice(&local);
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap_err(),
            "zip: local/CD compressed size mismatch"
        );
    }

    #[test]
    fn extract_uncomp_size_mismatch_rejected() {
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        // Local header claims uncomp_size=7, but CD says 5.
        let local = make_local_header(METHOD_STORED, 0, 5, 7, 4, 0);
        let mut file = vec![0u8; 30 + 4 + 5];
        file[..30].copy_from_slice(&local);
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap_err(),
            "zip: local/CD uncompressed size mismatch"
        );
    }

    #[test]
    fn extract_name_len_mismatch_rejected() {
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        // Local header name_len=5, but CD entry.name_len=4.
        let local = make_local_header(METHOD_STORED, 0, 5, 5, 5, 0);
        let mut file = vec![0u8; 30 + 5 + 5];
        file[..30].copy_from_slice(&local);
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap_err(),
            "zip: local/CD name length mismatch"
        );
    }

    #[test]
    fn extract_local_encrypted_rejected() {
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        // Local header has the encryption bit set.
        let local = make_local_header(METHOD_STORED, GPF_ENCRYPTED, 5, 5, 4, 0);
        let mut file = vec![0u8; 30 + 4 + 5];
        file[..30].copy_from_slice(&local);
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap_err(),
            "zip: local header has unsupported flags"
        );
    }

    #[test]
    fn cd_harmless_flag_bit4_and_over_256_entries_accepted() {
        let mut cd = Vec::new();
        for i in 0..300u16 {
            let name = alloc::format!("OEBPS/ch{:03}.xhtml", i);
            let mut h = [0u8; 46];
            h[0..4].copy_from_slice(&CD_SIG.to_le_bytes());
            // 0x0816: UTF-8 + bit 4 enhanced deflate + compression hints (real-world EPUBs)
            h[8..10].copy_from_slice(&0x0816u16.to_le_bytes());
            h[10..12].copy_from_slice(&METHOD_DEFLATE.to_le_bytes());
            h[28..30].copy_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&h);
            cd.extend_from_slice(name.as_bytes());
        }
        let mut idx = ZipIndex::new();
        idx.parse_central_directory(&cd).unwrap();
        assert_eq!(idx.count(), 300);
        assert_eq!(idx.entry_name(299), "OEBPS/ch299.xhtml");
    }

    #[test]
    fn cd_skips_unreadable_entry_when_valid_entries_exist() {
        let mut cd = Vec::new();
        // Encrypted entry (should be skipped, not abort archive)
        let mut bad = [0u8; 46];
        bad[0..4].copy_from_slice(&CD_SIG.to_le_bytes());
        bad[8..10].copy_from_slice(&GPF_ENCRYPTED.to_le_bytes());
        bad[28..30].copy_from_slice(&5u16.to_le_bytes());
        cd.extend_from_slice(&bad);
        cd.extend_from_slice(b"a.bin");
        // Valid entry
        let mut good = [0u8; 46];
        good[0..4].copy_from_slice(&CD_SIG.to_le_bytes());
        good[28..30].copy_from_slice(&6u16.to_le_bytes());
        cd.extend_from_slice(&good);
        cd.extend_from_slice(b"ok.htm");

        let mut idx = ZipIndex::new();
        idx.parse_central_directory(&cd).unwrap();
        assert_eq!(idx.count(), 1);
        assert_eq!(idx.entry_name(0), "ok.htm");
    }

    #[test]
    fn extract_local_data_descriptor_skips_size_check() {
        // Local header has GPF_DATA_DESCRIPTOR (sizes zeroed in local header),
        // but CD sizes are correct.  Extraction should succeed.
        let entry = ZipEntry {
            name_start: 0,
            name_len: 4,
            local_offset: 0,
            comp_size: 5,
            uncomp_size: 5,
            method: METHOD_STORED,
        };
        // Local sizes are 0 (data-descriptor convention), but method/name_len match.
        let local = make_local_header(METHOD_STORED, GPF_DATA_DESCRIPTOR, 0, 0, 4, 0);
        let mut file = vec![0u8; 30 + 4 + 5];
        file[..30].copy_from_slice(&local);
        file[34..39].copy_from_slice(b"world");
        assert_eq!(
            extract_entry(&entry, 0, make_reader(file)).unwrap(),
            b"world"
        );
    }
}
