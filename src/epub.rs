//! EPUB structure parser: `container.xml` → OPF → spine + metadata.
//!
//! `container.xml` gives the OPF path; the OPF gives metadata, a
//! manifest (`id` → `href`), and a spine (ordered `idref`s). Spine
//! references are resolved through the manifest to ZIP entry indices.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::xml;
use crate::zip::ZipIndex;

/// Maximum byte length of an EPUB title.
pub const TITLE_CAP: usize = 64;
/// Maximum byte length of an EPUB author name.
pub const AUTHOR_CAP: usize = 64;
/// Maximum number of spine entries (reading-order items).
pub const MAX_SPINE: usize = 512;
/// Maximum byte length of the OPF file path inside the ZIP.
pub const OPF_PATH_CAP: usize = 256;

/// EPUB book metadata (title and author), stored inline with fixed-size buffers.
pub struct EpubMeta {
    /// Raw UTF-8 bytes of the title (up to [`TITLE_CAP`] bytes).
    pub title: [u8; TITLE_CAP],
    /// Number of valid bytes in [`title`](Self::title).
    pub title_len: u8,
    /// Raw UTF-8 bytes of the author name (up to [`AUTHOR_CAP`] bytes).
    pub author: [u8; AUTHOR_CAP],
    /// Number of valid bytes in [`author`](Self::author).
    pub author_len: u8,
}

impl Default for EpubMeta {
    fn default() -> Self {
        Self::new()
    }
}

impl EpubMeta {
    /// Create a new, empty `EpubMeta`.
    pub const fn new() -> Self {
        Self {
            title: [0u8; TITLE_CAP],
            title_len: 0,
            author: [0u8; AUTHOR_CAP],
            author_len: 0,
        }
    }

    /// Return the title as a `&str`, or `""` if it is not valid UTF-8.
    pub fn title_str(&self) -> &str {
        core::str::from_utf8(&self.title[..self.title_len as usize]).unwrap_or("")
    }

    /// Return the author as a `&str`, or `""` if it is not valid UTF-8.
    pub fn author_str(&self) -> &str {
        core::str::from_utf8(&self.author[..self.author_len as usize]).unwrap_or("")
    }

    fn set_title(&mut self, s: &[u8]) {
        let n = decode_xml_entities_into(s, &mut self.title);
        self.title_len = n as u8;
    }

    fn set_author(&mut self, s: &[u8]) {
        let n = decode_xml_entities_into(s, &mut self.author);
        self.author_len = n as u8;
    }
}

/// The EPUB reading-order spine: an ordered list of ZIP entry indices.
pub struct EpubSpine {
    /// ZIP entry indices in reading order.
    pub items: [u16; MAX_SPINE],
    /// Number of valid entries in [`items`](Self::items).
    pub count: u16,
}

impl Default for EpubSpine {
    fn default() -> Self {
        Self::new()
    }
}

impl EpubSpine {
    /// Create a new, empty spine.
    pub const fn new() -> Self {
        Self {
            items: [0u16; MAX_SPINE],
            count: 0,
        }
    }

    #[inline]
    /// Number of items in the spine.
    pub fn len(&self) -> usize {
        self.count as usize
    }

    #[inline]
    /// Returns `true` if the spine contains no items.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

// ── table of contents ───────────────────────────────────────────────

/// Maximum number of entries in the table of contents.
pub const MAX_TOC: usize = 512;
/// Maximum byte length of a single TOC entry title.
pub const TOC_TITLE_CAP: usize = 48;

/// A single entry in the EPUB table of contents.
#[derive(Clone, Copy)]
pub struct TocEntry {
    /// Raw UTF-8 bytes of the entry title.
    pub title: [u8; TOC_TITLE_CAP],
    /// Number of valid bytes in [`title`](Self::title).
    pub title_len: u8,
    /// Index into [`EpubSpine::items`]; `0xFFFF` means unresolved.
    pub spine_idx: u16,
}

impl TocEntry {
    /// An empty, unresolved TOC entry.
    pub const EMPTY: Self = Self {
        title: [0u8; TOC_TITLE_CAP],
        title_len: 0,
        spine_idx: 0xFFFF,
    };

    /// Return the entry title as a `&str`, or `""` if not valid UTF-8.
    pub fn title_str(&self) -> &str {
        core::str::from_utf8(&self.title[..self.title_len as usize]).unwrap_or("")
    }
}

/// EPUB table of contents (flat list of [`TocEntry`] items).
pub struct EpubToc {
    /// TOC entries in document order.
    pub entries: [TocEntry; MAX_TOC],
    /// Number of valid entries.
    pub count: u16,
}

impl Default for EpubToc {
    fn default() -> Self {
        Self::new()
    }
}

impl EpubToc {
    /// Create a new, empty table of contents.
    pub const fn new() -> Self {
        Self {
            entries: [TocEntry::EMPTY; MAX_TOC],
            count: 0,
        }
    }

    /// Create a new, empty table of contents directly on the heap without
    /// staging the ~13 KB array on the call stack. Returns `None` on OOM.
    pub fn new_boxed() -> Option<Box<Self>> {
        let layout = core::alloc::Layout::new::<Self>();
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            return None;
        }
        let mut toc = unsafe { Box::from_raw(ptr) };
        for entry in toc.entries.iter_mut() {
            entry.spine_idx = 0xFFFF;
        }
        Some(toc)
    }

    /// Remove all entries.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    #[inline]
    /// Number of entries in the TOC.
    pub fn len(&self) -> usize {
        self.count as usize
    }

    #[inline]
    /// Returns `true` if the TOC contains no entries.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn push(&mut self, title: &[u8], spine_idx: u16) {
        if (self.count as usize) >= MAX_TOC {
            return;
        }
        let i = self.count as usize;
        self.entries[i] = TocEntry::EMPTY;
        let n = decode_xml_entities_into(title, &mut self.entries[i].title);
        self.entries[i].title_len = n as u8;
        self.entries[i].spine_idx = spine_idx;
        self.count += 1;
    }
}

/// Identifies where the table-of-contents data lives inside the EPUB ZIP.
#[derive(Clone, Copy, Debug)]
pub enum TocSource {
    /// EPUB 2 NCX document (ZIP entry index).
    Ncx(usize),
    /// EPUB 3 Navigation Document (ZIP entry index).
    Nav(usize),
}

impl TocSource {
    /// Return the ZIP entry index regardless of variant.
    pub fn zip_index(&self) -> usize {
        match *self {
            TocSource::Ncx(i) | TocSource::Nav(i) => i,
        }
    }
}

// parse container.xml to find the OPF path; write into out
/// Parse `META-INF/container.xml` and extract the OPF file path.
///
/// Writes the path into `out` and returns its byte length.
pub fn parse_container(data: &[u8], out: &mut [u8; OPF_PATH_CAP]) -> Result<usize, &'static str> {
    let mut found_len: Option<usize> = None;

    xml::for_each_tag(data, b"rootfile", |tag_bytes| {
        if found_len.is_some() {
            return;
        }
        if let Some(path) = xml::get_attr(tag_bytes, b"full-path") {
            let n = path.len().min(OPF_PATH_CAP);
            out[..n].copy_from_slice(&path[..n]);
            found_len = Some(n);
        }
    });

    found_len.ok_or("epub: no rootfile full-path in container.xml")
}

/// Scan ZIP entries for a `.opf` file and return its path.
///
/// This is a fallback for EPUBs that lack `META-INF/container.xml`.
/// Writes the first `.opf` entry name into `out` and returns its byte length.
pub fn find_opf_in_zip(
    zip: &ZipIndex,
    out: &mut [u8; OPF_PATH_CAP],
) -> Result<usize, &'static str> {
    for i in 0..zip.count() {
        let name = zip.entry_name(i);
        let bytes = name.as_bytes();
        if bytes.len() >= 5 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".opf") {
            let n = bytes.len().min(OPF_PATH_CAP);
            out[..n].copy_from_slice(&bytes[..n]);
            return Ok(n);
        }
    }
    Err("epub: no .opf file found in archive")
}

/// Parse an OPF document: extract metadata and build the reading-order spine.
///
/// Two-pass, zero heap: phase 1 collects `idref` byte offsets
/// (`MAX_SPINE` × 4 = 1 KB stack); phase 2 resolves each `idref`
/// through the manifest to a ZIP entry index.
pub fn parse_opf(
    opf: &[u8],
    opf_dir: &str,
    zip: &ZipIndex,
    meta: &mut EpubMeta,
    spine: &mut EpubSpine,
) -> Result<(), &'static str> {
    *meta = EpubMeta::new();
    spine.count = 0;

    if let Some(title) = xml::tag_text(opf, b"title") {
        meta.set_title(title);
    }
    if let Some(author) = xml::tag_text(opf, b"creator") {
        meta.set_author(author);
    }

    // phase 1: collect idref byte offsets (u32 start so OPFs > 64 KB work cleanly)
    #[derive(Clone, Copy)]
    struct IdrefLoc {
        start: u32,
        len: u16,
    }

    let mut idref_locs = [IdrefLoc { start: 0, len: 0 }; MAX_SPINE];
    let mut idref_count: usize = 0;

    xml::for_each_tag(opf, b"itemref", |tag_bytes| {
        if idref_count >= MAX_SPINE {
            return;
        }
        if let Some(idref) = xml::get_attr(tag_bytes, b"idref") {
            let offset = idref.as_ptr() as usize - opf.as_ptr() as usize;
            if offset <= u32::MAX as usize && idref.len() <= u16::MAX as usize {
                idref_locs[idref_count] = IdrefLoc {
                    start: offset as u32,
                    len: idref.len() as u16,
                };
                idref_count += 1;
            }
        }
    });

    // phase 2: for each idref, scan manifest for matching <item> and resolve href
    let mut path_buf = [0u8; 512];

    for loc in &idref_locs[..idref_count] {
        let idref = &opf[loc.start as usize..loc.start as usize + loc.len as usize];

        let mut found = false;
        xml::for_each_tag(opf, b"item", |item_tag| {
            if found {
                return;
            }
            let Some(id) = xml::get_attr(item_tag, b"id") else {
                return;
            };
            if id != idref {
                return;
            }
            let Some(href) = xml::get_attr(item_tag, b"href") else {
                return;
            };

            let decoded_href = percent_decode(href);
            let href_str = core::str::from_utf8(&decoded_href).unwrap_or("");
            let full_len = resolve_path(opf_dir, href_str, &mut path_buf);
            let full_path = core::str::from_utf8(&path_buf[..full_len]).unwrap_or("");

            if let Some(idx) = find_zip_entry_flexible(zip, full_path, href_str)
                && (spine.count as usize) < MAX_SPINE
            {
                spine.items[spine.count as usize] = idx as u16;
                spine.count += 1;
            }
            found = true;
        });
    }

    // Recovery fallback: if OPF spine resolution yielded nothing (e.g. broken
    // idrefs or non-standard OPF), collect HTML/XHTML documents from the ZIP.
    if spine.count == 0 {
        for i in 0..zip.count() {
            if (spine.count as usize) >= MAX_SPINE {
                break;
            }
            let n = zip.entry_name(i).as_bytes();
            let is_doc = (n.len() >= 6 && n[n.len() - 6..].eq_ignore_ascii_case(b".xhtml"))
                || (n.len() >= 5 && n[n.len() - 5..].eq_ignore_ascii_case(b".html"))
                || (n.len() >= 4 && n[n.len() - 4..].eq_ignore_ascii_case(b".htm"));
            if is_doc {
                spine.items[spine.count as usize] = i as u16;
                spine.count += 1;
            }
        }
    }

    if spine.count == 0 {
        return Err("epub: spine is empty after resolution");
    }

    Ok(())
}

/// Find the cover image declared by EPUB 3 manifest properties or EPUB 2 metadata.
///
/// Undeclared images are not treated as covers.
pub fn find_cover_image(opf: &[u8], opf_dir: &str, zip: &ZipIndex) -> Option<usize> {
    let mut cover_id = None;
    xml::for_each_tag(opf, b"meta", |tag| {
        if cover_id.is_none()
            && xml::get_attr(tag, b"name").is_some_and(|name| name.eq_ignore_ascii_case(b"cover"))
        {
            cover_id = xml::get_attr(tag, b"content");
        }
    });

    let mut modern_href = None;
    let mut legacy_href = None;
    xml::for_each_tag(opf, b"item", |tag| {
        let Some(href) = xml::get_attr(tag, b"href") else {
            return;
        };
        if xml::get_attr(tag, b"properties").is_some_and(|properties| {
            properties
                .split(u8::is_ascii_whitespace)
                .any(|property| property == b"cover-image")
        }) {
            modern_href.get_or_insert(href);
        }
        if cover_id.is_some() && xml::get_attr(tag, b"id") == cover_id {
            legacy_href.get_or_insert(href);
        }
    });

    let mut path_buf = [0; 512];
    for href in [modern_href, legacy_href].into_iter().flatten() {
        let decoded = percent_decode(href);
        let Ok(href) = core::str::from_utf8(&decoded) else {
            continue;
        };
        let len = resolve_path(opf_dir, href, &mut path_buf);
        let path = core::str::from_utf8(&path_buf[..len]).ok()?;
        if let Some(index) = zip.find(path).or_else(|| zip.find_icase(path)) {
            return Some(index);
        }
    }
    None
}

// locate TOC in ZIP: EPUB 3 nav first, EPUB 2 NCX fallback
/// Search the OPF manifest for a table-of-contents source.
///
/// Tries, in order: EPUB 3 `<item properties="nav">`, EPUB 2
/// `<spine toc="id">`, and a media-type fallback for NCX files.
pub fn find_toc_source(opf: &[u8], opf_dir: &str, zip: &ZipIndex) -> Option<TocSource> {
    let mut path_buf = [0u8; 512];

    // EPUB 3: manifest item with properties containing "nav"
    let mut nav_href_buf = [0u8; 256];
    let mut nav_href_len: usize = 0;
    xml::for_each_tag(opf, b"item", |tag_bytes| {
        if nav_href_len > 0 {
            return;
        }
        if let Some(props) = xml::get_attr(tag_bytes, b"properties")
            && props.split(|&b| b == b' ').any(|w| w == b"nav")
            && let Some(href) = xml::get_attr(tag_bytes, b"href")
        {
            let n = href.len().min(nav_href_buf.len());
            nav_href_buf[..n].copy_from_slice(&href[..n]);
            nav_href_len = n;
        }
    });

    if nav_href_len > 0 {
        let decoded = percent_decode(&nav_href_buf[..nav_href_len]);
        let href_str = core::str::from_utf8(&decoded).unwrap_or("");
        let full_len = resolve_path(opf_dir, href_str, &mut path_buf);
        let full_path = core::str::from_utf8(&path_buf[..full_len]).unwrap_or("");
        if let Some(idx) = zip.find(full_path).or_else(|| zip.find_icase(full_path)) {
            log::info!("epub: TOC source = EPUB3 nav (zip #{})", idx);
            return Some(TocSource::Nav(idx));
        }
    }

    // EPUB 2: <spine toc="id"> -> manifest item href
    let mut toc_id = [0u8; 64];
    let mut toc_id_len: usize = 0;
    xml::for_each_tag(opf, b"spine", |tag_bytes| {
        if toc_id_len > 0 {
            return;
        }
        if let Some(attr) = xml::get_attr(tag_bytes, b"toc") {
            let n = attr.len().min(toc_id.len());
            toc_id[..n].copy_from_slice(&attr[..n]);
            toc_id_len = n;
        }
    });

    if toc_id_len > 0 {
        let target_id = &toc_id[..toc_id_len];
        let mut ncx_href_buf = [0u8; 256];
        let mut ncx_href_len: usize = 0;
        xml::for_each_tag(opf, b"item", |tag_bytes| {
            if ncx_href_len > 0 {
                return;
            }
            if let Some(id) = xml::get_attr(tag_bytes, b"id")
                && id == target_id
                && let Some(href) = xml::get_attr(tag_bytes, b"href")
            {
                let n = href.len().min(ncx_href_buf.len());
                ncx_href_buf[..n].copy_from_slice(&href[..n]);
                ncx_href_len = n;
            }
        });

        if ncx_href_len > 0 {
            let decoded = percent_decode(&ncx_href_buf[..ncx_href_len]);
            let href_str = core::str::from_utf8(&decoded).unwrap_or("");
            let full_len = resolve_path(opf_dir, href_str, &mut path_buf);
            let full_path = core::str::from_utf8(&path_buf[..full_len]).unwrap_or("");
            if let Some(idx) = zip.find(full_path).or_else(|| zip.find_icase(full_path)) {
                log::info!(
                    "epub: TOC source = EPUB2 NCX via spine toc attr (zip #{})",
                    idx
                );
                return Some(TocSource::Ncx(idx));
            }
        }
    }

    // fallback: find NCX by media-type (many EPUB 2 books omit toc attr on <spine>)
    let mut ncx_fb_href = [0u8; 256];
    let mut ncx_fb_len: usize = 0;
    xml::for_each_tag(opf, b"item", |tag_bytes| {
        if ncx_fb_len > 0 {
            return;
        }
        if let Some(mt) = xml::get_attr(tag_bytes, b"media-type")
            && mt == b"application/x-dtbncx+xml"
            && let Some(href) = xml::get_attr(tag_bytes, b"href")
        {
            let n = href.len().min(ncx_fb_href.len());
            ncx_fb_href[..n].copy_from_slice(&href[..n]);
            ncx_fb_len = n;
        }
    });

    if ncx_fb_len > 0 {
        let decoded = percent_decode(&ncx_fb_href[..ncx_fb_len]);
        let href_str = core::str::from_utf8(&decoded).unwrap_or("");
        let full_len = resolve_path(opf_dir, href_str, &mut path_buf);
        let full_path = core::str::from_utf8(&path_buf[..full_len]).unwrap_or("");
        if let Some(idx) = zip.find(full_path).or_else(|| zip.find_icase(full_path)) {
            log::info!(
                "epub: TOC source = NCX via media-type fallback (zip #{})",
                idx
            );
            return Some(TocSource::Ncx(idx));
        }
    }

    log::warn!("epub: no TOC source found in OPF");
    None
}

/// Parse a TOC document (NCX or Navigation Document) into `toc`.
///
/// Dispatches to [`parse_ncx_toc`] or [`parse_nav_toc`] based on
/// the [`TocSource`] variant.
pub fn parse_toc(
    source: TocSource,
    data: &[u8],
    toc_dir: &str,
    spine: &EpubSpine,
    zip: &ZipIndex,
    toc: &mut EpubToc,
) {
    match source {
        TocSource::Ncx(_) => parse_ncx_toc(data, toc_dir, spine, zip, toc),
        TocSource::Nav(nav_idx) => parse_nav_toc(data, toc_dir, nav_idx, spine, zip, toc),
    }
}

/// Parse an EPUB 2 NCX document into flat TOC entries.
///
/// Nested `<navPoint>` elements are flattened into a linear list.
pub fn parse_ncx_toc(
    ncx: &[u8],
    ncx_dir: &str,
    spine: &EpubSpine,
    zip: &ZipIndex,
    toc: &mut EpubToc,
) {
    toc.clear();
    let mut pos: usize = 0;
    let mut title_buf = [0u8; TOC_TITLE_CAP];
    let mut title_len: usize = 0;

    while pos < ncx.len() {
        let Some(lt) = toc_find_byte(ncx, pos, b'<') else {
            break;
        };
        pos = lt + 1;
        if pos >= ncx.len() {
            break;
        }

        // skip comments and PIs
        if ncx[pos] == b'!' || ncx[pos] == b'?' {
            pos = toc_skip_to_gt(ncx, pos);
            continue;
        }

        // skip closing tags
        let is_close = ncx[pos] == b'/';
        if is_close {
            pos = toc_skip_to_gt(ncx, pos + 1);
            continue;
        }

        // read tag name
        let name_start = pos;
        while pos < ncx.len() && !is_toc_delim(ncx[pos]) {
            pos += 1;
        }
        let name = &ncx[name_start..pos];

        // <text>: capture label for the next <content>
        if name.eq_ignore_ascii_case(b"text") {
            pos = toc_skip_to_gt(ncx, pos);
            let text_start = pos;
            while pos < ncx.len() && ncx[pos] != b'<' {
                pos += 1;
            }
            let raw = toc_trim_ws(&ncx[text_start..pos]);
            title_len = raw.len().min(TOC_TITLE_CAP);
            title_buf[..title_len].copy_from_slice(&raw[..title_len]);
            continue;
        }

        // <content src="...">: emit TOC entry
        if name.eq_ignore_ascii_case(b"content") {
            let gt = toc_find_byte(ncx, pos, b'>').unwrap_or(ncx.len());
            let tag_bytes = &ncx[name_start..gt];
            if let Some(src) = xml::get_attr(tag_bytes, b"src") {
                let sidx = href_to_spine_idx(src, ncx_dir, None, spine, zip);
                toc.push(&title_buf[..title_len], sidx);
            }
            pos = if gt < ncx.len() { gt + 1 } else { gt };
            continue;
        }

        pos = toc_skip_to_gt(ncx, pos);
    }

    let unresolved = (0..toc.len())
        .filter(|&i| toc.entries[i].spine_idx == 0xFFFF)
        .count();
    if unresolved > 0 {
        log::warn!(
            "epub: NCX TOC: {} of {} entries unresolved",
            unresolved,
            toc.len()
        );
    }
}

/// Parse an EPUB 3 Navigation Document into flat TOC entries.
///
/// Extracts `<a>` elements from the `<nav epub:type="toc">` region
/// and flattens nested `<ol>` lists.
pub fn parse_nav_toc(
    nav: &[u8],
    nav_dir: &str,
    nav_zip_idx: usize,
    spine: &EpubSpine,
    zip: &ZipIndex,
    toc: &mut EpubToc,
) {
    toc.clear();

    // restrict scanning to the <nav epub:type="toc"> ... </nav> region
    let Some((region_start, region_end)) = find_nav_toc_region(nav) else {
        log::warn!("epub: nav document has no <nav epub:type=\"toc\"> region");
        return;
    };
    let region = &nav[region_start..region_end];

    let mut pos: usize = 0;
    while pos < region.len() {
        let Some(lt) = toc_find_byte(region, pos, b'<') else {
            break;
        };
        pos = lt + 1;
        if pos >= region.len() {
            break;
        }

        if region[pos] == b'!' || region[pos] == b'?' || region[pos] == b'/' {
            pos = toc_skip_to_gt(region, pos);
            continue;
        }

        let name_start = pos;
        while pos < region.len() && !is_toc_delim(region[pos]) {
            pos += 1;
        }
        let name = &region[name_start..pos];

        if !name.eq_ignore_ascii_case(b"a") {
            pos = toc_skip_to_gt(region, pos);
            continue;
        }

        // found <a ...>: extract href attribute
        let gt = toc_find_byte(region, pos, b'>').unwrap_or(region.len());
        let tag_bytes = &region[name_start..gt];
        let href = xml::get_attr(tag_bytes, b"href");
        pos = if gt < region.len() { gt + 1 } else { gt };

        // read text until </a>, stripping nested tags
        let mut title_buf = [0u8; TOC_TITLE_CAP];
        let mut title_len: usize = 0;
        while pos < region.len() {
            if region[pos] == b'<' {
                // check for </a>
                if pos + 1 < region.len() && region[pos + 1] == b'/' {
                    let cs = pos + 2;
                    let mut ce = cs;
                    while ce < region.len() && !is_toc_delim(region[ce]) {
                        ce += 1;
                    }
                    if region[cs..ce].eq_ignore_ascii_case(b"a") {
                        pos = toc_skip_to_gt(region, ce);
                        break;
                    }
                }
                // skip nested tag
                pos = toc_skip_to_gt(region, pos + 1);
                continue;
            }
            // accumulate text, collapse whitespace
            if title_len < TOC_TITLE_CAP {
                let b = region[pos];
                if is_toc_ws(b) {
                    if title_len > 0 && title_buf[title_len - 1] != b' ' {
                        title_buf[title_len] = b' ';
                        title_len += 1;
                    }
                } else {
                    title_buf[title_len] = b;
                    title_len += 1;
                }
            }
            pos += 1;
        }

        // trim trailing whitespace
        while title_len > 0 && title_buf[title_len - 1] == b' ' {
            title_len -= 1;
        }

        if let Some(href) = href {
            let sidx = href_to_spine_idx(href, nav_dir, Some(nav_zip_idx), spine, zip);
            toc.push(&title_buf[..title_len], sidx);
        }
    }

    let unresolved = (0..toc.len())
        .filter(|&i| toc.entries[i].spine_idx == 0xFFFF)
        .count();
    if unresolved > 0 {
        log::warn!(
            "epub: nav TOC: {} of {} entries unresolved",
            unresolved,
            toc.len()
        );
    }
}

// find the byte range of <nav epub:type="toc"> content; returns (start, end)
fn find_nav_toc_region(data: &[u8]) -> Option<(usize, usize)> {
    let mut pos: usize = 0;
    while pos < data.len() {
        let Some(lt) = toc_find_byte(data, pos, b'<') else {
            break;
        };
        pos = lt + 1;
        if pos >= data.len() {
            break;
        }
        if data[pos] == b'!' || data[pos] == b'?' || data[pos] == b'/' {
            pos = toc_skip_to_gt(data, pos);
            continue;
        }

        let name_start = pos;
        while pos < data.len() && !is_toc_delim(data[pos]) {
            pos += 1;
        }
        let name = &data[name_start..pos];

        if !name.eq_ignore_ascii_case(b"nav") {
            pos = toc_skip_to_gt(data, pos);
            continue;
        }

        // check for epub:type="toc" or type="toc"
        let gt = toc_find_byte(data, pos, b'>').unwrap_or(data.len());
        let tag_bytes = &data[name_start..gt];

        // epub:type may be space-separated tokens e.g. "toc landmarks"
        let is_toc = if let Some(t) = xml::get_attr(tag_bytes, b"epub:type") {
            t == b"toc" || t.split(|&b| b == b' ').any(|w| w == b"toc")
        } else {
            xml::get_attr(tag_bytes, b"type")
                .map(|t| t == b"toc" || t.split(|&b| b == b' ').any(|w| w == b"toc"))
                .unwrap_or(false)
        };

        if !is_toc {
            pos = if gt < data.len() { gt + 1 } else { gt };
            continue;
        }

        let content_start = if gt < data.len() { gt + 1 } else { gt };

        // find closing </nav>
        let mut search = content_start;
        while search < data.len() {
            if data[search] == b'<' && search + 2 < data.len() && data[search + 1] == b'/' {
                let ts = search + 2;
                let mut te = ts;
                while te < data.len() && !is_toc_delim(data[te]) {
                    te += 1;
                }
                if data[ts..te].eq_ignore_ascii_case(b"nav") {
                    return Some((content_start, search));
                }
            }
            search += 1;
        }
        // no closing tag; use rest of document
        return Some((content_start, data.len()));
    }
    None
}

// resolve TOC href to spine index; strip fragment, percent-decode, resolve relative path.
// returns 0xFFFF if unresolvable.
fn href_to_spine_idx(
    href: &[u8],
    base_dir: &str,
    self_zip_idx: Option<usize>,
    spine: &EpubSpine,
    zip: &ZipIndex,
) -> u16 {
    let decoded = percent_decode(href);
    let href_str = core::str::from_utf8(&decoded).unwrap_or("");
    // strip fragment
    let href_no_frag = href_str.split('#').next().unwrap_or(href_str);
    if href_no_frag.is_empty() {
        // fragment-only href (e.g. "#chapter1"): resolve against the
        // document's own zip entry so it can map to a spine index.
        if let Some(zi) = self_zip_idx {
            for (i, &item) in spine.items[..spine.len()].iter().enumerate() {
                if item as usize == zi {
                    return i as u16;
                }
            }
        }
        return 0xFFFF;
    }

    let mut path_buf = [0u8; 512];
    let full_len = resolve_path(base_dir, href_no_frag, &mut path_buf);
    let full_path = core::str::from_utf8(&path_buf[..full_len]).unwrap_or("");

    // 1. exact match, then case-insensitive
    let zip_idx = zip
        .find(full_path)
        .or_else(|| zip.find_icase(full_path))
        .or_else(|| {
            // 2. filename-only match (handles differing base dirs, leading ./, etc.)
            let filename = href_no_frag.rsplit('/').next().unwrap_or(href_no_frag);
            if filename.is_empty() {
                return None;
            }
            let fname = filename.as_bytes();
            for i in 0..zip.count() {
                let entry_name = zip.entry_name(i).as_bytes();
                let entry_fname = entry_name
                    .rsplit(|&b| b == b'/')
                    .next()
                    .unwrap_or(entry_name);
                if entry_fname.eq_ignore_ascii_case(fname) {
                    return Some(i);
                }
            }
            None
        });

    let Some(zip_idx) = zip_idx else {
        return 0xFFFF;
    };

    // 3. map zip entry index to spine position
    for (i, &item) in spine.items[..spine.len()].iter().enumerate() {
        if item as usize == zip_idx {
            return i as u16;
        }
    }

    // 4. filename fallback against spine entry names
    let target_fname = zip
        .entry_name(zip_idx)
        .as_bytes()
        .rsplit(|&b| b == b'/')
        .next()
        .unwrap_or(b"");
    if !target_fname.is_empty() {
        for (i, &item) in spine.items[..spine.len()].iter().enumerate() {
            let se_name = zip.entry_name(item as usize).as_bytes();
            let se_fname = se_name.rsplit(|&b| b == b'/').next().unwrap_or(se_name);
            if se_fname.eq_ignore_ascii_case(target_fname) {
                return i as u16;
            }
        }
    }

    0xFFFF
}

// TOC scanning helpers (private)

fn toc_find_byte(data: &[u8], start: usize, needle: u8) -> Option<usize> {
    data[start..]
        .iter()
        .position(|&b| b == needle)
        .map(|i| start + i)
}

fn toc_skip_to_gt(data: &[u8], mut pos: usize) -> usize {
    while pos < data.len() {
        if data[pos] == b'>' {
            return pos + 1;
        }
        pos += 1;
    }
    data.len()
}

#[inline]
fn is_toc_delim(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/')
}

#[inline]
fn is_toc_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn toc_trim_ws(data: &[u8]) -> &[u8] {
    let start = data
        .iter()
        .position(|b| !is_toc_ws(*b))
        .unwrap_or(data.len());
    let end = data
        .iter()
        .rposition(|b| !is_toc_ws(*b))
        .map(|p| p + 1)
        .unwrap_or(start);
    if start >= end { &[] } else { &data[start..end] }
}

// ── path helpers ────────────────────────────────────────────────────

/// Resolve a relative `href` against `base_dir`, writing the normalized path
/// into `out`. Returns the number of bytes written.
///
/// Strips `#fragment` and `?query`, normalizes `\` to `/`, handles trailing `/`
/// on `base_dir`, leading `/`, and arbitrary `.` / `..` segments.
pub fn resolve_path(base_dir: &str, href: &str, out: &mut [u8; 512]) -> usize {
    fn push_path<'a>(s: &'a str, segs: &mut [&'a [u8]; 32], seg_count: &mut usize) {
        for part in s.as_bytes().split(|&b| b == b'/' || b == b'\\') {
            if part.is_empty() || part == b"." {
                continue;
            }
            if part == b".." {
                *seg_count = seg_count.saturating_sub(1);
            } else if *seg_count < segs.len() {
                segs[*seg_count] = part;
                *seg_count += 1;
            }
        }
    }

    let href = href.split('#').next().unwrap_or(href);
    let href = href.split('?').next().unwrap_or(href);

    let mut segs: [&[u8]; 32] = [&[]; 32];
    let mut seg_count = 0usize;

    if !href.starts_with('/') && !href.starts_with('\\') && !base_dir.is_empty() {
        push_path(base_dir, &mut segs, &mut seg_count);
    }
    push_path(href, &mut segs, &mut seg_count);

    let mut w = 0usize;
    for (idx, seg) in segs[..seg_count].iter().enumerate() {
        if idx > 0 {
            if w >= out.len() {
                break;
            }
            out[w] = b'/';
            w += 1;
        }
        let copy = seg.len().min(out.len().saturating_sub(w));
        out[w..w + copy].copy_from_slice(&seg[..copy]);
        w += copy;
    }
    w
}

fn find_zip_entry_flexible(zip: &ZipIndex, full_path: &str, raw_href: &str) -> Option<usize> {
    if let Some(i) = zip.find(full_path).or_else(|| zip.find_icase(full_path)) {
        return Some(i);
    }
    // Fallback: match against href stripped of fragment/query/leading slashes
    let clean = raw_href
        .split('#')
        .next()
        .unwrap_or(raw_href)
        .split('?')
        .next()
        .unwrap_or(raw_href)
        .trim_start_matches(['/', '\\', '.']);
    if !clean.is_empty() {
        if let Some(i) = zip.find(clean).or_else(|| zip.find_icase(clean)) {
            return Some(i);
        }
        // Basename match only if unique in archive
        let fname = clean.rsplit(['/', '\\']).next().unwrap_or(clean).as_bytes();
        if !fname.is_empty() {
            let mut match_idx = None;
            for i in 0..zip.count() {
                let en = zip.entry_name(i).as_bytes();
                let ef = en.rsplit(|&b| b == b'/' || b == b'\\').next().unwrap_or(en);
                if ef.eq_ignore_ascii_case(fname) {
                    if match_idx.is_some() {
                        return None;
                    }
                    match_idx = Some(i);
                }
            }
            return match_idx;
        }
    }
    None
}

/// Decode common XML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`,
/// `&#NNN;`, `&#xHHH;`) into `out` while preserving valid UTF-8 boundaries.
fn decode_xml_entities_into(src: &[u8], out: &mut [u8]) -> usize {
    let mut i = 0usize;
    let mut w = 0usize;
    while i < src.len() && w < out.len() {
        if src[i] == b'&'
            && let Some(semi_rel) = src[i + 1..].iter().take(12).position(|&b| b == b';')
        {
            let entity = &src[i + 1..i + 1 + semi_rel];
            let decoded: Option<char> = match entity {
                b"amp" => Some('&'),
                b"lt" => Some('<'),
                b"gt" => Some('>'),
                b"quot" => Some('"'),
                b"apos" => Some('\''),
                b"nbsp" => Some(' '),
                e if e.starts_with(b"#x") || e.starts_with(b"#X") => {
                    core::str::from_utf8(&e[2..])
                        .ok()
                        .and_then(|s| u32::from_str_radix(s, 16).ok())
                        .and_then(char::from_u32)
                }
                e if e.starts_with(b"#") => core::str::from_utf8(&e[1..])
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                let mut utf8 = [0u8; 4];
                let bytes = ch.encode_utf8(&mut utf8).as_bytes();
                if w + bytes.len() <= out.len() {
                    out[w..w + bytes.len()].copy_from_slice(bytes);
                    w += bytes.len();
                    i += semi_rel + 2;
                    continue;
                }
                break;
            }
        }
        // Copy one complete UTF-8 codepoint without splitting multi-byte sequences.
        let b = src[i];
        let clen = if b < 0x80 {
            1
        } else if b & 0xE0 == 0xC0 {
            2
        } else if b & 0xF0 == 0xE0 {
            3
        } else if b & 0xF8 == 0xF0 {
            4
        } else {
            1
        };
        let end = (i + clen).min(src.len());
        let slice = &src[i..end];
        if w + slice.len() > out.len() {
            break;
        }
        out[w..w + slice.len()].copy_from_slice(slice);
        w += slice.len();
        i = end;
    }
    w
}

fn percent_decode(input: &[u8]) -> Vec<u8> {
    if !input.contains(&b'%') {
        return Vec::from(input);
    }

    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'%' && i + 2 < input.len() {
            let hi = hex_nibble(input[i + 1]);
            let lo = hex_nibble(input[i + 2]);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod cover_tests {
    use super::*;

    fn index(names: &[&str]) -> ZipIndex {
        let mut directory = Vec::new();
        for name in names {
            let mut header = [0; 46];
            header[..4].copy_from_slice(b"PK\x01\x02");
            header[28..30].copy_from_slice(&(name.len() as u16).to_le_bytes());
            directory.extend_from_slice(&header);
            directory.extend_from_slice(name.as_bytes());
        }
        let mut zip = ZipIndex::new();
        zip.parse_central_directory(&directory).unwrap();
        zip
    }

    #[test]
    fn resolve_path_handles_trailing_slash_backslashes_and_query() {
        let mut out = [0u8; 512];
        let n = resolve_path("OEBPS/", "./Text\\../Images/cover.jpg?v=1#top", &mut out);
        assert_eq!(&out[..n], b"OEBPS/Images/cover.jpg");
    }

    #[test]
    fn parse_opf_handles_large_opf_entities_and_spine_fallback() {
        let zip = index(&["OEBPS/ch1.xhtml", "OEBPS/ch2.xhtml"]);
        // Build an OPF > 65535 bytes so <spine> sits past u16::MAX!
        let mut opf = Vec::from(
            b"<package><metadata><dc:title>Butcher&#39;s &amp; Crossing</dc:title><dc:creator>John &quot;J&quot; Williams</dc:creator></metadata><manifest>" as &[u8],
        );
        for _ in 0..1400 {
            opf.extend_from_slice(b"<!-- padding padding padding padding padding padding -->");
        }
        assert!(opf.len() > 65536);
        opf.extend_from_slice(
            b"<item id=\"c1\" href=\"ch1.xhtml\"/></manifest><spine><itemref idref=\"c1\"/></spine></package>",
        );

        let mut meta = EpubMeta::new();
        let mut spine = EpubSpine::new();
        parse_opf(&opf, "OEBPS/", &zip, &mut meta, &mut spine).unwrap();
        assert_eq!(meta.title_str(), "Butcher's & Crossing");
        assert_eq!(meta.author_str(), "John \"J\" Williams");
        assert_eq!(spine.len(), 1);
        assert_eq!(zip.entry_name(spine.items[0] as usize), "OEBPS/ch1.xhtml");

        // Broken spine idref falls back to ZIP HTML documents in order.
        let broken = b"<package><manifest></manifest><spine><itemref idref=\"missing\"/></spine></package>";
        parse_opf(broken, "OEBPS", &zip, &mut meta, &mut spine).unwrap();
        assert_eq!(spine.len(), 2);
    }

    #[test]
    fn toc_new_boxed_initialises_unresolved_entries_directly_on_heap() {
        let toc = EpubToc::new_boxed().unwrap();
        assert_eq!(toc.len(), 0);
        assert!(toc.entries.iter().all(|e| e.spine_idx == 0xFFFF));
    }

    #[test]
    fn epub2_cover_metadata_selects_the_referenced_image_not_the_first_picture() {
        let zip = index(&["OPS/Images/diagram.png", "OPS/Images/cover.gif"]);
        let opf = br#"<package><metadata><opf:meta name="cover" content="front"/></metadata>
                <manifest><item id="diagram" href="Images/diagram.png"/>
                <item id="front" href="Images/cover.gif" media-type="image/jpeg"/></manifest></package>"#;
        assert_eq!(find_cover_image(opf, "OPS", &zip), Some(1));
    }

    #[test]
    fn epub3_cover_properties_take_priority_and_resolve_whitespace_percent_encoding_and_case() {
        let zip = index(&["OPS/old.png", "OPS/Images/cover art.gif"]);
        let opf = br#"<package><metadata><meta name="cover" content="old"/></metadata>
                <manifest><item id="old" href="../old.png"/>
                <item id="new" href="../Images/cover%20art.GIF#front" properties="remote-resources
                    cover-image scripted"/></manifest></package>"#;
        assert_eq!(find_cover_image(opf, "OPS/Text", &zip), Some(1));
    }

    #[test]
    fn absent_or_broken_cover_metadata_does_not_promote_an_unrelated_image() {
        let zip = index(&["OPS/picture.png"]);
        let opf = br#"<package><metadata><meta name="cover" content="missing"/></metadata>
                <manifest><item id="picture" href="picture.png" properties="cover-image-extra"/>
                <item id="cover" href="missing.png" properties="cover-image"/></manifest></package>"#;
        assert_eq!(find_cover_image(opf, "OPS", &zip), None);
        assert_eq!(
            find_cover_image(
                b"<manifest><item href=\"picture.png\"/></manifest>",
                "OPS",
                &zip
            ),
            None
        );
    }
}

/// Check if a filename looks like an EPUB (`.epub` or `.epu` for FAT 8.3 truncation).
pub fn is_epub_filename(name: &str) -> bool {
    let b = name.as_bytes();

    if b.len() >= 5 && b[b.len() - 5] == b'.' {
        return b[b.len() - 4..].eq_ignore_ascii_case(b"epub");
    }
    if b.len() >= 4 && b[b.len() - 4] == b'.' {
        return b[b.len() - 3..].eq_ignore_ascii_case(b"epu");
    }

    false
}
