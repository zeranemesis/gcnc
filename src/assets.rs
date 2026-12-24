//! File hints never control reconstruction. Unknown bytes stay in the image.
use crate::{gc_disc, gc_thp};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Data,
    Audio,
    Texture,
    Code,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    None,
    Yaz0,
    Lz11,
    Lz10,
    Zlib,
    /// Segment of Nintendo 64 streams (`MIO0`, `Yay0`, `Yaz0`, DEFLATE variants).
    N64(crate::n64::Order),
    /// Program code compressed backwards (DS).
    Blz,
}
pub struct Piece {
    pub start: usize,
    pub end: usize,
    pub kind: Kind,
    pub video: Vec<(usize, usize)>,
    pub container: Container,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u64,
    pub end: u64,
    pub kind: Kind,
    pub container: Container,
}
/// Streamed file-level asset map (lightweight metadata read via Seek/Read without
/// loading multi-GiB images into RAM).
#[derive(Default, Clone, Debug)]
pub struct FileMap {
    pub spans: Vec<Span>,
    pub ctr: bool,
    pub is_gc: bool,
}
#[derive(Default)]
pub struct Map {
    pub parts: Vec<Piece>,
    pub rom: usize,
    pub exe: usize,
    #[allow(dead_code)]
    pub ctr: bool,
    pub is_gc: bool,
}
fn word(x: &[u8], p: usize) -> usize {
    x.get(p..p + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
        .unwrap_or(0)
}
fn word_u64(x: &[u8], p: usize) -> u64 {
    x.get(p..p + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as u64)
        .unwrap_or(0)
}
fn u16_le(x: &[u8], p: usize) -> u16 {
    x.get(p..p + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .unwrap_or(0)
}
fn align64(n: u64) -> Option<u64> {
    n.checked_add(63).map(|v| v & !63)
}
/// If `x` begins with a valid Nintendo 3DS CIA header, return the byte offset
/// of the content section (where the primary NCCH resides).
pub fn cia_content_offset(x: &[u8]) -> Option<usize> {
    if x.len() < 32 || word(x, 0) != 0x2020 || u16_le(x, 4) != 0 {
        return None;
    }
    let off = align64(0x2020)?
        .checked_add(align64(word_u64(x, 8))?)?
        .checked_add(align64(word_u64(x, 12))?)?
        .checked_add(align64(word_u64(x, 16))?)?;
    usize::try_from(off).ok()
}
fn cia_content_offset_u64(x: &[u8]) -> Option<(u64, u64)> {
    if x.len() < 32 || word(x, 0) != 0x2020 || u16_le(x, 4) != 0 {
        return None;
    }
    let off = align64(0x2020)?
        .checked_add(align64(word_u64(x, 8))?)?
        .checked_add(align64(word_u64(x, 12))?)?
        .checked_add(align64(word_u64(x, 16))?)?;
    let content_size = u64::from_le_bytes(x[24..32].try_into().ok()?);
    Some((off, content_size))
}
fn kind(name: &str) -> Kind {
    match name
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "bcstm" | "bcsar" | "bcwav" | "cwav" | "dsp" | "adp" | "ast" | "hps" | "wav" | "brstm"
        | "asr" | "ssm" | "afc" | "aw" | "bnk" | "pck" | "bfstm" | "bfwav" | "bcseq" | "sdat"
        | "strm" | "swar" | "sseq" => Kind::Audio,
        "bctex" | "bclim" | "bcmdl" | "bch" | "tex" | "tpl" | "bti" | "tga" | "bmd" | "bdl"
        | "ctpk" | "cgfx" | "bcres" | "bflim" | "bfres" | "bcfnt" | "bclyt" | "bcptl"
        | "bcskla" | "ncgr" | "nsbtx" | "nsbmd" | "nclr" => Kind::Texture,
        "code" | "dol" | "rel" | "shbin" | "cro" | "crr" | "arm9" | "arm7" => Kind::Code,
        _ => Kind::Data,
    }
}
fn detect_container(header: &[u8], file_len: usize) -> Container {
    if file_len >= 64 && file_len <= (8 << 20) && header.len() >= 8 && &header[..4] == b"Yaz0" {
        let uncomp = u32::from_be_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if (64..=(12 << 20)).contains(&uncomp) {
            return Container::Yaz0;
        }
    }
    if crate::lz11::looks_like_lz11(header, file_len) {
        return Container::Lz11;
    }
    Container::None
}
fn detect_container_ncm(header: &[u8], file_len: usize) -> Container {
    let base = detect_container(header, file_len);
    if base != Container::None {
        return base;
    }
    if crate::lz10::looks_like_lz10(header, file_len) {
        return Container::Lz10;
    }
    if crate::zlib_repack::looks_like_zlib(header, file_len) {
        return Container::Zlib;
    }
    Container::None
}
fn read_at_buf(f: &mut File, off: u64, len: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; len];
    f.seek(SeekFrom::Start(off)).ok()?;
    f.read_exact(&mut buf).ok()?;
    Some(buf)
}
impl FileMap {
    fn add(&mut self, start: u64, n: u64, k: Kind, total: u64) {
        self.add_container(start, n, k, Container::None, total);
    }
    fn add_container(&mut self, start: u64, n: u64, k: Kind, container: Container, total: u64) {
        if n > 0 && start < total {
            let end = start.saturating_add(n).min(total);
            if end > start {
                self.spans.push(Span {
                    start,
                    end,
                    kind: k,
                    container,
                });
            }
        }
    }
    fn scan_ncch_file(&mut self, f: &mut File, base: u64, limit: u64, total: u64, ncm_mode: bool) {
        if limit < 512 || base + 512 > total {
            return;
        }
        let Some(hdr) = read_at_buf(f, base, 512) else {
            return;
        };
        if &hdr[256..260] != b"NCCH" {
            return;
        }
        self.ctr = true;
        let unit = 512u64 << hdr[0x18e].min(7);
        let eo = word_u64(&hdr, 0x1a0).saturating_mul(unit);
        let esz = word_u64(&hdr, 0x1a4).saturating_mul(unit);
        if esz >= 512 && eo + esz <= limit {
            if let Some(exehdr) = read_at_buf(f, base + eo, 512) {
                for rec in exehdr[..160].chunks_exact(16) {
                    let at = 512 + word_u64(rec, 8);
                    let n = word_u64(rec, 12);
                    if n > 0 && at + n <= esz && rec[0] != 0 {
                        let name = String::from_utf8_lossy(&rec[..8]);
                        let start = base + eo + at;
                        let packed = ncm_mode
                            && rec.starts_with(b".code\0")
                            && n <= 16 << 20
                            && read_at_buf(f, start, n as usize).is_some_and(|x| crate::blz::is_packed(&x));
                        let container = if packed { Container::Blz } else { Container::None };
                        self.add_container(start, n, kind(name.trim_end_matches('\0')), container, total);
                    }
                }
            }
        }
        let ro = word_u64(&hdr, 0x1b0).saturating_mul(unit);
        let rsz = word_u64(&hdr, 0x1b4).saturating_mul(unit);
        if rsz < 96 || ro + rsz > limit {
            return;
        }
        let Some(ivfc) = read_at_buf(f, base + ro, 96) else {
            return;
        };
        if !ivfc.starts_with(b"IVFC") {
            return;
        }
        let shift = word(&ivfc, 0x4c);
        if !(9..=20).contains(&shift) {
            return;
        }
        let block = 1u64 << shift;
        let level = (0x60 + word_u64(&ivfc, 8)).next_multiple_of(block);
        if level + 40 > rsz {
            return;
        }
        let Some(lhdr) = read_at_buf(f, base + ro + level, 40) else {
            return;
        };
        if word(&lhdr, 0) != 40 {
            return;
        }
        let file_meta_off = word_u64(&lhdr, 28);
        let file_meta_len = word_u64(&lhdr, 32);
        let data_off = word_u64(&lhdr, 36);
        let level_len = rsz - level;
        if file_meta_off < 40
            || file_meta_len > (32 << 20)
            || file_meta_off + file_meta_len > data_off
            || data_off > level_len
        {
            return;
        }
        let Some(meta) = read_at_buf(f, base + ro + level + file_meta_off, file_meta_len as usize)
        else {
            return;
        };
        let mut p = 0usize;
        while p + 32 <= meta.len() {
            let size = word(&meta, p + 28);
            if size > 4096 || size % 2 != 0 || p + 32 + size > meta.len() {
                break;
            }
            let at = data_off + word_u64(&meta, p + 8);
            let n = word_u64(&meta, p + 16);
            if word(&meta, p + 12) == 0 && word(&meta, p + 20) == 0 && at + n <= level_len && n > 0
            {
                let name: Vec<_> = meta[p + 32..p + 32 + size]
                    .chunks_exact(2)
                    .map(|s| u16::from_le_bytes([s[0], s[1]]))
                    .collect();
                let name_str = String::from_utf16_lossy(&name);
                let abs = base + ro + level + at;
                let container = if n >= 64 && n <= (8 << 20) {
                    read_at_buf(f, abs, 24)
                        .map(|h| detect_container(&h, n as usize))
                        .unwrap_or(Container::None)
                } else {
                    Container::None
                };
                self.add_container(abs, n, kind(&name_str), container, total);
            }
            p += 32 + size.next_multiple_of(4);
        }
    }
    fn scan_nds_file(&mut self, f: &mut File, hdr: &[u8], total: u64, ncm_mode: bool) {
        if hdr.len() < 512 || u16_le(hdr, 0x15c) != 0xCF56 {
            return;
        }
        let arm9_off = word_u64(hdr, 0x20);
        let arm9_len = word_u64(hdr, 0x2c);
        let arm7_off = word_u64(hdr, 0x30);
        let arm7_len = word_u64(hdr, 0x3c);
        if arm9_off >= 0x4000 && arm9_off + arm9_len <= total {
            self.add(arm9_off, arm9_len, Kind::Code, total);
        }
        if arm7_off >= 0x4000 && arm7_off + arm7_len <= total {
            self.add(arm7_off, arm7_len, Kind::Code, total);
        }
        let fnt_off = word_u64(hdr, 0x40);
        let fnt_len = word_u64(hdr, 0x44);
        let fat_off = word_u64(hdr, 0x48);
        let fat_len = word_u64(hdr, 0x4c);
        if fnt_len < 8
            || fnt_len > (16 << 20)
            || fat_len < 8
            || fat_len > (16 << 20)
            || fnt_off + fnt_len > total
            || fat_off + fat_len > total
        {
            return;
        }
        let (Some(fnt), Some(fat)) = (
            read_at_buf(f, fnt_off, fnt_len as usize),
            read_at_buf(f, fat_off, fat_len as usize),
        ) else {
            return;
        };
        let dirs = (u16_le(&fnt, 6) as usize).min(4096);
        let fat_count = fat.len() / 8;
        for d in 0..dirs {
            let entry = d * 8;
            if entry + 8 > fnt.len() {
                break;
            }
            let mut pos = word(&fnt, entry);
            let mut fid = u16_le(&fnt, entry + 4) as usize;
            while pos < fnt.len() {
                let tag = fnt[pos];
                pos += 1;
                if tag == 0 {
                    break;
                }
                let is_dir = (tag & 0x80) != 0;
                let nlen = (tag & 0x7f) as usize;
                if pos + nlen > fnt.len() {
                    break;
                }
                let name = String::from_utf8_lossy(&fnt[pos..pos + nlen]);
                pos += nlen;
                if is_dir {
                    pos = pos.saturating_add(2);
                } else {
                    if fid < fat_count {
                        let s = word_u64(&fat, fid * 8);
                        let e = word_u64(&fat, fid * 8 + 4);
                        if e > s && e <= total {
                            let sz = e - s;
                            let container = if ncm_mode && sz >= 64 && sz <= (8 << 20) {
                                read_at_buf(f, s, 24)
                                    .map(|h| detect_container_ncm(&h, sz as usize))
                                    .unwrap_or(Container::None)
                            } else {
                                Container::None
                            };
                            self.add_container(s, sz, kind(&name), container, total);
                        }
                    }
                    fid += 1;
                }
            }
        }
    }
    /// Lightweight metadata scan across the entire file without loading payloads.
    pub fn scan_file(f: &mut File, total: u64) -> Self {
        Self::scan_file_inner(f, total, false)
    }
    /// Metadata scan for `GC12` (`ncm`) preserving top-level `Yaz0`, `LZ11`, `LZ10`, and `Zlib` files whole.
    pub(crate) fn scan_file_ncm(f: &mut File, total: u64) -> Self {
        Self::scan_file_inner(f, total, true)
    }
    fn scan_file_inner(f: &mut File, total: u64, ncm_mode: bool) -> Self {
        let saved = f.stream_position().ok();
        let mut fm = Self::default();
        if total >= 512 {
            if let Some(hdr) = read_at_buf(f, 0, total.min(4096) as usize) {
                if hdr.get(256..260) == Some(b"NCSD") {
                    fm.ctr = true;
                    for p in (288..352).step_by(8) {
                        let a = word_u64(&hdr, p) * 512;
                        let len = word_u64(&hdr, p + 4) * 512;
                        if len > 0 && a < total {
                            fm.scan_ncch_file(f, a, len.min(total - a), total, ncm_mode);
                        }
                    }
                } else if hdr.get(256..260) == Some(b"NCCH") {
                    fm.scan_ncch_file(f, 0, total, total, ncm_mode);
                } else if let Some((off, csz)) = cia_content_offset_u64(&hdr) {
                    if off + 512 <= total {
                        let limit = if csz > 0 {
                            csz.min(total - off)
                        } else {
                            total - off
                        };
                        fm.scan_ncch_file(f, off, limit, total, ncm_mode);
                    }
                } else if let Ok(gh) = gc_disc::parse_header(&hdr) {
                    fm.is_gc = true;
                    let fst_off = gh.fst_offset as u64;
                    let fst_sz = gh.fst_size as u64;
                    if fst_sz >= 12 && fst_sz <= (64 << 20) && fst_off + fst_sz <= total {
                        if let Some(fst_bytes) = read_at_buf(f, fst_off, fst_sz as usize) {
                            // Reuse parser via tiny synthetic header + FST view if contiguous,
                            // or parse FST entries directly.
                            if let Some(files) = parse_gc_fst_bytes(&fst_bytes, total) {
                                for (off, sz, name) in files {
                                    let container = if sz >= 64
                                        && sz <= (8 << 20)
                                        && (name.ends_with(".szs")
                                            || name.ends_with(".SZS")
                                            || name.ends_with(".arc")
                                            || name.ends_with(".szp"))
                                    {
                                        read_at_buf(f, off, 24)
                                            .map(|h| detect_container(&h, sz as usize))
                                            .unwrap_or(Container::None)
                                    } else {
                                        Container::None
                                    };
                                    fm.add_container(off, sz, kind(&name), container, total);
                                }
                            }
                        }
                    }
                } else {
                    fm.scan_nds_file(f, &hdr, total, ncm_mode);
                }
            }
        }
        fm.spans.sort_by_key(|s| s.start);
        if let Some(pos) = saved {
            let _ = f.seek(SeekFrom::Start(pos));
        }
        fm
    }
}
fn parse_gc_fst_bytes(fst: &[u8], disc_len: u64) -> Option<Vec<(u64, u64, String)>> {
    if fst.len() < 12 {
        return None;
    }
    let total_entries = u32::from_be_bytes([fst[8], fst[9], fst[10], fst[11]]) as usize;
    if total_entries == 0 || total_entries * 12 > fst.len() {
        return None;
    }
    let str_base = total_entries * 12;
    let mut out = Vec::new();
    for i in 1..total_entries {
        let e = &fst[i * 12..(i + 1) * 12];
        if e[0] != 0 {
            continue; // directory
        }
        let name_off = (((e[1] as usize) << 16) | ((e[2] as usize) << 8) | (e[3] as usize))
            .saturating_add(str_base);
        let name = if name_off < fst.len() {
            let end = fst[name_off..]
                .iter()
                .position(|&b| b == 0)
                .map(|p| name_off + p)
                .unwrap_or(fst.len());
            String::from_utf8_lossy(&fst[name_off..end]).into_owned()
        } else {
            String::new()
        };
        let off = u32::from_be_bytes([e[4], e[5], e[6], e[7]]) as u64;
        let sz = u32::from_be_bytes([e[8], e[9], e[10], e[11]]) as u64;
        if sz > 0 && off + sz <= disc_len {
            out.push((off, sz, name));
        }
    }
    Some(out)
}
impl Map {
    /// Replace the parts of a Nintendo 64 image window with its compressed segments, found across
    /// the whole window (streams would straddle ordinary content-defined cuts).
    pub(crate) fn split_n64(
        &mut self,
        x: &[u8],
        order: crate::n64::Order,
        multi: bool,
        threads: usize,
    ) {
        if order == crate::n64::Order::Nitro {
            // Files keep their own cuts; segments may span several small ones.
            let programs = crate::blz::programs(x);
            let mut segments: Vec<_> = crate::n64::segments(x, order, multi, threads)
                .into_iter()
                .filter(|&(s, e)| {
                    let i = programs.partition_point(|p| p.1 <= s);
                    programs.get(i).is_none_or(|p| p.0 >= e)
                })
                .map(|(s, e)| (s, e, Container::N64(order)))
                .chain(programs.iter().map(|&(s, e)| (s, e, Container::Blz)))
                .collect();
            segments.sort_unstable_by_key(|s| s.0);
            self.overlay(segments);
            return;
        }
        self.parts = crate::n64::segments(x, order, multi, threads)
            .into_iter()
            .map(|(start, end)| Piece {
                start,
                end,
                kind: Kind::Data,
                video: vec![],
                container: Container::N64(order),
            })
            .collect();
        self.finalize(x, multi.into());
    }
    /// Isolate the DEFLATE streams of any other image, before ordinary cuts can break them. Videos
    /// and recognized containers stay as they are.
    pub(crate) fn split_disc(&mut self, x: &[u8], multi: bool, threads: usize) {
        let taken: Vec<_> = self
            .parts
            .iter()
            .filter(|p| !p.video.is_empty() || p.container != Container::None)
            .map(|p| (p.start, p.end))
            .collect();
        let segments = crate::n64::disc_segments(x, multi, threads)
            .into_iter()
            .filter(|&(s, e)| {
                let i = taken.partition_point(|p| p.1 <= s);
                taken.get(i).is_none_or(|p| p.0 >= e)
            })
            .map(|(s, e)| (s, e, Container::N64(crate::n64::Order::Disc)))
            .collect();
        self.overlay(segments);
        // The files of an archive are known for sure: they replace what was guessed.
        let packed = crate::blz::archives(x);
        if !packed.is_empty() {
            self.overlay(packed.into_iter().map(|(s, e)| (s, e, Container::Blz)).collect());
        }
    }
    /// Cut sorted, disjoint `segments` out of the parts.
    fn overlay(&mut self, segments: Vec<(usize, usize, Container)>) {
            let mut segments = segments.into_iter().peekable();
            let mut out = Vec::with_capacity(self.parts.len());
            let mut at = 0;
            for mut p in std::mem::take(&mut self.parts) {
                p.start = p.start.max(at);
                while let Some(&(s, e, container)) = segments.peek().filter(|s| s.0 < p.end) {
                    if s > p.start {
                        out.push(Piece {
                            start: p.start,
                            end: s,
                            kind: p.kind,
                            video: vec![],
                            container: Container::None,
                        });
                    }
                    out.push(Piece {
                        start: s,
                        end: e,
                        kind: Kind::Data,
                        video: vec![],
                        container,
                    });
                    segments.next();
                    at = e;
                    p.start = e;
                    p.video.clear();
                    p.container = Container::None;
                }
                if p.start < p.end {
                    out.push(p);
                }
            }
            self.parts = out;
    }
    fn add(&mut self, start: usize, n: usize, name: &str) {
        if n > 0 {
            self.parts.push(Piece {
                start,
                end: start + n,
                kind: kind(name),
                video: vec![],
                container: Container::None,
            });
        }
    }
    fn add_checked(&mut self, x: &[u8], start: usize, n: usize, name: &str) {
        if n > 0 {
            let container = x
                .get(start..start + 24.min(n))
                .map(|h| detect_container(h, n))
                .unwrap_or(Container::None);
            self.parts.push(Piece {
                start,
                end: start + n,
                kind: kind(name),
                video: vec![],
                container,
            });
        }
    }
    fn add_checked_ncm(&mut self, x: &[u8], start: usize, n: usize, name: &str, ncm_mode: bool) {
        if n > 0 {
            let container = x
                .get(start..start + 24.min(n))
                .map(|h| {
                    if ncm_mode {
                        detect_container_ncm(h, n)
                    } else {
                        detect_container(h, n)
                    }
                })
                .unwrap_or(Container::None);
            self.parts.push(Piece {
                start,
                end: start + n,
                kind: kind(name),
                video: vec![],
                container,
            });
        }
    }
    fn partition(&mut self, x: &[u8], base: usize, ncm_mode: bool) {
        if x.get(256..260) != Some(b"NCCH") || x.len() < 512 {
            return;
        }
        let unit = 512usize << x[0x18e].min(7);
        let section = |p| {
            let at = word(x, p) * unit;
            let size = word(x, p + 4) * unit;
            (at, x.get(at..at + size).unwrap_or_default())
        };
        let (eo, e) = section(0x1a0);
        if e.len() >= 512 {
            for rec in e[..160].chunks_exact(16) {
                let at = 512 + word(rec, 8);
                let n = word(rec, 12);
                if n > 0 && at + n <= e.len() && rec[0] != 0 {
                    self.add(
                        base + eo + at,
                        n,
                        String::from_utf8_lossy(&rec[..8]).trim_end_matches('\0'),
                    );
                    // The main program is packed in most games.
                    if ncm_mode && rec.starts_with(b".code\0") && crate::blz::is_packed(&e[at..at + n]) {
                        self.parts.last_mut().unwrap().container = Container::Blz;
                    }
                    self.exe += 1;
                }
            }
        }
        let (ro, r) = section(0x1b0);
        if !r.starts_with(b"IVFC") || r.len() < 96 {
            return;
        }
        let shift = word(r, 0x4c);
        if !(9..=20).contains(&shift) {
            return;
        }
        let block = 1usize << shift;
        let level = (0x60 + word(r, 8)).next_multiple_of(block);
        let Some(l) = r.get(level..) else {
            return;
        };
        if word(l, 0) != 40 {
            return;
        }
        let mut p = word(l, 28);
        let stop = p + word(l, 32);
        let data = word(l, 36);
        if p < 40 || stop > data || data > l.len() {
            return;
        }
        while p + 32 <= stop {
            let size = word(l, p + 28);
            if size > 4096 || size % 2 != 0 || p + 32 + size > stop {
                break;
            }
            let at = data + word(l, p + 8);
            let n = word(l, p + 16);
            if word(l, p + 12) == 0 && word(l, p + 20) == 0 && at + n <= l.len() && n > 0 {
                let name: Vec<_> = l[p + 32..p + 32 + size]
                    .chunks_exact(2)
                    .map(|s| u16::from_le_bytes([s[0], s[1]]))
                    .collect();
                let fname = String::from_utf16_lossy(&name);
                let abs = base + ro + level + at;
                let container = l
                    .get(at..at + 24.min(n))
                    .map(|h| {
                        if ncm_mode {
                            detect_container_ncm(h, n)
                        } else {
                            detect_container(h, n)
                        }
                    })
                    .unwrap_or(Container::None);
                self.parts.push(Piece {
                    start: abs,
                    end: abs + n,
                    kind: kind(&fname),
                    video: vec![],
                    container,
                });
                self.rom += 1;
            }
            p += 32 + size.next_multiple_of(4);
        }
    }
    fn scan_nds(&mut self, x: &[u8], ncm_mode: bool) {
        if x.len() < 512 || u16_le(x, 0x15c) != 0xCF56 {
            return;
        }
        let arm9_off = word(x, 0x20);
        let arm9_len = word(x, 0x2c);
        let arm7_off = word(x, 0x30);
        let arm7_len = word(x, 0x3c);
        if arm9_off >= 0x4000 && arm9_off.saturating_add(arm9_len) <= x.len() {
            self.add(arm9_off, arm9_len, "main.arm9");
        }
        if arm7_off >= 0x4000 && arm7_off.saturating_add(arm7_len) <= x.len() {
            self.add(arm7_off, arm7_len, "sub.arm7");
        }
        let fnt_off = word(x, 0x40);
        let fnt_len = word(x, 0x44);
        let fat_off = word(x, 0x48);
        let fat_len = word(x, 0x4c);
        let (Some(fnt), Some(fat)) = (
            x.get(fnt_off..fnt_off.saturating_add(fnt_len)),
            x.get(fat_off..fat_off.saturating_add(fat_len)),
        ) else {
            return;
        };
        if fnt.len() < 8 || fat.len() < 8 {
            return;
        }
        let dirs = (u16_le(fnt, 6) as usize).min(4096);
        let fat_count = fat.len() / 8;
        for d in 0..dirs {
            let entry = d * 8;
            if entry + 8 > fnt.len() {
                break;
            }
            let mut pos = word(fnt, entry);
            let mut fid = u16_le(fnt, entry + 4) as usize;
            while pos < fnt.len() {
                let tag = fnt[pos];
                pos += 1;
                if tag == 0 {
                    break;
                }
                let is_dir = (tag & 0x80) != 0;
                let nlen = (tag & 0x7f) as usize;
                if pos + nlen > fnt.len() {
                    break;
                }
                let name = String::from_utf8_lossy(&fnt[pos..pos + nlen]);
                pos += nlen;
                if is_dir {
                    pos = pos.saturating_add(2);
                } else {
                    if fid < fat_count {
                        let s = word(fat, fid * 8);
                        let e = word(fat, fid * 8 + 4);
                        if e > s && e <= x.len() {
                            if ncm_mode {
                                self.add_checked_ncm(x, s, e - s, &name, true);
                            } else {
                                self.add(s, e - s, &name);
                            }
                        }
                    }
                    fid += 1;
                }
            }
        }
    }
    /// Build a window Map by intersecting a pre-scanned global `FileMap` with `[base, base + x.len())`.
    pub fn scan_window(x: &[u8], base: u64, file_map: &FileMap, multi: impl Into<Layout>) -> Self {
        let mut m = Self {
            ctr: file_map.ctr,
            is_gc: file_map.is_gc,
            ..Self::default()
        };
        let win_end = base + x.len() as u64;
        let idx = file_map.spans.partition_point(|s| s.end <= base);
        for s in &file_map.spans[idx..] {
            if s.start >= win_end {
                break;
            }
            let a = s.start.max(base) - base;
            let b = s.end.min(win_end) - base;
            if b > a {
                let container = if s.start >= base && s.end <= win_end {
                    s.container
                } else {
                    Container::None
                };
                m.parts.push(Piece {
                    start: a as usize,
                    end: b as usize,
                    kind: s.kind,
                    video: vec![],
                    container,
                });
            }
        }
        m.finalize(x, multi.into());
        m
    }
    #[cfg(test)]
    pub fn scan(x: &[u8]) -> Self {
        Self::scan_layout(x, Layout::Single)
    }
    pub(crate) fn scan_layout(x: &[u8], multi: Layout) -> Self {
        Self::scan_layout_inner(x, multi, false)
    }
    pub(crate) fn scan_layout_ncm(x: &[u8], multi: Layout) -> Self {
        Self::scan_layout_inner(x, multi, true)
    }
    fn scan_layout_inner(x: &[u8], multi: Layout, ncm_mode: bool) -> Self {
        let mut m = Self {
            ctr: crate::format::is_ctr(x),
            ..Self::default()
        };
        if x.get(256..260) == Some(b"NCSD") {
            for p in (288..352).step_by(8) {
                let a = word(x, p) * 512;
                let b = (a + word(x, p + 4) * 512).min(x.len());
                if let Some(part) = x.get(a..b) {
                    m.partition(part, a, ncm_mode);
                }
            }
        } else if x.get(256..260) == Some(b"NCCH") {
            m.partition(x, 0, ncm_mode);
        } else if let Some(off) = cia_content_offset(x) {
            if let Some(part) = x.get(off..) {
                m.partition(part, off, ncm_mode);
            }
        } else if let Ok(files) = gc_disc::parse_header(x).and_then(|h| gc_disc::parse_fst(x, &h)) {
            m.is_gc = true;
            for f in files {
                let end = f.offset + f.size;
                if end > x.len() || f.size == 0 {
                    continue;
                }
                if x[f.offset..end].starts_with(gc_thp::THP_MAGIC)
                    && word_be_frames(&x[f.offset..end]) <= f.size / 12
                {
                    if let Some(part) = gc_thp::partition_thp_file(x, f.offset, f.size) {
                        let mut start = f.offset;
                        // Each group owns all interleaved audio and frame headers up
                        // to the end of the last audio packet. 16-frame GOPs halve I-frame overhead.
                        for g in part.frame_layout.chunks(16) {
                            let last = g.last().unwrap();
                            let stop = f.offset + last.2 as usize + last.3 as usize;
                            if stop - start <= 8 * 1024 * 1024 {
                                let video = g
                                    .iter()
                                    .map(|t| (f.offset + t.0 as usize - start, t.1 as usize))
                                    .collect();
                                m.parts.push(Piece {
                                    start,
                                    end: stop,
                                    kind: Kind::Audio,
                                    video,
                                    container: Container::None,
                                });
                            }
                            start = stop;
                        }
                        continue;
                    }
                }
                if ncm_mode {
                    m.add_checked_ncm(x, f.offset, f.size, &f.path, true);
                } else {
                    m.add_checked(x, f.offset, f.size, &f.path);
                }
            }
        } else {
            m.scan_nds(x, ncm_mode);
        }
        m.finalize(x, multi);
        m
    }
    fn finalize(&mut self, x: &[u8], multi: Layout) {
        self.parts.sort_by_key(|p| p.start);
        let mut start = 0;
        let mut pieces = Vec::new();
        let is_wii = x.get(24..28) == Some(&[0x5D, 0x1C, 0x9E, 0xA3]);
        // Only scan 32 KiB gaps for GameCube LFG junk on real GameCube discs or tiny standalone blocks.
        let check_lfg = self.is_gc || (!self.ctr && !is_wii && x.len() <= (1 << 20));
        for p in std::mem::take(&mut self.parts) {
            if p.start < start {
                continue;
            }
            cut_with_lfg(&mut pieces, x, start, p.start, Kind::Data, multi, check_lfg);
            start = p.end;
            if !p.video.is_empty() || p.container != Container::None {
                pieces.push(p);
            } else {
                cut(&mut pieces, x, p.start, p.end, p.kind, multi);
            }
        }
        cut_with_lfg(&mut pieces, x, start, x.len(), Kind::Data, multi, check_lfg);
        self.parts = pieces;
    }
}
#[derive(Clone, Copy)]
pub(crate) enum Layout {
    Single,
    Library,
    Fine,
    Balanced,
}
impl From<bool> for Layout {
    fn from(multi: bool) -> Self {
        if multi {
            Self::Library
        } else {
            Self::Single
        }
    }
}
/// Cut an unpacked Yaz0/LZ11 raw buffer into content-defined FastCDC chunks for global dedup.
pub fn cut_raw(x: &[u8], kind: Kind) -> Vec<Piece> {
    let mut pieces = Vec::new();
    cut(&mut pieces, x, 0, x.len(), kind, true.into());
    pieces
}
fn word_be_frames(x: &[u8]) -> usize {
    x.get(20..24)
        .map(|v| u32::from_be_bytes(v.try_into().unwrap()) as usize)
        .unwrap_or(0)
}
/// Isolate 32 KiB-aligned GameCube LFG junk blocks inside gaps so they compress 475:1.
fn cut_with_lfg(
    out: &mut Vec<Piece>,
    x: &[u8],
    mut start: usize,
    end: usize,
    kind: Kind,
    multi: Layout,
    check_lfg: bool,
) {
    if !check_lfg || end.saturating_sub(start) < 0x8000 {
        cut(out, x, start, end, kind, multi);
        return;
    }
    let mut blk = start.next_multiple_of(0x8000);
    while blk + 0x8000 <= end {
        if crate::gc_lfg::detect_lfg_block(&x[blk..blk + 0x8000]).is_some() {
            if start < blk {
                cut(out, x, start, blk, kind, multi);
            }
            out.push(Piece {
                start: blk,
                end: blk + 0x8000,
                kind: Kind::Data,
                video: vec![],
                container: Container::None,
            });
            start = blk + 0x8000;
        }
        blk += 0x8000;
    }
    if start < end {
        cut(out, x, start, end, kind, multi);
    }
}
#[inline]
fn uniform_run_len(x: &[u8], start: usize, limit: usize) -> usize {
    let n = limit - start;
    if n < 64 {
        return 0;
    }
    let b = x[start];
    let word = u64::from_ne_bytes([b; 8]);
    let mut p = start;
    // Quick 64-byte probe first so normal data rejects in ~8 cycles.
    for _ in 0..8 {
        if u64::from_ne_bytes(x[p..p + 8].try_into().unwrap()) != word {
            return 0;
        }
        p += 8;
    }
    let max_end = limit.min(start + (1 << 20));
    while p + 8 <= max_end && u64::from_ne_bytes(x[p..p + 8].try_into().unwrap()) == word {
        p += 8;
    }
    while p < max_end && x[p] == b {
        p += 1;
    }
    p - start
}
// Reuse Gear fingerprints, at larger boundaries than the dense codec.
fn cut(out: &mut Vec<Piece>, x: &[u8], mut start: usize, end: usize, kind: Kind, multi: Layout) {
    // In collections cut on exact content boundaries. Rounding relative
    // to the file start prevents resynchronization after unaligned inserts.
    let (floor, shift) = match multi {
        Layout::Single => (16384, 49),
        Layout::Library => (8192, 50),
        Layout::Fine => (128, 55),
        Layout::Balanced => (256, 54),
    };
    while start < end {
        // Fast-path long uniform runs (>= 64 KiB, e.g. Wii/3DS/GC 0x00 or 0xFF padding) up to 1 MiB.
        let run = uniform_run_len(x, start, end);
        if run >= 65536 {
            out.push(Piece {
                start,
                end: start + run,
                kind,
                video: vec![],
                container: Container::None,
            });
            start += run;
            continue;
        }
        let mut stop = end.min(start + 98304);
        if stop - start > floor * 2 {
            let mut fp = 0u64;
            for i in start + floor..stop {
                fp = (fp << 1).wrapping_add(crate::dedup::GEAR[x[i] as usize]);
                if fp >> shift == 0 {
                    stop = if !matches!(multi, Layout::Single) {
                        i + 1
                    } else {
                        (i + 1).next_multiple_of(16).min(stop)
                    };
                    break;
                }
            }
        }
        out.push(Piece {
            start,
            end: stop,
            kind,
            video: vec![],
            container: Container::None,
        });
        start = stop;
    }
}

#[test]
fn scans_both_ctr_sections_and_preserves_gaps() {
    fn set(x: &mut [u8], i: usize, v: u32) {
        x[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut x = vec![0; 16384];
    x[256..260].copy_from_slice(b"NCCH");
    set(&mut x, 416, 2);
    set(&mut x, 420, 2);
    x[1024..1029].copy_from_slice(b".code");
    set(&mut x, 1036, 192);
    set(&mut x, 432, 8);
    set(&mut x, 436, 24);
    x[4096..4100].copy_from_slice(b"IVFC");
    set(&mut x, 4096 + 76, 12);
    let z = &mut x[8192..];
    set(z, 0, 40);
    set(z, 28, 40);
    set(z, 32, 48);
    set(z, 36, 128);
    set(z, 56, 128);
    set(z, 68, 14);
    for (i, c) in b"a.bcstm".iter().enumerate() {
        z[72 + 2 * i] = *c;
    }
    let m = Map::scan(&x);
    assert_eq!((m.exe, m.rom), (1, 1));
    assert!(m
        .parts
        .iter()
        .any(|p| p.kind == Kind::Code && p.start == 1536));
    assert!(m
        .parts
        .iter()
        .any(|p| p.kind == Kind::Audio && p.start == 8320));
    let mut cursor = 0;
    for p in m.parts {
        assert_eq!(cursor, p.start);
        cursor = p.end;
    }
    assert_eq!(cursor, x.len());
    set(&mut x, 8192 + 32, u32::MAX);
    assert_eq!(Map::scan(&x).rom, 0);
}

#[test]
fn packed_programs_of_the_3ds_are_found() {
    use std::io::Write;
    let raw: Vec<u8> = (0..40_000u32).map(|i| (i / 9 * 7) as u8 ^ (i % 4) as u8).collect();
    let mut m = crate::mio0::SlideMatcher::new();
    // No prefix, no padding, matches that never overlap.
    let code = crate::blz::rebuild(&mut m, &raw, &[0, 0, 0, 0, 0, 23]).unwrap();
    let mut x = vec![0u8; 1536];
    x[256..260].copy_from_slice(b"NCCH");
    x[416] = 2;
    x[1024..1029].copy_from_slice(b".code");
    x[1036..1040].copy_from_slice(&(code.len() as u32).to_le_bytes());
    x.extend(&code);
    x.resize(x.len().next_multiple_of(512), 0);
    let sectors = (x.len() / 512 - 2) as u32;
    x[420..424].copy_from_slice(&sectors.to_le_bytes());
    let found = |m: Map| {
        let p = m.parts.iter().find(|p| p.start == 1536).unwrap();
        (p.end - p.start == code.len()).then_some(p.container)
    };
    assert_eq!(found(Map::scan_layout_ncm(&x, false.into())), Some(Container::Blz));
    assert!(found(Map::scan_layout(&x, false.into())) != Some(Container::Blz));
    let mut f = tempfile::tempfile().unwrap();
    f.write_all(&x).unwrap();
    let files = FileMap::scan_file_ncm(&mut f, x.len() as u64);
    assert_eq!(found(Map::scan_window(&x, 0, &files, false)), Some(Container::Blz));
}

#[test]
fn scans_cia_nds_and_streamed_file_map() {
    use std::io::Write;
    fn set32(x: &mut [u8], i: usize, v: u32) {
        x[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn set16(x: &mut [u8], i: usize, v: u16) {
        x[i..i + 2].copy_from_slice(&v.to_le_bytes());
    }
    // 1. Build a synthetic CIA wrapping an NCCH with ExeFS .code
    let mut cia = vec![0u8; 32768];
    set32(&mut cia, 0, 0x2020); // header size
    set16(&mut cia, 4, 0); // type
    set32(&mut cia, 8, 64); // cert
    set32(&mut cia, 12, 64); // ticket
    set32(&mut cia, 16, 64); // tmd
    let c_off = cia_content_offset(&cia).unwrap();
    assert_eq!(c_off, 0x2040 + 192);
    cia[c_off + 256..c_off + 260].copy_from_slice(b"NCCH");
    set32(&mut cia, c_off + 0x1a0, 2); // exefs offset = 1024
    set32(&mut cia, c_off + 0x1a4, 2); // exefs size = 1024
    cia[c_off + 1024..c_off + 1029].copy_from_slice(b".code");
    set32(&mut cia, c_off + 1036, 256);
    assert!(crate::format::is_ctr(&cia));
    let m = Map::scan(&cia);
    assert!(m
        .parts
        .iter()
        .any(|p| p.kind == Kind::Code && p.start == c_off + 1536));
    let mut f = tempfile::tempfile().unwrap();
    f.write_all(&cia).unwrap();
    let fm = FileMap::scan_file(&mut f, cia.len() as u64);
    assert!(fm.ctr);
    assert!(fm
        .spans
        .iter()
        .any(|s| s.kind == Kind::Code && s.start == (c_off + 1536) as u64));
    // Intersect with a small window starting mid-file
    let win_base = (c_off + 1024) as u64;
    let wm = Map::scan_window(&cia[win_base as usize..], win_base, &fm, false);
    assert!(wm
        .parts
        .iter()
        .any(|p| p.kind == Kind::Code && p.start == 512));

    // 2. Build a synthetic NDS ROM with ARM9 + NitroFS audio file
    let mut nds = vec![0u8; 65536];
    set16(&mut nds, 0x15c, 0xCF56); // Nintendo logo CRC16
    set32(&mut nds, 0x20, 0x4000); // ARM9 offset
    set32(&mut nds, 0x2c, 0x1000); // ARM9 size
    set32(&mut nds, 0x40, 0x6000); // FNT offset
    set32(&mut nds, 0x44, 0x100); // FNT size
    set32(&mut nds, 0x48, 0x6200); // FAT offset
    set32(&mut nds, 0x4c, 0x100); // FAT size
                                  // Root directory entry in FNT
    set32(&mut nds, 0x6000, 8); // subtable offset
    set16(&mut nds, 0x6004, 0); // first file id
    set16(&mut nds, 0x6006, 1); // total dirs
    let fname = b"sound.sdat";
    nds[0x6008] = fname.len() as u8;
    nds[0x6009..0x6009 + fname.len()].copy_from_slice(fname);
    nds[0x6009 + fname.len()] = 0;
    // FAT entry 0
    set32(&mut nds, 0x6200, 0x8000);
    set32(&mut nds, 0x6204, 0x9000);
    let nm = Map::scan(&nds);
    assert!(nm
        .parts
        .iter()
        .any(|p| p.kind == Kind::Code && p.start == 0x4000));
    assert!(nm
        .parts
        .iter()
        .any(|p| p.kind == Kind::Audio && p.start == 0x8000));
    let mut nf = tempfile::tempfile().unwrap();
    nf.write_all(&nds).unwrap();
    let nfm = FileMap::scan_file(&mut nf, nds.len() as u64);
    assert!(!nfm.ctr);
    assert!(nfm
        .spans
        .iter()
        .any(|s| s.kind == Kind::Audio && s.start == 0x8000 && s.end == 0x9000));
}
