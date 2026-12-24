//! Nintendo 64 cartridge images: byte order, compressed asset discovery and bijective unpacking.
//!
//! N64 games hold thousands of small compressed assets. One Record 9 recipe therefore covers a
//! whole *segment*: consecutive streams plus the short gaps between them. Its raw side is the
//! concatenation of all decompressed assets, always in cartridge (big-endian) order, so the neural
//! coder sees long runs of plain data; its patch lists the items and their token overrides.
use crate::disc_lz;
use crate::mio0::{self, Layout, SlideMatcher};
use crate::refpack;
use crate::rnc;
use crate::studio_lz;
use crate::zlib_repack::{self as deflate, GzipMatcher};

/// Order of the bytes in a dump. Content decides: file extensions are often wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// `80 37 12 40`, as on the cartridge.
    Big,
    /// `37 80 40 12`, 16-bit words swapped.
    Swap16,
    /// `40 12 37 80`, 32-bit words swapped.
    Swap32,
    /// Not a cartridge of that console: a DS or GBA image, whose streams have no magic but are
    /// aligned to 4 bytes.
    Nitro,
    /// An image of any other console.
    Disc,
}

impl Order {
    /// Recognize a cartridge image from its first word.
    pub fn detect(x: &[u8]) -> Option<Self> {
        if x.len() < 0x1000 {
            return None;
        }
        if x[0x15C..0x15E] == [0x56, 0xCF] || x[4..8] == [0x24, 0xFF, 0xAE, 0x51] {
            return Some(Self::Nitro);
        }
        match x[..4] {
            [0x80, 0x37, 0x12, 0x40] => Some(Self::Big),
            [0x37, 0x80, 0x40, 0x12] => Some(Self::Swap16),
            [0x40, 0x12, 0x37, 0x80] => Some(Self::Swap32),
            _ => None,
        }
    }
    fn from_id(id: u8) -> Result<Self, String> {
        match id {
            0 => Ok(Self::Big),
            1 => Ok(Self::Swap16),
            2 => Ok(Self::Swap32),
            3 => Ok(Self::Nitro),
            4 => Ok(Self::Disc),
            _ => Err("bad N64 byte order".into()),
        }
    }
    fn width(self) -> usize {
        match self {
            Self::Big | Self::Nitro | Self::Disc => 1,
            Self::Swap16 => 2,
            Self::Swap32 => 4,
        }
    }
    /// Convert in place to or from cartridge order. Trailing bytes of a partial word are kept.
    pub fn swap(self, x: &mut [u8]) {
        if self.width() > 1 {
            for w in x.chunks_exact_mut(self.width()) {
                w.reverse();
            }
        }
    }
}

/// Smallest DEFLATE stream accepted: without a checksum, short ones prove little.
const MIN_DEFLATE: usize = 128;
/// Smallest slide stream accepted; these have a real magic and a full header.
const MIN_SLIDE: usize = 24;
/// Smallest RNC stream accepted, header included: two checksums prove it.
const MIN_RNC: usize = 24;
/// First byte of the patch of a `refpack` stream; `disc_lz` uses smaller ones.
const REFPACK: u8 = 0x40;
/// Largest decompressed asset accepted.
const MAX_RAW: usize = 8 << 20;
/// Shorter gaps between two streams stay in their segment as literal items.
const MAX_GAP: usize = 16 << 10;
/// Target raw size of a segment (one neural block).
const SEGMENT: usize = 1 << 20;
/// In collections, segments may end from this size on, at a boundary chosen by content.
const SEGMENT_MIN: usize = 128 << 10;

/// Container framing of an item. The discriminants are part of the archive format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd)]
enum Frame {
    Literal = 0,
    Mio0 = 1,
    Yay0 = 2,
    Yaz0 = 3,
    /// RFC 1950, header bytes kept, Adler-32 recomputed.
    Zlib = 4,
    /// RFC 1952, header bytes kept, CRC-32 and size recomputed.
    Gzip = 5,
    /// Rare: `11 72`, 32-bit size.
    Rare32 = 6,
    /// Rare (GoldenEye): `11 72` alone.
    RareBare = 7,
    /// Rare (Perfect Dark): `11 73`, 24-bit size.
    Rare24 = 8,
    Lz10 = 9,
    Lz11 = 10,
    /// The same, followed by zeros up to a multiple of 4 bytes.
    Lz10Pad = 11,
    Lz11Pad = 12,
    /// DEFLATE without any header (Banjo-Tooie, Conker, `CSO` discs).
    Deflate = 13,
    /// See `disc_lz`, `refpack` when the patch starts with `REFPACK`, and `studio_lz`.
    Disc = 14,
    /// RNC ProPack, both methods.
    Rnc = 15,
}

impl Frame {
    fn from_id(id: usize) -> Result<Self, String> {
        Ok(match id {
            0 => Self::Literal,
            1 => Self::Mio0,
            2 => Self::Yay0,
            3 => Self::Yaz0,
            4 => Self::Zlib,
            5 => Self::Gzip,
            6 => Self::Rare32,
            7 => Self::RareBare,
            8 => Self::Rare24,
            9 => Self::Lz10,
            10 => Self::Lz11,
            11 => Self::Lz10Pad,
            12 => Self::Lz11Pad,
            13 => Self::Deflate,
            14 => Self::Disc,
            15 => Self::Rnc,
            _ => return Err("bad N64 item".into()),
        })
    }
    fn slide(self) -> Option<Layout> {
        match self {
            Self::Mio0 => Some(Layout::Mio0),
            Self::Yay0 => Some(Layout::Yay0),
            Self::Yaz0 => Some(Layout::Yaz0),
            Self::Lz10 | Self::Lz10Pad => Some(Layout::Lz10),
            Self::Lz11 | Self::Lz11Pad => Some(Layout::Lz11),
            _ => None,
        }
    }
}

enum Stream {
    Slide(mio0::Parsed),
    /// Parsed stream, and the header bytes that cannot be recomputed.
    Deflate(deflate::RawDeflate, Vec<u8>),
    Disc(disc_lz::Stream),
    Rnc(rnc::Stream),
    Studio(studio_lz::Stream),
    RefPack(refpack::Stream),
}

struct Asset {
    frame: Frame,
    stream: Stream,
    /// Length of the whole container.
    len: usize,
}

impl Asset {
    fn raw(&self) -> &[u8] {
        match &self.stream {
            Stream::Slide(p) => &p.raw,
            Stream::Deflate(d, _) => d.raw(),
            Stream::Disc(s) => &s.raw,
            Stream::Rnc(s) => &s.raw,
            Stream::RefPack(s) => &s.raw,
            Stream::Studio(s) => &s.raw,
        }
    }
}

#[inline]
fn is_candidate(x: &[u8], i: usize) -> bool {
    match x[i] {
        b'M' => x[i..].starts_with(b"MIO0"),
        b'R' => x[i..].starts_with(b"RNC"),
        b'C' | b'G' => studio_lz::is_magic(&x[i..]),
        0x10 | 0x11 | 0x90 | 0x91 if refpack::is_magic(&x[i..]) => true,
        b'Y' => x[i..].starts_with(b"Yay0") || x[i..].starts_with(b"Yaz0"),
        0x11 => matches!(x.get(i + 1), Some(0x72 | 0x73)),
        0x1F => x[i..].starts_with(&[0x1F, 0x8B, 8]),
        0x78 => matches!(x.get(i + 1), Some(0x01 | 0x5E | 0x9C | 0xDA)),
        _ => false,
    }
}

fn crc32(x: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        *t = (0..8).fold(i as u32, |c, _| (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg()));
    }
    !x.iter().fold(!0u32, |c, &b| {
        (c >> 8) ^ table[usize::from(c as u8 ^ b)]
    })
}

/// Length of a gzip header, if it is well formed.
fn gzip_header_len(x: &[u8]) -> Option<usize> {
    let flags = *x.get(3)?;
    if flags & 0xE0 != 0 {
        return None;
    }
    let mut p = 10usize;
    if flags & 4 != 0 {
        p += 2 + usize::from(u16::from_le_bytes([*x.get(10)?, *x.get(11)?]));
    }
    for bit in [8, 16] {
        if flags & bit != 0 {
            p += x.get(p..)?.iter().take(256).position(|&b| b == 0)? + 1;
        }
    }
    if flags & 2 != 0 {
        p += 2;
    }
    Some(p)
}

/// Fully decode the container at the start of `x`, or reject it.
fn parse_asset(x: &[u8]) -> Option<Asset> {
    if x.len() < 16 {
        return None;
    }
    if x[0] == b'R' {
        let s = rnc::parse(x)?;
        return Some(Asset { frame: Frame::Rnc, len: s.len, stream: Stream::Rnc(s) });
    }
    if refpack::is_magic(x) {
        let s = refpack::parse(x)?;
        return Some(Asset { frame: Frame::Disc, len: s.len, stream: Stream::RefPack(s) });
    }
    if let Some(layout) = Layout::detect(x) {
        let p = mio0::parse(x)?;
        let frame = match layout {
            Layout::Mio0 => Frame::Mio0,
            Layout::Yay0 => Frame::Yay0,
            Layout::Yaz0 => Frame::Yaz0,
            Layout::Lz10 | Layout::Lz11 | Layout::Blz => return None,
        };
        return Some(Asset {
            frame,
            len: p.consumed,
            stream: Stream::Slide(p),
        });
    }
    let done = |frame, d: deflate::RawDeflate, header: &[u8], trailer: usize| {
        Some(Asset {
            frame,
            len: d.end() + trailer,
            stream: Stream::Deflate(d, header.to_vec()),
        })
    };
    match (x[0], x[1]) {
        (0x11, 0x72) => {
            let size = u32::from_be_bytes(x[2..6].try_into().ok()?) as usize;
            if (1..=MAX_RAW).contains(&size) {
                if let Some(d) = deflate::parse_deflate(x, 6, size) {
                    if d.raw().len() == size {
                        return done(Frame::Rare32, d, &[], 0);
                    }
                }
            }
            done(
                Frame::RareBare,
                deflate::parse_deflate(x, 2, MAX_RAW)?,
                &[],
                0,
            )
        }
        (0x11, 0x73) => {
            let size = u32::from_be_bytes([0, x[2], x[3], x[4]]) as usize;
            if size == 0 || size > MAX_RAW {
                return None;
            }
            let d = deflate::parse_deflate(x, 5, size)?;
            if d.raw().len() != size {
                return None;
            }
            done(Frame::Rare24, d, &[], 0)
        }
        (0x1F, 0x8B) => {
            let start = gzip_header_len(x)?;
            let d = deflate::parse_deflate(x, start, MAX_RAW)?;
            let trailer = x.get(d.end()..d.end() + 8)?;
            if trailer[..4] != crc32(d.raw()).to_le_bytes()
                || trailer[4..] != (d.raw().len() as u32).to_le_bytes()
            {
                return None;
            }
            done(Frame::Gzip, d, &x[..start], 8)
        }
        (0x78, b) if deflate::is_zlib_header(0x78, b) => {
            let d = deflate::parse_deflate(x, 2, MAX_RAW)?;
            if *x.get(d.end()..d.end() + 4)? != deflate::adler32(d.raw()).to_be_bytes() {
                return None;
            }
            done(Frame::Zlib, d, &x[..2], 4)
        }
        _ => None,
    }
}

fn nitro_at(x: &[u8], i: usize) -> Option<Asset> {
    if i % 4 != 0 || !matches!(x[i], 0x10 | 0x11) {
        return None;
    }
    let p = mio0::parse_nitro(&x[i..])?;
    let n = p.consumed.next_multiple_of(4);
    let pad = x.get(i + p.consumed..i + n).unwrap_or_default();
    let padded = !pad.is_empty() && pad.iter().all(|&b| b == 0);
    let frame = match (x[i], padded) {
        (0x10, false) => Frame::Lz10,
        (0x10, true) => Frame::Lz10Pad,
        (_, false) => Frame::Lz11,
        (_, true) => Frame::Lz11Pad,
    };
    Some(Asset {
        frame,
        len: if padded { n } else { p.consumed },
        stream: Stream::Slide(p),
    })
}

/// Cheap test for the formats of `studio_lz`. The one without a magic number is aligned in its image, and
/// starts with a literal.
#[inline(always)]
fn studio_at(x: &[u8], i: usize) -> bool {
    match x[i] {
        b'C' | b'G' if studio_lz::is_magic(&x[i..]) => true,
        b if i % 4 == 0 && b & 7 == 1 => x
            .get(i + 1..i + 5)
            .is_some_and(|t| t[2] < 4 && t[3] < 128 && (b > 0x80 || t[..3] != [0; 3])),
        _ => false,
    }
}

fn studio_asset(x: &[u8], i: usize) -> Option<Asset> {
    let s = if studio_at(x, i) { studio_lz::at(&x[i..])? } else { return None };
    Some(Asset { frame: Frame::Disc, len: s.len, stream: Stream::Studio(s) })
}

/// The container at `x[i..]`, if there is one worth isolating.
fn asset_at(x: &[u8], i: usize, order: Order) -> Option<Asset> {
    // These two have a magic number on every console.
    let sure = x[i] == b'R' || refpack::is_magic(&x[i..]);
    if matches!(order, Order::Disc | Order::Nitro) {
        if let Some(a) = studio_asset(x, i) {
            return Some(a);
        }
    }
    if order == Order::Nitro && !sure {
        return nitro_at(x, i);
    }
    if order == Order::Disc && !sure {
        if let Some(s) = disc_lz::at(x, i) {
            return Some(Asset {
                frame: Frame::Disc,
                len: s.len,
                stream: Stream::Disc(s),
            });
        }
    }
    let known = if is_candidate(x, i) { parse_asset(&x[i..]) } else { None };
    let a = match known {
        Some(a) => a,
        None if order == Order::Nitro => return None,
        None if deflate::looks_like_deflate(x, i) => {
            let d = deflate::parse_deflate(x, i, MAX_RAW)?;
            Asset {
                frame: Frame::Deflate,
                len: d.end() - i,
                stream: Stream::Deflate(d, vec![]),
            }
        }
        None => return None,
    };
    let min = match a.stream {
        Stream::Slide(_) | Stream::Disc(_) => MIN_SLIDE,
        // A checksum proves even a short stream.
        Stream::Rnc(_) | Stream::RefPack(_) | Stream::Studio(_) => MIN_RNC,
        Stream::Deflate(..) if matches!(a.frame, Frame::Gzip | Frame::Zlib) => MIN_SLIDE,
        Stream::Deflate(..) => MIN_DEFLATE,
    };
    (a.len >= min).then_some(a)
}

/// `(start, end, raw length)` of a container.
type Found = (usize, usize, usize);

/// All containers of an image in cartridge order, sorted and disjoint.
fn scan(x: &[u8], order: Order, threads: usize) -> Vec<Found> {
    scan_with(x, threads, &|x, i| asset_at(x, i, order))
}
fn scan_with(x: &[u8], threads: usize, find: &(impl Fn(&[u8], usize) -> Option<Asset> + Sync)) -> Vec<Found> {
    const BLOCK: usize = 1 << 18;
    let last = x.len().saturating_sub(MIN_SLIDE);
    let found = crate::format::parallel_map(last.div_ceil(BLOCK), threads, |b| {
        let mut out: Vec<Found> = Vec::new();
        let mut i = b * BLOCK;
        let end = last.min(i + BLOCK);
        while i < end {
            if let Some(a) = find(x, i) {
                out.push((i, i + a.len, a.raw().len()));
                i += a.len;
                continue;
            }
            i += 1;
        }
        out
    });
    let mut out: Vec<Found> = Vec::new();
    for f in found.into_iter().flatten() {
        // A stream that crosses into the next block hides whatever was matched inside it.
        if out.last().is_none_or(|l| f.0 >= l.1) {
            out.push(f);
        }
    }
    out
}

/// Segments of DEFLATE streams (zlib, gzip or without header) and of the formats of `disc_lz` in the
/// image of any other console.
/// Unlike `segments`, a hit needs no known cartridge around it: checksums or complete Huffman
/// codes prove it.
pub fn disc_segments(x: &[u8], multi: bool, threads: usize) -> Vec<(usize, usize)> {
    let found = scan_with(x, threads, &|x, i| {
        if let Some(a) = studio_asset(x, i) {
            return Some(a);
        }
        let likely = match x[i] {
            0x1F | 0x78 | b'R' | 0x10 | 0x11 | 0x90 | 0x91 if is_candidate(x, i) => true,
            _ => deflate::looks_like_deflate(x, i),
        };
        if likely { asset_at(x, i, Order::Big) } else { None }
    });
    // Whatever a stream without a magic number covers cannot hold another one.
    let known = disc_lz::scan(x, threads);
    let mut found = found;
    found.retain(|f| {
        let i = known.partition_point(|k| k.1 <= f.0);
        known.get(i).is_none_or(|k| k.0 >= f.1)
    });
    found.extend(known);
    group(x, disc_lz::disjoint(found), Order::Disc, multi)
}

/// Split an image into segments: `(start, end)` ranges to hand to `unpack`, sorted and disjoint.
/// Uncovered ranges are ordinary data; a byte-swapped image is covered entirely.
pub fn segments(x: &[u8], order: Order, multi: bool, threads: usize) -> Vec<(usize, usize)> {
    let mut swapped = Vec::new();
    let big = if order.width() == 1 {
        x
    } else {
        swapped.extend_from_slice(x);
        order.swap(&mut swapped);
        &swapped
    };
    group(big, scan(big, order, threads), order, multi)
}
/// Join neighbouring streams of `big`, an image in cartridge order, into segments.
fn group(big: &[u8], found: Vec<Found>, order: Order, multi: bool) -> Vec<(usize, usize)> {
    let width = order.width();
    let limit = big.len() / width * width;
    let mut out: Vec<(usize, usize)> = Vec::new();
    // Open segment and its raw size.
    let mut open: Option<(usize, usize, usize)> = None;
    for (start, end, raw) in found {
        // Keep whole words, so that swapping a segment is swapping the image.
        let (a, b) = (start / width * width, end.next_multiple_of(width));
        if b > limit {
            continue;
        }
        if let Some((s, e, n)) = open {
            let n = n + a.saturating_sub(e) + raw;
            // The word shared by two adjacent streams forces them together.
            if a < e || (a - e <= MAX_GAP && n <= SEGMENT) {
                open = Some((s, b, n));
            } else {
                out.push((s, e));
                open = None;
            }
        }
        let (s, e, n) = open.unwrap_or((a, b, raw));
        open = Some((s, e, n));
        if multi && n >= SEGMENT_MIN {
            // Cut after about one stream in eight, wherever the same stream occurs.
            let h = big[start..end]
                .iter()
                .fold(0u32, |h, &b| h.wrapping_mul(0x0100_0193) ^ u32::from(b));
            if (h ^ (h >> 15)) & 7 == 0 {
                out.push((s, e));
                open = None;
            }
        }
    }
    if let Some((s, e, _)) = open {
        out.push((s, e));
    }
    // A cut can fall inside a word shared with the next segment.
    let mut end = 0;
    out.retain(|&(s, e)| {
        let keep = s >= end;
        if keep {
            end = e;
        }
        keep
    });
    if order.width() > 1 {
        let mut all = Vec::with_capacity(out.len() * 2 + big.len() / SEGMENT + 2);
        let mut at = 0;
        for (s, e) in out.into_iter().chain([(limit, limit)]) {
            while at < s {
                let stop = s.min(at + SEGMENT);
                all.push((at, stop));
                at = stop;
            }
            if e > s {
                all.push((s, e));
            }
            at = e;
        }
        return all;
    }
    out
}

/// Length of the `MIO0` or `Yay0` stream at the start of `x`, for images of other consoles.
pub fn slide_len(x: &[u8]) -> Option<usize> {
    if !x.starts_with(b"MIO0") && !x.starts_with(b"Yay0") {
        return None;
    }
    let n = mio0::parse(x)?.consumed;
    (n >= MIN_DEFLATE).then_some(n)
}

/// Whether `x` is one `MIO0` or `Yay0` file, at most padded.
pub fn is_slide_file(x: &[u8]) -> bool {
    slide_len(x).is_some_and(|n| x.len() - n < 64)
}

fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn take<'a>(p: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    let (x, tail) = p.split_at_checked(n).ok_or("short N64 patch")?;
    *p = tail;
    Ok(x)
}

fn get_varint(p: &mut &[u8]) -> Result<usize, String> {
    let mut v = 0usize;
    for shift in (0..28).step_by(7) {
        let b = take(p, 1)?[0];
        v |= usize::from(b & 0x7F) << shift;
        if b < 0x80 {
            return Ok(v);
        }
    }
    Err("bad N64 varint".into())
}

#[derive(Default)]
pub struct N64Workspace {
    slide: SlideMatcher,
    gzip: GzipMatcher,
    disc: disc_lz::Workspace,
    rnc: rnc::Packer,
    refpack: refpack::Packer,
    studio: studio_lz::Workspace,
}

/// Encoder settings that worked for the previous asset: slide, DEFLATE, DS slide, RNC.
type Hint = (mio0::Style, u8, mio0::Style, [u8; 2]);
const HINT: Hint = (mio0::Style::Oldest, 9, mio0::Style::Nitro, [0, 1]);

fn encode_asset(ws: &mut N64Workspace, a: &Asset, hint: &mut Hint) -> Vec<u8> {
    match &a.stream {
        Stream::Slide(p) if a.frame >= Frame::Lz10 => {
            mio0::encode_patch(&mut ws.slide, p, &mut hint.2)
        }
        Stream::Slide(p) => mio0::encode_patch(&mut ws.slide, p, &mut hint.0),
        Stream::Disc(s) => disc_lz::encode_patch(&mut ws.disc, s),
        Stream::Studio(s) => studio_lz::encode_patch(&mut ws.studio, s),
        // Refused when it is no smaller than the stream.
        Stream::Rnc(s) => {
            rnc::encode_patch(&mut ws.rnc, s, &mut hint.3).unwrap_or_else(|| vec![0; a.len])
        }
        Stream::RefPack(s) => {
            let mut patch = vec![REFPACK];
            match refpack::encode_patch(&mut ws.refpack, s, &mut patch) {
                Some(()) => patch,
                None => vec![0; a.len],
            }
        }
        Stream::Deflate(d, header) => {
            let mut patch = Vec::new();
            match a.frame {
                Frame::Gzip => {
                    put_varint(&mut patch, header.len());
                    patch.extend_from_slice(header);
                }
                Frame::Zlib => patch.extend_from_slice(header),
                _ => {}
            }
            patch.extend(deflate::encode_deflate_patch(&mut ws.gzip, d, &mut hint.1));
            patch
        }
    }
}

fn decode_asset(
    ws: &mut N64Workspace,
    frame: Frame,
    raw: &[u8],
    mut patch: &[u8],
) -> Result<Vec<u8>, String> {
    if let Some(layout) = frame.slide() {
        let mut out = mio0::reconstruct(&mut ws.slide, layout, raw, patch)?;
        if matches!(frame, Frame::Lz10Pad | Frame::Lz11Pad) {
            out.resize(out.len().next_multiple_of(4), 0);
        }
        return Ok(out);
    }
    if frame == Frame::Disc {
        if patch.first() == Some(&REFPACK) {
            return refpack::decode(&mut ws.refpack, raw, &patch[1..]);
        }
        if studio_lz::is_patch(patch) {
            return studio_lz::decode(&mut ws.studio, raw, patch);
        }
        return disc_lz::decode(&mut ws.disc, raw, patch);
    }
    if frame == Frame::Rnc {
        return rnc::decode(&mut ws.rnc, raw, patch);
    }
    let size = (raw.len() as u32).to_be_bytes();
    let head = match frame {
        Frame::Zlib => take(&mut patch, 2)?.to_vec(),
        Frame::Gzip => {
            let n = get_varint(&mut patch)?;
            take(&mut patch, n)?.to_vec()
        }
        Frame::Rare32 => [&[0x11, 0x72], &size[..]].concat(),
        Frame::RareBare => vec![0x11, 0x72],
        Frame::Rare24 => [&[0x11, 0x73], &size[1..]].concat(),
        Frame::Deflate => vec![],
        _ => return Err("bad N64 item".into()),
    };
    let mut out = deflate::reconstruct_deflate(&mut ws.gzip, raw, patch, head)?;
    match frame {
        Frame::Zlib => out.extend_from_slice(&deflate::adler32(raw).to_be_bytes()),
        Frame::Gzip => {
            out.extend_from_slice(&crc32(raw).to_le_bytes());
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        }
        _ => {}
    }
    Ok(out)
}

/// Unpack one segment into `(raw, patch)`. Every stream is rebuilt and compared before being
/// accepted; anything else stays as it is, in cartridge order.
///
/// Patch: byte order, then per item `raw length << 4 | frame: varint` and, except for literals,
/// `patch length: varint, patch`.
pub fn unpack(ws: &mut N64Workspace, original: &[u8], order: Order) -> Option<(Vec<u8>, Vec<u8>)> {
    if original.is_empty() || !original.len().is_multiple_of(order.width()) {
        return None;
    }
    let mut x = original.to_vec();
    order.swap(&mut x);
    let mut raw = Vec::with_capacity(x.len() * 2);
    let mut patch = vec![order as u8];
    let mut literal = 0usize;
    let mut hint = HINT;
    let mut i = 0usize;
    while i < x.len() {
        if let Some(a) = asset_at(&x, i, order) {
            let p = encode_asset(ws, &a, &mut hint);
            let small = p.len() * 2 < a.len;
            let exact = |ws: &mut N64Workspace| match &a.stream {
                // The patch comes from comparing these tokens with the same model as the decoder's,
                // so running it again would only cost time.
                Stream::Disc(s) => disc_lz::original(s) == x[i..i + a.len],
                Stream::Studio(s) => studio_lz::original(s) == x[i..i + a.len],
                Stream::Rnc(s) => rnc::original(s).is_some_and(|y| y == x[i..i + a.len]),
                Stream::RefPack(s) => refpack::original(s).is_some_and(|y| y == x[i..i + a.len]),
                _ => decode_asset(ws, a.frame, a.raw(), &p).is_ok_and(|y| y == x[i..i + a.len]),
            };
            if small && exact(ws) {
                if literal > 0 {
                    put_varint(&mut patch, literal << 4);
                    literal = 0;
                }
                put_varint(&mut patch, (a.raw().len() << 4) | a.frame as usize);
                put_varint(&mut patch, p.len());
                patch.extend(p);
                raw.extend_from_slice(a.raw());
                i += a.len;
                continue;
            }
            // Looking for streams inside a refused one could take forever.
            raw.extend_from_slice(&x[i..i + a.len]);
            literal += a.len;
            i += a.len;
            continue;
        }
        raw.push(x[i]);
        literal += 1;
        i += 1;
    }
    if literal > 0 {
        put_varint(&mut patch, literal << 4);
    }
    // Nothing unpacked, or data that reads the same in both byte orders (padding).
    (raw != original).then_some((raw, patch))
}

/// Rebuild the exact bytes of a segment of `expected` bytes.
pub fn rebuild(
    ws: &mut N64Workspace,
    mut raw: &[u8],
    patch: &[u8],
    expected: usize,
) -> Result<Vec<u8>, String> {
    let mut p = patch;
    let order = Order::from_id(take(&mut p, 1)?[0])?;
    let mut out = Vec::new();
    while !p.is_empty() {
        let v = get_varint(&mut p)?;
        let frame = Frame::from_id(v & 15)?;
        let part = take(&mut raw, v >> 4)?;
        if part.is_empty() {
            return Err("empty N64 item".into());
        }
        if frame == Frame::Literal {
            out.extend_from_slice(part);
        } else {
            let n = get_varint(&mut p)?;
            let item = take(&mut p, n)?;
            out.extend(decode_asset(ws, frame, part, item)?);
        }
        if out.len() > expected {
            return Err("N64 segment too long".into());
        }
    }
    if !raw.is_empty() || out.len() != expected {
        return Err("bad N64 segment size".into());
    }
    order.swap(&mut out);
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Nine streams of `RNC` and `RefPack` with the same content.
    pub(crate) fn streams() -> Vec<u8> {
        let mut ws = N64Workspace::default();
        let raw = asset(5, 40_000);
        let items = [
            rnc::decode(&mut ws.rnc, &raw, &[0]).unwrap(),
            rnc::decode(&mut ws.rnc, &raw, &[1 | 1 << 1]).unwrap(),
            refpack::decode(&mut ws.refpack, &raw, &[0x10]).unwrap(),
        ];
        let mut big: Vec<u8> = (0..999u32).map(|i| (i * i >> 3) as u8 | 1).collect();
        for y in items.iter().cycle().take(9) {
            big.extend(y);
            big.extend([9, 8, 7, 6, 5]);
        }
        big.resize(big.len().next_multiple_of(4), 1);
        big
    }

    /// A stream may seem to start in the last bytes of a segment.
    #[test]
    fn segments_may_end_anywhere() {
        let mut ws = N64Workspace::default();
        for n in 1..40 {
            for b in [0, 1, 9, 0x10, 0x11, 0x78, 0x81, 0x89, b'C', b'G', b'M', b'R', b'Y', 0xFF] {
                for order in [Order::Big, Order::Nitro, Order::Disc] {
                    let mut x = vec![b; n];
                    let _ = unpack(&mut ws, &x, order);
                    x[..n - 1].fill(1);
                    let _ = unpack(&mut ws, &x, order);
                    x[n / 2..].fill(0);
                    let _ = unpack(&mut ws, &x, order);
                }
            }
        }
    }

    #[test]
    fn rnc_and_refpack_are_found_on_every_console() {
        let mut ws = N64Workspace::default();
        let raw = asset(5, 40_000);
        let big = streams();
        for order in [Order::Big, Order::Swap16, Order::Swap32, Order::Nitro, Order::Disc] {
            let mut x = big.clone();
            order.swap(&mut x);
            let parts = if order == Order::Disc { disc_segments(&x, false, 2) } else { segments(&x, order, false, 2) };
            let mut total = 0;
            for (s, e) in parts {
                if let Some((raw, patch)) = unpack(&mut ws, &x[s..e], order) {
                    total += raw.len();
                    assert!(rebuild(&mut ws, &raw, &patch, e - s).unwrap() == x[s..e]);
                }
            }
            assert!(total >= 9 * raw.len(), "{order:?}: {total}");
        }
    }

    /// Statistics on real cartridges: `GCNC_N64=<file>;<file>... cargo test survey -- --ignored`.
    #[test]
    #[ignore]
    fn survey_cartridges() {
        let list = std::env::var("GCNC_N64").unwrap_or_default();
        println!("order | frame: streams, packed, raw, patch, bytes refused | rejected candidates | file");
        for path in list.split(';').filter(|p| !p.is_empty()) {
            let Ok(mut x) = std::fs::read(path) else {
                println!("unreadable {path}");
                continue;
            };
            let Some(order) = Order::detect(&x) else {
                println!("not N64 {path}");
                continue;
            };
            order.swap(&mut x);
            let found = scan(&x, order, 4);
            let parts = crate::format::parallel_map_with_state(
                found.len(),
                4,
                N64Workspace::default,
                |ws, i| {
                    let (s, e, _) = found[i];
                    let a = asset_at(&x[s..e], 0, if order == Order::Nitro { order } else { Order::Big }).unwrap();
                    let p = encode_asset(ws, &a, &mut HINT.clone());
                    // An encoder too different from the models is refused.
                    let ok = p.len() * 2 >= a.len || decode_asset(ws, a.frame, a.raw(), &p).unwrap() == x[s..e];
                    (a.frame, a.len, a.raw().len(), p.len(), ok)
                },
            );
            print!("{order:?}");
            for id in 1..16 {
                let frame = Frame::from_id(id).unwrap();
                let of: Vec<_> = parts.iter().filter(|p| p.0 == frame).collect();
                if !of.is_empty() {
                    let sum = |f: fn(&(Frame, usize, usize, usize, bool)) -> usize| {
                        of.iter().map(|p| f(p)).sum::<usize>()
                    };
                    print!(
                        " | {frame:?}: {}, {}, {}, {}, {}",
                        of.len(),
                        sum(|p| p.1),
                        sum(|p| p.2),
                        sum(|p| p.3),
                        sum(|p| if p.3 * 2 >= p.1 { p.1 } else { 0 }),
                    );
                    assert!(of.iter().all(|p| p.4), "rebuild mismatch");
                }
            }
            // Unambiguous magics that were found outside accepted streams.
            let mut at = 0;
            let mut bad = [0usize; 4];
            for &(s, e, _) in found.iter().chain([&(x.len(), x.len(), 0)]) {
                for i in at..s {
                    match x.get(i..i + 4) {
                        Some(b"MIO0") => bad[0] += 1,
                        Some(b"Yay0") => bad[1] += 1,
                        Some(b"Yaz0") => bad[2] += 1,
                        Some([0x1F, 0x8B, 8, _]) => bad[3] += 1,
                        _ => {}
                    }
                }
                at = e;
            }
            let covered: usize = found.iter().map(|f| f.1 - f.0).sum();
            println!(
                " | MIO0/Yay0/Yaz0/gzip rejected {bad:?} | covered {}% | {}",
                covered * 100 / x.len(),
                path.rsplit('/').next().unwrap()
            );
        }
    }

    #[test]
    fn nitro_streams_roundtrip_with_every_style() {
        let mut ws = N64Workspace::default();
        let mut x = vec![0xEE; 0x1000];
        x[0x15C..0x15E].copy_from_slice(&[0x56, 0xCF]);
        assert_eq!(Order::detect(&x), Some(Order::Nitro));
        let mut count = 0;
        for style in (8..16u8).chain([0]) {
            for (frame, side) in [(Frame::Lz10, vec![]), (Frame::Lz11, vec![0]), (Frame::Lz11, vec![1]), (Frame::Lz11, vec![2])] {
                let mut raw = asset(u32::from(style) + 50, 5000);
                raw.extend([7; 900]);
                let patch = [&[style][..], &side].concat();
                let y = decode_asset(&mut ws, frame, &raw, &patch).unwrap();
                let a = nitro_at(&y, 0).unwrap();
                assert!(a.raw() == raw);
                let mut hint = HINT;
                let again = encode_asset(&mut ws, &a, &mut hint);
                assert!(decode_asset(&mut ws, a.frame, &raw, &again).unwrap() == y[..a.len]);
                if style >= 8 {
                    assert!(again.len() < 40, "style {style}: {}", again.len());
                }
                x.extend(&y);
                x.resize(x.len().next_multiple_of(4), 0);
                x.extend([1, 2, 3, 4]);
                count += 1;
            }
        }
        // An unknown encoder is refused, and kept as it is.
        let foreign = decode_asset(&mut ws, Frame::Lz10, &asset(3, 9000), &[1]).unwrap();
        assert!(nitro_at(&foreign, 0).is_some());
        assert!(unpack(&mut ws, &foreign, Order::Nitro).is_none());
        x.extend([0xFF; 5000]);
        assert_eq!(scan(&x, Order::Nitro, 2).len(), count);
        for multi in [false, true] {
            for (s, e) in segments(&x, Order::Nitro, multi, 2) {
                let (raw, patch) = unpack(&mut ws, &x[s..e], Order::Nitro).unwrap();
                assert!(raw.len() > e - s);
                assert!(rebuild(&mut ws, &raw, &patch, e - s).unwrap() == x[s..e]);
                for i in (0..patch.len()).step_by(7) {
                    let mut bad = patch.clone();
                    bad[i] ^= 0x55;
                    let _ = rebuild(&mut ws, &raw, &bad, e - s);
                }
            }
        }
    }

    /// Time per step on a real image: `GCNC_NDS=<file> cargo test nitro_timing -- --ignored`.
    #[test]
    #[ignore]
    fn nitro_timing() {
        let x = std::fs::read(std::env::var("GCNC_NDS").unwrap()).unwrap();
        let t = std::time::Instant::now();
        let found = scan(&x, Order::Nitro, 4);
        let packed: usize = found.iter().map(|f| f.1 - f.0).sum();
        let raw: usize = found.iter().map(|f| f.2).sum();
        println!("scan {:?}: {} streams, {packed} -> {raw}", t.elapsed(), found.len());
        let mut ws = N64Workspace::default();
        let (mut hint, mut total, mut kept, mut styles) = (HINT, 0, 0, [0usize; 16]);
        let mut slow = Vec::new();
        for &(s, e, raw) in &found {
            if t.elapsed().as_secs() > 60 {
                println!("stopped at {s}");
                break;
            }
            let u = std::time::Instant::now();
            let a = asset_at(&x[..e], s, Order::Nitro).unwrap();
            let p = encode_asset(&mut ws, &a, &mut hint);
            total += p.len();
            kept += usize::from(p.len() * 2 < a.len);
            styles[usize::from(p[0])] += 1;
            slow.push((u.elapsed(), s, e - s, raw, p.len()));
        }
        for (s, e) in segments(&x, Order::Nitro, false, 4) {
            let u = std::time::Instant::now();
            let r = unpack(&mut ws, &x[s..e], Order::Nitro);
            if u.elapsed().as_millis() > 300 {
                println!("segment {s} {} {:?} {:?}", e - s, u.elapsed(), r.map(|r| (r.0.len(), r.1.len())));
            }
        }
        println!("segments done {:?}", t.elapsed());
        slow.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        println!("patches {total}, kept {kept}, styles {styles:?}, {:?}\nslowest {:?}", t.elapsed(), &slow[..slow.len().min(12)]);
    }

    fn asset(seed: u32, n: usize) -> Vec<u8> {
        let mut s = seed;
        let mut raw = Vec::with_capacity(n + 40);
        while raw.len() < n {
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            raw.extend_from_slice(&(s >> 20).to_be_bytes());
            raw.extend_from_slice(&[0, 1, 2, (s >> 28) as u8][..(s >> 24 & 3) as usize]);
            raw.extend(std::iter::repeat_n(0xFF, (s >> 16 & 15) as usize));
        }
        raw.truncate(n);
        raw
    }

    /// A cartridge with every kind of stream, short gaps, a long gap and uniform padding.
    pub(crate) fn cartridge() -> (Vec<u8>, usize) {
        let mut ws = N64Workspace::default();
        let mut x = vec![0x80, 0x37, 0x12, 0x40];
        x.extend(asset(9, 5000));
        let gzip = [&[10, 0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 2, 3][..], &[9, 1, 2, 0]].concat();
        let kinds: [(Frame, &[u8]); 10] = [
            (Frame::Mio0, &[0, 0, 0]),
            (Frame::Mio0, &[1, 0, 0]),
            (Frame::Yay0, &[0, 0, 0]),
            (Frame::Yaz0, &[0, 16]),
            (Frame::Zlib, &[0x78, 0xDA, 6, 1, 2, 0]),
            (Frame::Gzip, &gzip),
            (Frame::Rare32, &[9, 1, 2, 0]),
            (Frame::RareBare, &[9, 1, 2, 0]),
            (Frame::Rare24, &[9, 1, 2, 0]),
            (Frame::Deflate, &[9, 1, 2, 0]),
        ];
        let mut count = 0;
        for round in 0..3u32 {
            for (i, (frame, patch)) in kinds.iter().enumerate() {
                let raw = asset(round * 16 + i as u32, 3000 + 777 * i);
                x.extend(decode_asset(&mut ws, *frame, &raw, patch).unwrap());
                x.resize(x.len() + (i * 5) % 7, 0xEE);
                if round == 0 && i == 0 {
                    // A segment of pure padding, identical in every byte order.
                    x.resize(x.len() + 6000, 0xFF);
                }
                count += 1;
            }
            x.extend(asset(99 + round, 4000));
        }
        x.resize(x.len().next_multiple_of(4) + 70_000, 0xFF);
        (x, count)
    }

    #[test]
    fn n64_segments_are_bijective_in_every_byte_order() {
        let (big, count) = cartridge();
        assert_eq!(scan(&big, Order::Big, 2).len(), count);
        let mut ws = N64Workspace::default();
        let mut raws = Vec::new();
        for order in [Order::Big, Order::Swap16, Order::Swap32] {
            let mut x = big.clone();
            order.swap(&mut x);
            assert_eq!(Order::detect(&x), Some(order));
            for multi in [false, true] {
                let mut at = 0;
                let mut all = Vec::new();
                for (s, e) in segments(&x, order, multi, 2) {
                    assert!(s >= at && e > s && e <= x.len());
                    at = e;
                    let Some((raw, patch)) = unpack(&mut ws, &x[s..e], order) else {
                        continue;
                    };
                    assert_eq!(
                        rebuild(&mut ws, &raw, &patch, e - s).unwrap(),
                        x[s..e],
                        "{order:?}"
                    );
                    all.extend(raw);
                }
                raws.push(all.len());
            }
        }
        // Far more data than the image holds: the streams were found in all three orders.
        assert!(raws.iter().all(|&n| n > big.len()), "{raws:?}");
    }

    #[test]
    fn n64_patch_corruption_is_an_error_not_a_panic() {
        let (x, _) = cartridge();
        let mut ws = N64Workspace::default();
        let (s, e) = segments(&x, Order::Big, false, 1)[0];
        let (raw, patch) = unpack(&mut ws, &x[s..e], Order::Big).unwrap();
        for cut in 0..patch.len() {
            assert!(rebuild(&mut ws, &raw, &patch[..cut], e - s).is_err());
        }
        assert!(rebuild(&mut ws, &raw[1..], &patch, e - s).is_err());
        assert!(rebuild(&mut ws, &raw, &patch, e - s - 1).is_err());
        let mut seed = 7u32;
        for _ in 0..300 {
            seed = seed.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            let mut bad = patch.clone();
            let at = (seed >> 8) as usize % bad.len();
            bad[at] ^= 1 << (seed >> 29);
            if let Ok(y) = rebuild(&mut ws, &raw, &bad, e - s) {
                assert_eq!(y.len(), e - s);
            }
        }
        // A damaged image still splits into reversible segments.
        for _ in 0..20 {
            let mut bad = x.clone();
            for _ in 0..40 {
                seed = seed.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
                let at = 4 + (seed >> 8) as usize % (bad.len() - 4);
                bad[at] ^= 1 << (seed >> 29);
            }
            for (s, e) in segments(&bad, Order::Big, false, 1) {
                if let Some((raw, patch)) = unpack(&mut ws, &bad[s..e], Order::Big) {
                    assert_eq!(rebuild(&mut ws, &raw, &patch, e - s).unwrap(), bad[s..e]);
                }
            }
        }
    }
}
