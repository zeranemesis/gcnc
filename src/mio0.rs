//! From-scratch bit-exact reversible codec for Nintendo's "slide" family: `MIO0` and `Yay0`
//! (Nintendo 64 split streams) and `Yaz0` (the interleaved successor also used by N64 games).
//!
//! `MIO0` / `Yay0` layout (big-endian): magic, raw size, offset of the 16-bit pair stream, offset
//! of the literal stream, then 32-bit mask words from 0x10 (1 = literal, 0 = pair).
//! All three encoders share one canonical matcher (longest match, oldest candidate first, one-step
//! lookahead); only the tokens that differ from its prediction are stored in the patch.

/// Largest raw size accepted from a header (the biggest cartridges hold 64 MiB).
const MAX_RAW: usize = 8 << 20;
/// Largest gap accepted between the canonical and the actual offset of a sub-stream.
const MAX_GAP: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Mio0,
    Yay0,
    Yaz0,
    /// `10`, 24-bit size (BIOS of the GBA and DS).
    Lz10,
    /// `11`, the same with long matches (DS, DSi, 3DS).
    Lz11,
    /// Reversed body of a `BLZ` program, see `blz`.
    Blz,
}

impl Layout {
    pub fn detect(src: &[u8]) -> Option<Self> {
        match src.get(..4)? {
            b"MIO0" => Some(Self::Mio0),
            b"Yay0" => Some(Self::Yay0),
            b"Yaz0" => Some(Self::Yaz0),
            _ => None,
        }
    }
    fn magic(self) -> &'static [u8; 4] {
        match self {
            Self::Mio0 => b"MIO0",
            Self::Yay0 => b"Yay0",
            Self::Yaz0 => b"Yaz0",
            Self::Lz10 | Self::Lz11 | Self::Blz => unreachable!("no magic"),
        }
    }
    fn nitro(self) -> bool {
        matches!(self, Self::Lz10 | Self::Lz11 | Self::Blz)
    }
    /// Longest match the encoder looks for; `side` tells the LZ11 encoders apart.
    fn max_len(self, side: &[u8]) -> usize {
        match self {
            Self::Mio0 | Self::Lz10 | Self::Blz => 18,
            Self::Yay0 | Self::Yaz0 => 273,
            Self::Lz11 if side.first().is_some_and(|f| f & LONG != 0) => usize::from(u16::MAX),
            Self::Lz11 => 0x110,
        }
    }
}

/// `side` flags of LZ11: 32-bit size field, and matches longer than 0x110.
const WIDE: u8 = 1;
const LONG: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token {
    Literal,
    /// `(dist in 1..=4096, len in 3..=max_len)`
    Match(u16, u16),
}

pub struct Parsed {
    layout: Layout,
    pub raw: Vec<u8>,
    tokens: Vec<Token>,
    /// Header peculiarities, already in patch form (see `put_gap`).
    side: Vec<u8>,
    /// Exact stream length inside the source slice.
    pub consumed: usize,
}

fn be32(src: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(src.get(at..at + 4)?.try_into().ok()?) as usize)
}

fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(src: &mut &[u8]) -> Result<usize, String> {
    let mut v = 0usize;
    for shift in (0..28).step_by(7) {
        let b = take(src, 1)?[0];
        v |= ((b & 0x7F) as usize) << shift;
        if b < 0x80 {
            return Ok(v);
        }
    }
    Err("bad varint in slide patch".into())
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    let (x, tail) = src.split_at_checked(n).ok_or("short slide patch")?;
    *src = tail;
    Ok(x)
}

/// Padding between two sub-streams: `len << 1 | nonzero`, then the bytes unless all are zero.
fn put_gap(out: &mut Vec<u8>, gap: &[u8]) {
    let nonzero = gap.iter().any(|&b| b != 0);
    put_varint(out, (gap.len() << 1) | usize::from(nonzero));
    if nonzero {
        out.extend_from_slice(gap);
    }
}

fn get_gap(src: &mut &[u8]) -> Result<Vec<u8>, String> {
    let v = get_varint(src)?;
    let n = v >> 1;
    if n > MAX_GAP {
        return Err("bad slide padding".into());
    }
    if v & 1 == 0 {
        Ok(vec![0; n])
    } else {
        Ok(take(src, n)?.to_vec())
    }
}

fn copy_match(raw: &mut Vec<u8>, dist: usize, len: usize, end: usize) -> Option<()> {
    if dist > raw.len() || raw.len() + len > end {
        return None;
    }
    let from = raw.len() - dist;
    for i in from..from + len {
        raw.push(raw[i]);
    }
    Some(())
}

/// Decompress the stream at the start of `src` (which may have trailing data) while recording
/// every token choice. Returns `None` unless the stream is complete and has the canonical shape.
pub fn parse(src: &[u8]) -> Option<Parsed> {
    let layout = Layout::detect(src)?;
    let raw_len = be32(src, 4)?;
    if raw_len == 0 || raw_len > MAX_RAW {
        return None;
    }
    // One pair (2..3 bytes + 1 mask bit) yields at most 273 bytes.
    if raw_len / 137 > src.len() {
        return None;
    }
    if layout == Layout::Yaz0 {
        return parse_interleaved(src, raw_len);
    }
    let pairs = be32(src, 8)?;
    let literals = be32(src, 12)?;
    if pairs < 20 || pairs % 4 != 0 || literals < pairs || literals > src.len() {
        return None;
    }

    let mut raw = Vec::with_capacity(raw_len);
    let mut tokens = Vec::with_capacity(raw_len / 4);
    let (mut mp, mut pp, mut lp) = (16usize, pairs, literals);
    let mut mask = 0u32;
    let mut left = 0u32;
    while raw.len() < raw_len {
        if left == 0 {
            if mp + 4 > pairs {
                return None;
            }
            mask = be32(src, mp)? as u32;
            mp += 4;
            left = 32;
        }
        if mask >> 31 != 0 {
            raw.push(*src.get(lp)?);
            lp += 1;
            tokens.push(Token::Literal);
        } else {
            if pp + 2 > literals {
                return None;
            }
            let v = usize::from(u16::from_be_bytes([src[pp], src[pp + 1]]));
            pp += 2;
            let dist = (v & 0xFFF) + 1;
            let len = match (layout, v >> 12) {
                (Layout::Mio0, n) => n + 3,
                (_, 0) => {
                    lp += 1;
                    usize::from(*src.get(lp - 1)?) + 18
                }
                (_, n) => n + 2,
            };
            copy_match(&mut raw, dist, len, raw_len)?;
            tokens.push(Token::Match(dist as u16, len as u16));
        }
        mask <<= 1;
        left -= 1;
    }
    if mask != 0 || pairs - mp > MAX_GAP || literals - pp > MAX_GAP {
        return None;
    }
    let mut side = Vec::new();
    put_gap(&mut side, &src[mp..pairs]);
    put_gap(&mut side, &src[pp..literals]);
    Some(Parsed {
        layout,
        raw,
        tokens,
        side,
        consumed: lp,
    })
}

fn parse_interleaved(src: &[u8], raw_len: usize) -> Option<Parsed> {
    let mut side = Vec::new();
    put_gap(&mut side, src.get(8..16)?);
    let mut raw = Vec::with_capacity(raw_len);
    let mut tokens = Vec::with_capacity(raw_len / 4);
    let mut p = 16usize;
    let mut mask = 0u8;
    let mut left = 0u32;
    while raw.len() < raw_len {
        if left == 0 {
            mask = *src.get(p)?;
            p += 1;
            left = 8;
        }
        if mask >> 7 != 0 {
            raw.push(*src.get(p)?);
            p += 1;
            tokens.push(Token::Literal);
        } else {
            let v = usize::from(u16::from_be_bytes(src.get(p..p + 2)?.try_into().ok()?));
            p += 2;
            let dist = (v & 0xFFF) + 1;
            let len = if v >> 12 == 0 {
                p += 1;
                usize::from(*src.get(p - 1)?) + 18
            } else {
                (v >> 12) + 2
            };
            copy_match(&mut raw, dist, len, raw_len)?;
            tokens.push(Token::Match(dist as u16, len as u16));
        }
        mask <<= 1;
        left -= 1;
    }
    if mask != 0 {
        return None;
    }
    Some(Parsed {
        layout: Layout::Yaz0,
        raw,
        tokens,
        side,
        consumed: p,
    })
}

/// Decompress the size-prefixed `10` / `11` stream at the start of `src`, giving up early on
/// data that is not one.
pub fn parse_nitro(src: &[u8]) -> Option<Parsed> {
    let layout = match src.first()? {
        0x10 => Layout::Lz10,
        0x11 => Layout::Lz11,
        _ => return None,
    };
    let mut raw_len = u32::from_le_bytes(src.get(..4)?.try_into().ok()?) as usize >> 8;
    let (mut p, mut flags) = (4, 0);
    if raw_len == 0 && layout == Layout::Lz11 {
        raw_len = u32::from_le_bytes(src.get(4..8)?.try_into().ok()?) as usize;
        (p, flags) = (8, WIDE);
    }
    // The first token is always a literal.
    if !(64..=MAX_RAW).contains(&raw_len) || src.get(p)? >> 7 != 0 {
        return None;
    }
    // Most candidates fail within a few bytes: grow on demand.
    let mut raw = Vec::new();
    let mut tokens = Vec::new();
    let (mut mask, mut left, mut matches) = (0u8, 0u32, 0u32);
    while raw.len() < raw_len {
        if left == 0 {
            mask = *src.get(p)?;
            p += 1;
            left = 8;
            // Real encoders find something in the first hundreds of bytes.
            if (matches < 8 && p > 256 && raw.len() * 10 < p * 11) || raw.len() > p * 40 + 65536 {
                return None;
            }
        }
        if mask >> 7 == 0 {
            raw.push(*src.get(p)?);
            p += 1;
            tokens.push(Token::Literal);
        } else {
            let mut v = usize::from(*src.get(p)?);
            p += 1;
            let mut next = |v: usize, n: usize| -> Option<usize> {
                p += n;
                Some(src.get(p - n..p)?.iter().fold(v, |v, &b| v << 8 | usize::from(b)))
            };
            let len = if layout == Layout::Lz10 {
                v = next(v, 1)?;
                (v >> 12) + 3
            } else {
                match v >> 4 {
                    0 => {
                        v = next(v, 2)?;
                        (v >> 12) + 0x11
                    }
                    1 => {
                        v = next(v, 3)?;
                        flags |= LONG;
                        (v >> 12 & 0xFFFF) + 0x111
                    }
                    n => {
                        v = next(v, 1)?;
                        n + 1
                    }
                }
            };
            let dist = (v & 0xFFF) + 1;
            copy_match(&mut raw, dist, len, raw_len)?;
            tokens.push(Token::Match(dist as u16, u16::try_from(len).ok()?));
            matches += 1;
        }
        mask <<= 1;
        left -= 1;
    }
    // Unlikely shapes are chance matches in other data.
    if mask != 0 || matches < 8 || raw_len * 20 < p * 23 || raw_len > p * 40 {
        return None;
    }
    Some(Parsed {
        layout,
        raw,
        tokens,
        side: if layout == Layout::Lz11 { vec![flags] } else { vec![] },
        consumed: p,
    })
}

/// Decompress the reversed body of a `BLZ` program that must yield `raw_len` bytes.
pub fn parse_blz(src: &[u8], raw_len: usize) -> Option<Parsed> {
    if raw_len > src.len() * 9 {
        return None;
    }
    let mut raw = Vec::with_capacity(raw_len);
    let mut tokens = Vec::with_capacity(raw_len / 4);
    let mut p = 0;
    let (mut mask, mut left) = (0u8, 0u32);
    while raw.len() < raw_len {
        if left == 0 {
            mask = *src.get(p)?;
            p += 1;
            left = 8;
        }
        if mask >> 7 == 0 {
            raw.push(*src.get(p)?);
            p += 1;
            tokens.push(Token::Literal);
        } else {
            let v = usize::from(u16::from_be_bytes(src.get(p..p + 2)?.try_into().ok()?));
            p += 2;
            let (dist, len) = ((v & 0xFFF) + 3, (v >> 12) + 3);
            copy_match(&mut raw, dist, len, raw_len)?;
            tokens.push(Token::Match(dist as u16, len as u16));
        }
        mask <<= 1;
        left -= 1;
    }
    (mask == 0 && p == src.len()).then_some(Parsed {
        layout: Layout::Blz,
        raw,
        tokens,
        side: vec![],
        consumed: p,
    })
}

fn build_nitro(layout: Layout, raw: &[u8], tokens: &[Token], side: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(raw.len() / 2 + 64);
    let size = raw.len() as u32;
    if layout == Layout::Blz {
        // The size is in the footer.
    } else if side.first().is_some_and(|f| f & WIDE != 0) {
        out.extend_from_slice(&[0x11, 0, 0, 0]);
        out.extend_from_slice(&size.to_le_bytes());
    } else if size >> 24 != 0 {
        return Err("slide stream too long".into());
    } else {
        let id = if layout == Layout::Lz10 { 0x10 } else { 0x11 };
        out.extend_from_slice(&(size << 8 | id).to_le_bytes());
    }
    let mut pos = 0usize;
    for group in tokens.chunks(8) {
        let at = out.len();
        out.push(0);
        for (i, &t) in group.iter().enumerate() {
            match t {
                Token::Literal => {
                    out.push(raw[pos]);
                    pos += 1;
                }
                Token::Match(dist, len) => {
                    out[at] |= 0x80 >> i;
                    let least = if layout == Layout::Blz { 3 } else { 1 };
                    let d = dist.checked_sub(least).ok_or("bad slide distance")?;
                    let (d, n) = (u32::from(d), u32::from(len));
                    if layout != Layout::Lz11 {
                        out.extend_from_slice(&((n - 3) << 12 | d).to_be_bytes()[2..]);
                    } else if n <= 0x10 {
                        out.extend_from_slice(&((n - 1) << 12 | d).to_be_bytes()[2..]);
                    } else if n <= 0x110 {
                        out.extend_from_slice(&((n - 0x11) << 12 | d).to_be_bytes()[1..]);
                    } else {
                        out.extend_from_slice(&(1 << 28 | (n - 0x111) << 12 | d).to_be_bytes());
                    }
                    pos += usize::from(len);
                }
            }
        }
    }
    Ok(out)
}

/// Lay `tokens` out exactly like the original stream. Token ranges were checked by the caller.
fn build(layout: Layout, raw: &[u8], tokens: &[Token], mut side: &[u8]) -> Result<Vec<u8>, String> {
    if layout.nitro() {
        return build_nitro(layout, raw, tokens, side);
    }
    let mut out = Vec::with_capacity(raw.len() / 2 + 64);
    out.extend_from_slice(layout.magic());
    out.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    let mut pos = 0usize;
    if layout == Layout::Yaz0 {
        let reserved = get_gap(&mut side)?;
        if reserved.len() != 8 {
            return Err("bad Yaz0 reserved field".into());
        }
        out.extend_from_slice(&reserved);
        for group in tokens.chunks(8) {
            let at = out.len();
            out.push(0);
            for (i, &t) in group.iter().enumerate() {
                match t {
                    Token::Literal => {
                        out[at] |= 0x80 >> i;
                        out.push(raw[pos]);
                        pos += 1;
                    }
                    Token::Match(dist, len) => {
                        let nibble = if len >= 18 { 0 } else { len - 2 };
                        out.extend_from_slice(&((nibble << 12) | (dist - 1)).to_be_bytes());
                        if len >= 18 {
                            out.push((len - 18) as u8);
                        }
                        pos += usize::from(len);
                    }
                }
            }
        }
        return Ok(out);
    }

    let gap_pairs = get_gap(&mut side)?;
    let gap_literals = get_gap(&mut side)?;
    let mut pairs = Vec::new();
    let mut literals = Vec::new();
    out.extend_from_slice(&[0; 8]);
    for group in tokens.chunks(32) {
        let mut mask = 0u32;
        for (i, &t) in group.iter().enumerate() {
            match t {
                Token::Literal => {
                    mask |= 0x8000_0000 >> i;
                    literals.push(raw[pos]);
                    pos += 1;
                }
                Token::Match(dist, len) => {
                    let nibble = match layout {
                        Layout::Mio0 => len - 3,
                        _ if len >= 18 => {
                            literals.push((len - 18) as u8);
                            0
                        }
                        _ => len - 2,
                    };
                    pairs.extend_from_slice(&((nibble << 12) | (dist - 1)).to_be_bytes());
                    pos += usize::from(len);
                }
            }
        }
        out.extend_from_slice(&mask.to_be_bytes());
    }
    out.extend_from_slice(&gap_pairs);
    let pairs_at = out.len() as u32;
    out.extend_from_slice(&pairs);
    out.extend_from_slice(&gap_literals);
    let literals_at = out.len() as u32;
    out.extend_from_slice(&literals);
    out[8..12].copy_from_slice(&pairs_at.to_be_bytes());
    out[12..16].copy_from_slice(&literals_at.to_be_bytes());
    Ok(out)
}

const HASH_BITS: usize = 15;
const HASH_MASK: usize = (1 << HASH_BITS) - 1;
const WINDOW: usize = 4096;
/// Chain slots, enough for the widest window.
const RING: usize = 2 * WINDOW;

/// Search strategy of the original encoder; stored as the first patch byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Style(u8);

#[allow(non_upper_case_globals)]
impl Style {
    /// Oldest longest match, one-step lookahead (Nintendo).
    pub const Oldest: Self = Self(0);
    /// Greedy classic LZSS with a binary search tree (Paradigm Entertainment).
    pub const Tree: Self = Self(1);
    /// DS and GBA tools: a combination of the flags below.
    pub const Nitro: Self = Self(8 | Self::NEAREST | Self::GREEDY);
    /// Bottom LZ: distances from 3 to 4098.
    pub const Blz: Self = Self(16 | Self::NEAREST | Self::GREEDY);
    /// Bottom LZ written from the start of the file, so that matches are the longest seen from their other end.
    /// This model is exact or not used at all: it has no overrides.
    pub const Ahead: Self = Self(24);
    const NEAREST: u8 = 1;
    /// Distance 1 is never used (video memory takes 16-bit writes only).
    const FAR: u8 = 2;
    /// The same flag for bottom LZ, whose distances are never so short: a match and its source never overlap.
    const APART: u8 = 2;
    const GREEDY: u8 = 4;

    fn from_id(id: u8) -> Result<Self, String> {
        match id {
            0 | 1 | 8..=24 => Ok(Self(id)),
            _ => Err("bad slide style".into()),
        }
    }
    fn has(self, flag: u8) -> bool {
        self.0 >= 8 && self.0 & flag != 0
    }
    fn min_dist(self) -> usize {
        if self.0 >= 16 {
            3
        } else {
            1 + usize::from(self.has(Self::FAR))
        }
    }
    fn window(self) -> usize {
        if self.0 >= 16 {
            WINDOW + 2
        } else {
            WINDOW
        }
    }
}

/// Deterministic model of the slide encoders. The originals scan the whole window, so the chain
/// is walked to its end, unlike `gc_yaz0`.
pub struct SlideMatcher {
    head: Vec<i32>,
    prev: Vec<i32>,
    tree: Tree,
    cached: Option<Token>,
}

impl SlideMatcher {
    pub fn new() -> Self {
        Self {
            head: vec![-1; 1 << HASH_BITS],
            prev: vec![-1; RING],
            tree: Tree::new(),
            cached: None,
        }
    }
    fn reset(&mut self, style: Style) {
        if style == Style::Tree {
            self.tree.reset();
            return;
        }
        self.head.fill(-1);
        self.prev.fill(-1);
        self.cached = None;
    }
    #[inline(always)]
    fn hash3(raw: &[u8], pos: usize) -> usize {
        ((usize::from(raw[pos]) << 10)
            ^ (usize::from(raw[pos + 1]) << 5)
            ^ usize::from(raw[pos + 2]))
            & HASH_MASK
    }
    #[inline(always)]
    fn insert(&mut self, raw: &[u8], pos: usize) {
        if pos + 3 <= raw.len() {
            let h = Self::hash3(raw, pos);
            self.prev[pos & (RING - 1)] = self.head[h];
            self.head[h] = pos as i32;
        }
    }
    /// Longest match at `pos`, oldest candidate first among equals; length 0 if none.
    fn find(&self, raw: &[u8], pos: usize, max_len: usize, style: Style) -> (usize, usize) {
        if pos + 3 > raw.len() {
            return (0, 0);
        }
        let max_len = max_len.min(raw.len() - pos);
        let min_pos = pos.saturating_sub(style.window());
        // Nothing beats a full-length match at the oldest position (padding runs).
        let nearest = style.has(Style::NEAREST);
        let last = (pos + 1).saturating_sub(style.min_dist());
        if min_pos < last && !nearest {
            let l = common(raw, min_pos, pos, max_len);
            if l == max_len {
                return (pos - min_pos, l);
            }
        }
        let mut best_len = 2usize;
        const NONE: usize = usize::MAX;
        let mut best_pos = NONE;
        let mut cand = self.head[Self::hash3(raw, pos)];
        let apart = style.0 >= 16 && style.has(Style::APART);
        // LZ11 matches are long: bound the comparisons of one search (part of the format).
        let mut work = if style.0 >= 8 { 1 << 17 } else { usize::MAX };
        while cand >= min_pos as i32 {
            let c = cand as usize;
            if c < last && raw[c + best_len - 1] == raw[pos + best_len - 1] && raw[c] == raw[pos] {
                let l = common(raw, c, pos, if apart { max_len.min(pos - c) } else { max_len });
                let Some(rest) = work.checked_sub(l) else {
                    break;
                };
                work = rest;
                if l >= best_len.max(3) && !(nearest && l == best_len && best_pos != NONE) {
                    best_len = l;
                    best_pos = c;
                    if nearest && l == max_len {
                        break;
                    }
                }
            }
            let next = self.prev[c & (RING - 1)];
            if next >= cand {
                break;
            }
            cand = next;
        }
        if best_len >= 3 {
            (pos - best_pos, best_len)
        } else {
            (0, 0)
        }
    }
    /// Predict the token at `pos`; every earlier position must have been inserted.
    fn predict(&mut self, raw: &[u8], pos: usize, max_len: usize, style: Style) -> Token {
        if style == Style::Tree {
            let (dist, len) = self.tree.insert(raw);
            let len = len.min(raw.len() - pos);
            return if len < 3 {
                Token::Literal
            } else {
                Token::Match(dist as u16, len as u16)
            };
        }
        if let Some(t) = self.cached.take() {
            return t;
        }
        let (dist, len) = self.find(raw, pos, max_len, style);
        if len < 3 {
            return Token::Literal;
        }
        if len + 1 < max_len && !style.has(Style::GREEDY) {
            // `pos` itself is a candidate for the lookahead search.
            let h = Self::hash3(raw, pos);
            let (old_head, old_prev) = (self.head[h], self.prev[pos & (RING - 1)]);
            self.insert(raw, pos);
            let (dist2, len2) = self.find(raw, pos + 1, max_len, style);
            self.head[h] = old_head;
            self.prev[pos & (RING - 1)] = old_prev;
            if len2 > len + 1 {
                self.cached = Some(Token::Match(dist2 as u16, len2 as u16));
                return Token::Literal;
            }
        }
        Token::Match(dist as u16, len as u16)
    }
    /// Move past `token`, returning the next position.
    fn advance(&mut self, raw: &[u8], pos: usize, token: Token, style: Style) -> usize {
        let end = match token {
            Token::Literal => pos + 1,
            Token::Match(_, len) => pos + usize::from(len),
        };
        if style == Style::Tree {
            while self.tree.inserted < end {
                self.tree.insert(raw);
            }
            return end;
        }
        for p in pos..end {
            self.insert(raw, p);
        }
        end
    }
}

const NIL: usize = WINDOW;
/// Lookahead of the tree encoder; positions leave its window `TREE_LEN` bytes early.
const TREE_LEN: usize = 18;

/// Binary search tree matcher of the classic LZSS encoder: ties between equally long matches
/// depend on the shape of the tree (the deepest wins), so its exact insertions and deletions are
/// replayed.
struct Tree {
    left: Vec<u16>,
    right: Vec<u16>,
    parent: Vec<u16>,
    /// Positions before this one are in the tree.
    inserted: usize,
}

impl Tree {
    fn new() -> Self {
        Self {
            left: vec![NIL as u16; WINDOW + 257],
            right: vec![NIL as u16; WINDOW + 257],
            parent: vec![NIL as u16; WINDOW + 257],
            inserted: 0,
        }
    }
    fn reset(&mut self) {
        self.left.fill(NIL as u16);
        self.right.fill(NIL as u16);
        self.parent.fill(NIL as u16);
        self.inserted = 0;
    }
    /// Put `new` where `old` hangs under its parent, and detach `old`.
    fn replace(&mut self, old: usize, new: usize) {
        let up = usize::from(self.parent[old]);
        self.parent[new] = up as u16;
        if usize::from(self.right[up]) == old {
            self.right[up] = new as u16;
        } else {
            self.left[up] = new as u16;
        }
        self.parent[old] = NIL as u16;
    }
    fn delete(&mut self, p: usize) {
        if usize::from(self.parent[p]) == NIL {
            return;
        }
        let (l, r) = (usize::from(self.left[p]), usize::from(self.right[p]));
        let q = if r == NIL {
            l
        } else if l == NIL {
            r
        } else {
            let mut q = l;
            if usize::from(self.right[q]) != NIL {
                while usize::from(self.right[q]) != NIL {
                    q = usize::from(self.right[q]);
                }
                let (up, child) = (self.parent[q], self.left[q]);
                self.right[usize::from(up)] = child;
                self.parent[usize::from(child)] = up;
                self.left[q] = l as u16;
                self.parent[l] = q as u16;
            }
            self.right[q] = r as u16;
            self.parent[r] = q as u16;
            q
        };
        self.replace(p, q);
    }
    /// Insert the next position and return the match `(dist, len)` met on the way down.
    fn insert(&mut self, raw: &[u8]) -> (usize, usize) {
        // Past the end the original compares what its ring buffer still holds.
        let byte = |i: usize| match raw.get(i) {
            Some(&b) => b,
            None => i.checked_sub(WINDOW).map_or(0, |i| raw[i]),
        };
        let pos = self.inserted;
        self.inserted += 1;
        let node = pos & (WINDOW - 1);
        self.delete((pos + TREE_LEN - 1) & (WINDOW - 1));
        self.left[node] = NIL as u16;
        self.right[node] = NIL as u16;
        let mut p = WINDOW + 1 + usize::from(raw[pos]);
        let mut greater = true;
        let mut best = (0usize, 0usize);
        loop {
            let side = if greater {
                &mut self.right
            } else {
                &mut self.left
            };
            let next = usize::from(side[p]);
            if next == NIL {
                side[p] = node as u16;
                self.parent[node] = p as u16;
                return best;
            }
            p = next;
            let dist = pos.wrapping_sub(p) & (WINDOW - 1);
            let mut l = 1;
            while l < TREE_LEN && byte(pos + l) == byte(pos - dist + l) {
                l += 1;
            }
            if l >= best.1 {
                best = (dist, l);
                if l == TREE_LEN {
                    break;
                }
            }
            greater = byte(pos + l) >= byte(pos - dist + l);
        }
        // Same key: the new node takes the place of the old one.
        let (l, r) = (self.left[p], self.right[p]);
        self.left[node] = l;
        self.right[node] = r;
        self.parent[usize::from(l)] = node as u16;
        self.parent[usize::from(r)] = node as u16;
        self.replace(p, node);
        best
    }
}

impl Default for SlideMatcher {
    fn default() -> Self {
        Self::new()
    }
}

/// Common prefix length of `raw[a..]` and `raw[b..]`, up to `max`
/// (`b + max <= raw.len()`, `a < b`).
#[inline(always)]
fn common(raw: &[u8], a: usize, b: usize, max: usize) -> usize {
    let mut l = 0usize;
    while l + 8 <= max {
        let x = u64::from_le_bytes(raw[a + l..a + l + 8].try_into().unwrap());
        let y = u64::from_le_bytes(raw[b + l..b + l + 8].try_into().unwrap());
        if x != y {
            return l + ((x ^ y).trailing_zeros() >> 3) as usize;
        }
        l += 8;
    }
    while l < max && raw[a + l] == raw[b + l] {
        l += 1;
    }
    l
}

impl SlideMatcher {
    /// Tokens of `raw` in the `Ahead` style, last first, until `take` refuses one.
    ///
    /// The encoder keeps the nearest of the longest matches, stops at the first of 19 bytes and writes 18 of them.
    fn ahead(&mut self, raw: &[u8], mut take: impl FnMut(Token) -> bool) -> bool {
        const FAR: usize = WINDOW + 1;
        self.head.fill(-1);
        // Distance from the end of each group of three bytes to the previous one of the same hash, 0 if out of reach.
        let mut link = vec![0u16; raw.len() + 1];
        for end in 3..=raw.len() {
            let last = &mut self.head[Self::hash3(raw, end - 3)];
            if *last >= 0 && end - *last as usize <= FAR {
                link[end] = (end - *last as usize) as u16;
            }
            *last = end as i32;
        }
        let mut end = raw.len();
        while end > 0 {
            let (mut dist, mut len) = (0, 2);
            let mut c = end;
            while link[c] != 0 && len < 19 {
                c -= usize::from(link[c]);
                let d = end - c;
                if d > FAR {
                    break;
                }
                let max = d.min(c).min(19);
                if max > len && raw[c - 1 - len] == raw[end - 1 - len] {
                    let l = (0..max).take_while(|k| raw[c - 1 - k] == raw[end - 1 - k]).count();
                    if l > len {
                        (dist, len) = (d, l);
                    }
                }
            }
            let token = if dist == 0 { Token::Literal } else { Token::Match(dist as u16, len.min(18) as u16) };
            if !take(token) {
                return false;
            }
            end -= if dist == 0 { 1 } else { len.min(18) };
        }
        true
    }
}

/// Patch: style, header peculiarities, then `(tokens predicted right: varint, override)` pairs
/// where an override is `0` for a literal, else `len - 2: varint, dist - 1: u16 LE`.
/// `style` is tried first and updated to the best one, so that neighbours start from it.
pub fn encode_patch(m: &mut SlideMatcher, parsed: &Parsed, style: &mut Style) -> Vec<u8> {
    if parsed.layout == Layout::Blz {
        let mut actual = parsed.tokens.iter().rev();
        if m.ahead(&parsed.raw, |t| actual.next() == Some(&t)) {
            return vec![Style::Ahead.0];
        }
    }
    let mut best;
    if parsed.layout.nitro() {
        let blz = parsed.layout == Layout::Blz;
        let far = !parsed.tokens.iter().any(|&t| match t {
            Token::Match(dist, len) => dist == 1 || (blz && len > dist),
            Token::Literal => false,
        });
        let first = style.0 & !Style::FAR | if far { Style::FAR } else { 0 };
        best = overrides(m, parsed, Style(first), parsed.consumed);
        *style = Style(first);
        for flip in 1..4u8 {
            // Good enough: a search costs more than the few bytes it could still save.
            if best.len() * 64 < parsed.consumed {
                break;
            }
            let other = Style(first ^ (flip & 1) * Style::NEAREST ^ (flip >> 1) * Style::GREEDY);
            let trial = overrides(m, parsed, other, best.len());
            if trial.len() < best.len() {
                best = trial;
                *style = other;
            }
        }
    } else {
        best = overrides(m, parsed, *style, usize::MAX);
    }
    if !best.is_empty() && !parsed.layout.nitro() {
        let other = Style(style.0 ^ 1);
        let trial = overrides(m, parsed, other, best.len());
        if trial.len() < best.len() {
            best = trial;
            *style = other;
        }
    }
    let mut patch = Vec::with_capacity(1 + parsed.side.len() + best.len());
    patch.push(style.0);
    patch.extend_from_slice(&parsed.side);
    patch.extend(best);
    patch
}

/// Overrides for `style`. A useless trial (`limit` bytes or more, or half of the stream) is cut
/// short and padded to at least the size of the stream, so that it is never kept.
fn overrides(m: &mut SlideMatcher, parsed: &Parsed, style: Style, limit: usize) -> Vec<u8> {
    let mut patch = Vec::new();
    let mut packed = 0usize;
    m.reset(style);
    let max_len = parsed.layout.max_len(&parsed.side);
    let mut pos = 0usize;
    let mut run = 0usize;
    for &actual in &parsed.tokens {
        if m.predict(&parsed.raw, pos, max_len, style) == actual {
            run += 1;
        } else {
            m.cached = None;
            put_varint(&mut patch, run);
            run = 0;
            match actual {
                Token::Literal => patch.push(0),
                Token::Match(dist, len) => {
                    put_varint(&mut patch, usize::from(len - 2));
                    patch.extend_from_slice(&(dist - 1).to_le_bytes());
                }
            }
        }
        packed += match actual {
            Token::Literal => 9,
            Token::Match(..) => 17,
        };
        // Neither a chance match in other data nor an unknown encoder is worth a full search.
        if patch.len() >= limit || (parsed.layout.nitro() && patch.len() > 64 + packed / 16) {
            patch.resize(patch.len().max(parsed.consumed), 0);
            break;
        }
        pos = m.advance(&parsed.raw, pos, actual, style);
    }
    patch
}

/// Rebuild the exact original stream from its decompressed bytes and its patch.
pub fn reconstruct(
    m: &mut SlideMatcher,
    layout: Layout,
    raw: &[u8],
    patch: &[u8],
) -> Result<Vec<u8>, String> {
    let (&style, patch) = patch.split_first().ok_or("short slide patch")?;
    let style = Style::from_id(style)?;
    let mut p = patch;
    match layout {
        Layout::Lz10 | Layout::Blz => {}
        Layout::Lz11 => {
            if take(&mut p, 1)?[0] & !(WIDE | LONG) != 0 {
                return Err("bad LZ11 flags".into());
            }
        }
        Layout::Yaz0 => {
            get_gap(&mut p)?;
        }
        Layout::Mio0 | Layout::Yay0 => {
            get_gap(&mut p)?;
            get_gap(&mut p)?;
        }
    }
    let side = &patch[..patch.len() - p.len()];
    if style == Style::Ahead {
        if layout != Layout::Blz || !p.is_empty() {
            return Err("bad slide style".into());
        }
        let mut tokens = Vec::with_capacity(raw.len() / 4);
        m.ahead(raw, |t| {
            tokens.push(t);
            true
        });
        tokens.reverse();
        return build(layout, raw, &tokens, side);
    }
    m.reset(style);
    let max_len = layout.max_len(side);
    let mut tokens = Vec::with_capacity(raw.len() / 4);
    let mut pos = 0usize;
    let mut run = if p.is_empty() {
        usize::MAX
    } else {
        get_varint(&mut p)?
    };
    while pos < raw.len() {
        let predicted = m.predict(raw, pos, max_len, style);
        let token = if run > 0 {
            run -= 1;
            predicted
        } else {
            m.cached = None;
            let n = get_varint(&mut p)?;
            let token = if n == 0 {
                Token::Literal
            } else {
                let dist = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap());
                let len = n + 2;
                if usize::from(dist) >= style.window() || len > max_len || len > raw.len() - pos {
                    return Err("bad slide override".into());
                }
                Token::Match(dist + 1, len as u16)
            };
            run = if p.is_empty() {
                usize::MAX
            } else {
                get_varint(&mut p)?
            };
            token
        };
        pos = m.advance(raw, pos, token, style);
        tokens.push(token);
    }
    if !p.is_empty() {
        return Err("trailing slide patch".into());
    }
    build(layout, raw, &tokens, side)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut raw = Vec::new();
        let mut s = 1u32;
        for i in 0..600u32 {
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            raw.extend_from_slice(b"vtx");
            raw.extend_from_slice(&(s >> (16 + i % 9)).to_be_bytes());
            raw.extend(std::iter::repeat_n(0, (s >> 27) as usize));
        }
        raw.extend_from_slice(&[7; 700]);
        raw
    }

    /// Canonical stream for `raw`, i.e. what an empty patch rebuilds.
    fn canonical(layout: Layout, raw: &[u8]) -> Vec<u8> {
        let side: &[u8] = match layout {
            Layout::Yaz0 => &[0, 16],
            _ => &[0, 0, 0],
        };
        reconstruct(&mut SlideMatcher::new(), layout, raw, side).unwrap()
    }

    #[test]
    fn slide_roundtrip_with_tail_and_peculiar_padding() {
        let raw = sample();
        let mut m = SlideMatcher::new();
        for layout in [Layout::Mio0, Layout::Yay0, Layout::Yaz0] {
            let mut stream = canonical(layout, &raw);
            let n = stream.len();
            stream.extend_from_slice(b"next asset");
            let p = parse(&stream).unwrap();
            assert_eq!((p.consumed, &p.raw), (n, &raw));
            let patch = encode_patch(&mut m, &p, &mut { Style::Oldest });
            assert!(patch.len() <= 3, "{layout:?} {}", patch.len());
            assert_eq!(
                reconstruct(&mut m, layout, &raw, &patch).unwrap(),
                stream[..n]
            );
        }
        // Two padding bytes before the literals, as real cartridges have.
        let mut stream = canonical(Layout::Mio0, &raw);
        let at = be32(&stream, 12).unwrap();
        stream.splice(at..at, [0, 9]);
        stream[12..16].copy_from_slice(&(at as u32 + 2).to_be_bytes());
        let p = parse(&stream).unwrap();
        let patch = encode_patch(&mut m, &p, &mut { Style::Oldest });
        assert_eq!(
            reconstruct(&mut m, Layout::Mio0, &raw, &patch).unwrap(),
            stream
        );
    }

    #[test]
    fn slide_tree_style_is_recognized() {
        let raw = sample();
        let mut m = SlideMatcher::new();
        let stream = reconstruct(&mut m, Layout::Mio0, &raw, &[1, 0, 0]).unwrap();
        assert_ne!(stream, canonical(Layout::Mio0, &raw));
        let mut style = Style::Oldest;
        let patch = encode_patch(&mut m, &parse(&stream).unwrap(), &mut style);
        assert_eq!((patch, style), (vec![1, 0, 0], Style::Tree));
    }

    #[test]
    fn slide_overrides_reproduce_a_foreign_encoder() {
        // Literals only, then a match the canonical encoder would not choose.
        let raw = b"abcabcabcabcabcabcabcabcabcabc".to_vec();
        let mut tokens = vec![Token::Literal; 6];
        tokens.push(Token::Match(3, 4));
        tokens.push(Token::Match(6, 18));
        tokens.push(Token::Literal);
        tokens.push(Token::Literal);
        let mut m = SlideMatcher::new();
        for (layout, side) in [
            (Layout::Mio0, &[0u8, 0][..]),
            (Layout::Yay0, &[0, 0]),
            (Layout::Yaz0, &[16]),
        ] {
            let stream = build(layout, &raw, &tokens, side).unwrap();
            let p = parse(&stream).unwrap();
            assert_eq!((&p.raw, &p.tokens), (&raw, &tokens));
            let patch = encode_patch(&mut m, &p, &mut { Style::Oldest });
            assert_eq!(reconstruct(&mut m, layout, &raw, &patch).unwrap(), stream);
        }
    }

    #[test]
    fn slide_rejects_truncated_and_corrupted_input() {
        let raw = sample();
        let mut m = SlideMatcher::new();
        for layout in [Layout::Mio0, Layout::Yay0, Layout::Yaz0] {
            let stream = canonical(layout, &raw);
            for cut in (0..stream.len()).step_by(7) {
                assert!(parse(&stream[..cut]).is_none(), "{layout:?} {cut}");
            }
            let mut s = 7u32;
            for _ in 0..300 {
                s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
                let mut bad = stream.clone();
                let at = (s >> 8) as usize % bad.len();
                bad[at] ^= 1 << (s >> 29);
                // Either refused, or a different but still perfectly reversible stream.
                if let Some(p) = parse(&bad) {
                    let patch = encode_patch(&mut m, &p, &mut { Style::Oldest });
                    let back = reconstruct(&mut m, layout, &p.raw, &patch).unwrap();
                    assert_eq!(back, bad[..p.consumed]);
                }
            }
            // Corrupted patches must fail or produce something else, never panic.
            for _ in 0..300 {
                s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
                let junk: Vec<u8> = (0..(s >> 27))
                    .map(|i| (s >> (i % 24)) as u8 ^ i as u8)
                    .collect();
                let _ = reconstruct(&mut m, layout, &raw, &junk);
            }
        }
    }
}
