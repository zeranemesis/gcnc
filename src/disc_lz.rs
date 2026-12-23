//! LZ formats of GameCube games that have no magic number, unpacked and rebuilt bit for bit:
//!
//! * Okumura's `LZSS.C` with a little-endian header (F-Zero GX, Super Monkey Ball);
//! * the entries of Mario Party archives: the same encoder with a 1 KiB window, and a relative of
//!   `Yaz0` with 32-bit masks;
//! * `PRS` (Sonic Team).
//!
//! As in `mio0`, a model of the original encoder predicts every token, and a patch only keeps the
//! exceptions. Real discs need almost none.
use crate::format::parallel_map;

const MAX_RAW: usize = 8 << 20;

/// Framing of a stream. The discriminants are part of the archive format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Packed size including this header, raw size (little-endian).
    Okumura = 0,
    /// The same, with a packed size that excludes the header.
    OkumuraBody = 1,
    /// Raw size, 1 (big-endian).
    Party = 2,
    /// Raw size, 2 to 4, raw size again.
    Slide2 = 3,
    Slide3 = 4,
    Slide4 = 5,
    /// No header; an empty long match ends the stream.
    Prs = 6,
}

impl Kind {
    const ALL: [Self; 7] = [
        Self::Okumura,
        Self::OkumuraBody,
        Self::Party,
        Self::Slide2,
        Self::Slide3,
        Self::Slide4,
        Self::Prs,
    ];
    /// Window and longest match of the encoders with a search tree.
    fn ring(self) -> Option<(usize, usize)> {
        match self {
            Self::Okumura | Self::OkumuraBody => Some((4096, 18)),
            Self::Party => Some((1024, 66)),
            _ => None,
        }
    }
    fn window(self) -> usize {
        match self {
            Self::Party => 1024,
            Self::Prs => 8191,
            _ => 4096,
        }
    }
    fn lengths(self) -> std::ops::RangeInclusive<usize> {
        match self {
            Self::Okumura | Self::OkumuraBody => 3..=18,
            Self::Party => 3..=66,
            Self::Prs => 2..=256,
            _ => 3..=273,
        }
    }
    fn header(self, raw: usize, body: usize) -> Vec<u8> {
        let raw = raw as u32;
        match self {
            Self::Okumura => [(body as u32 + 8).to_le_bytes(), raw.to_le_bytes()].concat(),
            Self::OkumuraBody => [(body as u32).to_le_bytes(), raw.to_le_bytes()].concat(),
            Self::Party => [raw, 1].map(u32::to_be_bytes).concat(),
            Self::Slide2 | Self::Slide3 | Self::Slide4 => {
                [raw, self as u32 - 1, raw].map(u32::to_be_bytes).concat()
            }
            Self::Prs => vec![],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Token {
    Literal,
    /// Distance and length.
    Match(u16, u16),
}

impl Token {
    fn new(dist: usize, len: usize) -> Self {
        Self::Match(dist as u16, len as u16)
    }
    fn len(self) -> usize {
        match self {
            Self::Literal => 1,
            Self::Match(_, len) => len.into(),
        }
    }
}

pub struct Stream {
    kind: Kind,
    pub raw: Vec<u8>,
    tokens: Vec<Token>,
    /// Length of the stream, header included.
    pub len: usize,
}

/// Decompressed bytes and tokens so far, with the checks that reject other data early.
struct Output {
    raw: Vec<u8>,
    tokens: Vec<Token>,
    matches: usize,
    end: usize,
    kind: Kind,
    /// Tokens to have before the next comparison with the original encoder.
    check: usize,
}

impl Output {
    fn new(kind: Kind, end: usize) -> Self {
        Self {
            raw: Vec::new(),
            tokens: Vec::new(),
            matches: 0,
            end,
            kind,
            check: 64,
        }
    }
    fn literal(&mut self, b: Option<&u8>) -> Option<()> {
        (self.raw.len() < self.end).then_some(())?;
        self.raw.push(*b?);
        self.tokens.push(Token::Literal);
        Some(())
    }
    /// `zeros` is how many of the zeros in front of the data the encoder searches.
    fn copy(&mut self, dist: usize, len: usize, zeros: usize) -> Option<()> {
        let n = self.raw.len();
        if n + len > self.end || dist > n + zeros {
            return None;
        }
        for i in n..n + len {
            self.raw.push(i.checked_sub(dist).map_or(0, |i| self.raw[i]));
        }
        self.tokens.push(Token::new(dist, len));
        self.matches += 1;
        Some(())
    }
    /// Whether the original encoder could have produced the `read` bytes read so far. Without this,
    /// other data can look like a stream for megabytes.
    fn plausible(&mut self, read: usize) -> Option<()> {
        if self.matches < 8 && read >= 256 && self.raw.len() * 10 < read * 11 {
            return None;
        }
        if self.tokens.len() < self.check {
            return Some(());
        }
        self.check *= 8;
        thread_local!(static MODEL: std::cell::RefCell<Workspace> = Default::default());
        MODEL.with_borrow_mut(|ws| ws.agrees(self)).then_some(())
    }
    fn finish(self, kind: Kind, len: usize) -> Option<Stream> {
        (self.matches >= 4 && self.raw.len() > len).then_some(Stream {
            kind,
            raw: self.raw,
            tokens: self.tokens,
            len,
        })
    }
}

fn parse_ring(kind: Kind, body: &[u8], raw_len: usize) -> Option<(Output, usize)> {
    let (n, f) = kind.ring()?;
    // Bits of the second byte that belong to the length.
    let low = if f == 18 { 15usize } else { 63 };
    let mut out = Output::new(kind, raw_len);
    let (mut p, mut mask, mut left) = (0usize, 0u8, 0u32);
    while out.raw.len() < raw_len {
        if left == 0 {
            mask = *body.get(p)?;
            p += 1;
            left = 8;
            out.plausible(p)?;
        }
        if mask & 1 != 0 {
            out.literal(body.get(p))?;
            p += 1;
        } else {
            let (a, b) = (usize::from(*body.get(p)?), usize::from(*body.get(p + 1)?));
            p += 2;
            let at = a | (b & !low) << (8 - low.count_ones());
            let dist = (out.raw.len() + n - f).wrapping_sub(at + 1) % n + 1;
            out.copy(dist, (b & low) + 3, f)?;
        }
        mask >>= 1;
        left -= 1;
    }
    (mask == 0).then_some((out, p))
}

fn parse_slide(body: &[u8], raw_len: usize) -> Option<(Output, usize)> {
    let mut out = Output::new(Kind::Slide4, raw_len);
    let (mut p, mut mask, mut left) = (0usize, 0u32, 0u32);
    while out.raw.len() < raw_len {
        if left == 0 {
            mask = u32::from_be_bytes(body.get(p..p + 4)?.try_into().ok()?);
            p += 4;
            left = 32;
            out.plausible(p)?;
        }
        if mask >> 31 != 0 {
            out.literal(body.get(p))?;
            p += 1;
        } else {
            let v = usize::from(u16::from_be_bytes(body.get(p..p + 2)?.try_into().ok()?));
            p += 2;
            let len = if v >> 12 == 0 {
                p += 1;
                usize::from(*body.get(p - 1)?) + 18
            } else {
                (v >> 12) + 2
            };
            out.copy((v & 0xFFF) + 1, len, 0)?;
        }
        mask <<= 1;
        left -= 1;
    }
    (mask == 0).then_some((out, p))
}

/// Whether the first matches stay inside the data. This rules out nearly everything else before any
/// allocation.
fn starts_prs(x: &[u8]) -> bool {
    let (mut p, mut len, mut same) = (0, 0, 0);
    let (mut mask, mut left) = (0u8, 0);
    let mut bit = |p: &mut usize| {
        if left == 0 {
            mask = *x.get(*p)?;
            *p += 1;
            left = 8;
        }
        let b = mask & 1;
        mask >>= 1;
        left -= 1;
        Some(b)
    };
    let mut token = || {
        let dist = if bit(&mut p)? != 0 {
            // Equal bytes are never many literals.
            same = if x.get(p)? == x.get(p + 1)? { same + 1 } else { 0 };
            p += 1;
            len += 1;
            return (same < 4).then_some(());
        } else if bit(&mut p)? != 0 {
            let v = usize::from(u16::from_le_bytes(x.get(p..p + 2)?.try_into().ok()?));
            p += 2;
            len += (v & 7) + 2;
            if v & 7 == 0 {
                len += usize::from(*x.get(p)?);
                p += 1;
            }
            8192 - (v >> 3)
        } else {
            len += usize::from(bit(&mut p)? << 1 | bit(&mut p)?) + 2;
            p += 1;
            256 - usize::from(*x.get(p - 1)?)
        };
        // `len` already counts this match, which only makes the test weaker.
        (dist < len).then_some(())
    };
    (0..48).all(|_| token().is_some())
}

fn parse_prs(x: &[u8]) -> Option<(Output, usize)> {
    if !starts_prs(x) {
        return None;
    }
    let mut out = Output::new(Kind::Prs, MAX_RAW);
    let (mut p, mut mask, mut left) = (0usize, 0u8, 0u32);
    loop {
        let mut bit = |p: &mut usize| {
            if left == 0 {
                mask = *x.get(*p)?;
                *p += 1;
                left = 8;
            }
            let b = mask & 1;
            mask >>= 1;
            left -= 1;
            Some(b)
        };
        if bit(&mut p)? != 0 {
            out.literal(x.get(p))?;
            p += 1;
            out.plausible(p)?;
        } else if bit(&mut p)? != 0 {
            let v = usize::from(u16::from_le_bytes(x.get(p..p + 2)?.try_into().ok()?));
            p += 2;
            if v == 0 {
                return (mask == 0).then_some((out, p));
            }
            let len = if v & 7 == 0 {
                p += 1;
                usize::from(*x.get(p - 1)?) + 1
            } else {
                (v & 7) + 2
            };
            out.copy(8192 - (v >> 3), len, 0)?;
        } else {
            let len = usize::from(bit(&mut p)? << 1 | bit(&mut p)?) + 2;
            out.copy(256 - usize::from(*x.get(p)?), len, 0)?;
            p += 1;
        }
    }
}

fn build(kind: Kind, raw: &[u8], tokens: &[Token]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2 + 64);
    let mut pos = 0usize;
    match kind {
        Kind::Prs => {
            // Place of the current control byte, and its bits in use.
            let (mut at, mut used) = (0usize, 8u32);
            let mut bits = |out: &mut Vec<u8>, bits: &[usize]| {
                for &b in bits {
                    if used == 8 {
                        at = out.len();
                        out.push(0);
                        used = 0;
                    }
                    out[at] |= (b as u8) << used;
                    used += 1;
                }
            };
            for &t in tokens {
                match t {
                    Token::Literal => {
                        bits(&mut out, &[1]);
                        out.push(raw[pos]);
                    }
                    Token::Match(dist, len) => {
                        let (dist, len) = (usize::from(dist), usize::from(len));
                        let far = (8192 - dist) << 3;
                        if len <= 5 && dist <= 256 {
                            bits(&mut out, &[0, 0, (len - 2) >> 1, (len - 2) & 1]);
                            out.push((256 - dist) as u8);
                        } else if (3..=9).contains(&len) {
                            bits(&mut out, &[0, 1]);
                            out.extend_from_slice(&((far | (len - 2)) as u16).to_le_bytes());
                        } else {
                            bits(&mut out, &[0, 1]);
                            out.extend_from_slice(&(far as u16).to_le_bytes());
                            out.push((len - 1) as u8);
                        }
                    }
                }
                pos += t.len();
            }
            bits(&mut out, &[0, 1]);
            out.extend_from_slice(&[0, 0]);
        }
        Kind::Slide2 | Kind::Slide3 | Kind::Slide4 => {
            for group in tokens.chunks(32) {
                let at = out.len();
                out.extend_from_slice(&[0; 4]);
                let mut mask = 0u32;
                for (i, &t) in group.iter().enumerate() {
                    match t {
                        Token::Literal => {
                            mask |= 0x8000_0000 >> i;
                            out.push(raw[pos]);
                        }
                        Token::Match(dist, len) => {
                            let nibble = if len >= 18 { 0 } else { len - 2 };
                            out.extend_from_slice(&(nibble << 12 | (dist - 1)).to_be_bytes());
                            if len >= 18 {
                                out.push((len - 18) as u8);
                            }
                        }
                    }
                    pos += t.len();
                }
                out[at..at + 4].copy_from_slice(&mask.to_be_bytes());
            }
        }
        Kind::Okumura | Kind::OkumuraBody | Kind::Party => {
            let (n, f) = kind.ring().unwrap();
            for group in tokens.chunks(8) {
                let at = out.len();
                out.push(0);
                for (i, &t) in group.iter().enumerate() {
                    match t {
                        Token::Literal => {
                            out[at] |= 1 << i;
                            out.push(raw[pos]);
                        }
                        Token::Match(dist, len) => {
                            let a = (pos + 2 * n - f - usize::from(dist)) % n;
                            let high = if f == 18 { a >> 8 << 4 } else { a >> 8 << 6 };
                            out.extend_from_slice(&[a as u8, high as u8 | (len - 3) as u8]);
                        }
                    }
                    pos += t.len();
                }
            }
        }
    }
    let mut all = kind.header(raw.len(), out.len());
    all.extend(out);
    all
}

/// Common prefix length of `raw[a..]` and `raw[b..]`, up to `max` (`a < b`, in bounds).
#[inline(always)]
fn common(raw: &[u8], a: usize, b: usize, max: usize) -> usize {
    let (x, y) = (&raw[a..a + max], &raw[b..b + max]);
    let mut l = 0;
    while l + 8 <= max {
        let d = u64::from_le_bytes(x[l..l + 8].try_into().unwrap())
            ^ u64::from_le_bytes(y[l..l + 8].try_into().unwrap());
        if d != 0 {
            return l + (d.trailing_zeros() >> 3) as usize;
        }
        l += 8;
    }
    while l < max && x[l] == y[l] {
        l += 1;
    }
    l
}

/// Binary search tree of `LZSS.C`. Which of several equally long matches it finds depends on the
/// shape of the tree, so every insertion and deletion is replayed, from the ones that the encoder
/// makes in the zeros in front of the data.
#[derive(Default)]
struct Tree {
    n: usize,
    f: usize,
    left: Vec<u16>,
    right: Vec<u16>,
    parent: Vec<u16>,
    next: usize,
}

impl Tree {
    fn reset(&mut self, raw: &[u8], (n, f): (usize, usize)) {
        (self.n, self.f, self.next) = (n, f, 0);
        for v in [&mut self.left, &mut self.right, &mut self.parent] {
            v.clear();
            v.resize(n + 257, n as u16);
        }
        for i in 1..=f as isize {
            self.put(raw, -i);
        }
    }
    fn node(&self, pos: isize) -> usize {
        (pos + (self.n - self.f) as isize) as usize & (self.n - 1)
    }
    fn replace(&mut self, old: usize, new: usize) {
        let up = usize::from(self.parent[old]);
        self.parent[new] = up as u16;
        if usize::from(self.right[up]) == old {
            self.right[up] = new as u16;
        } else {
            self.left[up] = new as u16;
        }
        self.parent[old] = self.n as u16;
    }
    fn delete(&mut self, p: usize) {
        let nil = self.n;
        if usize::from(self.parent[p]) == nil {
            return;
        }
        let (l, r) = (usize::from(self.left[p]), usize::from(self.right[p]));
        let q = if r == nil {
            l
        } else if l == nil {
            r
        } else {
            let mut q = l;
            if usize::from(self.right[q]) != nil {
                while usize::from(self.right[q]) != nil {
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
    /// Insert positions up to `pos` and return the match met there.
    fn search(&mut self, raw: &[u8], pos: usize) -> (usize, usize) {
        let mut best = (0, 0);
        while self.next <= pos {
            let p = self.next as isize;
            if p > 0 {
                self.delete(self.node(p + self.f as isize - 1));
            }
            best = self.put(raw, p);
            self.next += 1;
        }
        best
    }
    fn put(&mut self, raw: &[u8], pos: isize) -> (usize, usize) {
        let (n, f) = (self.n, self.f);
        // Past the end the encoder compares what its ring still holds.
        let byte = |i: isize| match usize::try_from(i) {
            Err(_) => 0,
            Ok(i) if i < raw.len() => raw[i],
            Ok(i) => i.checked_sub(n).map_or(0, |i| raw[i]),
        };
        let inside = pos >= 0 && pos as usize + f <= raw.len();
        let node = self.node(pos);
        self.left[node] = n as u16;
        self.right[node] = n as u16;
        let mut p = n + 1 + usize::from(byte(pos));
        let mut greater = true;
        let mut best = (0usize, 0usize);
        loop {
            let side = if greater { &mut self.right } else { &mut self.left };
            let next = usize::from(side[p]);
            if next == n {
                side[p] = node as u16;
                self.parent[node] = p as u16;
                return best;
            }
            p = next;
            let dist = (node.wrapping_sub(p + 1) & (n - 1)) + 1;
            let old = if pos < 0 {
                p as isize - (n - f) as isize
            } else {
                pos - dist as isize
            };
            let l = if inside && old >= 0 {
                common(raw, old as usize, pos as usize, f)
            } else {
                (1..f as isize)
                    .find(|&l| byte(pos + l) != byte(old + l))
                    .unwrap_or(f as isize) as usize
            };
            if l > best.1 {
                best = (dist, l);
                if l == f {
                    break;
                }
            }
            greater = l == f || byte(pos + l as isize) >= byte(old + l as isize);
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

const RING: usize = 8192;
/// Bound on the work of one `PRS` search (part of the archive format).
const EFFORT: usize = 1 << 15;

/// Exhaustive search with one step of lookahead: the oldest longest match for the slide format,
/// the nearest one for `PRS`.
#[derive(Default)]
struct Chain {
    head: Vec<i32>,
    prev: Vec<i32>,
    next: usize,
    cached: Option<Token>,
}

impl Chain {
    fn reset(&mut self, raw: &[u8]) {
        // Clearing the whole table would be most of the work on small streams.
        let slots = if raw.len() < 4096 { 1 << 12 } else { 1 << 16 };
        self.head.clear();
        self.head.resize(slots, -1);
        // Entries are always written before they are read.
        self.prev.resize(RING, -1);
        self.next = 0;
        self.cached = None;
    }
    #[inline(always)]
    fn slot(&self, raw: &[u8], pos: usize, near: bool) -> usize {
        let mut h = usize::from(raw[pos]) | usize::from(raw[pos + 1]) << 8;
        if !near {
            h ^= usize::from(raw[pos + 2]) * 0x9E5;
        }
        (h ^ h >> 9) & (self.head.len() - 1)
    }
    fn search(&mut self, raw: &[u8], pos: usize, kind: Kind) -> (usize, usize) {
        let near = kind == Kind::Prs;
        let (min, max) = kind.lengths().into_inner();
        while self.next < pos {
            let at = self.next;
            if at + min <= raw.len() {
                let h = self.slot(raw, at, near);
                self.prev[at % RING] = self.head[h];
                self.head[h] = at as i32;
            }
            self.next += 1;
        }
        if pos + min > raw.len() {
            return (0, 0);
        }
        let max = max.min(raw.len() - pos);
        let oldest = pos.saturating_sub(kind.window());
        // Nothing beats a full match at the oldest position (padding).
        if !near && oldest < pos && common(raw, oldest, pos, max) == max {
            return (pos - oldest, max);
        }
        let mut best = (0, min - 1);
        let mut work = if near { EFFORT } else { usize::MAX };
        let mut at = self.head[self.slot(raw, pos, near)];
        while at >= oldest as i32 {
            let c = at as usize;
            // Only a longer match counts for `PRS`, an equal one is enough for the others.
            let last = best.1 - usize::from(!near && best.0 != 0);
            if raw[c + last.min(max - 1)] == raw[pos + last.min(max - 1)] {
                let l = common(raw, c, pos, max);
                if l > best.1 || (!near && l == best.1 && best.0 != 0) {
                    best = (pos - c, l);
                    if near && l == max {
                        break;
                    }
                }
                work = work.saturating_sub(l / 8);
            }
            work = work.saturating_sub(1);
            let next = self.prev[c % RING];
            if next >= at || work == 0 {
                break;
            }
            at = next;
        }
        if best.0 == 0 {
            (0, 0)
        } else {
            best
        }
    }
    fn predict(&mut self, raw: &[u8], pos: usize, kind: Kind) -> Token {
        if let Some(t) = self.cached.take() {
            return t;
        }
        let (dist, len) = self.search(raw, pos, kind);
        if len == 0 || (len == 2 && dist > 256) {
            return Token::Literal;
        }
        if len + 1 < *kind.lengths().end() {
            let next = self.search(raw, pos + 1, kind);
            if next.1 > len + 1 {
                self.cached = Some(Token::new(next.0, next.1));
                return Token::Literal;
            }
        }
        Token::new(dist, len)
    }
}

#[derive(Default)]
pub struct Workspace {
    tree: Tree,
    chain: Chain,
}

impl Workspace {
    fn reset(&mut self, raw: &[u8], kind: Kind) {
        match kind.ring() {
            Some(ring) => self.tree.reset(raw, ring),
            None => self.chain.reset(raw),
        }
    }
    /// Whether the encoder would have chosen most of the matches so far.
    fn agrees(&mut self, out: &Output) -> bool {
        self.reset(&out.raw, out.kind);
        let (mut right, mut wrong, mut pos) = (0, 0, 0);
        for &t in &out.tokens {
            // The end of the data is not known yet.
            if pos + 40 > out.raw.len() {
                break;
            }
            let guess = self.predict(&out.raw, pos, out.kind);
            if t != guess {
                self.chain.cached = None;
            }
            if t != Token::Literal && pos + guess.len() < out.raw.len() {
                right += usize::from(t == guess);
                wrong += usize::from(t != guess);
            }
            pos += t.len();
        }
        wrong <= right + 2
    }
    /// The token that the original encoder would write at `pos`.
    fn predict(&mut self, raw: &[u8], pos: usize, kind: Kind) -> Token {
        if kind.ring().is_none() {
            return self.chain.predict(raw, pos, kind);
        }
        let (dist, len) = self.tree.search(raw, pos);
        let len = len.min(raw.len() - pos);
        if len < 3 {
            Token::Literal
        } else {
            Token::new(dist, len)
        }
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn take<'a>(p: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    let (x, tail) = p.split_at_checked(n).ok_or("short disc patch")?;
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
    Err("bad disc varint".into())
}

/// Patch: kind, then `(tokens predicted right: varint, override)` pairs where an override is `0`
/// for a literal, else `length - 1: varint, distance - 1: u16 LE`.
///
/// The work on data of an unknown encoder stops early, with a patch too long to be kept.
pub fn encode_patch(ws: &mut Workspace, s: &Stream) -> Vec<u8> {
    let mut patch = vec![s.kind as u8];
    ws.reset(&s.raw, s.kind);
    let (mut pos, mut run) = (0usize, 0usize);
    for (i, &t) in s.tokens.iter().enumerate() {
        if ws.predict(&s.raw, pos, s.kind) == t {
            run += 1;
        } else {
            ws.chain.cached = None;
            put_varint(&mut patch, run);
            run = 0;
            match t {
                Token::Literal => patch.push(0),
                Token::Match(dist, len) => {
                    put_varint(&mut patch, usize::from(len) - 1);
                    patch.extend_from_slice(&(dist - 1).to_le_bytes());
                }
            }
            if patch.len() > 64 + i / 4 {
                patch.resize(patch.len().max(s.len), 0);
                break;
            }
        }
        pos += t.len();
    }
    patch
}

/// The exact stream, from what was parsed.
pub fn original(s: &Stream) -> Vec<u8> {
    build(s.kind, &s.raw, &s.tokens)
}

/// Rebuild the exact stream from its decompressed bytes and its patch.
pub fn decode(ws: &mut Workspace, raw: &[u8], patch: &[u8]) -> Result<Vec<u8>, String> {
    let mut p = patch;
    let id = usize::from(take(&mut p, 1)?[0]);
    let kind = *Kind::ALL.get(id).ok_or("bad disc stream")?;
    ws.reset(raw, kind);
    let run_of = |p: &mut &[u8]| {
        if p.is_empty() {
            Ok(usize::MAX)
        } else {
            get_varint(p)
        }
    };
    let mut run = run_of(&mut p)?;
    let mut tokens = Vec::with_capacity(raw.len() / 4);
    let mut pos = 0usize;
    while pos < raw.len() {
        let mut t = ws.predict(raw, pos, kind);
        if run > 0 {
            run -= 1;
        } else {
            ws.chain.cached = None;
            t = match get_varint(&mut p)? {
                0 => Token::Literal,
                n => {
                    let dist = usize::from(u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap())) + 1;
                    if dist > kind.window() || !kind.lengths().contains(&(n + 1)) || n >= raw.len() - pos {
                        return Err("bad disc override".into());
                    }
                    Token::new(dist, n + 1)
                }
            };
            run = run_of(&mut p)?;
        }
        tokens.push(t);
        pos += t.len();
    }
    if !p.is_empty() {
        return Err("trailing disc patch".into());
    }
    Ok(build(kind, raw, &tokens))
}

fn be32(x: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_be_bytes(x.get(i..i + 4)?.try_into().ok()?) as usize)
}

/// The stream at `x[i..]`, if there seems to be one.
pub fn at(x: &[u8], i: usize) -> Option<Stream> {
    let head = x.get(i..i + 8)?;
    // Every size below 16 MiB has a zero in its highest byte.
    if head[3] == 0 && head[7] == 0 {
        if let Some(s) = okumura_at(x, i) {
            return Some(s);
        }
    }
    if head[0] == 0 && head[4..7] == [0; 3] {
        if let Some(s) = party_at(x, i) {
            return Some(s);
        }
    }
    let (out, n) = parse_prs(&x[i..])?;
    (n >= 64 && out.matches >= 8).then_some(())?;
    out.finish(Kind::Prs, n)
}

fn okumura_at(x: &[u8], i: usize) -> Option<Stream> {
    let le = |i: usize| u32::from_le_bytes(x[i..i + 4].try_into().unwrap()) as usize;
    let (packed, raw) = (le(i), le(i + 4));
    if packed < 32 || packed >= raw || raw > MAX_RAW || raw > packed * 9 {
        return None;
    }
    let end = x.len().min(i + 8 + packed);
    let (out, n) = parse_ring(Kind::Okumura, &x[i + 8..end], raw)?;
    let kind = match packed.checked_sub(n)? {
        8 => Kind::Okumura,
        0 => Kind::OkumuraBody,
        _ => return None,
    };
    out.finish(kind, n + 8)
}

fn party_at(x: &[u8], i: usize) -> Option<Stream> {
    let (raw, id) = (be32(x, i)?, be32(x, i + 4)?);
    if !(32..=MAX_RAW).contains(&raw) {
        return None;
    }
    if id == 1 {
        let (out, n) = parse_ring(Kind::Party, x.get(i + 8..)?, raw)?;
        return out.finish(Kind::Party, n + 8);
    }
    let kind = match id {
        2 => Kind::Slide2,
        3 => Kind::Slide3,
        4 => Kind::Slide4,
        _ => return None,
    };
    if be32(x, i + 8)? != raw {
        return None;
    }
    let (out, n) = parse_slide(x.get(i + 12..)?, raw)?;
    out.finish(kind, n + 12)
}

/// `(start, end, raw length)` of a stream.
type Found = (usize, usize, usize);

/// Streams of the archive at `x[i..]`: a count, offsets, then entries that start with a raw size
/// and a type.
fn archive_at(x: &[u8], i: usize) -> Option<Vec<Found>> {
    let count = be32(x, i)?;
    if !(1..=2048).contains(&count) || be32(x, i + 4)? != 4 + 4 * count {
        return None;
    }
    let mut out = Vec::new();
    let mut last = 0;
    for k in 0..count {
        let start = be32(x, i + 4 + 4 * k)?;
        if start <= last || start > MAX_RAW * 8 {
            return None;
        }
        last = start;
        let at = i + start;
        // An archive may go on after the end of this part of the image.
        let Some(id) = be32(x, at + 4) else { break };
        if id > 7 {
            return None;
        }
        if (1..=4).contains(&id) {
            if let Some(s) = party_at(x, at) {
                out.push((at, at + s.len, s.raw.len()));
            }
        }
    }
    Some(out)
}

/// Sorted, disjoint streams of a disc image. Files start at multiples of 4.
pub fn scan(x: &[u8], threads: usize) -> Vec<Found> {
    const BLOCK: usize = 1 << 18;
    let found = parallel_map(x.len().saturating_sub(16).div_ceil(BLOCK), threads, |b| {
        let mut out: Vec<Found> = Vec::new();
        let mut i = b * BLOCK;
        let end = (i + BLOCK).min(x.len() - 16);
        while i < end {
            if x[i..i + 2] == [0, 0] && x[i + 4..i + 6] == [0, 0] {
                if let Some(all) = archive_at(x, i) {
                    out.extend(all);
                    // Its other entries may still hold something.
                    i += 4;
                    continue;
                }
            }
            let known = out.get(out.partition_point(|f| f.1 <= i)).filter(|f| i >= f.0);
            if let Some(f) = known {
                i = f.1.next_multiple_of(4);
                continue;
            }
            // Without context, an entry of an archive proves too little.
            let s = if x[i + 3] == 0 && x[i + 7] == 0 {
                okumura_at(x, i)
            } else {
                None
            };
            let s = s.or_else(|| {
                let (out, n) = parse_prs(&x[i..])?;
                (n >= 64 && out.matches >= 8).then_some(())?;
                out.finish(Kind::Prs, n)
            });
            match s {
                Some(s) => {
                    out.push((i, i + s.len, s.raw.len()));
                    i = (i + s.len).next_multiple_of(4);
                }
                None => i += 4,
            }
        }
        out
    });
    disjoint(found.into_iter().flatten().collect())
}

/// Sort `found` and drop whatever overlaps an earlier stream.
pub fn disjoint(mut found: Vec<Found>) -> Vec<Found> {
    found.sort_unstable();
    let mut end = 0;
    found.retain(|f| {
        let keep = f.0 >= end;
        if keep {
            end = f.1;
        }
        keep
    });
    found
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut raw = vec![0; 5];
        let mut s = 1u32;
        for i in 0..900u32 {
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            raw.extend_from_slice(b"vtx");
            raw.extend_from_slice(&(s >> (16 + i % 9)).to_be_bytes());
            raw.extend(std::iter::repeat_n(0, (s >> 27) as usize));
        }
        raw.extend_from_slice(&[7; 700]);
        raw
    }

    /// The stream that the original encoder writes for `raw`.
    fn stream(kind: Kind, raw: &[u8]) -> Vec<u8> {
        decode(&mut Workspace::default(), raw, &[kind as u8]).unwrap()
    }

    /// A Mario Party archive, as in a disc image.
    pub(crate) fn archive(raw: &[u8]) -> Vec<u8> {
        let kinds = [Kind::Party, Kind::Slide4, Kind::Slide2];
        let mut out = (kinds.len() as u32).to_be_bytes().to_vec();
        let mut body = Vec::new();
        for kind in kinds {
            out.extend_from_slice(&((4 + 4 * kinds.len() + body.len()) as u32).to_be_bytes());
            body.extend(stream(kind, raw));
            body.resize(body.len().next_multiple_of(2), 0);
        }
        out.extend(body);
        out
    }

    /// Statistics on real discs: `GCNC_DISCS=<file>;<file>... cargo test survey -- --ignored`.
    #[test]
    #[ignore]
    fn survey_discs() {
        for path in std::env::var("GCNC_DISCS").unwrap_or_default().split(';') {
            let Ok(x) = std::fs::read(path) else { continue };
            let t = std::time::Instant::now();
            let found = scan(&x, 4);
            println!("{} s for {path}", t.elapsed().as_secs_f32());
            let t = std::time::Instant::now();
            let all = crate::format::parallel_map_with_state(found.len(), 4, Workspace::default, |ws, i| {
                let s = at(&x, found[i].0)?;
                let p = encode_patch(ws, &s);
                let good = p.len() * 2 < s.len;
                if good {
                    assert_eq!(decode(ws, &s.raw, &p).unwrap(), x[found[i].0..found[i].1]);
                }
                Some((s.kind, s.len, s.raw.len(), p.len(), good))
            });
            for kind in Kind::ALL {
                for good in [true, false] {
                    let of: Vec<_> = all.iter().flatten().filter(|a| a.0 == kind && a.4 == good).collect();
                    if !of.is_empty() {
                        let sum = |f: fn(&(Kind, usize, usize, usize, bool)) -> usize| of.iter().map(|a| f(a)).sum::<usize>();
                        println!("  {kind:?} good {good}: {} streams, {} -> {}, patches {}", of.len(), sum(|a| a.1), sum(|a| a.2), sum(|a| a.3));
                    }
                }
            }
            println!("  {} s", t.elapsed().as_secs_f32());
        }
    }

    #[test]
    fn every_kind_roundtrips_with_an_empty_patch() {
        let raw = sample();
        let mut ws = Workspace::default();
        for kind in Kind::ALL {
            let mut x = stream(kind, &raw);
            let n = x.len();
            x.extend_from_slice(b"next file");
            let s = at(&x, 0).unwrap();
            assert_eq!((s.kind, s.len, &s.raw), (kind, n, &raw));
            let patch = encode_patch(&mut ws, &s);
            assert_eq!(patch, [kind as u8]);
            assert_eq!(decode(&mut ws, &raw, &patch).unwrap(), x[..n]);
        }
    }

    #[test]
    fn overrides_reproduce_a_foreign_encoder() {
        let raw = b"abc".repeat(40);
        let mut tokens = vec![Token::Literal; 6];
        for (dist, len) in [(3, 3), (6, 4), (3, 11), (6, 18), (3, 17)] {
            tokens.extend([Token::new(dist, len), Token::Literal]);
        }
        let rest = raw.len() - tokens.iter().map(|t| t.len()).sum::<usize>();
        tokens.extend(vec![Token::new(3, 18); rest / 18]);
        tokens.extend(vec![Token::Literal; rest % 18]);
        let mut ws = Workspace::default();
        for kind in Kind::ALL {
            let x = build(kind, &raw, &tokens);
            let s = Stream {
                kind,
                raw: raw.clone(),
                tokens: tokens.clone(),
                len: 1 << 20,
            };
            let patch = encode_patch(&mut ws, &s);
            assert_eq!(decode(&mut ws, &raw, &patch).unwrap(), x, "{kind:?}");
        }
    }

    #[test]
    fn streams_are_found_in_an_image() {
        let raw = sample();
        let mut x = vec![0u8; 300_000];
        let mut want = Vec::new();
        for kind in [Kind::Okumura, Kind::Prs, Kind::OkumuraBody] {
            let s = stream(kind, &raw);
            want.push((x.len(), x.len() + s.len(), raw.len()));
            x.extend(s);
            x.resize(x.len().next_multiple_of(32) + 262_144, 0);
        }
        let first = x.len();
        x.extend(archive(&raw));
        let found = scan(&x, 3);
        assert_eq!(found[..3], want);
        assert_eq!(found.len(), 6);
        assert_eq!(found[3].0, first + 16);
        // Their segment unpacks and rebuilds.
        for (s, e) in crate::n64::disc_segments(&x, false, 2) {
            let mut ws = crate::n64::N64Workspace::default();
            let part = &x[s..e];
            let (y, patch) = crate::n64::unpack(&mut ws, part, crate::n64::Order::Disc).unwrap();
            assert!(y.len() >= raw.len() && patch.len() < 64);
            assert_eq!(crate::n64::rebuild(&mut ws, &y, &patch, part.len()).unwrap(), part);
        }
    }

    #[test]
    fn damaged_input_is_refused_without_panic() {
        let raw = sample();
        let mut ws = Workspace::default();
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            (seed >> 8) as usize
        };
        for kind in Kind::ALL {
            let good = stream(kind, &raw);
            for cut in (0..good.len()).step_by(97) {
                assert!(at(&good[..cut], 0).is_none_or(|s| s.kind != kind));
            }
            for _ in 0..150 {
                let mut x = good.clone();
                for _ in 0..3 {
                    let i = next() % x.len();
                    x[i] = next() as u8;
                }
                if let Some(s) = at(&x, 0) {
                    let patch = encode_patch(&mut ws, &s);
                    let _ = decode(&mut ws, &s.raw, &patch);
                }
                let mut patch = vec![kind as u8];
                patch.extend((0..next() % 40).map(|_| next() as u8));
                let _ = decode(&mut ws, &raw[..next() % raw.len()], &patch);
            }
        }
        assert!(decode(&mut ws, &raw, &[]).is_err());
        assert!(decode(&mut ws, &raw, &[9]).is_err());
    }
}
