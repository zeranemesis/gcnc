//! LZ formats that studios added to their own archives, unpacked and rebuilt bit for bit:
//!
//! * Level-5 (Inazuma Eleven, Professor Layton): `size << 3 | 1`, then tokens as in Nintendo's `10`;
//! * Good-Feel (`GFCP`, method 3), the same tokens;
//! * CRI (`CRILAYLA`): bits written from the end, 256 plain bytes for the start of the file.
//!
//! As in `disc_lz`, a model of the original encoder predicts every token, and a patch only keeps the
//! exceptions: none for the first two, about one token in 500 for the last.

const MAX_RAW: usize = 8 << 20;
/// Bytes that CRI leaves as they are.
const PLAIN: usize = 256;
/// First byte of a patch, with the kind.
const TAG: u8 = 0x50;

/// Framing of a stream. The discriminants are part of the archive format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Level5 = 0,
    GoodFeel = 1,
    Cri = 2,
}

/// What the original encoder searches: always a longest match, without lookahead.
struct Rule {
    nearest: bool,
    least: usize,
    most: usize,
    len: usize,
}

impl Kind {
    const ALL: [Self; 3] = [Self::Level5, Self::GoodFeel, Self::Cri];
    fn rule(self) -> Rule {
        match self {
            Self::Level5 => Rule { nearest: false, least: 2, most: 4096, len: 18 },
            Self::GoodFeel => Rule { nearest: true, least: 4, most: 4095, len: 18 },
            Self::Cri => Rule { nearest: true, least: 3, most: 8194, len: MAX_RAW },
        }
    }
    /// Distances that the format can write.
    fn distances(self) -> std::ops::RangeInclusive<usize> {
        if self == Self::Cri { 3..=8194 } else { 1..=4096 }
    }
}

/// Distance and length; no distance for a literal.
type Token = (u16, u32);
const LITERAL: Token = (0, 1);

pub struct Stream {
    kind: Kind,
    pub raw: Vec<u8>,
    /// For CRI, `raw` in the order of the encoder: from the end, without the plain bytes.
    turned: Vec<u8>,
    tokens: Vec<Token>,
    /// Unused bytes in front of the bits of CRI.
    spare: usize,
    /// Length of the stream, header included.
    pub len: usize,
}

fn le32(x: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_le_bytes(x.get(i..i + 4)?.try_into().ok()?) as usize)
}

fn copy(raw: &mut Vec<u8>, dist: usize, len: usize, end: usize) -> Option<()> {
    if dist > raw.len() || raw.len() + len > end {
        return None;
    }
    let from = raw.len() - dist;
    for i in from..from + len {
        raw.push(raw[i]);
    }
    Some(())
}

/// Tokens as in Nintendo's `10`, up to `size` bytes.
fn parse_pairs(body: &[u8], size: usize) -> Option<(Vec<u8>, Vec<Token>, usize)> {
    // The first token is always a literal.
    if body.first()? >> 7 != 0 {
        return None;
    }
    let (mut raw, mut tokens, mut p, mut matches) = (Vec::new(), Vec::new(), 0, 0);
    while raw.len() < size {
        let mask = *body.get(p)?;
        p += 1;
        for i in 0..8 {
            if raw.len() == size {
                // Unused flags are zero.
                if mask << i != 0 {
                    return None;
                }
                break;
            }
            if mask << i >> 7 == 0 {
                raw.push(*body.get(p)?);
                p += 1;
                tokens.push(LITERAL);
            } else {
                let v = usize::from(u16::from_be_bytes(body.get(p..p + 2)?.try_into().ok()?));
                p += 2;
                let (dist, len) = ((v & 0xFFF) + 1, (v >> 12) + 3);
                copy(&mut raw, dist, len, size)?;
                tokens.push((dist as u16, len as u32));
                matches += 1;
            }
        }
        // Real encoders find something in the first hundreds of bytes.
        if matches < 4 && p > 256 {
            return None;
        }
    }
    (matches >= 3 && p < size).then_some((raw, tokens, p))
}

/// Reads bits from the last byte to the first, high bits first.
struct Bits<'a> {
    x: &'a [u8],
    p: usize,
    word: u64,
    left: u32,
}
impl Bits<'_> {
    fn take(&mut self, n: u32) -> Option<usize> {
        while self.left < n {
            self.p = self.p.checked_sub(1)?;
            self.word = self.word << 8 | u64::from(self.x[self.p]);
            self.left += 8;
        }
        self.left -= n;
        Some((self.word >> self.left) as usize & ((1 << n) - 1))
    }
}

const STEPS: [u32; 4] = [2, 3, 5, 8];

fn parse_cri(x: &[u8]) -> Option<Stream> {
    let (size, packed) = (le32(x, 8)?, le32(x, 12)?);
    if !(16..=MAX_RAW - PLAIN).contains(&size) || packed > MAX_RAW * 2 {
        return None;
    }
    let body = x.get(16..16 + packed)?;
    let plain = x.get(16 + packed..16 + packed + PLAIN)?;
    let mut bits = Bits { x: body, p: packed, word: 0, left: 0 };
    let (mut turned, mut tokens) = (Vec::new(), Vec::new());
    while turned.len() < size {
        if bits.take(1)? == 0 {
            turned.push(bits.take(8)? as u8);
            tokens.push(LITERAL);
            continue;
        }
        let dist = bits.take(13)? + 3;
        let mut len = 3;
        let mut step = 0;
        loop {
            let v = bits.take(STEPS[step])?;
            len += v;
            if v + 1 != 1 << STEPS[step] {
                break;
            }
            step = (step + 1).min(3);
        }
        copy(&mut turned, dist, len, size)?;
        tokens.push((dist as u16, len as u32));
    }
    if bits.take(bits.left)? != 0 || body[..bits.p].iter().any(|&b| b != 0) || bits.p > 64 {
        return None;
    }
    let raw = plain.iter().chain(turned.iter().rev()).copied().collect();
    let len = 16 + packed + PLAIN;
    Some(Stream { kind: Kind::Cri, raw, turned, tokens, spare: bits.p, len })
}

fn build(kind: Kind, raw: &[u8], turned: &[u8], tokens: &[Token], spare: usize) -> Vec<u8> {
    let mut body = Vec::with_capacity(raw.len() / 2 + 64);
    if kind == Kind::Cri {
        let (mut word, mut held) = (0u64, 0u32);
        let mut put = |body: &mut Vec<u8>, v: usize, n: u32| {
            word = word << n | v as u64;
            held += n;
            while held >= 8 {
                held -= 8;
                body.push((word >> held) as u8);
            }
        };
        let mut pos = 0;
        for &(dist, len) in tokens {
            if dist == 0 {
                put(&mut body, turned[pos].into(), 9);
            } else {
                put(&mut body, 1 << 13 | (usize::from(dist) - 3), 14);
                let mut rest = len as usize - 3;
                let mut step = 0;
                loop {
                    let full = (1 << STEPS[step]) - 1;
                    put(&mut body, rest.min(full), STEPS[step]);
                    if rest < full {
                        break;
                    }
                    rest -= full;
                    step = (step + 1).min(3);
                }
            }
            pos += len as usize;
        }
        put(&mut body, 0, 7);
        body.resize(body.len() + spare, 0);
        body.reverse();
        let sizes = [turned.len() as u32, body.len() as u32].map(u32::to_le_bytes).concat();
        return [b"CRILAYLA", &sizes[..], &body, &raw[..PLAIN]].concat();
    }
    let mut pos = 0;
    for group in tokens.chunks(8) {
        let at = body.len();
        body.push(0);
        for (i, &(dist, len)) in group.iter().enumerate() {
            if dist == 0 {
                body.push(raw[pos]);
            } else {
                body[at] |= 0x80 >> i;
                body.extend_from_slice(&((len as u16 - 3) << 12 | (dist - 1)).to_be_bytes());
            }
            pos += len as usize;
        }
    }
    let size = raw.len() as u32;
    let head = if kind == Kind::Level5 {
        (size << 3 | 1).to_le_bytes().to_vec()
    } else {
        [u32::from_le_bytes(*b"GFCP"), 1, 3, size, body.len() as u32].map(u32::to_le_bytes).concat()
    };
    [head, body].concat()
}

const SLOTS: usize = 1 << 15;
const RING: usize = 16384;

/// Finds the match that the original encoder would take.
#[derive(Default)]
pub struct Workspace {
    head: Vec<i32>,
    prev: Vec<i32>,
    next: usize,
}

impl Workspace {
    fn reset(&mut self, n: usize) {
        self.head.clear();
        self.head.resize(if n < 4096 { SLOTS / 8 } else { SLOTS }, -1);
        // Entries are always written before they are read.
        self.prev.resize(RING, -1);
        self.next = 0;
    }
    #[inline(always)]
    fn slot(&self, raw: &[u8], at: usize) -> usize {
        let v = u32::from(raw[at]) | u32::from(raw[at + 1]) << 8 | u32::from(raw[at + 2]) << 16;
        (v.wrapping_mul(0x9E37_79B1) >> 16) as usize & (self.head.len() - 1)
    }
    fn predict(&mut self, raw: &[u8], pos: usize, rule: &Rule) -> Token {
        while self.next < pos {
            let at = self.next;
            if at + 3 <= raw.len() {
                let h = self.slot(raw, at);
                self.prev[at % RING] = self.head[h];
                self.head[h] = at as i32;
            }
            self.next += 1;
        }
        if pos + 3 > raw.len() {
            return LITERAL;
        }
        let max = rule.len.min(raw.len() - pos);
        let same = |c: usize| raw[c..].iter().zip(&raw[pos..pos + max]).take_while(|(a, b)| a == b).count();
        let oldest = pos.saturating_sub(rule.most);
        // Nothing beats a full match at the oldest position (padding).
        if !rule.nearest && oldest + rule.least <= pos && same(oldest) == max {
            return ((pos - oldest) as u16, max as u32);
        }
        let mut best = (0usize, 2usize);
        let mut at = self.head[self.slot(raw, pos)];
        while at >= oldest as i32 {
            let c = at as usize;
            if c + rule.least <= pos {
                // Only a longer match counts for the nearest one, an equal one is enough otherwise.
                let need = if rule.nearest { best.1 } else { (best.1 - 1).max(2) };
                if raw[c + need] == raw[pos + need] {
                    let l = same(c);
                    if l > best.1 || !rule.nearest && l == best.1 && l > 2 {
                        best = (pos - c, l);
                    }
                }
                if rule.nearest && best.1 == max {
                    break;
                }
            }
            let next = self.prev[c % RING];
            if next >= at {
                break;
            }
            at = next;
        }
        if best.0 == 0 { LITERAL } else { (best.0 as u16, best.1 as u32) }
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(p: &mut &[u8]) -> Result<usize, String> {
    let mut v = 0usize;
    for shift in (0..28).step_by(7) {
        let (&b, tail) = p.split_first().ok_or("short studio patch")?;
        *p = tail;
        v |= usize::from(b & 0x7F) << shift;
        if b < 0x80 {
            return Ok(v);
        }
    }
    Err("bad studio varint".into())
}

pub fn is_patch(patch: &[u8]) -> bool {
    patch.first().is_some_and(|b| b & 0xF0 == TAG)
}

/// Patch: kind, spare bytes for CRI, then `tokens predicted right, length or 1, distance if longer`
/// for each exception. The work on data of an unknown encoder stops early, with a patch too long to
/// be kept.
pub fn encode_patch(ws: &mut Workspace, s: &Stream) -> Vec<u8> {
    let mut patch = vec![TAG | s.kind as u8];
    let data = if s.kind == Kind::Cri { &s.turned } else { &s.raw };
    if s.kind == Kind::Cri {
        put_varint(&mut patch, s.spare);
    }
    let rule = s.kind.rule();
    ws.reset(data.len());
    let (mut pos, mut run) = (0usize, 0usize);
    for (i, &t) in s.tokens.iter().enumerate() {
        if ws.predict(data, pos, &rule) == t {
            run += 1;
        } else {
            put_varint(&mut patch, run);
            run = 0;
            put_varint(&mut patch, t.1 as usize);
            if t.0 != 0 {
                put_varint(&mut patch, t.0.into());
            }
            if patch.len() > 64 + i / 4 {
                patch.resize(patch.len().max(s.len), 0);
                break;
            }
        }
        pos += t.1 as usize;
    }
    patch
}

/// The exact stream, from what was parsed.
pub fn original(s: &Stream) -> Vec<u8> {
    build(s.kind, &s.raw, &s.turned, &s.tokens, s.spare)
}

/// Rebuild the exact stream from its decompressed bytes and its patch.
pub fn decode(ws: &mut Workspace, raw: &[u8], patch: &[u8]) -> Result<Vec<u8>, String> {
    let (&id, mut p) = patch.split_first().ok_or("empty studio patch")?;
    let kind = *Kind::ALL.get(usize::from(id ^ TAG)).ok_or("bad studio stream")?;
    let (mut spare, mut turned) = (0, Vec::new());
    let data = if kind == Kind::Cri {
        spare = get_varint(&mut p)?;
        if raw.len() < PLAIN || spare > 64 {
            return Err("bad CRI stream".into());
        }
        turned.extend(raw[PLAIN..].iter().rev());
        &turned[..]
    } else {
        raw
    };
    let rule = kind.rule();
    ws.reset(data.len());
    let run_of = |p: &mut &[u8]| if p.is_empty() { Ok(usize::MAX) } else { get_varint(p) };
    let mut run = run_of(&mut p)?;
    let mut tokens = Vec::with_capacity(data.len() / 4);
    let mut pos = 0usize;
    while pos < data.len() {
        let t = if run > 0 {
            run -= 1;
            ws.predict(data, pos, &rule)
        } else {
            let len = get_varint(&mut p)?;
            let dist = if len == 1 { 0 } else { get_varint(&mut p)? };
            let good = len == 1 || (3..=rule.len).contains(&len) && kind.distances().contains(&dist);
            if !good || len > data.len() - pos {
                return Err("bad studio override".into());
            }
            run = run_of(&mut p)?;
            (dist as u16, len as u32)
        };
        tokens.push(t);
        pos += t.1 as usize;
    }
    if !p.is_empty() {
        return Err("trailing studio patch".into());
    }
    Ok(build(kind, raw, &turned, &tokens, spare))
}

/// Whether a stream with a magic number may start here.
#[inline(always)]
pub fn is_magic(x: &[u8]) -> bool {
    x.starts_with(b"CRILAYLA") || x.starts_with(b"GFCP")
}

/// The stream at the start of `x`, if there is one.
pub fn at(x: &[u8]) -> Option<Stream> {
    if x.starts_with(b"CRILAYLA") {
        return parse_cri(x);
    }
    let size = le32(x, 0)?;
    let (kind, start, size) = if x.starts_with(b"GFCP") {
        if le32(x, 4)? != 1 || le32(x, 8)? != 3 {
            return None;
        }
        (Kind::GoodFeel, 20, le32(x, 12)?)
    } else {
        // Cheap test first: this one has no magic number.
        if size & 7 != 1 || size >> 3 > MAX_RAW {
            return None;
        }
        (Kind::Level5, 4, size >> 3)
    };
    if !(32..=MAX_RAW).contains(&size) {
        return None;
    }
    let (raw, tokens, n) = parse_pairs(&x[start..], size)?;
    if kind == Kind::GoodFeel && le32(x, 16)? != n {
        return None;
    }
    let s = Stream { kind, raw, turned: vec![], tokens, spare: 0, len: start + n };
    if kind == Kind::Level5 {
        // Its encoder is known exactly, and nothing else proves the stream.
        thread_local!(static MODEL: std::cell::RefCell<Workspace> = Default::default());
        let patch = MODEL.with_borrow_mut(|ws| encode_patch(ws, &s));
        if patch.len() > 1 + s.tokens.len() / 256 * 4 {
            return None;
        }
    }
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<u8> {
        let mut s = 5u32;
        let mut raw: Vec<u8> = (0..PLAIN).map(|i| (i * 7) as u8 & 63).collect();
        while raw.len() < n {
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            raw.extend_from_slice(b"mesh");
            raw.extend_from_slice(&(s >> (14 + s % 11)).to_le_bytes());
            raw.extend(std::iter::repeat_n(3, (s >> 26) as usize));
        }
        raw.extend([0; 900]);
        raw
    }

    #[test]
    fn every_kind_is_found_and_rebuilt() {
        let mut ws = Workspace::default();
        for n in [300, 70_000] {
            let raw = sample(n);
            for kind in Kind::ALL {
                let patch = if kind == Kind::Cri { vec![TAG | 2, 4] } else { vec![TAG | kind as u8] };
                let mut x = decode(&mut ws, &raw, &patch).unwrap();
                let len = x.len();
                x.extend(b"what comes next");
                let s = at(&x).unwrap();
                assert_eq!((s.kind, s.len, &s.raw), (kind, len, &raw));
                assert_eq!(encode_patch(&mut ws, &s), patch);
                assert_eq!(original(&s), x[..len]);
                for cut in (0..len).step_by(61) {
                    assert!(at(&x[..cut]).is_none());
                }
            }
        }
    }

    #[test]
    fn other_choices_are_kept() {
        let mut ws = Workspace::default();
        let raw = sample(9000);
        for kind in Kind::ALL {
            let first = if kind == Kind::Cri { vec![TAG | 2, 0] } else { vec![TAG | kind as u8] };
            let mut s = at(&decode(&mut ws, &raw, &first).unwrap()).unwrap();
            // Literals in place of some matches.
            s.tokens = std::mem::take(&mut s.tokens)
                .into_iter()
                .enumerate()
                .flat_map(|(i, t)| if i % 90 == 7 && t.1 < 9 { vec![LITERAL; t.1 as usize] } else { vec![t] })
                .collect();
            let x = original(&s);
            let patch = encode_patch(&mut ws, &s);
            assert!(patch.len() < x.len() / 4 && is_patch(&patch));
            assert_eq!(decode(&mut ws, &raw, &patch).unwrap(), x);
        }
    }

    #[test]
    fn damaged_input_is_refused_without_panic() {
        let mut ws = Workspace::default();
        let raw = sample(3000);
        let mut seed = 9u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            (seed >> 8) as usize
        };
        for kind in Kind::ALL {
            let first = if kind == Kind::Cri { vec![TAG | 2, 0] } else { vec![TAG | kind as u8] };
            let good = decode(&mut ws, &raw, &first).unwrap();
            for _ in 0..1500 {
                let mut x = good.clone();
                for _ in 0..3 {
                    let i = next() % x.len();
                    x[i] = next() as u8;
                }
                if let Some(s) = at(&x) {
                    assert_eq!(original(&s), x[..s.len]);
                    let patch = encode_patch(&mut ws, &s);
                    if patch.len() * 2 < s.len {
                        assert_eq!(decode(&mut ws, &s.raw, &patch).unwrap(), x[..s.len]);
                    }
                }
                let mut patch = first.clone();
                patch.extend((0..next() % 40).map(|_| next() as u8));
                let _ = decode(&mut ws, &raw[..next() % raw.len()], &patch);
            }
        }
        assert!(decode(&mut ws, &raw, &[]).is_err());
        assert!(decode(&mut ws, &raw, &[TAG | 3]).is_err());
    }
}
