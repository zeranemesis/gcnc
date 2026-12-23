//! RefPack (`10 FB`), the LZ77 format of Electronic Arts games, unpacked and rebuilt bit for bit.
//!
//! The encoder is greedy: at each position it keeps the match that saves the most bytes, the
//! nearest one among equals. A patch only holds the choices that differ from this model.

const MAX_RAW: usize = 8 << 20;
const WINDOW: usize = 1 << 17;
const LONGEST: usize = 1028;
/// Bound on the work of one search (part of the archive format).
const EFFORT: usize = 1 << 14;

/// Literals, then a match: `(literals, length, distance)`. The last item has no match.
type Item = (u32, u32, u32);

pub struct Stream {
    pub raw: Vec<u8>,
    /// Length of the stream, header included.
    pub len: usize,
    /// First byte and, if it announces one, the packed size.
    head: Vec<u8>,
    items: Vec<Item>,
}

/// Width of the sizes in the header.
fn width(first: u8) -> usize {
    if first & 0x80 != 0 { 4 } else { 3 }
}

pub fn is_magic(x: &[u8]) -> bool {
    x.len() >= 8 && x[1] == 0xFB && x[0] & 0x7E == 0x10
}

pub fn parse(x: &[u8]) -> Option<Stream> {
    if !is_magic(x) {
        return None;
    }
    let w = width(x[0]);
    let mut head = vec![x[0]];
    let mut p = 2;
    if x[0] & 1 != 0 {
        head.extend_from_slice(x.get(p..p + w)?);
        p += w;
    }
    let size = x.get(p..p + w)?.iter().fold(0, |v, &b| v << 8 | usize::from(b));
    p += w;
    if !(32..=MAX_RAW).contains(&size) {
        return None;
    }
    let mut raw = Vec::with_capacity(size);
    let mut items = Vec::new();
    let mut run = 0u32;
    loop {
        let at = |i: usize| x.get(p + i).map(|&b| usize::from(b));
        let a = at(0)?;
        let (used, lit, len, dist) = match a {
            0..=0x7F => (2, a & 3, (a >> 2 & 7) + 3, (a & 0x60) << 3 | at(1)?),
            0x80..=0xBF => {
                let b = at(1)?;
                (3, b >> 6, (a & 0x3F) + 4, (b & 0x3F) << 8 | at(2)?)
            }
            0xC0..=0xDF => {
                let dist = (a & 0x10) << 12 | at(1)? << 8 | at(2)?;
                (4, a & 3, ((a & 0xC) << 6 | at(3)?) + 5, dist)
            }
            0xE0..=0xFB => (1, ((a & 0x1F) << 2) + 4, 0, 0),
            _ => (1, a & 3, 0, 0),
        };
        p += used;
        raw.extend_from_slice(x.get(p..p + lit)?);
        p += lit;
        run += lit as u32;
        if raw.len() + len > size {
            return None;
        }
        if len > 0 {
            let from = raw.len().checked_sub(dist + 1)?;
            for i in from..from + len {
                raw.push(raw[i]);
            }
            items.push((run, len as u32, dist as u32 + 1));
            run = 0;
        } else if a >= 0xFC {
            items.push((run, 0, 0));
            break;
        }
    }
    (raw.len() == size && size > p).then_some(Stream { raw, len: p, head, items })
}

fn write(raw: &[u8], head: &[u8], items: &[Item]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len() / 2 + 16);
    let (&first, packed) = head.split_first()?;
    out.extend_from_slice(&[first, 0xFB]);
    out.extend_from_slice(packed);
    out.extend_from_slice(&(raw.len() as u32).to_be_bytes()[4 - width(first)..]);
    let mut rest = raw;
    for &(run, len, dist) in items {
        let (mut lit, tail) = rest.split_at_checked(run as usize)?;
        rest = tail.get(len as usize..)?;
        while lit.len() > 3 {
            let (now, later) = lit.split_at(112.min(lit.len() & !3));
            out.push(0xE0 + (now.len() / 4 - 1) as u8);
            out.extend_from_slice(now);
            lit = later;
        }
        let n = lit.len() as u32;
        if len == 0 {
            out.push(0xFC + n as u8);
        } else {
            let d = dist - 1;
            match cost(len as usize, dist as usize) {
                2 => out.extend([(d >> 8 << 5 | (len - 3) << 2 | n) as u8, d as u8]),
                3 => out.extend([0x80 + (len - 4) as u8, (n << 6 | d >> 8) as u8, d as u8]),
                _ => {
                    let l = len - 5;
                    let a = 0xC0 | d >> 16 << 4 | l >> 8 << 2 | n;
                    out.extend([a as u8, (d >> 8) as u8, d as u8, l as u8]);
                }
            }
        }
        out.extend_from_slice(lit);
    }
    rest.is_empty().then_some(out)
}

#[inline]
fn cost(len: usize, dist: usize) -> usize {
    if dist <= 1024 && len <= 10 {
        2
    } else if dist <= 16384 && len <= 67 {
        3
    } else {
        4
    }
}

/// Model of the encoder: chains of positions with the same first three bytes.
#[derive(Default)]
pub struct Packer {
    head: Vec<i32>,
    link: Vec<i32>,
}

impl Packer {
    fn reset(&mut self) {
        self.head.clear();
        self.head.resize(1 << 16, -1);
        // Entries are always written before they are read.
        self.link.resize(WINDOW, -1);
    }
    #[inline]
    fn slot(raw: &[u8], at: usize) -> usize {
        (usize::from(raw[at]) << 8 | usize::from(raw[at + 2])) ^ usize::from(raw[at + 1]) << 4
    }
    fn insert(&mut self, raw: &[u8], from: usize, n: usize) {
        for at in from..(from + n).min(raw.len().saturating_sub(2)) {
            let h = Self::slot(raw, at);
            self.link[at % WINDOW] = self.head[h];
            self.head[h] = at as i32;
        }
    }
    /// Length and distance of the match at `at`; 0 for a literal.
    fn predict(&self, raw: &[u8], at: usize) -> (u32, u32) {
        let most = (raw.len() - at).min(LONGEST);
        if most < 3 {
            return (0, 0);
        }
        let oldest = (at + 1).saturating_sub(WINDOW) as i32;
        let (mut best, mut price, mut far) = (2usize, 2usize, 0usize);
        let mut c = self.head[Self::slot(raw, at)];
        for _ in 0..EFFORT {
            if c < oldest {
                break;
            }
            let i = c as usize;
            if best < most && raw[i + best] == raw[at + best] {
                let n = raw[i..i + most].iter().zip(&raw[at..at + most]).take_while(|(a, b)| a == b).count();
                if n > best {
                    let p = cost(n, at - i);
                    if n + price > best + p {
                        (best, price, far) = (n, p, at - i);
                        if best >= most {
                            break;
                        }
                    }
                }
            }
            c = self.link[i % WINDOW];
        }
        if price >= best { (0, 0) } else { (best as u32, far as u32) }
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(p: &mut &[u8]) -> Result<u32, String> {
    let mut v = 0;
    for shift in (0..28).step_by(7) {
        let (&b, tail) = p.split_first().ok_or("short RefPack patch")?;
        *p = tail;
        v |= u32::from(b & 0x7F) << shift;
        if b < 0x80 {
            return Ok(v);
        }
    }
    Err("bad RefPack varint".into())
}

/// Append to `patch` the header, then `right guesses, length, distance` for each exception.
/// `None` when the model does not fit.
pub fn encode_patch(ws: &mut Packer, s: &Stream, patch: &mut Vec<u8>) -> Option<()> {
    patch.extend_from_slice(&s.head);
    ws.reset();
    let limit = patch.len() + s.len / 2;
    let (mut at, mut right) = (0usize, 0u32);
    for &(run, len, dist) in &s.items {
        let literals = std::iter::repeat_n((0, 0), run as usize);
        for t in literals.chain((len > 0).then_some((len, dist))) {
            if ws.predict(&s.raw, at) == t {
                right += 1;
            } else {
                put_varint(patch, right);
                right = 0;
                put_varint(patch, t.0);
                if t.0 > 0 {
                    put_varint(patch, t.1);
                }
                if patch.len() > limit {
                    return None;
                }
            }
            let n = t.0.max(1) as usize;
            ws.insert(&s.raw, at, n);
            at += n;
        }
    }
    Some(())
}

pub fn original(s: &Stream) -> Option<Vec<u8>> {
    write(&s.raw, &s.head, &s.items)
}

pub fn decode(ws: &mut Packer, raw: &[u8], mut patch: &[u8]) -> Result<Vec<u8>, String> {
    let bad = || String::from("bad RefPack patch");
    let &first = patch.first().ok_or_else(bad)?;
    let n = 1 + if first & 1 != 0 { width(first) } else { 0 };
    let (head, tail) = patch.split_at_checked(n).ok_or_else(bad)?;
    patch = tail;
    ws.reset();
    let next = |p: &mut &[u8]| if p.is_empty() { Ok(u32::MAX) } else { get_varint(p) };
    let mut right = next(&mut patch)?;
    let mut items = Vec::new();
    let (mut at, mut run) = (0usize, 0u32);
    while at < raw.len() {
        let mut t = ws.predict(raw, at);
        if right > 0 {
            right -= 1;
        } else {
            t.0 = get_varint(&mut patch)?;
            if t.0 > 0 {
                t.1 = get_varint(&mut patch)?;
                let range = cost(t.0 as usize, t.1 as usize) + 1..=LONGEST;
                if !range.contains(&(t.0 as usize)) || !(1..=WINDOW).contains(&(t.1 as usize)) {
                    return Err(bad());
                }
            }
            right = next(&mut patch)?;
        }
        let n = t.0.max(1) as usize;
        if n > raw.len() - at {
            return Err(bad());
        }
        ws.insert(raw, at, n);
        at += n;
        if t.0 == 0 {
            run += 1;
        } else {
            items.push((run, t.0, t.1));
            run = 0;
        }
    }
    items.push((run, 0, 0));
    if !patch.is_empty() {
        return Err(bad());
    }
    write(raw, head, &items).ok_or_else(bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize) -> Vec<u8> {
        let mut s = n as u32;
        let mut next = move || {
            s = s.wrapping_mul(0x0019_660D).wrapping_add(0x3C6E_F35F);
            s as usize >> 12
        };
        let mut x: Vec<u8> = Vec::new();
        while x.len() < n {
            match next() % 6 {
                0 => x.extend((0..next() % 150).map(|_| next() as u8)),
                1 => x.extend(vec![next() as u8 & 3; next() % 1500]),
                _ if x.len() > 8 => {
                    let d = 1 + next() % x.len();
                    for _ in 0..2 + next() % 90 {
                        x.push(x[x.len() - d]);
                    }
                }
                _ => x.push(next() as u8),
            }
        }
        x.truncate(n);
        x
    }

    #[test]
    fn streams_roundtrip_and_damage_is_harmless() {
        let mut p = Packer::default();
        for n in [32usize, 33, 100, 1029, 5000, 70_000, 400_000] {
            for head in [&[0x10u8][..], &[0x11, 1, 2, 3], &[0x90], &[0x91, 1, 2, 3, 4]] {
                let raw = data(n);
                let y = decode(&mut p, &raw, head).unwrap();
                let Some(s) = parse(&y) else {
                    assert!(n < 5000);
                    continue;
                };
                assert!(s.raw == raw && s.len == y.len() && original(&s).unwrap() == y);
                let mut patch = vec![];
                encode_patch(&mut p, &s, &mut patch).unwrap();
                assert_eq!(patch, head);
            }
        }
        // Another encoder: some matches are shorter, some are replaced.
        let raw = data(30_000);
        let y = decode(&mut p, &raw, &[0x10]).unwrap();
        let mut s = parse(&y).unwrap();
        let mut k = 0;
        while k + 1 < s.items.len() {
            if k % 40 == 3 {
                let (run, len, _) = s.items.remove(k);
                s.items[k].0 += run + len;
            }
            k += 1;
        }
        let z = original(&s).unwrap();
        let s = parse(&z).unwrap();
        assert!(s.raw == raw);
        let mut patch = vec![];
        encode_patch(&mut p, &s, &mut patch).unwrap();
        assert!(patch.len() > 1 && decode(&mut p, &raw, &patch).unwrap() == z);
        for i in 0..patch.len().min(300) {
            let mut bad = patch.clone();
            bad[i] ^= 1 << (i % 8);
            let _ = decode(&mut p, &raw, &bad);
            let _ = decode(&mut p, &raw, &patch[..i]);
            let _ = decode(&mut p, &raw[..i], &patch);
        }
        for i in 0..z.len().min(3000) {
            let mut bad = z.clone();
            bad[i] ^= 1 << (i % 8);
            let _ = parse(&bad);
            let _ = parse(&z[..i]);
        }
    }

    /// Statistics: `GCNC_N64="f1;f2" cargo test survey_refpack -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn survey_refpack() {
        for path in std::env::var("GCNC_N64").unwrap_or_default().split(';').filter(|p| !p.is_empty()) {
            let mut x = std::fs::read(path).unwrap();
            if let Some(o) = crate::n64::Order::detect(&x) {
                o.swap(&mut x);
            }
            let mut p = Packer::default();
            let (mut n, mut exact, mut packed, mut raw, mut patches, mut foreign, mut other) = (0, 0, 0, 0, 0, 0, 0);
            let mut heads = std::collections::BTreeMap::new();
            let mut show = 6;
            let mut i = 0;
            while i + 16 < x.len() {
                if let Some(s) = parse(&x[i..]) {
                    *heads.entry(s.head[0]).or_insert(0) += 1;
                    let mut d = vec![];
                    if original(&s).is_none_or(|y| y != x[i..i + s.len]) {
                        other += 1;
                    } else if encode_patch(&mut p, &s, &mut d).is_some() {
                        assert!(decode(&mut p, &s.raw, &d).unwrap() == x[i..i + s.len]);
                        n += 1;
                        packed += s.len;
                        raw += s.raw.len();
                        patches += d.len();
                        exact += usize::from(d.len() == s.head.len());
                        if d.len() > s.head.len() && show > 0 {
                            show -= 1;
                            println!("   at {i:x} len {} raw {} patch {} {:?}", s.len, s.raw.len(), d.len(), &d[..d.len().min(24)]);
                        }
                    } else {
                        foreign += 1;
                    }
                    i += s.len;
                    continue;
                }
                i += 1;
            }
            println!("{n} streams ({exact} exact) {packed} -> {raw}, patches {patches}, foreign {foreign}, unwritable {other}, heads {heads:x?} {}", path.rsplit('/').next().unwrap());
        }
    }
}
