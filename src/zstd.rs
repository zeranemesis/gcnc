//! Zstandard decoder (RFC 8878, without dictionaries), only used to open `.rvz` disc images.

type Result<T> = std::result::Result<T, String>;

const MAX_BLOCK: usize = 128 << 10;

/// Reads a bit stream from its end to its start.
struct Back<'a> {
    x: &'a [u8],
    /// Bits left; negative once more was read than the stream holds.
    left: isize,
}
impl<'a> Back<'a> {
    fn new(x: &'a [u8]) -> Result<Self> {
        match x.last() {
            // The highest set bit of the last byte only marks the end.
            Some(&b) if b != 0 => Ok(Self {
                x,
                left: (x.len() as isize - 1) * 8 + b.ilog2() as isize,
            }),
            _ => Err("bad zstd bit stream".into()),
        }
    }
    /// Next `n <= 32` bits without consuming them; bits before the start read as zero.
    #[inline(always)]
    fn peek(&self, n: u32) -> usize {
        let at = self.left - n as isize;
        let mask = (1u64 << n) - 1;
        if at >= 0 {
            let p = at as usize >> 3;
            let word = match self.x.get(p..p + 8) {
                Some(w) => u64::from_le_bytes(w.try_into().unwrap()),
                None => {
                    let mut w = [0; 8];
                    let tail = &self.x[p.min(self.x.len())..];
                    w[..tail.len()].copy_from_slice(tail);
                    u64::from_le_bytes(w)
                }
            };
            (word >> (at & 7) & mask) as usize
        } else if self.left <= 0 {
            0
        } else {
            let have = self.left as u32;
            let mut w = [0; 8];
            let k = self.x.len().min(8);
            w[..k].copy_from_slice(&self.x[..k]);
            ((u64::from_le_bytes(w) & ((1 << have) - 1)) << (n - have) & mask) as usize
        }
    }
    #[inline(always)]
    fn read(&mut self, n: u32) -> usize {
        let v = self.peek(n);
        self.left -= n as isize;
        v
    }
}

#[derive(Clone, Copy, Default)]
struct Cell {
    symbol: u8,
    bits: u8,
    base: u16,
}
#[derive(Clone)]
struct Fse {
    log: u32,
    cells: Vec<Cell>,
}
impl Fse {
    fn build(norm: &[i16], log: u32) -> Result<Self> {
        let size = 1usize << log;
        let mut cells = vec![Cell::default(); size];
        let mut next = [0u32; 256];
        let mut high = size;
        for (s, &p) in norm.iter().enumerate() {
            if p == -1 {
                high = high.checked_sub(1).ok_or("bad zstd table")?;
                cells[high].symbol = s as u8;
                next[s] = 1;
            }
        }
        let step = (size >> 1) + (size >> 3) + 3;
        let mut pos = 0;
        for (s, &p) in norm.iter().enumerate().filter(|s| *s.1 > 0) {
            next[s] = p as u32;
            for _ in 0..p {
                cells[pos].symbol = s as u8;
                loop {
                    pos = (pos + step) & (size - 1);
                    if pos < high {
                        break;
                    }
                }
            }
        }
        if pos != 0 {
            return Err("bad zstd table".into());
        }
        for c in &mut cells {
            let n = next[usize::from(c.symbol)];
            next[usize::from(c.symbol)] += 1;
            let bits = log - n.ilog2();
            c.bits = bits as u8;
            c.base = ((n << bits) - size as u32) as u16;
        }
        Ok(Self { log, cells })
    }
    fn single(symbol: u8) -> Self {
        let cells = vec![Cell { symbol, bits: 0, base: 0 }];
        Self { log: 0, cells }
    }
    /// Table description at the start of `x`, and its length in bytes.
    fn parse(x: &[u8], max_log: u32, max_symbol: usize) -> Result<(Self, usize)> {
        let mut bit = 0usize;
        let mut read = |n: u32, back: usize| -> usize {
            bit -= back;
            let mut v = 0usize;
            for i in 0..n as usize {
                let b = x.get((bit + i) >> 3).copied().unwrap_or(0);
                v |= usize::from(b >> ((bit + i) & 7) & 1) << i;
            }
            bit += n as usize;
            v
        };
        let log = read(4, 0) as u32 + 5;
        if log > max_log {
            return Err("zstd table too large".into());
        }
        let mut left = 1i32 << log;
        let mut norm: Vec<i16> = Vec::new();
        while left > 0 {
            if norm.len() > max_symbol {
                return Err("too many zstd symbols".into());
            }
            let bits = (left as u32 + 1).ilog2() + 1;
            let mut v = read(bits, 0) as i32;
            let low = (1 << (bits - 1)) - 1;
            let threshold = (1 << bits) - 1 - (left + 1);
            if v & low < threshold {
                read(0, 1);
                v &= low;
            } else if v > low {
                v -= threshold;
            }
            let p = v - 1;
            left -= p.abs();
            norm.push(p as i16);
            if p == 0 {
                loop {
                    let n = read(2, 0);
                    norm.extend([0; 3][..n].iter());
                    if n != 3 {
                        break;
                    }
                    if norm.len() > max_symbol {
                        return Err("too many zstd symbols".into());
                    }
                }
            }
        }
        let used = bit.div_ceil(8);
        if left != 0 || norm.len() > max_symbol + 1 || used > x.len() {
            return Err("bad zstd table description".into());
        }
        Ok((Self::build(&norm, log)?, used))
    }
}

/// Direct table: `symbol << 8 | length`, indexed by the next `log` bits.
struct Huff {
    log: u32,
    cells: Vec<u16>,
}
impl Huff {
    fn parse(x: &[u8]) -> Result<(Self, usize)> {
        let head = usize::from(*x.first().ok_or("short zstd literals")?);
        let mut weights: Vec<u8> = Vec::with_capacity(256);
        let used;
        if head >= 128 {
            let n = head - 127;
            used = 1 + n.div_ceil(2);
            let packed = x.get(1..used).ok_or("short zstd weights")?;
            weights.extend(packed.iter().flat_map(|b| [b >> 4, b & 15]).take(n));
        } else {
            used = 1 + head;
            let packed = x.get(1..used).ok_or("short zstd weights")?;
            let (t, at) = Fse::parse(packed, 6, 255)?;
            let mut b = Back::new(&packed[at..])?;
            let (mut s, mut other) = (b.read(t.log), b.read(t.log));
            if b.left < 0 {
                return Err("short zstd weights".into());
            }
            loop {
                let c = t.cells[s];
                weights.push(c.symbol);
                s = usize::from(c.base) + b.read(u32::from(c.bits));
                if b.left < 0 {
                    weights.push(t.cells[other].symbol);
                    break;
                }
                if weights.len() > 254 {
                    return Err("too many zstd weights".into());
                }
                std::mem::swap(&mut s, &mut other);
            }
        }
        if weights.len() > 255 || weights.iter().any(|&w| w > 11) {
            return Err("bad zstd weights".into());
        }
        let sum: u32 = weights.iter().filter(|w| **w > 0).map(|&w| 1u32 << (w - 1)).sum();
        if sum == 0 {
            return Err("empty zstd Huffman code".into());
        }
        let log = sum.ilog2() + 1;
        let rest = (1 << log) - sum;
        if log > 11 || !rest.is_power_of_two() {
            return Err("incomplete zstd Huffman code".into());
        }
        weights.push(rest.ilog2() as u8 + 1);
        let mut cells = Vec::with_capacity(1 << log);
        for w in 1..=log as u8 {
            for (s, _) in weights.iter().enumerate().filter(|x| *x.1 == w) {
                let cell = (s as u16) << 8 | (log as u16 + 1 - u16::from(w));
                cells.resize(cells.len() + (1 << (w - 1)), cell);
            }
        }
        if cells.len() != 1 << log {
            return Err("bad zstd Huffman code".into());
        }
        Ok((Self { log, cells }, used))
    }
    fn decode(&self, x: &[u8], n: usize, out: &mut Vec<u8>) -> Result<()> {
        let mut b = Back::new(x)?;
        for _ in 0..n {
            let c = self.cells[b.peek(self.log)];
            b.left -= (c & 255) as isize;
            out.push((c >> 8) as u8);
        }
        if b.left != 0 {
            return Err("bad zstd literals".into());
        }
        Ok(())
    }
}

const LL_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
];
const ML_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
const OF_NORM: [i16; 29] =
    [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1];
const LL_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
const ML_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2,
    3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
/// First length of every code: `first`, then the previous one plus its span. Codes from 25 (literals)
/// and 43 (matches) on are aligned to powers of two.
const fn bases<const N: usize>(bits: &[u8; N], first: u32, aligned: usize) -> [u32; N] {
    let mut out = [first; N];
    let mut i = 1;
    while i < N {
        out[i] = if i >= aligned {
            (1 << bits[i]) + first
        } else {
            out[i - 1] + (1 << bits[i - 1])
        };
        i += 1;
    }
    out
}
const LL_BASE: [u32; 36] = bases(&LL_BITS, 0, 25);
const ML_BASE: [u32; 53] = bases(&ML_BITS, 3, 43);

#[derive(Default)]
struct State {
    huff: Option<Huff>,
    /// Literal length, offset and match length tables.
    tables: [Option<Fse>; 3],
    reps: [usize; 3],
}

fn literals(st: &mut State, x: &[u8], out: &mut Vec<u8>) -> Result<usize> {
    let le = |n: usize| -> Result<usize> {
        let b = x.get(..n).ok_or("short zstd literals")?;
        Ok(b.iter().rev().fold(0, |v, &b| v << 8 | usize::from(b)))
    };
    let head = le(1)?;
    let (kind, format) = (head & 3, head >> 2 & 3);
    out.clear();
    if kind < 2 {
        let (at, n) = match format {
            1 => (2, le(2)? >> 4),
            3 => (3, le(3)? >> 4),
            _ => (1, head >> 3),
        };
        if n > MAX_BLOCK {
            return Err("zstd literals too long".into());
        }
        return if kind == 0 {
            out.extend_from_slice(x.get(at..at + n).ok_or("short zstd literals")?);
            Ok(at + n)
        } else {
            out.resize(n, *x.get(at).ok_or("short zstd literals")?);
            Ok(at + 1)
        };
    }
    let (at, bits) = [(3, 10), (3, 10), (4, 14), (5, 18)][format];
    let v = le(at)? >> 4;
    let (n, packed) = (v & ((1 << bits) - 1), v >> bits);
    let body = x.get(at..at + packed).ok_or("short zstd literals")?;
    if n > MAX_BLOCK {
        return Err("zstd literals too long".into());
    }
    let mut skip = 0;
    if kind == 2 {
        let (h, used) = Huff::parse(body)?;
        st.huff = Some(h);
        skip = used;
    }
    let h = st.huff.as_ref().ok_or("missing zstd Huffman code")?;
    let mut body = &body[skip..];
    if format == 0 {
        h.decode(body, n, out)?;
    } else {
        let jump = body.get(..6).ok_or("short zstd literals")?;
        body = &body[6..];
        let part = n.div_ceil(4);
        for i in 0..3 {
            let size = usize::from(u16::from_le_bytes([jump[2 * i], jump[2 * i + 1]]));
            if size > body.len() || out.len() + part > n {
                return Err("bad zstd literal streams".into());
            }
            let (a, b) = body.split_at(size);
            h.decode(a, part, out)?;
            body = b;
        }
        h.decode(body, n - out.len(), out)?;
    }
    Ok(at + packed)
}

/// Decode one compressed block. `lits` is scratch space.
fn block(st: &mut State, x: &[u8], lits: &mut Vec<u8>, out: &mut Vec<u8>, max: usize) -> Result<()> {
    let mut at = literals(st, x, lits)?;
    let mut byte = || {
        at += 1;
        x.get(at - 1).map(|&b| usize::from(b)).ok_or("short zstd block")
    };
    let count = match byte()? {
        n @ 0..=127 => n,
        255 => byte()? + (byte()? << 8) + 0x7F00,
        n => ((n - 128) << 8) + byte()?,
    };
    let limit = max.min(out.len() + MAX_BLOCK);
    if count == 0 {
        if at != x.len() || out.len() + lits.len() > limit {
            return Err("bad zstd block".into());
        }
        out.extend_from_slice(lits);
        return Ok(());
    }
    let modes = byte()?;
    if modes & 3 != 0 {
        return Err("bad zstd sequence modes".into());
    }
    let specs: [(&[i16], u32, u32, usize); 3] =
        [(&LL_NORM, 6, 9, 35), (&OF_NORM, 5, 8, 31), (&ML_NORM, 6, 9, 52)];
    for (i, (norm, log, max_log, max_symbol)) in specs.into_iter().enumerate() {
        match modes >> (6 - 2 * i) & 3 {
            0 => st.tables[i] = Some(Fse::build(norm, log)?),
            1 => {
                let s = *x.get(at).ok_or("short zstd block")?;
                if usize::from(s) > max_symbol {
                    return Err("bad zstd symbol".into());
                }
                st.tables[i] = Some(Fse::single(s));
                at += 1;
            }
            2 => {
                let (t, used) = Fse::parse(x.get(at..).ok_or("short zstd block")?, max_log, max_symbol)?;
                st.tables[i] = Some(t);
                at += used;
            }
            _ => {}
        }
    }
    let [Some(ll), Some(of), Some(ml)] = &st.tables else {
        return Err("missing zstd table".into());
    };
    let mut b = Back::new(x.get(at..).ok_or("short zstd block")?)?;
    let (mut l, mut o, mut m) = (b.read(ll.log), b.read(of.log), b.read(ml.log));
    let mut lit = 0;
    for i in 0..count {
        let (cl, co, cm) = (ll.cells[l], of.cells[o], ml.cells[m]);
        let value = (1usize << co.symbol) + b.read(u32::from(co.symbol));
        let cm_ = usize::from(cm.symbol);
        let len = ML_BASE[cm_] as usize + b.read(u32::from(ML_BITS[cm_]));
        let cl_ = usize::from(cl.symbol);
        let run = LL_BASE[cl_] as usize + b.read(u32::from(LL_BITS[cl_]));
        if i + 1 < count {
            l = usize::from(cl.base) + b.read(u32::from(cl.bits));
            m = usize::from(cm.base) + b.read(u32::from(cm.bits));
            o = usize::from(co.base) + b.read(u32::from(co.bits));
        }
        if b.left < 0 {
            return Err("short zstd sequences".into());
        }
        let r = &mut st.reps;
        let dist = if value > 3 {
            *r = [value - 3, r[0], r[1]];
            value - 3
        } else {
            match value + usize::from(run == 0) {
                1 => r[0],
                2 => {
                    r.swap(0, 1);
                    r[0]
                }
                3 => {
                    r.rotate_right(1);
                    r[0]
                }
                _ => {
                    *r = [r[0] - 1, r[0], r[1]];
                    r[0]
                }
            }
        };
        out.extend_from_slice(lits.get(lit..lit + run).ok_or("short zstd literals")?);
        lit += run;
        if dist == 0 || dist > out.len() || out.len() + len > limit {
            return Err("bad zstd match".into());
        }
        let from = out.len() - dist;
        if dist >= len {
            out.extend_from_within(from..from + len);
        } else {
            for i in from..from + len {
                out.push(out[i]);
            }
        }
    }
    if b.left != 0 || out.len() + lits.len() - lit > limit {
        return Err("bad zstd sequences".into());
    }
    out.extend_from_slice(&lits[lit..]);
    Ok(())
}

fn xxh64(x: &[u8]) -> u64 {
    const P: [u64; 5] = [
        0x9E37_79B1_85EB_CA87,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x85EB_CA77_C2B2_AE63,
        0x27D4_EB2F_1656_67C5,
    ];
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let round = |a: u64, v: u64| a.wrapping_add(v.wrapping_mul(P[1])).rotate_left(31).wrapping_mul(P[0]);
    let mut stripes = x.chunks_exact(32);
    let mut h = if x.len() >= 32 {
        let mut v = [P[0].wrapping_add(P[1]), P[1], 0, 0u64.wrapping_sub(P[0])];
        for s in &mut stripes {
            for (a, w) in v.iter_mut().zip(s.chunks_exact(8)) {
                *a = round(*a, word(w));
            }
        }
        let mut h = [1, 7, 12, 18].iter().zip(v).fold(0u64, |h, (&r, a)| h.wrapping_add(a.rotate_left(r)));
        for a in v {
            h = (h ^ round(0, a)).wrapping_mul(P[0]).wrapping_add(P[3]);
        }
        h
    } else {
        P[4]
    };
    h = h.wrapping_add(x.len() as u64);
    let mut words = stripes.remainder().chunks_exact(8);
    for w in &mut words {
        h = (h ^ round(0, word(w))).rotate_left(27).wrapping_mul(P[0]).wrapping_add(P[3]);
    }
    let mut rest = words.remainder();
    if rest.len() >= 4 {
        let w = u64::from(u32::from_le_bytes(rest[..4].try_into().unwrap()));
        h = (h ^ w.wrapping_mul(P[0])).rotate_left(23).wrapping_mul(P[1]).wrapping_add(P[2]);
        rest = &rest[4..];
    }
    for &b in rest {
        h = (h ^ u64::from(b).wrapping_mul(P[4])).rotate_left(11).wrapping_mul(P[0]);
    }
    h = (h ^ h >> 33).wrapping_mul(P[1]);
    h = (h ^ h >> 29).wrapping_mul(P[2]);
    h ^ h >> 32
}

/// Decode `x`, one whole frame, into at most `max` bytes.
pub(crate) fn decode(x: &[u8], max: usize) -> Result<Vec<u8>> {
    if !x.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
        return Err("not a zstd frame".into());
    }
    let head = *x.get(4).ok_or("short zstd frame")?;
    let single = head >> 5 & 1 != 0;
    if head & 0b1011 != 0 {
        return Err("unsupported zstd frame".into());
    }
    let mut at = 5 + usize::from(!single);
    let size_len = [usize::from(single), 2, 4, 8][usize::from(head >> 6)];
    let size = x.get(at..at + size_len).ok_or("short zstd frame")?;
    let size = size.iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b)) + if size_len == 2 { 256 } else { 0 };
    at += size_len;
    if size > max as u64 {
        return Err("zstd frame too large".into());
    }
    let mut out = Vec::with_capacity(max);
    let mut lits = Vec::new();
    let mut st = State { reps: [1, 4, 8], ..State::default() };
    loop {
        let h = x.get(at..at + 3).ok_or("short zstd frame")?;
        let h = usize::from(h[0]) | usize::from(h[1]) << 8 | usize::from(h[2]) << 16;
        at += 3;
        let (n, kind) = (h >> 3, h >> 1 & 3);
        if n > MAX_BLOCK || (kind < 2 && out.len() + n > max) {
            return Err("zstd block too large".into());
        }
        let packed = if kind == 1 { 1 } else { n };
        let body = x.get(at..at + packed).ok_or("short zstd block")?;
        at += packed;
        match kind {
            0 => out.extend_from_slice(body),
            1 => out.resize(out.len() + n, body[0]),
            2 => block(&mut st, body, &mut lits, &mut out, max)?,
            _ => return Err("bad zstd block type".into()),
        }
        if h & 1 != 0 {
            break;
        }
    }
    if head & 4 != 0 {
        let sum = x.get(at..at + 4).ok_or("short zstd frame")?;
        at += 4;
        if sum != &(xxh64(&out) as u32).to_le_bytes()[..] {
            return Err("zstd checksum differs".into());
        }
    }
    if at != x.len() || (size_len != 0 && size != out.len() as u64) {
        return Err("zstd frame size differs".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_match_the_format() {
        assert_eq!((LL_BASE[15], LL_BASE[16], LL_BASE[20], LL_BASE[24]), (15, 16, 24, 48));
        assert_eq!((LL_BASE[25], LL_BASE[26], LL_BASE[35]), (64, 128, 65536));
        assert_eq!((ML_BASE[31], ML_BASE[32], ML_BASE[36], ML_BASE[42]), (34, 35, 43, 99));
        assert_eq!((ML_BASE[43], ML_BASE[44], ML_BASE[52]), (131, 259, 65539));
        for (norm, log) in [(&LL_NORM[..], 6), (&ML_NORM[..], 6), (&OF_NORM[..], 5)] {
            assert_eq!(norm.iter().map(|p| p.unsigned_abs() as u32).sum::<u32>(), 1 << log);
        }
        assert_eq!(xxh64(b""), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"abc"), 0x44BC_2CF5_AD77_0999);
    }

    /// Frames of another encoder: `GCNC_ZST="packed=raw;packed=raw" cargo test foreign_frames -- --ignored`.
    #[test]
    #[ignore]
    fn foreign_frames() {
        for pair in std::env::var("GCNC_ZST").unwrap().split(';') {
            let (a, b) = pair.split_once('=').unwrap();
            let (packed, raw) = (std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
            let t = std::time::Instant::now();
            let got = decode(&packed, raw.len() + (1 << 20)).unwrap();
            println!("{a}: {} -> {} in {:?}", packed.len(), got.len(), t.elapsed());
            assert!(got == raw);
            for i in (0..packed.len()).step_by(packed.len() / 300 + 1) {
                let mut bad = packed.clone();
                bad[i] ^= 1 << (i % 8);
                let _ = decode(&bad, raw.len());
                assert!(decode(&packed[..i], raw.len()).is_err());
            }
        }
    }
}
