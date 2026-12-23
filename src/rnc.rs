//! RNC ProPack streams (Rob Northen, methods 1 and 2), common on the N64.
//!
//! A stream is LZ77 cut into chunks, with Huffman codes (method 1) or a fixed prefix code (method 2).
//! The packer is deterministic: `Packer` replays its match search on the unpacked data, so the patch
//! only holds the choices that differ. Its behaviour follows the study published at
//! <https://github.com/lab313ru/rnc_propack_source>.

const HEADER: usize = 18;
const MAX_RAW: usize = 8 << 20;
/// End of a chain, and unlinked position, in `Packer`.
const NONE: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Token {
    Literal,
    /// Length and distance.
    Match(u16, u16),
    /// End of the chunk. Within one byte of the end of the data, the rest are literals.
    End,
}

/// Lengths of the Huffman codes of literal runs, distances and match lengths.
type Tables = [[u8; 16]; 3];

/// A literal run and the match that follows it. The last item of a chunk has no match.
type Item = (u32, u16, u16);

#[derive(Default)]
struct Chunk {
    items: Vec<Item>,
    tables: Tables,
}

pub struct Stream {
    pub raw: Vec<u8>,
    /// Length with the header.
    pub len: usize,
    method: u8,
    leeway: u8,
    chunks: Vec<Chunk>,
}

struct Reader<'a> {
    x: &'a [u8],
    at: usize,
    bits: u32,
    left: u32,
    wide: bool,
}

impl Reader<'_> {
    fn byte(&mut self) -> Option<u8> {
        let b = *self.x.get(self.at)?;
        self.at += 1;
        Some(b)
    }
    fn bit(&mut self) -> Option<u32> {
        if self.left == 0 {
            self.bits = u32::from(self.byte()?);
            self.left = 8;
            if self.wide {
                // The second byte of the last word can be missing.
                self.bits |= u32::from(self.byte().unwrap_or(0)) << 8;
                self.left = 16;
            }
        }
        self.left -= 1;
        Some(if self.wide {
            let b = self.bits & 1;
            self.bits >>= 1;
            b
        } else {
            (self.bits >> self.left) & 1
        })
    }
    /// Least significant bit first, as in method 1.
    fn low(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0, |v, i| Some(v | self.bit()? << i))
    }
    /// Most significant bit first, as in method 2.
    fn high(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }
    fn table(&mut self) -> Option<[u8; 16]> {
        let n = self.low(5)? as usize;
        let mut t = [0u8; 16];
        for d in t.get_mut(..n)? {
            *d = self.low(4)? as u8;
        }
        Some(t)
    }
    fn value(&mut self, code: &Decoder) -> Option<u32> {
        let (mut v, mut first, mut index) = (0u32, 0u32, 0u32);
        for n in 1..16 {
            v |= self.bit()?;
            let count = u32::from(code.count[n]);
            if v < first + count {
                let s = u32::from(code.symbols[(index + v - first) as usize]);
                return Some(if s < 2 { s } else { 1 << (s - 1) | self.low(s - 1)? });
            }
            index += count;
            first = (first + count) << 1;
            v <<= 1;
        }
        None
    }
}

struct Decoder {
    count: [u8; 16],
    symbols: [u8; 16],
}

impl Decoder {
    fn new(t: &[u8; 16]) -> Option<Self> {
        let mut count = [0u8; 16];
        let mut symbols = [0u8; 16];
        let mut k = 0;
        let mut space = 0u32;
        for n in 1..16u8 {
            for (s, _) in t.iter().enumerate().filter(|(_, &d)| d == n) {
                symbols[k] = s as u8;
                k += 1;
                count[usize::from(n)] += 1;
                space += 1 << (15 - n);
            }
        }
        (space <= 1 << 15).then_some(Self { count, symbols })
    }
}

fn crc16(x: &[u8]) -> u16 {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            (0..8).fold(i as u16, |c, _| (c >> 1) ^ (0xA001 & (c & 1).wrapping_neg()))
        })
    });
    x.iter()
        .fold(0, |c, &b| (c >> 8) ^ table[usize::from(c as u8 ^ b)])
}

fn copy(raw: &mut Vec<u8>, size: usize, len: u32, dist: u32) -> Option<()> {
    let (len, dist) = (len as usize, dist as usize);
    if dist > raw.len() || raw.len() + len > size {
        return None;
    }
    let from = raw.len() - dist;
    for i in from..from + len {
        raw.push(raw[i]);
    }
    Some(())
}

/// Decode the stream at the start of `x`. Its two checksums prove it.
pub fn parse(x: &[u8]) -> Option<Stream> {
    if !x.starts_with(b"RNC") || x.len() < HEADER {
        return None;
    }
    let method = x[3];
    let word = |i: usize| u32::from_be_bytes([x[i], x[i + 1], x[i + 2], x[i + 3]]);
    let (size, packed) = (word(4) as usize, word(8) as usize);
    if !(1..=2).contains(&method) || size == 0 || size > MAX_RAW || packed == 0 {
        return None;
    }
    let len = packed.checked_add(HEADER)?;
    let body = x.get(HEADER..len)?;
    if crc16(body) != word(12) as u16 {
        return None;
    }
    let mut r = Reader { x: body, at: 0, bits: 0, left: 0, wide: method == 1 };
    // Locked or encrypted.
    if r.high(2)? != 0 {
        return None;
    }
    let mut raw = Vec::with_capacity(size);
    let mut chunks = Vec::new();
    while raw.len() < size {
        let before = raw.len();
        let chunk = if method == 1 {
            chunk1(&mut r, &mut raw, size)?
        } else {
            chunk2(&mut r, &mut raw, size)?
        };
        // `Token::End` could not tell these apart.
        if raw.len() == before || (raw.len() + 1 == size) {
            return None;
        }
        chunks.push(chunk);
    }
    if crc16(&raw) != (word(12) >> 16) as u16 {
        return None;
    }
    let s = Stream { raw, len, method, leeway: x[16], chunks };
    (s.chunks.len() as u8 == x[17]).then_some(s)
}

fn chunk1(r: &mut Reader, raw: &mut Vec<u8>, size: usize) -> Option<Chunk> {
    let tables = [r.table()?, r.table()?, r.table()?];
    let codes = [Decoder::new(&tables[0])?, Decoder::new(&tables[1])?, Decoder::new(&tables[2])?];
    let n = r.low(16)?;
    let mut items = Vec::with_capacity(n as usize);
    for i in 1..=n {
        let run = r.value(&codes[0])?;
        let bytes = r.x.get(r.at..r.at + run as usize)?;
        r.at += bytes.len();
        raw.extend_from_slice(bytes);
        if raw.len() > size {
            return None;
        }
        if i == n {
            items.push((run, 0, 0));
        } else {
            let dist = r.value(&codes[1])? + 1;
            let len = r.value(&codes[2])? + 2;
            copy(raw, size, len, dist)?;
            items.push((run, u16::try_from(len).ok()?, u16::try_from(dist).ok()?));
        }
    }
    (n > 0).then_some(Chunk { items, tables })
}

fn chunk2(r: &mut Reader, raw: &mut Vec<u8>, size: usize) -> Option<Chunk> {
    let mut items = Vec::new();
    let mut run = 0u32;
    loop {
        if r.bit()? == 0 {
            raw.push(r.byte()?);
            run += 1;
            if raw.len() > size {
                return None;
            }
            continue;
        }
        let mut short = false;
        let len = if r.bit()? == 0 {
            let n = 4 + r.bit()?;
            let n = if r.bit()? == 1 { (n - 1) * 2 + r.bit()? } else { n };
            if n == 9 {
                let n = (r.high(4)? * 4 + 12) as usize;
                raw.extend_from_slice(r.x.get(r.at..r.at + n)?);
                r.at += n;
                run += n as u32;
                if raw.len() > size {
                    return None;
                }
                continue;
            }
            n
        } else if r.bit()? == 0 {
            short = true;
            2
        } else if r.bit()? == 0 {
            3
        } else {
            let n = u32::from(r.byte()?);
            if n == 0 {
                items.push((run, 0, 0));
                // Whether another chunk follows.
                if (r.bit()? == 1) != (raw.len() < size) {
                    return None;
                }
                return Some(Chunk { items, tables: Tables::default() });
            }
            n + 8
        };
        let mut page = 0;
        if !short && r.bit()? == 1 {
            page = r.bit()?;
            if r.bit()? == 1 {
                page = page << 1 | r.bit()? | 4;
                if r.bit()? == 0 {
                    page = page << 1 | r.bit()?;
                }
            } else if page == 0 {
                page = r.bit()? + 2;
            }
        }
        let dist = (page << 8 | u32::from(r.byte()?)) + 1;
        copy(raw, size, len, dist)?;
        items.push((run, len as u16, dist as u16));
        run = 0;
    }
}

/// Bits are grouped in units of 8 or 16; bytes met inside a unit wait until it is full.
struct Writer {
    out: Vec<u8>,
    unit: u32,
    count: u32,
    wide: bool,
    wait: Vec<u8>,
    /// Bytes of data covered so far.
    done: usize,
    leeway: usize,
}

impl Writer {
    fn bit(&mut self, b: u32) {
        self.unit = if self.wide { self.unit | b << self.count } else { self.unit << 1 | b };
        self.count += 1;
        if self.count == if self.wide { 16 } else { 8 } {
            self.out.push(self.unit as u8);
            if self.wide {
                self.out.push((self.unit >> 8) as u8);
            }
            self.out.append(&mut self.wait);
            self.leeway = self.leeway.max(self.done.saturating_sub(self.out.len() - HEADER));
            (self.unit, self.count) = (0, 0);
        }
    }
    fn low(&mut self, v: u32, n: u32) {
        (0..n).for_each(|i| self.bit(v >> i & 1));
    }
    fn high(&mut self, v: u32, n: u32) {
        (0..n).rev().for_each(|i| self.bit(v >> i & 1));
    }
    fn byte(&mut self, b: u8) {
        if self.count == 0 {
            self.out.push(b);
        } else {
            self.wait.push(b);
        }
    }
    fn table(&mut self, t: &[u8; 16]) {
        let n = 16 - t.iter().rev().take_while(|&&d| d == 0).count();
        self.low(n as u32, 5);
        t[..n].iter().for_each(|&d| self.low(d.into(), 4));
    }
    fn value(&mut self, code: &[(u32, u32); 16], v: u32) {
        let s = symbol(v);
        self.low(code[s].0, code[s].1);
        if s > 1 {
            self.low(v - (1 << (s - 1)), s as u32 - 1);
        }
    }
    fn finish(mut self) -> (Vec<u8>, usize) {
        if self.count > 0 || !self.wait.is_empty() {
            if !self.wide {
                self.unit <<= 8 - self.count;
            }
            self.out.push(self.unit as u8);
            if self.wide && (self.count > 8 || !self.wait.is_empty()) {
                self.out.push((self.unit >> 8) as u8);
            }
        }
        self.out.append(&mut self.wait);
        (self.out, self.leeway)
    }
}

#[inline]
fn symbol(v: u32) -> usize {
    (32 - v.leading_zeros()) as usize
}

/// Codes, least significant bit first, and their lengths.
fn codes(t: &[u8; 16]) -> [(u32, u32); 16] {
    let mut out = [(0, 0); 16];
    let mut v = 0u32;
    for n in 1..16u8 {
        for (o, _) in out.iter_mut().zip(t).filter(|(_, &d)| d == n) {
            *o = ((v >> (16 - n)).reverse_bits() >> (32 - u32::from(n)), n.into());
            v += 1 << (16 - n);
        }
    }
    out
}

/// The code lengths the packer gives to these counts.
fn lengths(mut count: [u32; 16]) -> [u8; 16] {
    let mut depth = [0u8; 16];
    let mut next = [usize::MAX; 16];
    let used = count.iter().filter(|&&c| c > 0).count();
    if used == 1 {
        depth[count.iter().position(|&c| c > 0).unwrap()] = 1;
    }
    for _ in 1..used {
        // The two rarest, first come first.
        let (mut a, mut b) = (usize::MAX, usize::MAX);
        for i in (0..16).filter(|&i| count[i] > 0) {
            if a == usize::MAX || count[i] < count[a] {
                (a, b) = (i, a);
            } else if b == usize::MAX || count[i] < count[b] {
                b = i;
            }
        }
        count[a] += count[b];
        count[b] = 0;
        depth[a] += 1;
        while next[a] != usize::MAX {
            a = next[a];
            depth[a] += 1;
        }
        next[a] = b;
        depth[b] += 1;
        while next[b] != usize::MAX {
            b = next[b];
            depth[b] += 1;
        }
    }
    depth
}

fn tables_of(items: &[Item]) -> Tables {
    let mut count = [[0u32; 16]; 3];
    for (i, &(run, len, dist)) in items.iter().enumerate() {
        count[0][symbol(run).min(15)] += 1;
        if i + 1 < items.len() {
            count[1][symbol(u32::from(dist) - 1).min(15)] += 1;
            count[2][symbol(u32::from(len) - 2).min(15)] += 1;
        }
    }
    count.map(lengths)
}

/// Code and length for the lengths 3 to 8.
const LEN2: [(u32, u32); 6] = [(0xE, 4), (8, 4), (0xA, 4), (0x12, 5), (0x13, 5), (0x16, 5)];
const PAGE2: [(u32, u32); 16] = [
    (0, 1), (6, 3), (8, 4), (9, 4), (0x15, 5), (0x17, 5), (0x1D, 5), (0x1F, 5),
    (0x28, 6), (0x29, 6), (0x2C, 6), (0x2D, 6), (0x38, 6), (0x39, 6), (0x3C, 6), (0x3D, 6),
];

/// Write the stream again. The leeway byte is the packer's when `leeway` is `None`.
fn write(raw: &[u8], method: u8, chunks: &[Chunk], leeway: Option<u8>) -> Option<Vec<u8>> {
    let mut w = Writer {
        out: Vec::with_capacity(raw.len() / 2 + HEADER),
        unit: 0,
        count: 0,
        wide: method == 1,
        wait: Vec::new(),
        done: 0,
        leeway: 0,
    };
    w.out.extend_from_slice(b"RNC");
    w.out.push(method);
    w.out.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    w.out.resize(HEADER, 0);
    w.low(0, 2);
    for chunk in chunks {
        let last = chunk.items.len().checked_sub(1)?;
        if method == 1 {
            chunk.tables.iter().for_each(|t| w.table(t));
            w.low(chunk.items.len() as u32, 16);
        }
        let code = chunk.tables.map(|t| codes(&t));
        for (i, &(run, len, dist)) in chunk.items.iter().enumerate() {
            let bytes = raw.get(w.done..w.done + run as usize)?;
            if method == 1 {
                w.value(&code[0], run);
                for &b in bytes {
                    w.done += 1;
                    w.byte(b);
                }
                if i < last {
                    w.value(&code[1], u32::from(dist) - 1);
                    w.value(&code[2], u32::from(len) - 2);
                }
            } else {
                let mut rest = bytes;
                while !rest.is_empty() {
                    let n = if rest.len() < 12 || rest.len() % 4 != 0 {
                        w.bit(0);
                        1
                    } else {
                        let n = rest.len().min(72);
                        w.high(0x17, 5);
                        w.high((n as u32 - 12) / 4, 4);
                        n
                    };
                    let (now, later) = rest.split_at(n);
                    for &b in now {
                        w.done += 1;
                        w.byte(b);
                    }
                    rest = later;
                }
                if i < last {
                    let d = u32::from(dist) - 1;
                    match len {
                        2 => w.high(6, 3),
                        3..=8 => {
                            let (v, n) = LEN2[usize::from(len) - 3];
                            w.high(v, n);
                        }
                        _ => {
                            w.high(0xF, 4);
                            w.byte(u8::try_from(len - 8).ok()?);
                        }
                    }
                    if len > 2 {
                        let &(v, n) = PAGE2.get(d as usize >> 8)?;
                        w.high(v, n);
                    }
                    w.byte(d as u8);
                }
            }
            w.done += usize::from(len);
        }
        if method == 2 {
            w.high(0xF, 4);
            w.byte(0);
            w.bit(u32::from(w.done < raw.len()));
        }
        if w.count == 0 {
            let mut wait = std::mem::take(&mut w.wait);
            w.out.append(&mut wait);
        }
    }
    let (mut out, room) = w.finish();
    let packed = out.len() - HEADER;
    let model = match raw.len().checked_sub(packed) {
        Some(d) => room.saturating_sub(d),
        None => 0,
    } + if method == 2 { 2 } else { 0 };
    let crc = crc16(&out[HEADER..]);
    out[8..12].copy_from_slice(&(packed as u32).to_be_bytes());
    out[12..14].copy_from_slice(&crc16(raw).to_be_bytes());
    out[14..16].copy_from_slice(&crc.to_be_bytes());
    out[16] = leeway.unwrap_or(model as u8);
    out[17] = chunks.len() as u8;
    Some(out)
}

/// Settings of the packer. The index is part of the archive format.
#[derive(Clone, Copy)]
struct Setting {
    window: u16,
    chunk: usize,
}
const SETTINGS: [Setting; 8] = [
    Setting { window: 0x8000, chunk: 0x3000 },
    Setting { window: 0x1000, chunk: 0x3000 },
    Setting { window: 0x4000, chunk: 0x3000 },
    Setting { window: 0x2000, chunk: 0x3000 },
    Setting { window: 0x0800, chunk: 0x3000 },
    Setting { window: 0x0400, chunk: 0x3000 },
    Setting { window: 0x7FFF, chunk: 0x3000 },
    Setting { window: 0x0FFF, chunk: 0x3000 },
];

/// The match search of the original program. Positions live in a ring of `window` entries; each
/// chain links, from the oldest to the newest, the starts of byte runs with the same first 15 bits.
pub struct Packer {
    head: Vec<u16>,
    tail: Vec<u16>,
    next: Vec<u16>,
    /// Length of the run of equal bytes at each position.
    run: Vec<u16>,
    /// `window` zeros, the data, two zeros.
    x: Vec<u8>,
    window: usize,
    /// Position in `x`, and in the ring.
    at: usize,
    slot: usize,
    chunk: usize,
    /// End of the chunk and end of the bytes already read.
    max: usize,
    end: usize,
    items: usize,
    longest: usize,
    /// The match already searched for at the next position.
    ahead: Option<(usize, usize)>,
}

impl Default for Packer {
    fn default() -> Self {
        Self {
            head: vec![NONE; 1 << 15],
            tail: vec![NONE; 1 << 15],
            next: vec![NONE; 1 << 15],
            run: vec![0; 1 << 15],
            x: Vec::new(),
            window: 0,
            at: 0,
            slot: 0,
            chunk: 0,
            max: 0,
            end: 0,
            items: 0,
            longest: 0,
            ahead: None,
        }
    }
}

impl Packer {
    fn reset(&mut self, raw: &[u8], method: u8, s: Setting) {
        self.head.fill(NONE);
        self.tail.fill(NONE);
        self.run.fill(0);
        // An entry linked to itself is outside every chain.
        self.next.iter_mut().zip(0..).for_each(|(n, i)| *n = i);
        self.window = s.window.into();
        self.x.clear();
        self.x.resize(self.window, 0);
        self.x.extend_from_slice(raw);
        self.x.extend_from_slice(&[0; 2]);
        self.at = self.window;
        self.slot = 0;
        self.chunk = s.chunk;
        self.longest = if method == 1 { 0x1000 } else { 0xFF };
        self.open();
    }
    fn total(&self) -> usize {
        self.x.len() - 2
    }
    fn open(&mut self) {
        self.end = self.total().min(self.at + 0xFFFF - self.window);
        self.max = self.end.min(self.at + self.chunk);
        self.items = 0;
        self.ahead = None;
    }
    #[inline]
    fn key(&self, at: usize) -> usize {
        usize::from(self.x[at] & 0x7F) << 8 | usize::from(self.x[at + 1])
    }
    #[inline]
    fn run_at(&self, at: usize) -> usize {
        let b = self.x[at];
        1 + self.x[at + 1..self.end].iter().take_while(|&&c| c == b).count()
    }
    fn unlink(&mut self, restore: u16) {
        let k = self.key(self.at - self.window);
        self.head[k] = restore;
        if restore == NONE {
            self.tail[k] = NONE;
        }
    }
    /// Enter `n` bytes into the chains.
    fn insert(&mut self, mut n: usize) {
        loop {
            let s = self.slot;
            let old = std::mem::replace(&mut self.next[s], NONE);
            if usize::from(old) != s {
                self.unlink(old);
            }
            let k = self.key(self.at);
            if self.head[k] == NONE {
                self.head[k] = s as u16;
            } else {
                self.next[usize::from(self.tail[k])] = s as u16;
            }
            self.tail[k] = s as u16;
            let mut run = self.run_at(self.at);
            self.run[s] = run as u16;
            loop {
                self.slot = if self.slot + 1 == self.window { 0 } else { self.slot + 1 };
                self.at += 1;
                n -= 1;
                if n == 0 {
                    return;
                }
                run -= 1;
                if run <= 1 {
                    break;
                }
                let s = self.slot;
                self.run[s] = run as u16;
                let old = self.next[s];
                if usize::from(old) != s {
                    self.next[s] = s as u16;
                    self.unlink(old);
                }
            }
        }
    }
    /// Longest match for the bytes at `at`, the nearest of equals: `(length, distance)`.
    fn search(&self, at: usize, slot: usize) -> (usize, usize) {
        let (mut best, mut far) = (1usize, 0usize);
        let x = &self.x[..];
        let own = self.run_at(at);
        let room = self.end - at;
        let mut c = self.head[self.key(at)];
        while c != NONE {
            let i = usize::from(c);
            c = self.next[i];
            let mut dist = if slot <= i { slot + self.window - i } else { slot - i };
            if x[at - dist] == x[at] && x[at - dist + 1] == x[at + 1] {
                let mut len = usize::from(self.run[i]);
                if len <= dist {
                    if len > own {
                        dist -= len - own;
                        len = own;
                    }
                    if len == own {
                        if best > len && best <= room && x[at + best - 1] != x[at + best - 1 - dist] {
                            continue;
                        }
                        while len < room && x[at + len] == x[at + len - dist] {
                            len += 1;
                        }
                    }
                } else {
                    (dist, len) = (1, own);
                }
                len = len.min(self.longest);
                if len > best || (len == best && len < self.longest) {
                    (best, far) = (len, dist);
                }
            }
            if usize::from(c) == i {
                break;
            }
        }
        if best == 2 && far > 0x100 { (1, 0) } else { (best, far) }
    }
    fn predict(&mut self) -> Token {
        if self.at + 1 >= self.max || self.items >= 0xFFFE {
            return Token::End;
        }
        let (len, dist) = match self.ahead.take() {
            Some(m) => m,
            None => self.search(self.at, self.slot),
        };
        if len < 2 {
            return Token::Literal;
        }
        if self.max - self.at >= 3 {
            let slot = if self.slot + 1 == self.window { 0 } else { self.slot + 1 };
            if self.search(self.at + 1, slot).0 > len {
                return Token::Literal;
            }
        }
        if self.at + len > self.max {
            return Token::End;
        }
        Token::Match(len as u16, dist as u16)
    }
    fn advance(&mut self, t: Token) {
        match t {
            Token::Literal => self.insert(1),
            Token::Match(n, _) => {
                self.insert(n.into());
                self.items += 1;
            }
            Token::End => self.open(),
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

fn get_varint(p: &mut &[u8]) -> Result<usize, String> {
    let mut v = 0usize;
    for shift in (0..28).step_by(7) {
        let (&b, tail) = p.split_first().ok_or("short RNC patch")?;
        *p = tail;
        v |= usize::from(b & 0x7F) << shift;
        if b < 0x80 {
            return Ok(v);
        }
    }
    Err("bad RNC varint".into())
}

/// Differences between the packer and `s`: `right guesses: varint, 0 | 1 | length: varint, distance`.
fn compare(p: &mut Packer, s: &Stream, setting: Setting, limit: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    p.reset(&s.raw, s.method, setting);
    let mut right = 0usize;
    let mut step = |p: &mut Packer, t: Token| {
        if p.predict() == t {
            right += 1;
        } else {
            put_varint(&mut out, right);
            right = 0;
            match t {
                Token::Literal => out.push(0),
                Token::End => out.push(1),
                Token::Match(n, d) => {
                    put_varint(&mut out, n.into());
                    put_varint(&mut out, d.into());
                }
            }
        }
        p.advance(t);
        out.len() <= limit
    };
    let total = p.total();
    for chunk in &s.chunks {
        for (i, &(run, len, dist)) in chunk.items.iter().enumerate() {
            let last = i + 1 == chunk.items.len();
            for _ in 0..run {
                if (last && p.at + 1 >= total) || !step(p, Token::Literal) {
                    break;
                }
            }
            if !step(p, if last { Token::End } else { Token::Match(len, dist) }) {
                return None;
            }
        }
    }
    Some(out)
}

/// `hint`: setting that worked for the previous stream.
///
/// Patch: `method - 1 | setting << 1 | own tables << 4 | own leeway << 5`, the leeway, the tables,
/// then the output of `compare`.
pub fn encode_patch(p: &mut Packer, s: &Stream, hint: &mut [u8; 2]) -> Option<Vec<u8>> {
    let m = usize::from(s.method - 1);
    let mut limit = s.len / 2;
    let mut best = None;
    let mut order: Vec<u8> = vec![hint[m]];
    order.extend((0..SETTINGS.len() as u8).filter(|&i| i != hint[m]));
    for i in order {
        // Method 2 cannot tell farther distances.
        if m == 1 && SETTINGS[usize::from(i)].window > 0x1000 {
            continue;
        }
        if let Some(d) = compare(p, s, SETTINGS[usize::from(i)], limit) {
            let small = d.len() * 64 <= s.len + 64;
            limit = d.len().saturating_sub(1);
            best = Some((i, d));
            if small {
                break;
            }
        }
    }
    let (i, d) = best?;
    hint[m] = i;
    let own = s.method == 1 && s.chunks.iter().any(|c| c.tables != tables_of(&c.items));
    let leeway = write(&s.raw, s.method, &s.chunks, None)?[16] != s.leeway;
    let mut out = vec![m as u8 | i << 1 | u8::from(own) << 4 | u8::from(leeway) << 5];
    if leeway {
        out.push(s.leeway);
    }
    if own {
        put_varint(&mut out, s.chunks.len());
        for t in s.chunks.iter().flat_map(|c| &c.tables) {
            out.extend(t.chunks(2).map(|d| d[0] | d[1] << 4));
        }
    }
    out.extend(d);
    Some(out)
}

/// The bytes `s` was parsed from, unless another packer wrote them in its own way.
pub fn original(s: &Stream) -> Option<Vec<u8>> {
    write(&s.raw, s.method, &s.chunks, Some(s.leeway))
}

pub fn decode(p: &mut Packer, raw: &[u8], mut patch: &[u8]) -> Result<Vec<u8>, String> {
    let short = || String::from("short RNC patch");
    let (&head, tail) = patch.split_first().ok_or_else(short)?;
    patch = tail;
    if head >> 6 != 0 {
        return Err("bad RNC patch".into());
    }
    let method = (head & 1) + 1;
    let mut leeway = None;
    if head >> 5 & 1 != 0 {
        let (&b, tail) = patch.split_first().ok_or_else(short)?;
        (leeway, patch) = (Some(b), tail);
    }
    p.reset(raw, method, SETTINGS[usize::from(head >> 1 & 7)]);
    let own = head >> 4 & 1 != 0;
    let mut tables = Vec::new();
    if own {
        let n = get_varint(&mut patch)?;
        let (x, tail) = patch.split_at_checked(n * 24).ok_or_else(short)?;
        patch = tail;
        for c in x.chunks_exact(24) {
            tables.push([0, 8, 16].map(|i| std::array::from_fn(|j| c[i + j / 2] >> (j % 2 * 4) & 15)));
        }
    }
    let chunks = tokens(p, raw.len(), patch)?;
    let chunks: Vec<_> = chunks
        .into_iter()
        .enumerate()
        .map(|(i, items)| Chunk {
            tables: match tables.get(i) {
                Some(t) => *t,
                None if method == 1 => tables_of(&items),
                None => Tables::default(),
            },
            items,
        })
        .collect();
    write(raw, method, &chunks, leeway).ok_or_else(|| "bad RNC patch".into())
}

/// Replay the packer with the corrections of `patch`; the items of each chunk.
fn tokens(p: &mut Packer, total: usize, mut patch: &[u8]) -> Result<Vec<Vec<Item>>, String> {
    let bad = || String::from("bad RNC patch");
    let next = |patch: &mut &[u8]| {
        if patch.is_empty() { Ok(usize::MAX) } else { get_varint(patch) }
    };
    let mut right = next(&mut patch)?;
    let mut chunks = Vec::new();
    let mut items = Vec::new();
    let mut run = 0u32;
    loop {
        let guess = p.predict();
        let t = if right > 0 {
            right -= 1;
            guess
        } else {
            let t = match get_varint(&mut patch)? {
                0 => Token::Literal,
                1 => Token::End,
                n => Token::Match(
                    u16::try_from(n).map_err(|_| bad())?,
                    u16::try_from(get_varint(&mut patch)?).map_err(|_| bad())?,
                ),
            };
            right = next(&mut patch)?;
            t
        };
        let left = total - (p.at - p.window);
        match t {
            Token::Literal if left > 0 => run += 1,
            Token::Match(n, d) if usize::from(n) <= left && d > 0 => {
                items.push((run, n, d));
                run = 0;
            }
            Token::End => {
                let end = left <= 1;
                if end {
                    run += left as u32;
                }
                items.push((run, 0, 0));
                run = 0;
                chunks.push(std::mem::take(&mut items));
                if end {
                    return if patch.is_empty() { Ok(chunks) } else { Err(bad()) };
                }
                // An empty chunk would repeat forever.
                if chunks.len() > total {
                    return Err(bad());
                }
            }
            _ => return Err(bad()),
        }
        p.advance(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(seed: u32, n: usize) -> Vec<u8> {
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_mul(0x0019_660D).wrapping_add(0x3C6E_F35F);
            s >> 16
        };
        let mut x: Vec<u8> = Vec::new();
        while x.len() < n {
            match next() % 5 {
                0 => x.extend((0..next() % 40).map(|_| next() as u8)),
                1 => x.extend(vec![next() as u8 & 3; next() as usize % 300]),
                _ if x.len() > 8 => {
                    let d = 1 + next() as usize * 7 % x.len();
                    for _ in 0..2 + next() % 60 {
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
    fn streams_of_both_methods_roundtrip() {
        let mut p = Packer::default();
        for method in 1..=2u8 {
            for (i, n) in [2usize, 3, 40, 71, 5000, 0x3000, 0x3001, 0x6002, 150_000].into_iter().enumerate() {
                for setting in 0..SETTINGS.len() as u8 {
                    let i = i as u32;
                    if method == 2 && SETTINGS[usize::from(setting)].window > 0x1000 {
                        continue;
                    }
                    let raw = data(i * 9 + u32::from(setting), n);
                    let y = decode(&mut p, &raw, &[method - 1 | setting << 1]).unwrap();
                    let s = parse(&y).unwrap();
                    assert!(s.raw == raw && s.len == y.len());
                    assert!(original(&s).unwrap() == y);
                    let patch = encode_patch(&mut p, &s, &mut [setting; 2]);
                    if n >= 5000 {
                        assert_eq!(patch.as_ref().unwrap().len(), 1);
                    }
                    if let Some(patch) = patch {
                        assert!(decode(&mut p, &raw, &patch).unwrap() == y);
                    }
                }
            }
        }
    }

    #[test]
    fn foreign_choices_and_damage_are_handled() {
        let mut p = Packer::default();
        for method in 1..=2u8 {
            let raw = data(7, 40_000);
            let y = decode(&mut p, &raw, &[method - 1 | 1 << 1]).unwrap();
            let mut s = parse(&y).unwrap();
            // Another packer: matches replaced by literals, chunks joined, its own code lengths.
            for c in &mut s.chunks {
                let mut k = 0;
                while k + 1 < c.items.len() {
                    if k % 50 == 3 {
                        let (run, len, _) = c.items.remove(k);
                        c.items[k].0 += run + u32::from(len);
                    }
                    k += 1;
                }
                if method == 1 {
                    c.tables = tables_of(&c.items);
                    c.tables[0] = [5; 16];
                }
            }
            s.leeway ^= 0x55;
            let z = original(&s).unwrap();
            let again = parse(&z).unwrap();
            assert!(again.raw == raw);
            let patch = encode_patch(&mut p, &again, &mut [0, 1]).unwrap();
            assert!(patch.len() * 2 < z.len());
            assert!(decode(&mut p, &raw, &patch).unwrap() == z);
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
                assert!(i == 16 || parse(&bad).is_none());
                let _ = parse(&z[..i]);
            }
        }
    }

    /// Statistics on cartridges: `GCNC_N64="f1;f2" cargo test survey_rnc -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn survey_rnc() {
        for path in std::env::var("GCNC_N64").unwrap_or_default().split(';').filter(|p| !p.is_empty()) {
            let mut x = std::fs::read(path).unwrap();
            if let Some(o) = crate::n64::Order::detect(&x) {
                o.swap(&mut x);
            }
            let clock = std::time::Instant::now();
            let mut p = Packer::default();
            let mut hint = [0u8, 1];
            for m in 1..=2u8 {
                let (mut n, mut packed, mut raw, mut patch, mut refused, mut other, mut exact, mut heads) =
                    (0, 0, 0, 0, 0, 0, 0, [0usize; 64]);
                let mut worst = (0, 0, 0);
                let mut i = 0;
                while i + HEADER < x.len() {
                    if x[i..].starts_with(&[b'R', b'N', b'C', m]) {
                        match parse(&x[i..]) {
                            None => refused += 1,
                            Some(s) => {
                                if original(&s).is_none_or(|y| y != x[i..i + s.len]) {
                                    other += 1;
                                } else if let Some(d) = encode_patch(&mut p, &s, &mut hint) {
                                    assert!(decode(&mut p, &s.raw, &d).unwrap() == x[i..i + s.len]);
                                    n += 1;
                                    packed += s.len;
                                    raw += s.raw.len();
                                    patch += d.len();
                                    heads[usize::from(d[0])] += 1;
                                    exact += usize::from(d.len() == 1);
                                    if d.len() > worst.0 {
                                        worst = (d.len(), s.len, i);
                                    }
                                } else {
                                    other += 1;
                                }
                                i += s.len;
                                continue;
                            }
                        }
                    }
                    i += 1;
                }
                let heads: Vec<_> = heads.iter().enumerate().filter(|h| *h.1 > 0).collect();
                println!("m{m}: {n} streams ({exact} exact) {packed} -> {raw}, patches {patch}, worst {worst:x?}, refused {refused}, unwritable {other}, heads {heads:?}");
            }
            println!("  {:.1} s {}", clock.elapsed().as_secs_f32(), path.rsplit('/').next().unwrap());
        }
    }
}
