//! Open `.zip`, `.gcz` and `.rvz` inputs so that the games inside are modelled, not their DEFLATE bytes.
//!
//! The archive stores the members under their own names. The wrapper itself is not kept: ROM sets
//! use TorrentZip, whose bytes are a function of the member names and contents alone. A `.gcz`
//! or `.rvz` gives back its disc image.
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const WINDOW: usize = 32 << 10;
const FLUSH: usize = 1 << 20;
/// Largest packed member kept in memory.
const MAX_PACKED: u64 = 2 << 30;

static CRC: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut j = 1;
    while j < 8 {
        let mut i = 0usize;
        while i < 256 {
            t[j][i] = (t[j - 1][i] >> 8) ^ t[0][(t[j - 1][i] & 255) as usize];
            i += 1;
        }
        j += 1;
    }
    t
};

fn crc32(mut c: u32, x: &[u8]) -> u32 {
    let mut it = x.chunks_exact(8);
    for b in &mut it {
        let a = c ^ u32::from_le_bytes(b[..4].try_into().unwrap());
        c = CRC[7][(a & 255) as usize]
            ^ CRC[6][(a >> 8 & 255) as usize]
            ^ CRC[5][(a >> 16 & 255) as usize]
            ^ CRC[4][(a >> 24) as usize]
            ^ CRC[3][b[4] as usize]
            ^ CRC[2][b[5] as usize]
            ^ CRC[1][b[6] as usize]
            ^ CRC[0][b[7] as usize];
    }
    for &b in it.remainder() {
        c = (c >> 8) ^ CRC[0][((c ^ b as u32) & 255) as usize];
    }
    c
}

struct Bits<'a> {
    src: &'a [u8],
    at: usize,
    buf: u64,
    n: u32,
}
impl Bits<'_> {
    #[inline(always)]
    fn fill(&mut self) {
        if let Some(w) = self.src.get(self.at..self.at + 8) {
            self.buf |= u64::from_le_bytes(w.try_into().unwrap()) << self.n;
            let k = (63 - self.n) >> 3;
            self.at += k as usize;
            self.n += k * 8;
        } else {
            while self.n <= 56 {
                // Missing bytes read as zero, `overrun` reports them.
                self.buf |= (self.src.get(self.at).copied().unwrap_or(0) as u64) << self.n;
                self.at += 1;
                self.n += 8;
            }
        }
    }
    #[inline(always)]
    fn take(&mut self, k: u32) -> usize {
        let v = self.buf & ((1u64 << k) - 1);
        self.buf >>= k;
        self.n -= k;
        v as usize
    }
    fn bits(&mut self, k: u32) -> usize {
        self.fill();
        self.take(k)
    }
    fn overrun(&self) -> bool {
        self.at - (self.n / 8) as usize > self.src.len()
    }
}

/// Canonical Huffman decoder: one direct 15-bit table, entries are `symbol << 4 | length`.
struct Huff(Vec<u16>);
impl Huff {
    fn new(len: &[u8]) -> Result<Self> {
        let mut count = [0u32; 16];
        for &l in len {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for l in 1..16 {
            code = (code + count[l - 1]) << 1;
            next[l] = code;
            if code + count[l] > 1 << l {
                return Err("oversubscribed Huffman code".into());
            }
        }
        let mut t = vec![0u16; 1 << 15];
        for (s, &l) in len.iter().enumerate().filter(|(_, l)| **l != 0) {
            let c = next[l as usize];
            next[l as usize] += 1;
            let mut i = (c.reverse_bits() >> (32 - l as u32)) as usize;
            while i < t.len() {
                t[i] = (s as u16) << 4 | l as u16;
                i += 1 << l;
            }
        }
        Ok(Self(t))
    }
    #[inline(always)]
    fn get(&self, b: &mut Bits<'_>) -> Result<usize> {
        let e = self.0[(b.buf & 0x7FFF) as usize];
        if e == 0 {
            return Err("invalid Huffman code".into());
        }
        b.take((e & 15) as u32);
        Ok((e >> 4) as usize)
    }
}

const LEN: [(u16, u8); 29] = [
    (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (11, 1), (13, 1),
    (15, 1), (17, 1), (19, 2), (23, 2), (27, 2), (31, 2), (35, 3), (43, 3), (51, 3), (59, 3),
    (67, 4), (83, 4), (99, 4), (115, 4), (131, 5), (163, 5), (195, 5), (227, 5), (258, 0),
];

/// Inflate a raw DEFLATE stream of exactly `size` bytes into `out`, return its CRC-32.
fn inflate(src: &[u8], size: u64, out: &mut impl Write) -> Result<u32> {
    let mut b = Bits { src, at: 0, buf: 0, n: 0 };
    let mut o: Vec<u8> = Vec::with_capacity(FLUSH + WINDOW + 512);
    let (mut done, mut crc) = (0u64, !0u32);
    let mut start = 0usize; // first byte of `o` not written yet
    loop {
        let last = b.bits(1);
        let (lit, dist) = match b.take(2) {
            0 => {
                b.take(b.n & 7);
                let (n, m) = (b.bits(16), b.bits(16));
                if n ^ m != 0xFFFF {
                    return Err("bad stored block".into());
                }
                let at = b.at - (b.n / 8) as usize;
                o.extend_from_slice(src.get(at..at + n).ok_or("short stored block")?);
                (b.at, b.buf, b.n) = (at + n, 0, 0);
                (None, None)
            }
            1 => {
                let mut l = [8u8; 288];
                l[144..256].fill(9);
                l[256..280].fill(7);
                (Some(Huff::new(&l)?), Some(Huff::new(&[5; 30])?))
            }
            2 => {
                b.fill();
                let (hl, hd, hc) = (b.take(5) + 257, b.take(5) + 1, b.take(4) + 4);
                const ORDER: [usize; 19] =
                    [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl = [0u8; 19];
                for &i in &ORDER[..hc] {
                    cl[i] = b.bits(3) as u8;
                }
                let ch = Huff::new(&cl)?;
                let mut l = Vec::with_capacity(hl + hd + 138);
                while l.len() < hl + hd {
                    b.fill();
                    let (v, n) = match ch.get(&mut b)? {
                        16 => (*l.last().ok_or("bad repeat")?, 3 + b.take(2)),
                        17 => (0, 3 + b.take(3)),
                        18 => (0, 11 + b.take(7)),
                        s => (s as u8, 1),
                    };
                    l.resize(l.len() + n, v);
                }
                if l.len() != hl + hd {
                    return Err("bad code lengths".into());
                }
                (Some(Huff::new(&l[..hl])?), Some(Huff::new(&l[hl..])?))
            }
            _ => return Err("bad block type".into()),
        };
        if let (Some(lit), Some(dist)) = (lit, dist) {
            loop {
                b.fill();
                match lit.get(&mut b)? {
                    256 => break,
                    s @ 0..=255 => o.push(s as u8),
                    s => {
                        let (base, extra) = *LEN.get(s - 257).ok_or("bad length")?;
                        let n = base as usize + b.take(extra as u32);
                        let d = dist.get(&mut b)?;
                        if d > 29 {
                            return Err("bad distance".into());
                        }
                        let extra = (d as u32 / 2).saturating_sub(1);
                        let base = if d < 4 { d + 1 } else { ((2 + (d & 1)) << extra) + 1 };
                        let d = base + b.take(extra);
                        let from = o.len().checked_sub(d).ok_or("distance too far")?;
                        if d >= n {
                            o.extend_from_within(from..from + n);
                        } else {
                            for i in from..from + n {
                                o.push(o[i]);
                            }
                        }
                    }
                }
                if o.len() >= FLUSH + WINDOW {
                    if b.overrun() || done + (o.len() - start) as u64 > size {
                        return Err("member size differs".into());
                    }
                    crc = crc32(crc, &o[start..]);
                    out.write_all(&o[start..])?;
                    done += (o.len() - start) as u64;
                    let keep = o.len() - WINDOW;
                    o.drain(..keep);
                    start = WINDOW;
                }
            }
        }
        if b.overrun() {
            return Err("short DEFLATE stream".into());
        }
        if last == 1 {
            break;
        }
    }
    crc = crc32(crc, &o[start..]);
    out.write_all(&o[start..])?;
    if done + (o.len() - start) as u64 != size {
        return Err("member size differs".into());
    }
    Ok(!crc)
}

fn u16_at(x: &[u8], at: usize) -> usize {
    u16::from_le_bytes([x[at], x[at + 1]]) as usize
}
fn u32_at(x: &[u8], at: usize) -> u64 {
    u32::from_le_bytes(x[at..at + 4].try_into().unwrap()) as u64
}

/// Members of the zip at `path`, inflated into anonymous temporary files in `tmp`.
/// `None` when this is not a zip that can be opened completely: the caller then keeps it as is.
pub(crate) fn members(path: &Path, tmp: &Path) -> Result<Option<Vec<(String, File)>>> {
    let is = |ext: &str| path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext));
    if !is("zip") && !is("gcz") && !is("rvz") {
        return Ok(None);
    }
    let mut f = File::open(path)?;
    let opened = if !is("zip") {
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let disc = if is("gcz") { open_gcz(&mut f, tmp) } else { crate::rvz::open(&mut f, tmp) };
        disc.map(|x| vec![(format!("{name}.iso"), x)])
    } else {
        open(&mut f, || Ok(tempfile::tempfile_in(tmp)?))
    };
    match opened {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.is::<std::io::Error>() => Err(e), // disk full or network loss, not a format issue
        Err(e) => {
            eprintln!("{}: kept as a plain file ({e})", path.display());
            Ok(None)
        }
    }
}

struct Member {
    name: String,
    method: usize,
    crc: u32,
    packed: u64,
    raw: u64,
    at: u64,
}

/// The files that a zip lists.
fn directory(f: &mut File) -> Result<Vec<Member>> {
    let size = f.metadata()?.len();
    let tail_len = size.min(65_557);
    f.seek(SeekFrom::Start(size - tail_len))?;
    let mut tail = vec![0; tail_len as usize];
    f.read_exact(&mut tail)?;
    let e = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&i| tail[i..].starts_with(b"PK\x05\x06"))
        .ok_or("no zip directory")?;
    let (count, dir_len, dir_at) = (u16_at(&tail, e + 10), u32_at(&tail, e + 12), u32_at(&tail, e + 16));
    if count == 0 || count == 0xFFFF || dir_at == u32::MAX as u64 || dir_at + dir_len > size {
        return Err("empty or zip64 directory".into());
    }
    let mut dir = vec![0; dir_len as usize];
    f.seek(SeekFrom::Start(dir_at))?;
    f.read_exact(&mut dir)?;
    let mut d = dir.as_slice();
    let mut out: Vec<Member> = Vec::new();
    for _ in 0..count {
        if d.len() < 46 || !d.starts_with(b"PK\x01\x02") {
            return Err("bad zip entry".into());
        }
        let (flags, method, crc) = (u16_at(d, 8), u16_at(d, 10), u32_at(d, 16) as u32);
        let (packed, raw, at) = (u32_at(d, 20), u32_at(d, 24), u32_at(d, 42));
        let name_end = 46 + u16_at(d, 28);
        let next = name_end + u16_at(d, 30) + u16_at(d, 32);
        let name = String::from_utf8_lossy(d.get(46..name_end).ok_or("short name")?).into_owned();
        d = d.get(next..).ok_or("short zip entry")?;
        if name.ends_with('/') {
            continue;
        }
        if flags & 1 != 0 || !matches!(method, 0 | 8) || packed > MAX_PACKED || raw == u32::MAX as u64 {
            return Err("encrypted, zip64 or unsupported member".into());
        }
        let name = name.rsplit(['/', '\\']).next().unwrap_or("").to_string();
        if name.is_empty() || out.iter().any(|m| m.name == name) {
            return Err("ambiguous member names".into());
        }
        if at + 30 > size {
            return Err("bad member offset".into());
        }
        out.push(Member { name, method, crc, packed, raw, at });
    }
    if out.is_empty() {
        return Err("no file inside".into());
    }
    Ok(out)
}

fn extract(f: &mut File, m: &Member, out: &mut impl Write) -> Result<()> {
    let mut h = [0; 30];
    f.seek(SeekFrom::Start(m.at))?;
    f.read_exact(&mut h)?;
    let from = m.at + 30 + (u16_at(&h, 26) + u16_at(&h, 28)) as u64;
    if !h.starts_with(b"PK\x03\x04") || from + m.packed > f.metadata()?.len() {
        return Err("bad member header".into());
    }
    f.seek(SeekFrom::Start(from))?;
    let mut data = vec![0; m.packed as usize];
    f.read_exact(&mut data)?;
    let got = if m.method == 8 {
        inflate(&data, m.raw, out)?
    } else if m.packed == m.raw {
        out.write_all(&data)?;
        !crc32(!0, &data)
    } else {
        return Err("bad stored member".into());
    };
    if got != m.crc {
        return Err("member CRC-32 differs".into());
    }
    Ok(())
}

fn open<W: Write>(f: &mut File, make: impl Fn() -> Result<W>) -> Result<Vec<(String, W)>> {
    let mut out = Vec::new();
    for m in directory(f)? {
        let mut file = make()?;
        extract(f, &m, &mut file)?;
        out.push((m.name, file));
    }
    Ok(out)
}

/// Name and size of the only file of a zip.
pub(crate) fn single(path: &Path) -> Option<(String, u64)> {
    match &directory(&mut File::open(path).ok()?).ok()?[..] {
        [m] => Some((m.name.clone(), m.raw)),
        _ => None,
    }
}

/// Contents of the only file of a zip, of `most` bytes at most.
pub(crate) fn read_single(path: &Path, most: u64) -> Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let list = directory(&mut f)?;
    let [m] = &list[..] else { return Err("several files in a zip".into()) };
    if m.raw > most {
        return Err("too large for a library".into());
    }
    let mut out = Vec::new();
    extract(&mut f, m, &mut out)?;
    Ok(out)
}

fn adler32(x: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for part in x.chunks(5552) {
        for &v in part {
            a += u32::from(v);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

/// One GCZ block: stored, or a zlib stream. `hash` is the Adler-32 of the packed bytes.
fn gcz_block(packed: &[u8], stored: bool, hash: u32, size: usize) -> Result<Vec<u8>> {
    if adler32(packed) != hash {
        return Err("GCZ block checksum differs".into());
    }
    if stored {
        return if packed.len() == size { Ok(packed.to_vec()) } else { Err("bad stored GCZ block".into()) };
    }
    if packed.len() < 6 || packed[0] & 15 != 8 || packed[1] & 32 != 0 || (packed[0] as u32 * 256 + packed[1] as u32) % 31 != 0 {
        return Err("bad zlib header".into());
    }
    let (body, sum) = packed[2..].split_at(packed.len() - 6);
    let mut raw = Vec::with_capacity(size);
    inflate(body, size as u64, &mut raw)?;
    if adler32(&raw).to_be_bytes() != sum {
        return Err("GCZ block content differs".into());
    }
    Ok(raw)
}

/// Disc image of a Dolphin `.gcz`: a 32-byte header, block offsets (top bit: stored), Adler-32 of
/// every packed block, then the blocks.
fn open_gcz(f: &mut File, tmp: &Path) -> Result<File> {
    let file_size = f.metadata()?.len();
    let mut h = [0; 32];
    if file_size < 32 {
        return Err("short GCZ header".into());
    }
    f.read_exact(&mut h)?;
    let u64_at = |x: &[u8], at: usize| u64::from_le_bytes(x[at..at + 8].try_into().unwrap());
    let (packed_size, size) = (u64_at(&h, 8), u64_at(&h, 16));
    let (block, count) = (u32_at(&h, 24), u32_at(&h, 28));
    let start = 32 + 12 * count;
    if u32_at(&h, 0) != 0xB10B_C001
        || !(512..=1 << 22).contains(&block)
        || count == 0
        || size.div_ceil(block) != count
        || start.checked_add(packed_size) != Some(file_size)
    {
        return Err("not a complete GCZ image".into());
    }
    let (block, count) = (block as usize, count as usize);
    let mut table = vec![0; 12 * count];
    f.read_exact(&mut table)?;
    let (offsets, hashes) = table.split_at(8 * count);
    let at = |i: usize| if i == count { packed_size } else { u64_at(offsets, 8 * i) & !(1 << 63) };
    if at(0) != 0 || (0..count).any(|i| at(i) > at(i + 1) || at(i + 1) - at(i) > 2 * block as u64 + 64) {
        return Err("bad GCZ block table".into());
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let step = ((8 << 20) / block).max(1);
    let mut out = tempfile::tempfile_in(tmp)?;
    let mut left = size;
    for first in (0..count).step_by(step) {
        let last = (first + step).min(count);
        let mut data = vec![0; (at(last) - at(first)) as usize];
        f.read_exact(&mut data)?;
        let ids: Vec<usize> = (first..last).collect();
        let parts = std::thread::scope(|s| {
            let workers: Vec<_> = ids
                .chunks(ids.len().div_ceil(threads))
                .map(|ids| {
                    let (data, at) = (&data, &at);
                    s.spawn(move || {
                        let mut raw = Vec::with_capacity(ids.len() * block);
                        for &i in ids {
                            let packed = &data[(at(i) - at(first)) as usize..(at(i + 1) - at(first)) as usize];
                            let stored = u64_at(offsets, 8 * i) >> 63 != 0;
                            let hash = u32_at(hashes, 4 * i) as u32;
                            raw.extend(gcz_block(packed, stored, hash, block).map_err(|e| e.to_string())?);
                        }
                        Ok::<_, String>(raw)
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().expect("GCZ worker")).collect::<std::result::Result<Vec<_>, _>>()
        })?;
        for raw in parts {
            // The last block is padded.
            let n = left.min(raw.len() as u64) as usize;
            out.write_all(&raw[..n])?;
            left -= n as u64;
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
    pub(crate) fn zip(name: &str, raw: &[u8], packed: &[u8], method: u8) -> Vec<u8> {
        let crc = (!crc32(!0, raw)).to_le_bytes();
        let mut common = vec![20, 0, 0, 0, method, 0, 0, 0, 0, 0];
        common.extend(crc);
        common.extend((packed.len() as u32).to_le_bytes());
        common.extend((raw.len() as u32).to_le_bytes());
        common.extend((name.len() as u16).to_le_bytes());
        common.extend([0, 0]);
        let mut z = b"PK\x03\x04".to_vec();
        z.extend(&common);
        z.extend(name.as_bytes());
        z.extend(packed);
        let at = z.len() as u32;
        z.extend(b"PK\x01\x02\x14\x00");
        z.extend(&common);
        z.extend([0; 14]);
        z.extend(name.as_bytes());
        let n = z.len() as u32 - at;
        z.extend(b"PK\x05\x06\0\0\0\0\x01\0\x01\0");
        z.extend(n.to_le_bytes());
        z.extend(at.to_le_bytes());
        z.extend([0, 0]);
        z
    }
    fn write(dir: &Path, name: &str, x: &[u8]) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, x).unwrap();
        p
    }

    #[test]
    fn crc_reference_value() {
        assert_eq!(!crc32(!0, b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn inflate_reference_streams() {
        // Fixed Huffman with an overlapping copy, then a stored block.
        let mut out = Vec::new();
        inflate(&hex("4b4c44050000"), 0, &mut out).unwrap_err();
        out.clear();
        inflate(&[1, 3, 0, 0xFC, 0xFF, 1, 2, 3], 3, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3]);
        out.clear();
        // zlib level 9 raw stream of b"abcabcabcabc"
        inflate(&hex("4b4c4a4e842100"), 12, &mut out).unwrap();
        assert_eq!(out, b"abcabcabcabc");
        for cut in 0..7 {
            assert!(inflate(&hex("4b4c4a4e842100")[..cut], 12, &mut Vec::new()).is_err());
        }
    }

    #[test]
    fn members_are_checked_and_bad_zips_are_kept_whole() {
        let dir = tempfile::tempdir().unwrap();
        let raw = b"nitro".repeat(9);
        let good = zip("set/game.nds", &raw, &raw, 0);
        let mut v = members(&write(dir.path(), "a.zip", &good), dir.path()).unwrap().unwrap();
        assert_eq!(v[0].0, "game.nds");
        let mut got = Vec::new();
        v[0].1.rewind().unwrap();
        v[0].1.read_to_end(&mut got).unwrap();
        assert_eq!(got, raw);
        assert!(members(&write(dir.path(), "a.nds", &good), dir.path()).unwrap().is_none());
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 0xFF;
            let _ = members(&write(dir.path(), "b.zip", &bad), dir.path());
        }
        let mut bad = good.clone();
        bad[50] ^= 1;
        assert!(members(&write(dir.path(), "b.zip", &bad), dir.path()).unwrap().is_none());
        assert!(members(&write(dir.path(), "c.zip", &good[..40]), dir.path()).unwrap().is_none());
    }

    #[test]
    fn gcz_images_are_checked_block_by_block() {
        let dir = tempfile::tempdir().unwrap();
        let blocks: Vec<Vec<u8>> = (0..5).map(|k| (0..512u32).map(|i| (i * 7 + k * 31) as u8).collect()).collect();
        let size = 4 * 512 + 100;
        let (mut table, mut hashes, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for (i, x) in blocks.iter().enumerate() {
            let packed = if i % 2 == 0 {
                x.clone()
            } else {
                let stored = [&[0x78, 1, 1, 0, 2, 0xFF, 0xFD][..], x, &adler32(x).to_be_bytes()].concat();
                assert_eq!(stored.len(), 523);
                stored
            };
            let top = if i % 2 == 0 { 1u64 << 63 } else { 0 };
            table.extend((data.len() as u64 | top).to_le_bytes());
            hashes.extend(adler32(&packed).to_le_bytes());
            data.extend(packed);
        }
        let mut good = 0xB10B_C001u32.to_le_bytes().to_vec();
        good.extend([0; 4]);
        good.extend((data.len() as u64).to_le_bytes());
        good.extend((size as u64).to_le_bytes());
        good.extend(512u32.to_le_bytes());
        good.extend(5u32.to_le_bytes());
        good.extend([table, hashes, data].concat());
        let mut v = members(&write(dir.path(), "disc.GCZ", &good), dir.path()).unwrap().unwrap();
        assert_eq!(v[0].0, "disc.iso");
        let mut got = Vec::new();
        v[0].1.rewind().unwrap();
        v[0].1.read_to_end(&mut got).unwrap();
        assert_eq!(got, blocks.concat()[..size]);
        for i in (0..104).chain((104..good.len()).step_by(41)) {
            let mut bad = good.clone();
            bad[i] ^= 0x41;
            // Bytes 4..8 (console) do not matter, a smaller size within the last block is valid.
            let r = members(&write(dir.path(), "b.gcz", &bad), dir.path()).unwrap();
            assert!(r.is_none() || i < 24, "{i}");
        }
        assert!(members(&write(dir.path(), "c.gcz", &good[..good.len() - 1]), dir.path()).unwrap().is_none());
    }
}
