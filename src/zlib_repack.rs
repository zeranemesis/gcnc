//! From-scratch universal RFC 1950 (`zlib`) + RFC 1951 (`DEFLATE`) bit-exact reversible codec.
//!
//! Zero external crates, 100% pure integer, bit-exact reconstruction (identical SHA-256).
//! Unpacks embedded or standalone `zlib` streams across PC, Switch, 3DS, Wii, and GameCube games
//! into raw uncompressed payloads for global deduplication + 100% pure-neural NCM compression,
//! storing exact block Huffman headers + a tiny sparse token-mismatch patch against a fast
//! canonical greedy / zlib-lazy matcher.

const WINDOW_SIZE: usize = 32_768;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

#[inline]
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

/// Quick RFC 1950 zlib 2-byte header validation (no FDICT).
#[inline]
pub fn is_zlib_header(b0: u8, b1: u8) -> bool {
    (b0 & 0x0F) == 8
        && (b0 >> 4) <= 7
        && (b1 & 0x20) == 0
        && (((b0 as u16) << 8) | (b1 as u16)).is_multiple_of(31)
}

pub fn looks_like_zlib(header: &[u8], file_len: usize) -> bool {
    (64..=(8 << 20)).contains(&file_len)
        && header.len() >= 2
        && is_zlib_header(header[0], header[1])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZlibToken {
    Literal,
    /// `(dist in 1..=32768, len in 3..=258)`
    Match(u16, u16),
}

#[derive(Debug, Clone)]
pub enum BlockMeta {
    Stored {
        bfinal: bool,
        pad_bits: u8,
        pad_count: u8,
        raw_len: u16,
    },
    Fixed {
        bfinal: bool,
        raw_len: usize,
    },
    Dynamic {
        bfinal: bool,
        raw_len: usize,
        hdr_bit_len: u16,
        hdr_bytes: Vec<u8>,
    },
}

pub struct ZlibParsed {
    pub cmf: u8,
    pub flg: u8,
    pub raw: Vec<u8>,
    pub blocks: Vec<BlockMeta>,
    /// Tokens across all `Fixed` and `Dynamic` blocks in order (`Stored` blocks have no tokens).
    pub tokens: Vec<ZlibToken>,
    pub end_pad_bits: u8,
    pub end_pad_count: u8,
    pub consumed: usize,
    pub tail: Vec<u8>,
}

struct BitReader<'a> {
    src: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(src: &'a [u8], byte_offset: usize) -> Self {
        Self {
            src,
            bit_pos: byte_offset * 8,
        }
    }
    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u32> {
        let nu = n as usize;
        if nu == 0 {
            return Some(0);
        }
        if self.bit_pos + nu > self.src.len() * 8 {
            return None;
        }
        let at = self.bit_pos >> 3;
        let shift = self.bit_pos & 7;
        if let Some(w) = self.src.get(at..at + 4) {
            // At most 13 bits are ever requested, so 32 bits always cover them.
            let v = u32::from_le_bytes(w.try_into().unwrap()) >> shift;
            self.bit_pos += nu;
            return Some(v & ((1u32 << nu) - 1));
        }
        let mut val = 0u32;
        for i in 0..nu {
            let bp = self.bit_pos + i;
            let bit = ((self.src[bp >> 3] >> (bp & 7)) & 1) as u32;
            val |= bit << i;
        }
        self.bit_pos += nu;
        Some(val)
    }
    #[inline]
    fn align_byte(&mut self) -> (u8, u8) {
        let rem = self.bit_pos & 7;
        if rem == 0 {
            return (0, 0);
        }
        let count = (8 - rem) as u8;
        let bits = self.read_bits(count).unwrap_or(0) as u8;
        (bits, count)
    }
    fn extract_bit_slice(&self, start_bit: usize, bit_len: usize) -> Vec<u8> {
        let mut out = vec![0u8; bit_len.div_ceil(8)];
        for i in 0..bit_len {
            let bp = start_bit + i;
            let bit = (self.src[bp >> 3] >> (bp & 7)) & 1;
            out[i >> 3] |= bit << (i & 7);
        }
        out
    }
}

struct BitWriter {
    out: Vec<u8>,
    cur: u8,
    nbits: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            cur: 0,
            nbits: 0,
        }
    }
    #[inline]
    fn write_bits(&mut self, mut val: u32, mut n: u8) {
        while n > 0 {
            let take = n.min(8 - self.nbits);
            let mask = (1u32 << take) - 1;
            self.cur |= ((val & mask) as u8) << self.nbits;
            self.nbits += take;
            val >>= take;
            n -= take;
            if self.nbits == 8 {
                self.out.push(self.cur);
                self.cur = 0;
                self.nbits = 0;
            }
        }
    }
    fn write_bit_slice(&mut self, bytes: &[u8], bit_len: usize) {
        let full_bytes = bit_len / 8;
        let rem_bits = (bit_len & 7) as u8;
        if self.nbits == 0 {
            self.out.extend_from_slice(&bytes[..full_bytes]);
        } else {
            for &b in &bytes[..full_bytes] {
                self.write_bits(b as u32, 8);
            }
        }
        if rem_bits > 0 {
            self.write_bits(bytes[full_bytes] as u32, rem_bits);
        }
    }
    fn flush_with_pad(&mut self, pad_bits: u8, pad_count: u8) {
        if pad_count > 0 {
            self.write_bits(pad_bits as u32, pad_count);
        }
        if self.nbits > 0 {
            self.out.push(self.cur);
            self.cur = 0;
            self.nbits = 0;
        }
    }
}

struct HuffDec {
    counts: [u16; 16],
    symbols: Vec<u16>,
    // Fast 9-bit lookup table: (sym << 4) | len, or 0 for slow path
    fast: [u16; 512],
}

impl HuffDec {
    fn from_lengths(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return None;
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        // Check over-subscribed tree
        let mut left = 1i32;
        for &c in &counts[1..=15] {
            left <<= 1;
            left -= c as i32;
            if left < 0 {
                return None;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for l in 1..=15 {
            offsets[l] = total;
            total += counts[l];
        }
        if total == 0 {
            return None;
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                offsets[l as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        // Populate 9-bit reversed lookup table
        let mut fast = [0u16; 512];
        let mut code = 0u32;
        let mut si = 0usize;
        for (l, &cnt_u16) in counts.iter().enumerate().take(10).skip(1) {
            let cnt = cnt_u16 as usize;
            for _ in 0..cnt {
                let sym = symbols[si];
                si += 1;
                let rev = reverse_bits(code, l as u8) as usize;
                let step = 1usize << l;
                let entry = (sym << 4) | (l as u16);
                let mut k = rev;
                while k < 512 {
                    fast[k] = entry;
                    k += step;
                }
                code += 1;
            }
            code <<= 1;
        }
        Some(Self {
            counts,
            symbols,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Option<u16> {
        // Fast 9-bit peek path
        let bp = br.bit_pos;
        let byte_idx = bp >> 3;
        if byte_idx + 2 < br.src.len() {
            let raw = u32::from_le_bytes([
                br.src[byte_idx],
                br.src[byte_idx + 1],
                br.src[byte_idx + 2],
                0,
            ]);
            let peek = ((raw >> (bp & 7)) & 511) as usize;
            let e = self.fast[peek];
            if e != 0 {
                let len = (e & 0x0F) as usize;
                br.bit_pos = bp + len;
                return Some(e >> 4);
            }
        }
        // Slow canonical path (1..15 bits)
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for l in 1..=15usize {
            let bit = br.read_bits(1)? as i32;
            code |= bit;
            let cnt = self.counts[l] as i32;
            if code - cnt < first {
                return Some(self.symbols[(index + (code - first)) as usize]);
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        None
    }
}

struct HuffEnc {
    codes: Vec<u16>, // already bit-reversed for LSB-first DEFLATE output!
    lens: Vec<u8>,
}

impl HuffEnc {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("bad huffman length".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for l in 1..=15 {
            code = (code + counts[l - 1] as u32) << 1;
            next_code[l] = code;
        }
        let mut codes = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let c = next_code[l as usize];
                next_code[l as usize] += 1;
                codes[sym] = reverse_bits(c, l) as u16;
            }
        }
        Ok(Self {
            codes,
            lens: lengths.to_vec(),
        })
    }
    #[inline]
    fn encode(&self, bw: &mut BitWriter, sym: usize) -> Result<(), String> {
        let l = *self.lens.get(sym).ok_or("huff sym out of range")?;
        if l == 0 {
            return Err("zero-length huff sym".into());
        }
        bw.write_bits(self.codes[sym] as u32, l);
        Ok(())
    }
}

#[inline]
fn reverse_bits(mut v: u32, n: u8) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn fixed_lengths() -> ([u8; 288], [u8; 32]) {
    let mut ll = [0u8; 288];
    ll[0..=143].fill(8);
    ll[144..=255].fill(9);
    ll[256..=279].fill(7);
    ll[280..=287].fill(8);
    let dl = [5u8; 32];
    (ll, dl)
}

fn parse_dynamic_lengths(br: &mut BitReader<'_>) -> Option<(Vec<u8>, Vec<u8>)> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return None;
    }
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_dec = HuffDec::from_lengths(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_dec.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let prev = *lens.last()?;
                let rep = br.read_bits(2)? as usize + 3;
                if lens.len() + rep > total {
                    return None;
                }
                for _ in 0..rep {
                    lens.push(prev);
                }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if lens.len() + rep > total {
                    return None;
                }
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if lens.len() + rep > total {
                    return None;
                }
                lens.resize(lens.len() + rep, 0);
            }
            _ => return None,
        }
    }
    let dist_lens = lens.split_off(hlit);
    Some((lens, dist_lens))
}

#[inline]
fn encode_len_sym(len: u16) -> (usize, u32, u8) {
    if len == 258 {
        return (285, 0, 0);
    }
    for i in 0..28 {
        let next_base = LEN_BASE[i + 1];
        if len < next_base {
            return (257 + i, (len - LEN_BASE[i]) as u32, LEN_EXTRA[i]);
        }
    }
    (284, (len - LEN_BASE[27]) as u32, LEN_EXTRA[27])
}

#[inline]
fn encode_dist_sym(dist: u16) -> (usize, u32, u8) {
    for i in 0..29 {
        if dist < DIST_BASE[i + 1] {
            return (i, (dist - DIST_BASE[i]) as u32, DIST_EXTRA[i]);
        }
    }
    (29, (dist - DIST_BASE[29]) as u32, DIST_EXTRA[29])
}

/// Tokens and block structure of one raw RFC 1951 stream.
struct Inflated {
    raw: Vec<u8>,
    blocks: Vec<BlockMeta>,
    tokens: Vec<ZlibToken>,
    end_pad_bits: u8,
    end_pad_count: u8,
    /// Offset of the first byte after the (byte-aligned) final block.
    end: usize,
}

/// Decompress the raw DEFLATE stream at `src[start..]`, giving up past `max_raw` bytes.
fn inflate(src: &[u8], start: usize, max_raw: usize) -> Option<Inflated> {
    let mut br = BitReader::new(src, start);
    let mut raw = Vec::with_capacity((src.len() * 2).min(1 << 20).min(max_raw));
    let mut blocks = Vec::new();
    let mut tokens = Vec::new();

    loop {
        if blocks.len() >= 1024 {
            return None;
        }
        let bfinal = br.read_bits(1)? != 0;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let (pad_bits, pad_count) = br.align_byte();
                let bp = br.bit_pos >> 3;
                if bp + 4 > src.len() {
                    return None;
                }
                let len = u16::from_le_bytes([src[bp], src[bp + 1]]);
                let nlen = u16::from_le_bytes([src[bp + 2], src[bp + 3]]);
                if len != !nlen {
                    return None;
                }
                let dstart = bp + 4;
                let dend = dstart + len as usize;
                if dend > src.len() || raw.len() + len as usize > max_raw {
                    return None;
                }
                raw.extend_from_slice(&src[dstart..dend]);
                br.bit_pos = dend * 8;
                blocks.push(BlockMeta::Stored {
                    bfinal,
                    pad_bits,
                    pad_count,
                    raw_len: len,
                });
            }
            1 | 2 => {
                let (ll_dec, d_dec, dyn_hdr) = if btype == 1 {
                    let (ll, dl) = fixed_lengths();
                    (
                        HuffDec::from_lengths(&ll)?,
                        HuffDec::from_lengths(&dl)?,
                        None,
                    )
                } else {
                    let hstart = br.bit_pos;
                    let (ll, dl) = parse_dynamic_lengths(&mut br)?;
                    let hlen = br.bit_pos - hstart;
                    if hlen > 65535 {
                        return None;
                    }
                    let hbytes = br.extract_bit_slice(hstart, hlen);
                    let ll_d = HuffDec::from_lengths(&ll)?;
                    // Distance tree may be empty if block has only literals!
                    let d_d = HuffDec::from_lengths(&dl);
                    (
                        ll_d,
                        d_d.unwrap_or_else(|| HuffDec::from_lengths(&[1]).unwrap()),
                        Some((hlen as u16, hbytes)),
                    )
                };
                let block_raw_start = raw.len();
                loop {
                    let sym = ll_dec.decode(&mut br)?;
                    if sym < 256 {
                        if raw.len() >= max_raw {
                            return None;
                        }
                        raw.push(sym as u8);
                        tokens.push(ZlibToken::Literal);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = (sym - 257) as usize;
                        let extra = br.read_bits(LEN_EXTRA[li])? as u16;
                        let len = LEN_BASE[li] + extra;
                        // Reject non-canonical sym 284 + 31 == 258 so encoding is strictly canonical.
                        if sym == 284 && len == 258 {
                            return None;
                        }
                        let dsym = d_dec.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return None;
                        }
                        let dextra = br.read_bits(DIST_EXTRA[dsym])? as u16;
                        let dist = DIST_BASE[dsym] + dextra;
                        let dist_u = dist as usize;
                        let len_u = len as usize;
                        if dist_u == 0 || dist_u > raw.len() || raw.len() + len_u > max_raw {
                            return None;
                        }
                        let start = raw.len() - dist_u;
                        for i in 0..len_u {
                            let b = raw[start + i];
                            raw.push(b);
                        }
                        tokens.push(ZlibToken::Match(dist, len));
                    } else {
                        return None;
                    }
                }
                let block_raw_len = raw.len() - block_raw_start;
                if let Some((hdr_bit_len, hdr_bytes)) = dyn_hdr {
                    blocks.push(BlockMeta::Dynamic {
                        bfinal,
                        raw_len: block_raw_len,
                        hdr_bit_len,
                        hdr_bytes,
                    });
                } else {
                    blocks.push(BlockMeta::Fixed {
                        bfinal,
                        raw_len: block_raw_len,
                    });
                }
            }
            _ => return None,
        }
        if bfinal {
            break;
        }
    }

    let (end_pad_bits, end_pad_count) = br.align_byte();
    let end = br.bit_pos >> 3;
    Some(Inflated {
        raw,
        blocks,
        tokens,
        end_pad_bits,
        end_pad_count,
        end,
    })
}

/// Parse and decompress a valid RFC 1950 `zlib` stream starting at `src[0]`.
/// When `allow_trailing` is false (full file container), rejects >64 bytes of trailing data.
/// When `allow_trailing` is true (embedded scanner), sets `consumed` to exact stream length and `tail` empty.
pub fn parse_zlib(src: &[u8], allow_trailing: bool) -> Option<ZlibParsed> {
    if src.len() < 12 || !is_zlib_header(src[0], src[1]) {
        return None;
    }
    let cmf = src[0];
    let flg = src[1];
    let Inflated {
        raw,
        blocks,
        tokens,
        end_pad_bits,
        end_pad_count,
        end: adler_pos,
    } = inflate(src, 2, 8 << 20)?;
    if adler_pos + 4 > src.len() {
        return None;
    }
    let expected_adler = u32::from_be_bytes([
        src[adler_pos],
        src[adler_pos + 1],
        src[adler_pos + 2],
        src[adler_pos + 3],
    ]);
    if adler32(&raw) != expected_adler {
        return None;
    }
    let consumed = adler_pos + 4;
    if raw.len() < 128 || consumed < 32 {
        return None;
    }
    let tail = if allow_trailing {
        Vec::new()
    } else {
        if src.len() - consumed > 64 {
            return None;
        }
        src[consumed..].to_vec()
    };

    Some(ZlibParsed {
        cmf,
        flg,
        raw,
        blocks,
        tokens,
        end_pad_bits,
        end_pad_count,
        consumed,
        tail,
    })
}

/// Fast deterministic 32 KiB hash-chain matcher (mode 0 = greedy, mode 1 = standard zlib lazy-1).
pub struct ZlibMatcher {
    head: Vec<i32>,
    prev: Vec<i32>,
}

impl Default for ZlibMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl ZlibMatcher {
    pub fn new() -> Self {
        Self {
            head: vec![-1i32; HASH_SIZE],
            prev: vec![-1i32; WINDOW_SIZE],
        }
    }
    pub fn reset(&mut self) {
        self.head.fill(-1);
        self.prev.fill(-1);
    }
    #[inline(always)]
    fn hash3(raw: &[u8], pos: usize) -> usize {
        (((raw[pos] as usize) << 10) ^ ((raw[pos + 1] as usize) << 5) ^ (raw[pos + 2] as usize))
            & HASH_MASK
    }
    #[inline(always)]
    fn insert(&mut self, raw: &[u8], pos: usize) {
        if pos + 3 <= raw.len() {
            let h = Self::hash3(raw, pos);
            self.prev[pos & WINDOW_MASK] = self.head[h];
            self.head[h] = pos as i32;
        }
    }
    fn best_match(&self, raw: &[u8], pos: usize, limit: usize, steps_max: usize) -> (usize, usize) {
        if pos == 0 || pos + 3 > limit {
            return (0, 0);
        }
        let max_len = (limit - pos).min(258);
        let min_pos = pos.saturating_sub(WINDOW_SIZE) as i32;
        let h = Self::hash3(raw, pos);
        let mut cand = self.head[h];
        let mut best_len = 2usize;
        let mut best_dist = 0usize;
        let mut steps = steps_max;
        let b0 = raw[pos];
        let b1 = raw[pos + 1];
        let b2 = raw[pos + 2];

        while cand >= min_pos && steps > 0 {
            let c = cand as usize;
            if c < pos
                && raw[c] == b0
                && raw[c + 1] == b1
                && raw[c + 2] == b2
                && (best_len < 3
                    || (raw[c + best_len - 1] == raw[pos + best_len - 1]
                        && raw[c + (best_len >> 1)] == raw[pos + (best_len >> 1)]))
            {
                let mut l = 3usize;
                while l + 8 <= max_len {
                    let w1 = u64::from_le_bytes(raw[c + l..c + l + 8].try_into().unwrap());
                    let w2 = u64::from_le_bytes(raw[pos + l..pos + l + 8].try_into().unwrap());
                    let diff = w1 ^ w2;
                    if diff != 0 {
                        l += (diff.trailing_zeros() >> 3) as usize;
                        break;
                    }
                    l += 8;
                }
                while l < max_len && raw[c + l] == raw[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = pos - c;
                    if best_len == max_len {
                        break;
                    }
                }
            }
            cand = self.prev[c & WINDOW_MASK];
            steps -= 1;
        }
        if best_len >= 3 {
            (best_dist, best_len)
        } else {
            (0, 0)
        }
    }

    fn predict_token(&self, raw: &[u8], pos: usize, block_end: usize, lazy: bool) -> ZlibToken {
        let (dist, len) = self.best_match(raw, pos, block_end, 64);
        if len < 3 {
            return ZlibToken::Literal;
        }
        if lazy && len < 32 && pos + 4 <= block_end {
            let (_, next_len) = self.best_match(raw, pos + 1, block_end, 32);
            if next_len > len + 1 {
                return ZlibToken::Literal;
            }
        }
        ZlibToken::Match(dist as u16, len as u16)
    }
}

#[inline]
fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

#[inline]
fn get_varint(src: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut v = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= src.len() {
            return Err("truncated zlib patch varint".into());
        }
        let b = src[*pos];
        *pos += 1;
        v |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift >= 35 {
            return Err("overflow zlib patch varint".into());
        }
    }
}

fn push_match_patch(patch: &mut Vec<u8>, dist: u16, len: u16) {
    // 0 = literal
    // 1..=254 => len = tag + 2 (covers 3..=256)
    // 255 => followed by 1 byte (len - 257) for 257..=258
    if len <= 256 {
        patch.push((len - 2) as u8);
    } else {
        patch.push(255);
        patch.push((len - 257) as u8);
    }
    let d = dist - 1;
    patch.push((d >> 8) as u8);
    patch.push((d & 0xFF) as u8);
}

fn encode_patch_clean(parsed: &ZlibParsed, lazy: bool) -> Vec<u8> {
    let mut patch = Vec::with_capacity(256);
    patch.push(parsed.cmf);
    patch.push(parsed.flg);
    patch.push(u8::from(lazy));
    patch.push(parsed.end_pad_count);
    patch.push(parsed.end_pad_bits);
    put_varint(&mut patch, parsed.tail.len());
    patch.extend_from_slice(&parsed.tail);

    put_varint(&mut patch, parsed.blocks.len());
    for blk in &parsed.blocks {
        match blk {
            BlockMeta::Stored {
                bfinal,
                pad_bits,
                pad_count,
                raw_len,
            } => {
                patch.push(if *bfinal { 0x80 } else { 0x00 });
                patch.push(*pad_count);
                patch.push(*pad_bits);
                put_varint(&mut patch, *raw_len as usize);
            }
            BlockMeta::Fixed { bfinal, raw_len } => {
                patch.push(if *bfinal { 0x81 } else { 0x01 });
                put_varint(&mut patch, *raw_len);
            }
            BlockMeta::Dynamic {
                bfinal,
                raw_len,
                hdr_bit_len,
                hdr_bytes,
            } => {
                patch.push(if *bfinal { 0x82 } else { 0x02 });
                put_varint(&mut patch, *raw_len);
                put_varint(&mut patch, *hdr_bit_len as usize);
                patch.extend_from_slice(hdr_bytes);
            }
        }
    }

    let mut matcher = ZlibMatcher::new();
    let raw = &parsed.raw;
    let mut rpos = 0usize;
    let mut tidx = 0usize;
    let mut skip = 0usize;

    for blk in &parsed.blocks {
        match blk {
            BlockMeta::Stored { raw_len, .. } => {
                let end = rpos + *raw_len as usize;
                while rpos < end {
                    matcher.insert(raw, rpos);
                    rpos += 1;
                }
            }
            BlockMeta::Fixed { raw_len, .. } | BlockMeta::Dynamic { raw_len, .. } => {
                let block_end = rpos + *raw_len;
                while rpos < block_end {
                    let actual = parsed.tokens[tidx];
                    tidx += 1;
                    let pred = matcher.predict_token(raw, rpos, block_end, lazy);
                    if pred == actual {
                        skip += 1;
                    } else {
                        put_varint(&mut patch, skip);
                        skip = 0;
                        match actual {
                            ZlibToken::Literal => patch.push(0),
                            ZlibToken::Match(dist, len) => push_match_patch(&mut patch, dist, len),
                        }
                    }
                    let adv = match actual {
                        ZlibToken::Literal => 1,
                        ZlibToken::Match(_, len) => len as usize,
                    };
                    for k in 0..adv {
                        matcher.insert(raw, rpos + k);
                    }
                    rpos += adv;
                }
            }
        }
    }
    patch
}

/// Build the smallest sparse token-mismatch patch (auto-selecting zlib lazy-1 vs greedy).
pub fn build_patch(parsed: &ZlibParsed) -> Vec<u8> {
    let p_lazy = encode_patch_clean(parsed, true);
    let p_greedy = encode_patch_clean(parsed, false);
    if p_lazy.len() <= p_greedy.len() {
        p_lazy
    } else {
        p_greedy
    }
}

/// Reconstruct the 100.000% bit-exact original `zlib` stream from `raw` and `patch`.
pub fn reconstruct_from_patch_with(
    matcher: &mut ZlibMatcher,
    raw: &[u8],
    patch: &[u8],
) -> Result<Vec<u8>, String> {
    if patch.len() < 7 {
        return Err("short zlib patch".into());
    }
    let cmf = patch[0];
    let flg = patch[1];
    let lazy = patch[2] != 0;
    let end_pad_count = patch[3];
    let end_pad_bits = patch[4];
    let mut p = 5usize;
    let tail_len = get_varint(patch, &mut p)?;
    if tail_len > 64 || p + tail_len > patch.len() {
        return Err("bad zlib tail".into());
    }
    let tail = &patch[p..p + tail_len];
    p += tail_len;

    let num_blocks = get_varint(patch, &mut p)?;
    if num_blocks == 0 || num_blocks > 1024 {
        return Err("bad zlib block count".into());
    }
    let mut blocks = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        if p >= patch.len() {
            return Err("truncated zlib block meta".into());
        }
        let tag = patch[p];
        p += 1;
        let bfinal = (tag & 0x80) != 0;
        let btype = tag & 0x03;
        match btype {
            0 => {
                if p + 2 > patch.len() {
                    return Err("truncated stored meta".into());
                }
                let pad_count = patch[p];
                let pad_bits = patch[p + 1];
                p += 2;
                let raw_len = get_varint(patch, &mut p)? as u16;
                blocks.push(BlockMeta::Stored {
                    bfinal,
                    pad_bits,
                    pad_count,
                    raw_len,
                });
            }
            1 => {
                let raw_len = get_varint(patch, &mut p)?;
                blocks.push(BlockMeta::Fixed { bfinal, raw_len });
            }
            2 => {
                let raw_len = get_varint(patch, &mut p)?;
                let hdr_bit_len = get_varint(patch, &mut p)? as u16;
                let hdr_byte_len = (hdr_bit_len as usize).div_ceil(8);
                if p + hdr_byte_len > patch.len() {
                    return Err("truncated dynamic hdr".into());
                }
                let hdr_bytes = patch[p..p + hdr_byte_len].to_vec();
                p += hdr_byte_len;
                blocks.push(BlockMeta::Dynamic {
                    bfinal,
                    raw_len,
                    hdr_bit_len,
                    hdr_bytes,
                });
            }
            _ => return Err("invalid zlib block type".into()),
        }
    }

    let mut bw = BitWriter::new(raw.len() / 2 + tail.len() + 32);
    bw.out.push(cmf);
    bw.out.push(flg);

    matcher.reset();
    let mut rpos = 0usize;
    let mut next_skip = if p < patch.len() {
        Some(get_varint(patch, &mut p)?)
    } else {
        None
    };

    for blk in &blocks {
        match blk {
            BlockMeta::Stored {
                bfinal,
                pad_bits,
                pad_count,
                raw_len,
            } => {
                bw.write_bits(u32::from(*bfinal), 1);
                bw.write_bits(0, 2);
                bw.flush_with_pad(*pad_bits, *pad_count);
                let len = *raw_len;
                bw.out.extend_from_slice(&len.to_le_bytes());
                bw.out.extend_from_slice(&(!len).to_le_bytes());
                let end = rpos + len as usize;
                if end > raw.len() {
                    return Err("zlib stored overflow".into());
                }
                bw.out.extend_from_slice(&raw[rpos..end]);
                while rpos < end {
                    matcher.insert(raw, rpos);
                    rpos += 1;
                }
            }
            BlockMeta::Fixed { bfinal, raw_len } => {
                bw.write_bits(u32::from(*bfinal), 1);
                bw.write_bits(1, 2);
                let (ll, dl) = fixed_lengths();
                let ll_enc = HuffEnc::from_lengths(&ll)?;
                let d_enc = HuffEnc::from_lengths(&dl)?;
                let block_end = rpos + *raw_len;
                if block_end > raw.len() {
                    return Err("zlib fixed overflow".into());
                }
                reconstruct_block_tokens(
                    matcher,
                    raw,
                    &mut rpos,
                    block_end,
                    lazy,
                    patch,
                    &mut p,
                    &mut next_skip,
                    &ll_enc,
                    &d_enc,
                    &mut bw,
                )?;
                ll_enc.encode(&mut bw, 256)?;
            }
            BlockMeta::Dynamic {
                bfinal,
                raw_len,
                hdr_bit_len,
                hdr_bytes,
            } => {
                bw.write_bits(u32::from(*bfinal), 1);
                bw.write_bits(2, 2);
                bw.write_bit_slice(hdr_bytes, *hdr_bit_len as usize);
                let mut hbr = BitReader::new(hdr_bytes, 0);
                let (ll, dl) = parse_dynamic_lengths(&mut hbr)
                    .ok_or("failed to re-parse dynamic huffman lengths")?;
                let ll_enc = HuffEnc::from_lengths(&ll)?;
                let d_enc = HuffEnc::from_lengths(&dl)?;
                let block_end = rpos + *raw_len;
                if block_end > raw.len() {
                    return Err("zlib dynamic overflow".into());
                }
                reconstruct_block_tokens(
                    matcher,
                    raw,
                    &mut rpos,
                    block_end,
                    lazy,
                    patch,
                    &mut p,
                    &mut next_skip,
                    &ll_enc,
                    &d_enc,
                    &mut bw,
                )?;
                ll_enc.encode(&mut bw, 256)?;
            }
        }
    }

    if rpos != raw.len() {
        return Err(format!("zlib raw size mismatch: {rpos} != {}", raw.len()));
    }
    bw.flush_with_pad(end_pad_bits, end_pad_count);
    bw.out.extend_from_slice(&adler32(raw).to_be_bytes());
    bw.out.extend_from_slice(tail);
    Ok(bw.out)
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_block_tokens(
    matcher: &mut ZlibMatcher,
    raw: &[u8],
    rpos: &mut usize,
    block_end: usize,
    lazy: bool,
    patch: &[u8],
    p: &mut usize,
    next_skip: &mut Option<usize>,
    ll_enc: &HuffEnc,
    d_enc: &HuffEnc,
    bw: &mut BitWriter,
) -> Result<(), String> {
    while *rpos < block_end {
        let tok = if let Some(s) = *next_skip {
            if s == 0 {
                if *p >= patch.len() {
                    return Err("truncated zlib patch token".into());
                }
                let tag = patch[*p];
                *p += 1;
                let t = if tag == 0 {
                    ZlibToken::Literal
                } else {
                    let len = if tag <= 254 {
                        (tag as u16) + 2
                    } else {
                        if *p >= patch.len() {
                            return Err("truncated zlib match len".into());
                        }
                        let ex = patch[*p] as u16;
                        *p += 1;
                        257 + ex
                    };
                    if *p + 2 > patch.len() {
                        return Err("truncated zlib match dist".into());
                    }
                    let d = (((patch[*p] as u16) << 8) | (patch[*p + 1] as u16)) + 1;
                    *p += 2;
                    ZlibToken::Match(d, len)
                };
                *next_skip = if *p < patch.len() {
                    Some(get_varint(patch, p)?)
                } else {
                    None
                };
                t
            } else {
                *next_skip = Some(s - 1);
                matcher.predict_token(raw, *rpos, block_end, lazy)
            }
        } else {
            matcher.predict_token(raw, *rpos, block_end, lazy)
        };

        match tok {
            ZlibToken::Literal => {
                ll_enc.encode(bw, raw[*rpos] as usize)?;
                matcher.insert(raw, *rpos);
                *rpos += 1;
            }
            ZlibToken::Match(dist, len) => {
                let len_u = len as usize;
                if *rpos + len_u > block_end {
                    return Err("zlib match exceeds block".into());
                }
                let (lsym, lextra, lbits) = encode_len_sym(len);
                ll_enc.encode(bw, lsym)?;
                if lbits > 0 {
                    bw.write_bits(lextra, lbits);
                }
                let (dsym, dextra, dbits) = encode_dist_sym(dist);
                d_enc.encode(bw, dsym)?;
                if dbits > 0 {
                    bw.write_bits(dextra, dbits);
                }
                for k in 0..len_u {
                    matcher.insert(raw, *rpos + k);
                }
                *rpos += len_u;
            }
        }
    }
    Ok(())
}

/// Match search effort of gzip / zlib levels 4..=9: `(good, max_lazy, nice, max_chain)`.
const LEVELS: [(usize, usize, usize, usize); 6] = [
    (4, 4, 16, 16),
    (8, 16, 32, 32),
    (8, 16, 128, 128),
    (8, 32, 128, 256),
    (32, 128, 258, 1024),
    (32, 258, 258, 4096),
];
/// Farthest distance produced by gzip / zlib (window minus the minimum lookahead).
const MAX_DIST: usize = WINDOW_SIZE - 262;
/// Three-byte matches farther than this are dropped by gzip / zlib.
const TOO_FAR: usize = 4096;

/// Exact model of the lazy matcher shared by gzip 1.2.4 and zlib (`deflate_slow`), so streams
/// made by either tool need no token patch at all.
pub struct GzipMatcher {
    head: Vec<i32>,
    prev: Vec<i32>,
    inserted: usize,
    pending: Option<(usize, usize)>,
}

impl Default for GzipMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl GzipMatcher {
    pub fn new() -> Self {
        Self {
            head: vec![-1i32; HASH_SIZE],
            prev: vec![-1i32; WINDOW_SIZE],
            inserted: 0,
            pending: None,
        }
    }
    fn reset(&mut self) {
        self.head.fill(-1);
        self.prev.fill(-1);
        self.inserted = 0;
        self.pending = None;
    }
    /// Index every position before `end`.
    #[inline]
    fn insert_until(&mut self, raw: &[u8], end: usize) {
        while self.inserted < end {
            let pos = self.inserted;
            if pos + 3 <= raw.len() {
                let h = ZlibMatcher::hash3(raw, pos);
                self.prev[pos & WINDOW_MASK] = self.head[h];
                self.head[h] = pos as i32;
            }
            self.inserted += 1;
        }
    }
    /// `longest_match`: a match strictly longer than `prev_len`, else `(0, prev_len)`.
    fn find(&mut self, raw: &[u8], pos: usize, prev_len: usize, level: u8) -> (usize, usize) {
        self.insert_until(raw, pos);
        let none = (0, prev_len);
        if pos + 3 > raw.len() {
            return none;
        }
        let (good, _, nice, mut chain) = LEVELS[usize::from(level) - 4];
        let mut cand = self.head[ZlibMatcher::hash3(raw, pos)];
        // Position 0 doubles as the end-of-chain marker in the original.
        if cand <= 0 || pos - cand as usize > MAX_DIST {
            return none;
        }
        if prev_len >= good {
            chain >>= 2;
        }
        let max_len = (raw.len() - pos).min(258);
        let nice = nice.min(max_len);
        let limit = pos.saturating_sub(MAX_DIST) as i32;
        let (mut best_dist, mut best_len) = none;
        loop {
            let c = cand as usize;
            if best_len < max_len
                && raw[c + best_len] == raw[pos + best_len]
                && raw[c + best_len - 1] == raw[pos + best_len - 1]
                && raw[c] == raw[pos]
            {
                let mut l = 0usize;
                while l + 8 <= max_len {
                    let a = u64::from_le_bytes(raw[c + l..c + l + 8].try_into().unwrap());
                    let b = u64::from_le_bytes(raw[pos + l..pos + l + 8].try_into().unwrap());
                    if a != b {
                        l += ((a ^ b).trailing_zeros() >> 3) as usize;
                        break;
                    }
                    l += 8;
                }
                while l < max_len && raw[c + l] == raw[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = pos - c;
                    if l >= nice {
                        break;
                    }
                }
            }
            cand = self.prev[c & WINDOW_MASK];
            chain -= 1;
            if cand <= limit || chain == 0 {
                break;
            }
        }
        if best_len < 3 || (best_len == 3 && best_dist > TOO_FAR) {
            return none;
        }
        (best_dist, best_len)
    }
    /// Predict the token at `pos`.
    fn predict(&mut self, raw: &[u8], pos: usize, level: u8) -> ZlibToken {
        let (dist, len) = match self.pending.take() {
            Some(m) => m,
            None => self.find(raw, pos, 2, level),
        };
        if len < 3 {
            return ZlibToken::Literal;
        }
        if len < LEVELS[usize::from(level) - 4].1 {
            let next = self.find(raw, pos + 1, len, level);
            if next.1 > len {
                self.pending = Some(next);
                return ZlibToken::Literal;
            }
        }
        ZlibToken::Match(dist as u16, len as u16)
    }
}

/// Code lengths chosen by gzip / zlib `build_tree` for the given frequencies.
/// Returns the lengths and the largest used symbol.
fn gzip_code_lengths(freqs: &[u32], max_length: usize) -> (Vec<u8>, usize) {
    let elems = freqs.len();
    let mut freq = freqs.to_vec();
    freq.resize(2 * elems + 1, 0);
    let mut depth = vec![0u32; 2 * elems + 1];
    let mut dad = vec![0usize; 2 * elems + 1];
    let mut len = vec![0u8; 2 * elems + 1];
    let mut heap = vec![0usize]; // 1-based
    let mut max_code = None;
    for (n, &f) in freqs.iter().enumerate() {
        if f != 0 {
            heap.push(n);
            max_code = Some(n);
        }
    }
    // The format needs at least two codes, even unused ones.
    while heap.len() < 3 {
        let node = match max_code {
            Some(m) if m >= 2 => 0,
            m => {
                let n = m.map_or(0, |m| m + 1);
                max_code = Some(n);
                n
            }
        };
        heap.push(node);
        freq[node] = 1;
    }
    let max_code = max_code.unwrap_or(0);

    fn sift(heap: &mut [usize], freq: &[u32], depth: &[u32], mut k: usize) {
        let smaller = |n: usize, m: usize| (freq[n], depth[n]) <= (freq[m], depth[m]);
        let v = heap[k];
        let mut j = k * 2;
        while j < heap.len() {
            if j + 1 < heap.len() && smaller(heap[j + 1], heap[j]) {
                j += 1;
            }
            if smaller(v, heap[j]) {
                break;
            }
            heap[k] = heap[j];
            k = j;
            j *= 2;
        }
        heap[k] = v;
    }
    for k in (1..=(heap.len() - 1) / 2).rev() {
        sift(&mut heap, &freq, &depth, k);
    }
    // Nodes by decreasing frequency, the root last until reversed.
    let mut order = Vec::with_capacity(2 * elems);
    let mut node = elems;
    loop {
        let n = heap[1];
        let last = heap.pop().unwrap();
        heap[1] = last;
        sift(&mut heap, &freq, &depth, 1);
        let m = heap[1];
        order.push(n);
        order.push(m);
        freq[node] = freq[n].saturating_add(freq[m]);
        depth[node] = depth[n].max(depth[m]) + 1;
        dad[n] = node;
        dad[m] = node;
        heap[1] = node;
        node += 1;
        sift(&mut heap, &freq, &depth, 1);
        if heap.len() < 3 {
            break;
        }
    }

    // `gen_bitlen`: depth of every node, then move leaves up from the overflowing levels.
    let mut count = [0usize; 16];
    let mut overflow = 0i32;
    for &n in order.iter().rev() {
        let mut bits = usize::from(len[dad[n]]) + 1;
        if bits > max_length {
            bits = max_length;
            overflow += 1;
        }
        len[n] = bits as u8;
        if n < elems {
            count[bits] += 1;
        }
    }
    if overflow > 0 {
        while overflow > 0 {
            let mut bits = max_length - 1;
            while count[bits] == 0 {
                bits -= 1;
            }
            count[bits] -= 1;
            count[bits + 1] += 2;
            count[max_length] -= 1;
            overflow -= 2;
        }
        let mut leaves = order.iter().filter(|&&n| n < elems);
        for bits in (1..=max_length).rev() {
            for _ in 0..count[bits] {
                if let Some(&n) = leaves.next() {
                    len[n] = bits as u8;
                }
            }
        }
    }
    len.truncate(elems);
    (len, max_code)
}

/// Run-length symbols of a code length table (`scan_tree` / `send_tree`): `(symbol, extra, bits)`.
fn gzip_length_runs(lens: &[u8], out: &mut Vec<(u8, u8, u8)>) {
    let mut prev = 0xFFu8;
    let mut i = 0usize;
    while i < lens.len() {
        let cur = lens[i];
        let max = match (cur, cur == prev) {
            (0, _) => 138,
            (_, true) => 6,
            _ => 7,
        };
        let mut n = lens[i..].iter().take(max).take_while(|&&l| l == cur).count();
        i += n;
        let min = if cur == 0 || cur == prev { 3 } else { 4 };
        if n < min {
            out.extend(std::iter::repeat_n((cur, 0, 0), n));
        } else if cur != 0 {
            if cur != prev {
                out.push((cur, 0, 0));
                n -= 1;
            }
            out.push((16, (n - 3) as u8, 2));
        } else if n <= 10 {
            out.push((17, (n - 3) as u8, 3));
        } else {
            out.push((18, (n - 11) as u8, 7));
        }
        prev = cur;
    }
}

/// Dynamic block header gzip / zlib writes for these tokens: `(bits, bit length)`.
fn gzip_block_header(raw: &[u8], mut pos: usize, tokens: &[ZlibToken]) -> (Vec<u8>, usize) {
    let mut ll = [0u32; 286];
    let mut dl = [0u32; 30];
    ll[256] = 1;
    for &t in tokens {
        match t {
            ZlibToken::Literal => {
                ll[usize::from(raw[pos])] += 1;
                pos += 1;
            }
            ZlibToken::Match(dist, len) => {
                ll[encode_len_sym(len).0] += 1;
                dl[encode_dist_sym(dist).0] += 1;
                pos += usize::from(len);
            }
        }
    }
    let (ll, lmax) = gzip_code_lengths(&ll, 15);
    let (dl, dmax) = gzip_code_lengths(&dl, 15);
    let mut runs = Vec::new();
    gzip_length_runs(&ll[..=lmax], &mut runs);
    gzip_length_runs(&dl[..=dmax], &mut runs);
    let mut freq = [0u32; 19];
    for r in &runs {
        freq[usize::from(r.0)] += 1;
    }
    let (cl, _) = gzip_code_lengths(&freq, 7);
    let count = (4..=19)
        .rev()
        .find(|&n| cl[CL_ORDER[n - 1]] != 0)
        .unwrap_or(4);
    let mut bw = BitWriter::new(128);
    bw.write_bits(lmax as u32 - 256, 5);
    bw.write_bits(dmax as u32, 5);
    bw.write_bits(count as u32 - 4, 4);
    for &sym in &CL_ORDER[..count] {
        bw.write_bits(u32::from(cl[sym]), 3);
    }
    if let Ok(enc) = HuffEnc::from_lengths(&cl) {
        for (sym, extra, bits) in runs {
            // Every symbol was counted above, so it always has a code.
            let _ = enc.encode(&mut bw, usize::from(sym));
            bw.write_bits(u32::from(extra), bits);
        }
    }
    let bits = bw.out.len() * 8 + usize::from(bw.nbits);
    bw.flush_with_pad(0, 0);
    (bw.out, bits)
}

/// One raw DEFLATE stream (no container header or checksum) and its token choices.
pub struct RawDeflate(Inflated);

impl RawDeflate {
    pub fn raw(&self) -> &[u8] {
        &self.0.raw
    }
    /// Offset of the first byte after the stream in the parsed slice.
    pub fn end(&self) -> usize {
        self.0.end
    }
}

/// Whether `src[at..]` starts with a dynamic block whose three Huffman codes are complete, as every
/// real encoder writes them. Almost no other data passes, so that streams without any header can
/// be searched for.
pub fn looks_like_deflate(src: &[u8], at: usize) -> bool {
    // A run of code lengths must fill the code space exactly.
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let word = |bit: usize| -> u64 {
        let p = at + (bit >> 3);
        match src.get(p..p + 8) {
            Some(w) => u64::from_le_bytes(w.try_into().unwrap()) >> (bit & 7),
            None => 0,
        }
    };
    let head = word(0);
    let (hlit, hdist, hclen) = ((head >> 3 & 31) as usize, (head >> 8 & 31) as usize, (head >> 13 & 15) as usize);
    if head >> 1 & 3 != 2 || hlit > 29 || hdist > 29 {
        return false;
    }
    let codes = word(17);
    let mut lens = [0u8; 19];
    let mut space = 0u32;
    for (i, &sym) in ORDER[..hclen + 4].iter().enumerate() {
        // 19 fields of 3 bits: 57 bits, one read is enough.
        let l = (codes >> (3 * i) & 7) as u8;
        lens[sym] = l;
        space += if l == 0 { 0 } else { 128 >> l };
    }
    if space != 128 {
        return false;
    }
    let mut table = [0u8; 128];
    let mut code = 0u32;
    for l in 1..=7u32 {
        for (sym, _) in lens.iter().enumerate().filter(|s| u32::from(*s.1) == l) {
            let mut i = (code.reverse_bits() >> (32 - l)) as usize;
            while i < 128 {
                table[i] = (sym as u8) << 3 | l as u8;
                i += 1 << l;
            }
            code += 1;
        }
        code <<= 1;
    }
    let mut bit = 17 + 3 * (hclen + 4);
    let (nlit, total) = (hlit + 257, hlit + hdist + 258);
    let (mut lit, mut dist, mut n, mut last, mut end) = (0u32, 0u32, 0usize, 0u32, false);
    let mut distances = 0;
    while n < total {
        let w = word(bit);
        let e = table[(w & 127) as usize];
        let (sym, l) = (u32::from(e >> 3), usize::from(e & 7));
        let (value, count, used) = match sym {
            16 if n == 0 => return false,
            16 => (last, 3 + (w >> l & 3) as usize, l + 2),
            17 => (0, 3 + (w >> l & 7) as usize, l + 3),
            18 => (0, 11 + (w >> l & 127) as usize, l + 7),
            v => (v, 1, l),
        };
        bit += used;
        if n + count > total {
            return false;
        }
        if value != 0 {
            let first = nlit.saturating_sub(n).min(count);
            lit += (first as u32) << (15 - value);
            dist += ((count - first) as u32) << (15 - value);
            distances += count - first;
            end |= (n..n + count).contains(&256);
            if lit > 1 << 15 || dist > 1 << 15 {
                return false;
            }
        }
        last = value;
        n += count;
    }
    // One distance code alone may leave half of the space unused.
    end && lit == 1 << 15 && (dist == 1 << 15 || distances <= 1)
}

/// Parse the raw DEFLATE stream at `src[start..]`, which may have trailing data.
pub fn parse_deflate(src: &[u8], start: usize, max_raw: usize) -> Option<RawDeflate> {
    let x = inflate(src, start, max_raw)?;
    (!x.raw.is_empty()).then_some(RawDeflate(x))
}

const TAG_KIND: u8 = 3;
const TAG_HEADER: u8 = 4;
const TAG_PAD: u8 = 8;

/// Token overrides against the given level: `(tokens predicted right: varint, override)`.
fn deflate_overrides(m: &mut GzipMatcher, x: &Inflated, level: u8, patch: &mut Vec<u8>) {
    m.reset();
    let mut tokens = x.tokens.iter();
    let mut pos = 0usize;
    let mut run = 0usize;
    for blk in &x.blocks {
        let end = match blk {
            BlockMeta::Stored { raw_len, .. } => {
                pos += usize::from(*raw_len);
                m.pending = None;
                continue;
            }
            BlockMeta::Fixed { raw_len, .. } | BlockMeta::Dynamic { raw_len, .. } => pos + raw_len,
        };
        while pos < end {
            let Some(&actual) = tokens.next() else {
                return;
            };
            if m.predict(&x.raw, pos, level) == actual {
                run += 1;
            } else {
                m.pending = None;
                put_varint(patch, run);
                run = 0;
                match actual {
                    ZlibToken::Literal => patch.push(0),
                    ZlibToken::Match(dist, len) => push_match_patch(patch, dist, len),
                }
            }
            pos += match actual {
                ZlibToken::Literal => 1,
                ZlibToken::Match(_, len) => usize::from(len),
            };
        }
    }
}

/// Patch of a raw stream: level, block count, one description per block, token overrides.
/// `level` is tried first and updated to the best one, so that neighbours start from it.
pub fn encode_deflate_patch(m: &mut GzipMatcher, s: &RawDeflate, level: &mut u8) -> Vec<u8> {
    let x = &s.0;
    let mut best = Vec::new();
    deflate_overrides(m, x, *level, &mut best);
    let first = *level;
    for other in [9, 6, 8, 7, 5, 4] {
        if best.is_empty() {
            break;
        }
        if other == first {
            continue;
        }
        let mut trial = Vec::new();
        deflate_overrides(m, x, other, &mut trial);
        if trial.len() < best.len() {
            best = trial;
            *level = other;
        }
    }

    let mut patch = Vec::with_capacity(best.len() + 16);
    patch.push(*level);
    put_varint(&mut patch, x.blocks.len());
    let mut pos = 0usize;
    let mut tok = 0usize;
    for (i, blk) in x.blocks.iter().enumerate() {
        let last = i + 1 == x.blocks.len();
        let raw_len = match blk {
            BlockMeta::Stored { raw_len, .. } => usize::from(*raw_len),
            BlockMeta::Fixed { raw_len, .. } | BlockMeta::Dynamic { raw_len, .. } => *raw_len,
        };
        let (mut kind, mut pad, mut header) = (0u8, 0u8, None);
        if let BlockMeta::Stored { pad_bits, .. } = blk {
            pad = *pad_bits;
        } else {
            let start = tok;
            let mut p = pos;
            while p < pos + raw_len {
                p += match x.tokens[tok] {
                    ZlibToken::Literal => 1,
                    ZlibToken::Match(_, len) => usize::from(len),
                };
                tok += 1;
            }
            kind = 1;
            if let BlockMeta::Dynamic {
                hdr_bit_len,
                hdr_bytes,
                ..
            } = blk
            {
                kind = 2;
                let bits = usize::from(*hdr_bit_len);
                let (bytes, n) = gzip_block_header(&x.raw, pos, &x.tokens[start..tok]);
                if n != bits || bytes != *hdr_bytes {
                    header = Some((bits, hdr_bytes));
                }
            }
        }
        let mut tag = kind;
        if header.is_some() {
            tag |= TAG_HEADER;
        }
        if pad != 0 {
            tag |= TAG_PAD;
        }
        patch.push(tag);
        if !last {
            put_varint(&mut patch, raw_len);
        }
        if pad != 0 {
            patch.push(pad);
        }
        if let Some((bits, bytes)) = header {
            put_varint(&mut patch, bits);
            patch.extend_from_slice(bytes);
        }
        pos += raw_len;
    }
    patch.push(x.end_pad_bits);
    patch.extend_from_slice(&best);
    patch
}

fn patch_byte(patch: &[u8], p: &mut usize) -> Result<u8, String> {
    let b = *patch.get(*p).ok_or("truncated deflate patch")?;
    *p += 1;
    Ok(b)
}

/// Append the exact raw DEFLATE stream described by `raw` and `patch` to `out`.
pub fn reconstruct_deflate(
    m: &mut GzipMatcher,
    raw: &[u8],
    patch: &[u8],
    out: Vec<u8>,
) -> Result<Vec<u8>, String> {
    let mut p = 0usize;
    let level = patch_byte(patch, &mut p)?;
    if !(4..=9).contains(&level) {
        return Err("bad deflate level".into());
    }
    let count = get_varint(patch, &mut p)?;
    if count == 0 || count > 1024 {
        return Err("bad deflate block count".into());
    }
    // (tag, raw length, padding bits, explicit header)
    let mut blocks = Vec::with_capacity(count);
    let mut left = raw.len();
    for i in 0..count {
        let tag = patch_byte(patch, &mut p)?;
        let n = if i + 1 == count {
            left
        } else {
            get_varint(patch, &mut p)?
        };
        left = left.checked_sub(n).ok_or("bad deflate block size")?;
        let pad = if tag & TAG_PAD != 0 {
            patch_byte(patch, &mut p)?
        } else {
            0
        };
        let mut header = None;
        if tag & TAG_HEADER != 0 {
            let bits = get_varint(patch, &mut p)?;
            let end = p.saturating_add(bits.div_ceil(8));
            header = Some((patch.get(p..end).ok_or("truncated deflate header")?, bits));
            p = end;
        }
        blocks.push((tag & TAG_KIND, n, pad, header));
    }
    let end_pad = patch_byte(patch, &mut p)?;
    let mut run = if p < patch.len() {
        get_varint(patch, &mut p)?
    } else {
        usize::MAX
    };

    m.reset();
    let mut bw = BitWriter {
        out,
        cur: 0,
        nbits: 0,
    };
    let mut pos = 0usize;
    let mut tokens = Vec::new();
    for (i, (kind, n, pad, header)) in blocks.into_iter().enumerate() {
        bw.write_bits(u32::from(i + 1 == count), 1);
        bw.write_bits(u32::from(kind), 2);
        let end = pos + n;
        if kind == 0 {
            let len = u16::try_from(n).map_err(|_| "bad stored block size")?;
            let fill = (8 - bw.nbits) & 7;
            bw.flush_with_pad(pad, fill);
            bw.out.extend_from_slice(&len.to_le_bytes());
            bw.out.extend_from_slice(&(!len).to_le_bytes());
            bw.out.extend_from_slice(&raw[pos..end]);
            pos = end;
            m.pending = None;
            continue;
        }
        tokens.clear();
        let start = pos;
        while pos < end {
            let predicted = m.predict(raw, pos, level);
            let token = if run > 0 {
                run -= 1;
                predicted
            } else {
                m.pending = None;
                let token = match patch_byte(patch, &mut p)? {
                    0 => ZlibToken::Literal,
                    tag => {
                        let len = match tag {
                            255 => 257 + u16::from(patch_byte(patch, &mut p)?),
                            _ => u16::from(tag) + 2,
                        };
                        let hi = patch_byte(patch, &mut p)?;
                        let lo = patch_byte(patch, &mut p)?;
                        if len > 258 || hi > 127 {
                            return Err("bad deflate override".into());
                        }
                        ZlibToken::Match(u16::from_be_bytes([hi, lo]) + 1, len)
                    }
                };
                run = if p < patch.len() {
                    get_varint(patch, &mut p)?
                } else {
                    usize::MAX
                };
                token
            };
            pos += match token {
                ZlibToken::Literal => 1,
                ZlibToken::Match(_, len) => usize::from(len),
            };
            tokens.push(token);
        }
        if pos != end {
            return Err("deflate match exceeds block".into());
        }
        let (ll, dl) = match kind {
            1 => {
                let (ll, dl) = fixed_lengths();
                (ll.to_vec(), dl.to_vec())
            }
            2 => {
                let predicted;
                let (bytes, bits) = match header {
                    Some(h) => h,
                    None => {
                        predicted = gzip_block_header(raw, start, &tokens);
                        (&predicted.0[..], predicted.1)
                    }
                };
                bw.write_bit_slice(bytes, bits);
                parse_dynamic_lengths(&mut BitReader::new(bytes, 0))
                    .ok_or("bad deflate block header")?
            }
            _ => return Err("bad deflate block type".into()),
        };
        let ll = HuffEnc::from_lengths(&ll)?;
        let dl = HuffEnc::from_lengths(&dl)?;
        let mut at = start;
        for &t in &tokens {
            match t {
                ZlibToken::Literal => {
                    ll.encode(&mut bw, usize::from(raw[at]))?;
                    at += 1;
                }
                ZlibToken::Match(dist, len) => {
                    let (sym, extra, bits) = encode_len_sym(len);
                    ll.encode(&mut bw, sym)?;
                    bw.write_bits(extra, bits);
                    let (sym, extra, bits) = encode_dist_sym(dist);
                    dl.encode(&mut bw, sym)?;
                    bw.write_bits(extra, bits);
                    at += usize::from(len);
                }
            }
        }
        ll.encode(&mut bw, 256)?;
    }
    let fill = (8 - bw.nbits) & 7;
    bw.flush_with_pad(end_pad, fill);
    Ok(bw.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zlib_fixed_and_stored_bit_exact_roundtrip() {
        // Construct a valid multi-block RFC 1950 zlib stream (Fixed Huffman + Stored block)
        let mut raw = Vec::new();
        for i in 0..200u32 {
            raw.extend_from_slice(b"ZLIB_UNIVERSAL_GAME_ASSET_BLOCK_");
            raw.extend_from_slice(&i.to_le_bytes());
        }
        let split = raw.len() - 64;
        let (ll, dl) = fixed_lengths();
        let ll_enc = HuffEnc::from_lengths(&ll).unwrap();
        let d_enc = HuffEnc::from_lengths(&dl).unwrap();

        let mut bw = BitWriter::new(4096);
        bw.out.push(0x78);
        bw.out.push(0x9C);
        // Block 1: Fixed Huffman (bfinal = 0)
        bw.write_bits(0, 1);
        bw.write_bits(1, 2);
        let mut m = ZlibMatcher::new();
        let mut pos = 0;
        while pos < split {
            let tok = m.predict_token(&raw, pos, split, true);
            match tok {
                ZlibToken::Literal => {
                    ll_enc.encode(&mut bw, raw[pos] as usize).unwrap();
                    m.insert(&raw, pos);
                    pos += 1;
                }
                ZlibToken::Match(d, l) => {
                    let (ls, le, lb) = encode_len_sym(l);
                    ll_enc.encode(&mut bw, ls).unwrap();
                    if lb > 0 {
                        bw.write_bits(le, lb);
                    }
                    let (ds, de, db) = encode_dist_sym(d);
                    d_enc.encode(&mut bw, ds).unwrap();
                    if db > 0 {
                        bw.write_bits(de, db);
                    }
                    for k in 0..l as usize {
                        m.insert(&raw, pos + k);
                    }
                    pos += l as usize;
                }
            }
        }
        ll_enc.encode(&mut bw, 256).unwrap();
        // Block 2: Stored block (bfinal = 1)
        bw.write_bits(1, 1);
        bw.write_bits(0, 2);
        bw.flush_with_pad(0, 0);
        let slen = (raw.len() - split) as u16;
        bw.out.extend_from_slice(&slen.to_le_bytes());
        bw.out.extend_from_slice(&(!slen).to_le_bytes());
        bw.out.extend_from_slice(&raw[split..]);
        bw.out.extend_from_slice(&adler32(&raw).to_be_bytes());
        let orig = bw.out;

        let parsed = parse_zlib(&orig, false).expect("parse_zlib failed");
        assert_eq!(parsed.raw, raw);
        let patch = build_patch(&parsed);
        assert!(
            patch.len() < 48,
            "expected tiny sparse zlib patch, got {} bytes",
            patch.len()
        );
        let mut dec_m = ZlibMatcher::new();
        let rebuilt = reconstruct_from_patch_with(&mut dec_m, &parsed.raw, &patch).unwrap();
        assert_eq!(rebuilt, orig);
    }

    /// Text-like data with repeats at many distances.
    fn sample(n: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(n + 64);
        let mut s = 1u32;
        while raw.len() < n {
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            let back = (s >> 12) as usize % 5000 + 1;
            if s >> 30 == 0 || raw.len() < back + 40 {
                raw.extend_from_slice(&s.to_be_bytes()[..1 + (s >> 9 & 3) as usize]);
            } else {
                let at = raw.len() - back;
                raw.extend_from_within(at..at + back.min(3 + (s >> 4) as usize % 30));
            }
        }
        raw.truncate(n);
        raw
    }

    /// Canonical stream of `level`: one predicted dynamic block and no override.
    fn canonical(raw: &[u8], level: u8) -> Vec<u8> {
        reconstruct_deflate(&mut GzipMatcher::new(), raw, &[level, 1, 2, 0], vec![]).unwrap()
    }

    #[test]
    fn raw_deflate_matches_gzip_output() {
        // `printf 'abcabcabcabcabcabc hello hello hello' | gzip -9n`, header and trailer removed:
        // a fixed block, so tokens and bit layout are checked against the real tool.
        let raw = b"abcabcabcabcabcabc hello hello hello";
        let real = [
            0x4b, 0x4c, 0x4a, 0x4e, 0x44, 0x45, 0x0a, 0x19, 0xa9, 0x39, 0x39, 0xf9, 0xc8, 0x24, 0,
        ];
        let s = parse_deflate(&real, 0, 1 << 20).unwrap();
        assert_eq!((s.raw(), s.end()), (&raw[..], real.len()));
        let mut m = GzipMatcher::new();
        let patch = encode_deflate_patch(&mut m, &s, &mut 9);
        assert_eq!(patch, [9, 1, 1, 0]);
        assert_eq!(reconstruct_deflate(&mut m, raw, &patch, vec![]).unwrap(), real);
    }

    #[test]
    fn raw_deflate_roundtrip_all_levels_and_foreign_streams() {
        let raw = sample(60_000);
        let mut m = GzipMatcher::new();
        for made in 4..=9 {
            let mut stream = canonical(&raw, made);
            let n = stream.len();
            stream.extend_from_slice(b"tail");
            let s = parse_deflate(&stream, 0, raw.len()).unwrap();
            assert_eq!((s.raw(), s.end()), (&raw[..], n));
            let mut level = 9;
            let patch = encode_deflate_patch(&mut m, &s, &mut level);
            assert_eq!((patch.len(), &patch[1..]), (4, &[1, 2, 0][..]));
            assert_eq!(
                reconstruct_deflate(&mut m, &raw, &patch, vec![1]).unwrap(),
                [&[1], &stream[..n]].concat()
            );
        }
        // Another matcher and a fixed block: overrides must rebuild it exactly.
        let mut x = parse_deflate(&canonical(&raw, 9), 0, raw.len()).unwrap().0;
        x.tokens.clear();
        x.blocks = vec![BlockMeta::Fixed {
            bfinal: true,
            raw_len: raw.len(),
        }];
        let mut greedy = ZlibMatcher::new();
        let mut pos = 0;
        while pos < raw.len() {
            let t = greedy.predict_token(&raw, pos, raw.len(), false);
            let len = match t {
                ZlibToken::Literal => 1,
                ZlibToken::Match(_, len) => usize::from(len),
            };
            for p in pos..pos + len {
                greedy.insert(&raw, p);
            }
            pos += len;
            x.tokens.push(t);
        }
        let tokens = x.tokens.clone();
        let patch = encode_deflate_patch(&mut m, &RawDeflate(x), &mut 9);
        assert!(patch.len() > 4);
        let stream = reconstruct_deflate(&mut m, &raw, &patch, vec![]).unwrap();
        let back = parse_deflate(&stream, 0, raw.len()).unwrap();
        assert_eq!((back.raw(), &back.0.tokens), (&raw[..], &tokens));
    }

    #[test]
    fn raw_deflate_rejects_truncated_and_corrupted_input() {
        let raw = sample(6000);
        let stream = canonical(&raw, 9);
        let mut m = GzipMatcher::new();
        assert!(parse_deflate(&stream, 0, raw.len() - 1).is_none());
        for cut in (0..stream.len()).step_by(11) {
            assert!(parse_deflate(&stream[..cut], 0, 1 << 20).is_none());
        }
        let mut s = 7u32;
        for _ in 0..400 {
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            let mut bad = stream.clone();
            let at = (s >> 8) as usize % bad.len();
            bad[at] ^= 1 << (s >> 29);
            if let Some(p) = parse_deflate(&bad, 0, 1 << 20) {
                let patch = encode_deflate_patch(&mut m, &p, &mut 9);
                if let Ok(back) = reconstruct_deflate(&mut m, p.raw(), &patch, vec![]) {
                    assert_eq!(back, bad[..p.end()]);
                }
            }
            // Corrupted patches must fail or rebuild something else, never panic.
            let junk: Vec<u8> = [4 + (s >> 24 & 7) as u8, 1 + (s >> 22 & 3) as u8]
                .into_iter()
                .chain((0..s >> 27).map(|i| (s >> (i % 24)) as u8 ^ i as u8))
                .collect();
            let _ = reconstruct_deflate(&mut m, &raw, &junk, vec![]);
        }
    }
}
