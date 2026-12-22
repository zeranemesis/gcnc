//! From-scratch Nintendo LZ10 (`0x10`) bit-exact reversible codec (NDS / GBA / 3DS / Wii).
//!
//! Unpacks Nintendo LZ10 assets (such as Mario Kart DS `.carc` archives and NDS/3DS `0x10` streams)
//! into raw uncompressed payloads for global deduplication and 100% pure-neural NCM compression,
//! while recording a tiny sparse token-mismatch patch against a fast deterministic matcher
//! for 100.000% bit-exact reconstruction (identical SHA-256).

const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;
const WINDOW_SIZE: usize = 4096;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lz10Token {
    Literal,
    /// `(dist in 1..=4096, len in 3..=18)`
    Match(u16, u8),
}

pub struct Lz10Parsed {
    pub raw: Vec<u8>,
    pub tokens: Vec<Lz10Token>,
    pub tail: Vec<u8>,
}

/// Quick header check for Nintendo LZ10 (`0x10`).
pub fn looks_like_lz10(header: &[u8], file_len: usize) -> bool {
    if !(32..=(8 << 20)).contains(&file_len) || header.len() < 4 || header[0] != 0x10 {
        return false;
    }
    let uncomp = (header[1] as usize) | ((header[2] as usize) << 8) | ((header[3] as usize) << 16);
    (64..=(12 << 20)).contains(&uncomp) && uncomp * 10 >= file_len * 8
}

/// Parse and decompress a Nintendo LZ10 (`0x10`) stream while recording exact token choices.
pub fn parse_lz10(src: &[u8]) -> Option<Lz10Parsed> {
    if src.len() < 16 || src.len() > (8 << 20) || src[0] != 0x10 {
        return None;
    }
    let uncomp = (src[1] as usize) | ((src[2] as usize) << 8) | ((src[3] as usize) << 16);
    if !(64..=(12 << 20)).contains(&uncomp) {
        return None;
    }

    let mut pos = 4usize;
    let mut raw = Vec::with_capacity(uncomp);
    let mut tokens = Vec::with_capacity(src.len() / 2);

    while raw.len() < uncomp {
        if pos >= src.len() {
            return None;
        }
        let flags = src[pos];
        pos += 1;

        for bit in (0..8).rev() {
            if raw.len() >= uncomp {
                // Remaining unused flag bits must be 0 so re-encoding is strictly bit-exact.
                let rem_mask = (1u8 << (bit + 1)) - 1;
                if (flags & rem_mask) != 0 {
                    return None;
                }
                break;
            }
            if ((flags >> bit) & 1) != 0 {
                if pos + 2 > src.len() {
                    return None;
                }
                let b0 = src[pos];
                let b1 = src[pos + 1];
                pos += 2;
                let len = ((b0 >> 4) as usize) + 3;
                let dist = ((((b0 & 0x0F) as usize) << 8) | (b1 as usize)) + 1;
                if dist > raw.len() || raw.len() + len > uncomp {
                    return None;
                }
                let start = raw.len() - dist;
                for i in 0..len {
                    let b = raw[start + i];
                    raw.push(b);
                }
                tokens.push(Lz10Token::Match(dist as u16, len as u8));
            } else {
                if pos >= src.len() {
                    return None;
                }
                raw.push(src[pos]);
                pos += 1;
                tokens.push(Lz10Token::Literal);
            }
        }
    }

    // Reject false positives that leave huge unconsumed garbage (unless exact padding <= 64B).
    let tail_len = src.len() - pos;
    if tail_len > 64 {
        return None;
    }
    let tail = src[pos..].to_vec();
    Some(Lz10Parsed { raw, tokens, tail })
}

/// Re-encode `raw` + exact `tokens` + `tail` back into the EXACT original LZ10 bytes.
pub fn encode_from_tokens(
    raw: &[u8],
    tokens: &[Lz10Token],
    tail: &[u8],
) -> Result<Vec<u8>, String> {
    if raw.len() > 0xFF_FFFF {
        return Err("LZ10 raw exceeds 24-bit header".into());
    }
    let mut out = Vec::with_capacity(raw.len() / 2 + tail.len() + 16);
    out.push(0x10);
    out.push((raw.len() & 0xFF) as u8);
    out.push(((raw.len() >> 8) & 0xFF) as u8);
    out.push(((raw.len() >> 16) & 0xFF) as u8);

    let mut rpos = 0usize;
    let mut tidx = 0usize;
    while tidx < tokens.len() {
        let flag_pos = out.len();
        out.push(0u8);
        let mut flags = 0u8;
        for bit in (0..8).rev() {
            if tidx >= tokens.len() {
                break;
            }
            match tokens[tidx] {
                Lz10Token::Literal => {
                    if rpos >= raw.len() {
                        return Err("LZ10 literal out of bounds".into());
                    }
                    out.push(raw[rpos]);
                    rpos += 1;
                }
                Lz10Token::Match(dist, len) => {
                    let len_u = len as usize;
                    if dist == 0
                        || dist as usize > WINDOW_SIZE
                        || !(3..=18).contains(&len_u)
                        || rpos + len_u > raw.len()
                    {
                        return Err("LZ10 match out of bounds".into());
                    }
                    flags |= 1u8 << bit;
                    let d = (dist - 1) as usize;
                    out.push((((len_u - 3) as u8) << 4) | (((d >> 8) as u8) & 0x0F));
                    out.push((d & 0xFF) as u8);
                    rpos += len_u;
                }
            }
            tidx += 1;
        }
        out[flag_pos] = flags;
    }

    if rpos != raw.len() {
        return Err(format!(
            "LZ10 reconstruction size mismatch: {rpos} != {}",
            raw.len()
        ));
    }
    out.extend_from_slice(tail);
    Ok(out)
}

/// Fast deterministic hash-chain LZ10 matcher (matching Nintendo SDK `ntrcomp` / `lzss`).
pub struct Lz10Matcher {
    head: Vec<i32>,
    prev: Vec<i32>,
}

impl Default for Lz10Matcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Lz10Matcher {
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

    fn predict_token(&self, raw: &[u8], pos: usize, min_dist: usize) -> Lz10Token {
        if pos < min_dist || pos + 3 > raw.len() {
            return Lz10Token::Literal;
        }
        let max_len = (raw.len() - pos).min(18);
        let min_pos = pos.saturating_sub(WINDOW_SIZE) as i32;
        let max_cand = pos - min_dist;
        let h = Self::hash3(raw, pos);
        let mut cand = self.head[h];
        let mut best_len = 2usize;
        let mut best_pos = 0usize;
        let mut steps = 512usize;

        let b0 = raw[pos];
        let b1 = raw[pos + 1];
        let b2 = raw[pos + 2];

        while cand >= min_pos && steps > 0 {
            let c = cand as usize;
            if c <= max_cand && raw[c] == b0 && raw[c + 1] == b1 && raw[c + 2] == b2 {
                let mut l = 3usize;
                while l < max_len && raw[c + l] == raw[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_pos = c;
                    if best_len == max_len {
                        break;
                    }
                }
            }
            cand = self.prev[c & WINDOW_MASK];
            steps -= 1;
        }

        if best_len >= 3 {
            Lz10Token::Match((pos - best_pos) as u16, best_len as u8)
        } else {
            Lz10Token::Literal
        }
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
            return Err("truncated LZ10 patch varint".into());
        }
        let b = src[*pos];
        *pos += 1;
        v |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift >= 35 {
            return Err("overflow LZ10 patch varint".into());
        }
    }
}

fn encode_patch_with_mode(parsed: &Lz10Parsed, min_dist: usize) -> Vec<u8> {
    let mut matcher = Lz10Matcher::new();
    let mut patch = Vec::with_capacity(64);
    patch.push(min_dist as u8);
    put_varint(&mut patch, parsed.tail.len());
    patch.extend_from_slice(&parsed.tail);

    let raw = &parsed.raw;
    let mut rpos = 0usize;
    let mut skip = 0usize;

    for &actual in &parsed.tokens {
        let pred = matcher.predict_token(raw, rpos, min_dist);
        if pred == actual {
            skip += 1;
        } else {
            put_varint(&mut patch, skip);
            skip = 0;
            match actual {
                Lz10Token::Literal => patch.push(0),
                Lz10Token::Match(dist, len) => {
                    patch.push(len);
                    let d = dist - 1;
                    patch.push((d >> 8) as u8);
                    patch.push((d & 0xFF) as u8);
                }
            }
        }
        let adv = match actual {
            Lz10Token::Literal => 1,
            Lz10Token::Match(_, len) => len as usize,
        };
        for k in 0..adv {
            matcher.insert(raw, rpos + k);
        }
        rpos += adv;
    }
    patch
}

/// Build the smallest sparse token-mismatch patch (auto-selecting `min_dist=2` VRAM-safe vs `min_dist=1`).
pub fn build_patch(parsed: &Lz10Parsed) -> Vec<u8> {
    let has_dist1 = parsed
        .tokens
        .iter()
        .any(|&t| matches!(t, Lz10Token::Match(1, _)));
    if has_dist1 {
        encode_patch_with_mode(parsed, 1)
    } else {
        let p2 = encode_patch_with_mode(parsed, 2);
        let p1 = encode_patch_with_mode(parsed, 1);
        if p2.len() <= p1.len() {
            p2
        } else {
            p1
        }
    }
}

/// Reconstruct the exact original LZ10 bytes from `raw` and `patch`.
pub fn reconstruct_from_patch_with(
    matcher: &mut Lz10Matcher,
    raw: &[u8],
    patch: &[u8],
) -> Result<Vec<u8>, String> {
    if patch.len() < 2 {
        return Err("short LZ10 patch".into());
    }
    let min_dist = patch[0] as usize;
    if min_dist != 1 && min_dist != 2 {
        return Err("bad LZ10 min_dist".into());
    }
    let mut p = 1usize;
    let tail_len = get_varint(patch, &mut p)?;
    if tail_len > 64 || p + tail_len > patch.len() {
        return Err("bad LZ10 tail".into());
    }
    let tail = &patch[p..p + tail_len];
    p += tail_len;

    matcher.reset();
    let mut tokens = Vec::with_capacity(raw.len() / 2 + 16);
    let mut rpos = 0usize;
    let mut next_skip = if p < patch.len() {
        Some(get_varint(patch, &mut p)?)
    } else {
        None
    };

    while rpos < raw.len() {
        let tok = if let Some(s) = next_skip {
            if s == 0 {
                if p >= patch.len() {
                    return Err("truncated LZ10 patch token".into());
                }
                let tag = patch[p];
                p += 1;
                let t = if tag == 0 {
                    Lz10Token::Literal
                } else {
                    if p + 2 > patch.len() {
                        return Err("truncated LZ10 match".into());
                    }
                    let d = (((patch[p] as u16) << 8) | (patch[p + 1] as u16)) + 1;
                    p += 2;
                    Lz10Token::Match(d, tag)
                };
                next_skip = if p < patch.len() {
                    Some(get_varint(patch, &mut p)?)
                } else {
                    None
                };
                t
            } else {
                next_skip = Some(s - 1);
                matcher.predict_token(raw, rpos, min_dist)
            }
        } else {
            matcher.predict_token(raw, rpos, min_dist)
        };

        let adv = match tok {
            Lz10Token::Literal => 1,
            Lz10Token::Match(_, len) => len as usize,
        };
        if rpos + adv > raw.len() {
            return Err("LZ10 patch overflow".into());
        }
        for k in 0..adv {
            matcher.insert(raw, rpos + k);
        }
        rpos += adv;
        tokens.push(tok);
    }

    encode_from_tokens(raw, &tokens, tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz10_bit_exact_roundtrip() {
        let mut raw = Vec::with_capacity(16384);
        for i in 0..256u32 {
            raw.extend_from_slice(b"NARC_MKDS_COURSE_HEADER_");
            raw.extend_from_slice(&(i & 0xFF).to_le_bytes());
            raw.extend_from_slice(&[0xAA; 12]);
            raw.extend_from_slice(&((i * 17) as u32).to_le_bytes());
        }
        // Encode a realistic LZ10 stream (min_dist=2 with deliberate non-greedy deviations + tail pad)
        let mut m = Lz10Matcher::new();
        let mut toks = Vec::new();
        let mut pos = 0;
        while pos < raw.len() {
            let mut t = m.predict_token(&raw, pos, 2);
            if pos % 503 == 7 && matches!(t, Lz10Token::Match(_, l) if l > 4) {
                t = Lz10Token::Literal;
            }
            let adv = match t {
                Lz10Token::Literal => 1,
                Lz10Token::Match(_, l) => l as usize,
            };
            for k in 0..adv {
                m.insert(&raw, pos + k);
            }
            pos += adv;
            toks.push(t);
        }
        let orig = encode_from_tokens(&raw, &toks, &[0x00, 0x00]).unwrap();
        let parsed = parse_lz10(&orig).expect("parse_lz10 failed");
        assert_eq!(parsed.raw, raw);
        let patch = build_patch(&parsed);
        assert!(
            patch.len() < 128,
            "expected tiny sparse LZ10 patch, got {} bytes",
            patch.len()
        );
        let mut dec_m = Lz10Matcher::new();
        let rebuilt = reconstruct_from_patch_with(&mut dec_m, &parsed.raw, &patch).unwrap();
        assert_eq!(rebuilt, orig);
    }
}
