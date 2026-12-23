//! From-scratch Nintendo LZ11 (`0x11`) & SEGA/3DS `CPRS`-wrapped LZ11 bit-exact reversible codec.
//!
//! Unpacks LZ11 assets (such as 3DS `.bcmdl`/`.motp`/`.coli`/`.arc` `CPRS` files and raw `0x11`
//! Nintendo DS/3DS streams) into raw payloads for global FastCDC deduplication and neural coding,
//! while recording a tiny sparse token-mismatch patch against a fast canonical greedy matcher
//! for 100% bit-exact reconstruction.

pub const CPRS_MAGIC: &[u8; 4] = b"CPRS";
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;
const WINDOW_SIZE: usize = 4096;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lz11Token {
    Literal,
    /// `(dist in 1..=4096, len in 3..=65808, form: 0=2B, 1=3B, 2=4B)`
    Match(u16, u32, u8),
}

pub struct Lz11Parsed {
    pub prefix: Vec<u8>, // empty for raw 0x11, or 16-byte CPRS header
    pub ext_header: bool,
    pub raw: Vec<u8>,
    pub tokens: Vec<Lz11Token>,
    pub tail: Vec<u8>,
}

/// Quick header check for raw LZ11 (`0x11`) or `CPRS` + 16-byte header + `0x11`.
pub fn looks_like_lz11(header: &[u8], file_len: usize) -> bool {
    if file_len < 64 || file_len > (8 << 20) || header.len() < 24 {
        return false;
    }
    let s = if &header[..4] == CPRS_MAGIC {
        if header[16] != 0x11 {
            return false;
        }
        &header[16..]
    } else if header[0] == 0x11 {
        header
    } else {
        return false;
    };
    let mut uncomp = (s[1] as usize) | ((s[2] as usize) << 8) | ((s[3] as usize) << 16);
    if uncomp == 0 {
        if s.len() < 8 {
            return false;
        }
        uncomp = u32::from_le_bytes([s[4], s[5], s[6], s[7]]) as usize;
    }
    (64..=(12 << 20)).contains(&uncomp)
}

/// Parse and decompress a Nintendo LZ11 (or `CPRS`+LZ11) stream while recording exact tokens.
pub fn parse_lz11(src: &[u8]) -> Option<Lz11Parsed> {
    if src.len() < 24 || src.len() > (8 << 20) {
        return None;
    }
    let (prefix_len, body) = if &src[..4] == CPRS_MAGIC {
        if src.len() < 24 || src[16] != 0x11 {
            return None;
        }
        (16usize, &src[16..])
    } else if src[0] == 0x11 {
        (0usize, src)
    } else {
        return None;
    };

    let mut uncomp = (body[1] as usize) | ((body[2] as usize) << 8) | ((body[3] as usize) << 16);
    let (ext_header, mut pos) = if uncomp == 0 {
        if body.len() < 8 {
            return None;
        }
        uncomp = u32::from_le_bytes(body[4..8].try_into().ok()?) as usize;
        (true, 8usize)
    } else {
        (false, 4usize)
    };
    if !(64..=(12 << 20)).contains(&uncomp) {
        return None;
    }

    let mut raw = Vec::with_capacity(uncomp);
    let mut tokens = Vec::with_capacity(body.len() / 2);

    while raw.len() < uncomp {
        if pos >= body.len() {
            return None;
        }
        let flags = body[pos];
        pos += 1;

        for bit in (0..8).rev() {
            if raw.len() >= uncomp {
                // Remaining flag bits must be 0 so re-encoding is strictly bit-exact.
                let rem_mask = (1u8 << (bit + 1)) - 1;
                if (flags & rem_mask) != 0 {
                    return None;
                }
                break;
            }
            if ((flags >> bit) & 1) != 0 {
                if pos + 2 > body.len() {
                    return None;
                }
                let b0 = body[pos];
                pos += 1;
                let top = b0 >> 4;
                let (len, dist, form) = if top == 0 {
                    if pos + 2 > body.len() {
                        return None;
                    }
                    let b1 = body[pos];
                    let b2 = body[pos + 1];
                    pos += 2;
                    let l = ((((b0 & 0x0F) as usize) << 4) | ((b1 >> 4) as usize)) + 0x11;
                    let d = ((((b1 & 0x0F) as usize) << 8) | (b2 as usize)) + 1;
                    (l, d, 1u8)
                } else if top == 1 {
                    if pos + 3 > body.len() {
                        return None;
                    }
                    let b1 = body[pos];
                    let b2 = body[pos + 1];
                    let b3 = body[pos + 2];
                    pos += 3;
                    let l = ((((b0 & 0x0F) as usize) << 12)
                        | ((b1 as usize) << 4)
                        | ((b2 >> 4) as usize))
                        + 0x111;
                    let d = ((((b2 & 0x0F) as usize) << 8) | (b3 as usize)) + 1;
                    (l, d, 2u8)
                } else {
                    let b1 = body[pos];
                    pos += 1;
                    let l = (top as usize) + 1;
                    let d = ((((b0 & 0x0F) as usize) << 8) | (b1 as usize)) + 1;
                    (l, d, 0u8)
                };
                if dist > raw.len() || raw.len() + len > uncomp {
                    return None;
                }
                let mut s = raw.len() - dist;
                for _ in 0..len {
                    let b = raw[s];
                    raw.push(b);
                    s += 1;
                }
                tokens.push(Lz11Token::Match(dist as u16, len as u32, form));
            } else {
                if pos >= body.len() {
                    return None;
                }
                raw.push(body[pos]);
                pos += 1;
                tokens.push(Lz11Token::Literal);
            }
        }
    }

    let tail = body[pos..].to_vec();
    if tail.len() > 65536 {
        return None;
    }

    Some(Lz11Parsed {
        prefix: src[..prefix_len].to_vec(),
        ext_header,
        raw,
        tokens,
        tail,
    })
}

fn encode_lz11_from_tokens(
    prefix: &[u8],
    ext_header: bool,
    raw: &[u8],
    tokens: &[Lz11Token],
    tail: &[u8],
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(prefix.len() + raw.len() / 2 + tail.len() + 32);
    out.extend_from_slice(prefix);
    let n = raw.len();
    if ext_header || n >= (1 << 24) {
        out.extend_from_slice(&[0x11, 0, 0, 0]);
        out.extend_from_slice(&(n as u32).to_le_bytes());
    } else {
        out.push(0x11);
        out.push((n & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
        out.push(((n >> 16) & 0xFF) as u8);
    }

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
                Lz11Token::Literal => {
                    if rpos >= raw.len() {
                        return Err("LZ11 literal out of bounds".into());
                    }
                    out.push(raw[rpos]);
                    rpos += 1;
                }
                Lz11Token::Match(dist, len, form) => {
                    let len_u = len as usize;
                    if dist == 0 || dist as usize > 4096 || rpos + len_u > raw.len() {
                        return Err("LZ11 match out of bounds".into());
                    }
                    flags |= 1u8 << bit;
                    let d = (dist - 1) as usize;
                    match form {
                        0 => {
                            if !(3..=16).contains(&len_u) {
                                return Err("LZ11 form0 len".into());
                            }
                            let top = (len_u - 1) as u8;
                            out.push((top << 4) | ((d >> 8) as u8 & 0x0F));
                            out.push((d & 0xFF) as u8);
                        }
                        1 => {
                            if !(0x11..=0x110).contains(&len_u) {
                                return Err("LZ11 form1 len".into());
                            }
                            let l = len_u - 0x11;
                            out.push(((l >> 4) & 0x0F) as u8);
                            out.push((((l & 0x0F) as u8) << 4) | ((d >> 8) as u8 & 0x0F));
                            out.push((d & 0xFF) as u8);
                        }
                        2 => {
                            if !(0x111..=0x10110).contains(&len_u) {
                                return Err("LZ11 form2 len".into());
                            }
                            let l = len_u - 0x111;
                            out.push(0x10 | (((l >> 12) & 0x0F) as u8));
                            out.push(((l >> 4) & 0xFF) as u8);
                            out.push((((l & 0x0F) as u8) << 4) | ((d >> 8) as u8 & 0x0F));
                            out.push((d & 0xFF) as u8);
                        }
                        _ => return Err("LZ11 invalid form".into()),
                    }
                    rpos += len_u;
                }
            }
            tidx += 1;
        }
        out[flag_pos] = flags;
    }

    if rpos != raw.len() {
        return Err(format!(
            "LZ11 reconstruction size mismatch: {rpos} != {}",
            raw.len()
        ));
    }
    out.extend_from_slice(tail);
    Ok(out)
}

/// Fast deterministic hash-chain LZ11 matcher (8-byte comparison, bounded chain for speed).
pub struct Lz11Matcher {
    head: Vec<i32>,
    prev: Vec<i32>,
}

impl Lz11Matcher {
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

    /// Longest match of the window. Some encoders keep the nearest one, others the `far`thest.
    fn predict_token(&self, raw: &[u8], pos: usize, min_dist: usize, far: bool) -> Lz11Token {
        if pos < min_dist || pos + 3 > raw.len() {
            return Lz11Token::Literal;
        }
        let max_len = (raw.len() - pos).min(0x10110);
        let min_pos = pos.saturating_sub(WINDOW_SIZE) as i32;
        let max_cand = pos - min_dist;
        let h = Self::hash3(raw, pos);
        let mut cand = self.head[h];
        let mut best_len = 2usize;
        let mut best_pos = 0usize;
        let mut steps = if far { WINDOW_SIZE } else { 64 };

        let b0 = raw[pos];
        let b1 = raw[pos + 1];
        let b2 = raw[pos + 2];

        while cand >= min_pos && steps > 0 {
            let c = cand as usize;
            if c <= max_cand && raw[c] == b0 && raw[c + 1] == b1 && raw[c + 2] == b2 {
                if best_len < 3
                    || (raw[c + best_len - 1] == raw[pos + best_len - 1]
                        && raw[c + (best_len >> 1)] == raw[pos + (best_len >> 1)])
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
                    if l > best_len || far && l == best_len {
                        best_len = l;
                        best_pos = c;
                        if !far && (best_len >= 272 || best_len == max_len) {
                            break;
                        }
                    }
                }
            }
            let next = self.prev[c & WINDOW_MASK];
            if next >= cand {
                break;
            }
            cand = next;
            steps -= 1;
        }

        if best_len >= 3 {
            let form = if best_len <= 16 {
                0
            } else if best_len <= 0x110 {
                1
            } else {
                2
            };
            Lz11Token::Match((pos - best_pos) as u16, best_len as u32, form)
        } else {
            Lz11Token::Literal
        }
    }
}

#[inline]
fn write_varint(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

#[inline]
fn read_varint(src: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        if *pos >= src.len() || shift >= 35 {
            return Err("Truncated LZ11 varint".into());
        }
        let b = src[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

/// Encode metadata (prefix, flags, tail) + sparse token-override patch for LZ11.
pub fn encode_patch_with(matcher: &mut Lz11Matcher, parsed: &Lz11Parsed) -> Vec<u8> {
    let near = encode_patch_mode(matcher, parsed, false);
    if near.len() < 64 + parsed.prefix.len() + parsed.tail.len() + parsed.tokens.len() / 64 {
        return near;
    }
    let far = encode_patch_mode(matcher, parsed, true);
    if far.len() < near.len() { far } else { near }
}
fn encode_patch_mode(matcher: &mut Lz11Matcher, parsed: &Lz11Parsed, far: bool) -> Vec<u8> {
    matcher.reset();
    let vram_safe = !parsed
        .tokens
        .iter()
        .any(|t| matches!(t, Lz11Token::Match(1, _, _)));
    let min_dist = if vram_safe { 2 } else { 1 };
    let flags = u8::from(parsed.ext_header) | (u8::from(vram_safe) << 1) | (u8::from(far) << 2);
    let mut patch = Vec::with_capacity(64 + parsed.tail.len() + parsed.tokens.len() / 8);
    patch.push(parsed.prefix.len() as u8);
    patch.extend_from_slice(&parsed.prefix);
    patch.push(flags);
    patch.extend_from_slice(&(parsed.tail.len() as u32).to_le_bytes());
    patch.extend_from_slice(&parsed.tail);

    let raw = &parsed.raw;
    let mut rpos = 0usize;
    let mut skip_run = 0u32;

    for &actual in &parsed.tokens {
        let pred = matcher.predict_token(raw, rpos, min_dist, far);
        if actual == pred {
            skip_run += 1;
        } else {
            write_varint(&mut patch, skip_run);
            skip_run = 0;
            match actual {
                Lz11Token::Literal => patch.push(0),
                Lz11Token::Match(dist, len, form) => {
                    let d = dist - 1;
                    match form {
                        0 => {
                            patch.push(1);
                            patch.push((d & 0xFF) as u8);
                            patch.push(((d >> 8) as u8 & 0x0F) | (((len - 3) as u8) << 4));
                        }
                        1 => {
                            patch.push(2);
                            patch.push((d & 0xFF) as u8);
                            patch.push((d >> 8) as u8 & 0x0F);
                            patch.push((len - 0x11) as u8);
                        }
                        _ => {
                            patch.push(3);
                            patch.push((d & 0xFF) as u8);
                            patch.push((d >> 8) as u8 & 0x0F);
                            let l = (len - 0x111) as u16;
                            patch.extend_from_slice(&l.to_le_bytes());
                        }
                    }
                }
            }
        }
        let step = match actual {
            Lz11Token::Literal => 1,
            Lz11Token::Match(_, l, _) => l as usize,
        };
        for k in 0..step {
            matcher.insert(raw, rpos + k);
        }
        rpos += step;
    }
    patch
}

/// Reconstruct the exact original LZ11 / `CPRS`+LZ11 bytes from `raw` and `patch`.
pub fn reconstruct_from_patch_with(
    matcher: &mut Lz11Matcher,
    raw: &[u8],
    patch: &[u8],
) -> Result<Vec<u8>, String> {
    matcher.reset();
    let mut ppos = 0usize;
    if patch.is_empty() {
        return Err("Empty LZ11 patch".into());
    }
    let prefix_len = patch[ppos] as usize;
    ppos += 1;
    if prefix_len > 32 || ppos + prefix_len + 5 > patch.len() {
        return Err("Truncated LZ11 patch header".into());
    }
    let prefix = &patch[ppos..ppos + prefix_len];
    ppos += prefix_len;
    let flags = patch[ppos];
    let ext_header = (flags & 1) != 0;
    let min_dist = if (flags & 2) != 0 { 2 } else { 1 };
    let far = flags & 4 != 0;
    ppos += 1;
    let tail_len = u32::from_le_bytes(patch[ppos..ppos + 4].try_into().unwrap()) as usize;
    ppos += 4;
    if tail_len > 65536 || ppos + tail_len > patch.len() {
        return Err("Truncated LZ11 patch tail".into());
    }
    let tail = &patch[ppos..ppos + tail_len];
    ppos += tail_len;

    let mut tokens = Vec::with_capacity(raw.len() / 2);
    let mut rpos = 0usize;
    let mut next_override = if ppos < patch.len() {
        Some(read_varint(patch, &mut ppos)?)
    } else {
        None
    };

    while rpos < raw.len() {
        let pred = matcher.predict_token(raw, rpos, min_dist, far);
        let tok = if let Some(0) = next_override {
            if ppos >= patch.len() {
                return Err("Truncated LZ11 override tag".into());
            }
            let tag = patch[ppos];
            ppos += 1;
            let ov = match tag {
                0 => Lz11Token::Literal,
                1 => {
                    if ppos + 2 > patch.len() {
                        return Err("Truncated LZ11 form0 override".into());
                    }
                    let d = (patch[ppos] as u16) | (((patch[ppos + 1] & 0x0F) as u16) << 8);
                    let l = ((patch[ppos + 1] >> 4) as u32) + 3;
                    ppos += 2;
                    Lz11Token::Match(d + 1, l, 0)
                }
                2 => {
                    if ppos + 3 > patch.len() {
                        return Err("Truncated LZ11 form1 override".into());
                    }
                    let d = (patch[ppos] as u16) | (((patch[ppos + 1] & 0x0F) as u16) << 8);
                    let l = (patch[ppos + 2] as u32) + 0x11;
                    ppos += 3;
                    Lz11Token::Match(d + 1, l, 1)
                }
                3 => {
                    if ppos + 4 > patch.len() {
                        return Err("Truncated LZ11 form2 override".into());
                    }
                    let d = (patch[ppos] as u16) | (((patch[ppos + 1] & 0x0F) as u16) << 8);
                    let l = u16::from_le_bytes([patch[ppos + 2], patch[ppos + 3]]) as u32 + 0x111;
                    ppos += 4;
                    Lz11Token::Match(d + 1, l, 2)
                }
                _ => return Err(format!("Unknown LZ11 override tag {tag}")),
            };
            next_override = if ppos < patch.len() {
                Some(read_varint(patch, &mut ppos)?)
            } else {
                None
            };
            ov
        } else {
            if let Some(ref mut rem) = next_override {
                *rem -= 1;
            }
            pred
        };

        let step = match tok {
            Lz11Token::Literal => 1,
            Lz11Token::Match(_, l, _) => l as usize,
        };
        if rpos + step > raw.len() {
            return Err("LZ11 token exceeds raw length".into());
        }
        for k in 0..step {
            matcher.insert(raw, rpos + k);
        }
        tokens.push(tok);
        rpos += step;
    }

    encode_lz11_from_tokens(prefix, ext_header, raw, &tokens, tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cprs_and_raw_lz11_bit_exact_roundtrip() {
        for far in [false, true] {
            roundtrip(far);
        }
    }

    fn roundtrip(far: bool) {
        let mut raw = Vec::new();
        for i in 0..512u32 {
            raw.extend_from_slice(b"darc_SEGA_3DS_Model_Block_012345");
            raw.extend_from_slice(&i.to_le_bytes());
            raw.extend_from_slice(&[0u8; 28]);
        }
        // Build a synthetic CPRS + LZ11 stream using our matcher + deliberate mismatches
        let mut m = Lz11Matcher::new();
        let mut tokens = Vec::new();
        let mut rpos = 0;
        let mut step_num = 0usize;
        while rpos < raw.len() {
            let mut tok = m.predict_token(&raw, rpos, 2, far);
            // Inject deliberate non-canonical override every 23 tokens
            if step_num % 23 == 7 {
                tok = Lz11Token::Literal;
            }
            let step = match tok {
                Lz11Token::Literal => 1,
                Lz11Token::Match(_, l, _) => l as usize,
            };
            for k in 0..step {
                m.insert(&raw, rpos + k);
            }
            tokens.push(tok);
            rpos += step;
            step_num += 1;
        }
        let mut prefix = vec![0u8; 16];
        prefix[..4].copy_from_slice(CPRS_MAGIC);
        prefix[4..8].copy_from_slice(&(raw.len() as u32).to_le_bytes());
        let tail = vec![0x00, 0x00, 0x00];
        let encoded = encode_lz11_from_tokens(&prefix, false, &raw, &tokens, &tail).unwrap();
        assert!(looks_like_lz11(&encoded, encoded.len()));

        let parsed = parse_lz11(&encoded).expect("parse_lz11 failed");
        assert_eq!(parsed.raw, raw);
        let patch = encode_patch_with(&mut m, &parsed);
        assert!(
            patch.len() < encoded.len() / 4 && patch[1 + prefix.len()] >> 2 == u8::from(far),
            "patch too large: {}",
            patch.len()
        );
        let rebuilt = reconstruct_from_patch_with(&mut m, &parsed.raw, &patch).unwrap();
        assert_eq!(
            rebuilt, encoded,
            "CPRS+LZ11 roundtrip must be 100% bit-exact!"
        );
    }
}
