//! Reversible GameCube asset pre-transforms (pure integer, bit-exact).
//!
//! GameCube assets have strong multi-byte alignment structure:
//! - PowerPC 32-bit Big-Endian code (handled via `ppc_filter`)
//! - 32-bit Big-Endian floats / RGBA8 pixels / 32-bit pointer tables -> 4-byte lane transpose + delta
//! - 16-bit Big-Endian PCM audio / RGB5A3 textures / mesh indices -> 2-byte lane transpose + delta

use crate::lz_hybrid::{decode_lz_hybrid, try_encode_lz_hybrid};
use crate::ppc_filter::{decode_ppc_branches, encode_ppc_branches, looks_like_ppc_code};

pub const TRANSFORM_NONE: u8 = 0;
pub const TRANSFORM_PPC: u8 = 1;
pub const TRANSFORM_STRIDE4_DELTA: u8 = 2;
pub const TRANSFORM_STRIDE2_DELTA: u8 = 3;
pub const TRANSFORM_STRIDE8_SPLIT: u8 = 4;
pub const TRANSFORM_LZ_HYBRID: u8 = 5;
pub const TRANSFORM_PPC_LZ: u8 = 6;

/// Transpose into `stride` byte planes (no delta — ideal for GameCube 8-byte CMPR textures
/// and 8-byte DSP ADPCM audio frames where byte 0 is header and bytes 1..7 are nibbles).
pub fn encode_stride_split(data: &[u8], stride: usize) -> Vec<u8> {
    let n = data.len();
    let full = (n / stride) * stride;
    let count = full / stride;
    let mut out = vec![0u8; n];

    for lane in 0..stride {
        let base = lane * count;
        for i in 0..count {
            out[base + i] = data[i * stride + lane];
        }
    }
    out[full..].copy_from_slice(&data[full..]);
    out
}

/// Exact inverse of `encode_stride_split`.
pub fn decode_stride_split(data: &[u8], stride: usize) -> Vec<u8> {
    let n = data.len();
    let full = (n / stride) * stride;
    let count = full / stride;
    let mut out = vec![0u8; n];

    for lane in 0..stride {
        let base = lane * count;
        for i in 0..count {
            out[i * stride + lane] = data[base + i];
        }
    }
    out[full..].copy_from_slice(&data[full..]);
    out
}

/// Transpose into `stride` byte planes and apply wrapping delta encoding within each plane.
pub fn encode_stride_delta(data: &[u8], stride: usize) -> Vec<u8> {
    let n = data.len();
    let full = (n / stride) * stride;
    let count = full / stride;
    let mut out = vec![0u8; n];

    for lane in 0..stride {
        let mut prev = 0u8;
        let base = lane * count;
        for i in 0..count {
            let cur = data[i * stride + lane];
            out[base + i] = cur.wrapping_sub(prev);
            prev = cur;
        }
    }
    // Copy any trailing bytes (< stride) untouched
    out[full..].copy_from_slice(&data[full..]);
    out
}

/// Exact inverse of `encode_stride_delta`.
pub fn decode_stride_delta(data: &[u8], stride: usize) -> Vec<u8> {
    let n = data.len();
    let full = (n / stride) * stride;
    let count = full / stride;
    let mut out = vec![0u8; n];

    for lane in 0..stride {
        let mut acc = 0u8;
        let base = lane * count;
        for i in 0..count {
            acc = acc.wrapping_add(data[base + i]);
            out[i * stride + lane] = acc;
        }
    }
    out[full..].copy_from_slice(&data[full..]);
    out
}

/// Fast pure-integer compressibility proxy: counts how many adjacent bytes are identical
/// or have tiny deltas (`|d| <= 2`), plus zero-byte density. Higher score = more structured.
fn smoothness_score(data: &[u8]) -> u64 {
    if data.len() < 2 {
        return 0;
    }
    // Sample up to 32 KiB for speed
    let step = (data.len() / 32768).max(1);
    let mut score = 0u64;
    let mut i = step;
    while i < data.len() {
        let b = data[i];
        let prev = data[i - 1];
        if b == 0 {
            score += 3;
        }
        let d = b.wrapping_sub(prev) as i8;
        if d == 0 {
            score += 4;
        } else if (-2..=2).contains(&d) {
            score += 2;
        } else if (-8..=8).contains(&d) {
            score += 1;
        }
        i += step;
    }
    score
}

/// Compile-time pure-integer `log2(x)` in Q8 (`256 = 1.0`) for `x in 1..=32768`.
/// Computed strictly via integer bit-width + mantissa approximation (zero floats).
#[inline(always)]
fn log2_q8(x: u32) -> u32 {
    if x <= 1 {
        return 0;
    }
    let msb = 31 - x.leading_zeros(); // integer part of log2(x)
    // Top 8 fractional bits after leading 1 (linear interp of log2(1+f) in [0, 1))
    let frac = if msb >= 8 {
        (x >> (msb - 8)) & 0xFF
    } else {
        (x << (8 - msb)) & 0xFF
    };
    // Concave correction: log2(1 + f) ~= f + f*(1-f)/3 in Q8
    let corr = (frac * (256 - frac)) / 768;
    (msb << 8) + frac + corr
}

/// Fast pure-integer Order-0 Shannon entropy in Q8 bits/byte (`2048 = 8.00 bits/byte`)
/// plus 4-byte LZ match hit count over a 16 KiB probe window.
pub fn chunk_entropy_and_matches(chunk: &[u8]) -> (u32, usize) {
    let sample_len = chunk.len().min(32_768);
    if sample_len == 0 {
        return (0, 0);
    }
    let stride = (chunk.len() / sample_len).max(1);
    let mut hist = [0u32; 256];
    let mut idx = 0usize;
    for _ in 0..sample_len {
        hist[chunk[idx] as usize] += 1;
        idx += stride;
    }

    let n = sample_len as u64;
    let log_n = log2_q8(sample_len as u32) as u64;
    let mut sum_c_log_c: u64 = 0;
    for &c in &hist {
        if c > 0 {
            sum_c_log_c += (c as u64) * (log2_q8(c) as u64);
        }
    }
    // H0_q8 = log2(N) - (sum c*log2(c)) / N
    let h0_q8 = log_n.saturating_sub(sum_c_log_c / n) as u32;

    // 4-byte LZ match probe over 16 KiB
    let probe_len = chunk.len().min(16_384);
    let mut ht = [0u32; 4096];
    let mut hits = 0usize;
    for i in 0..probe_len.saturating_sub(4) {
        let w = u32::from_le_bytes([chunk[i], chunk[i + 1], chunk[i + 2], chunk[i + 3]]);
        let h = ((w.wrapping_mul(0x9E37_79B1)) >> 20) as usize;
        let prev = ht[h] as usize;
        if prev > 0 && prev <= i && i - prev < 16_384 {
            let p = prev - 1;
            if chunk[p..p + 4] == chunk[i..i + 4] {
                hits += 1;
            }
        }
        ht[h] = (i + 1) as u32;
    }

    (h0_q8, hits)
}

/// Fast pure-integer incompressibility pre-check (runs at > 4 GB/s).
/// Detects already-compressed high-entropy streams (such as GameCube `.thp` MJPEG video
/// and high-entropy DSP ADPCM audio) so the byte-level neural compressor does not waste CPU time.
pub fn is_incompressible_fast(chunk: &[u8]) -> bool {
    if chunk.len() < 16_384 || looks_like_ppc_code(chunk) {
        return false;
    }
    let (h0_q8, hits) = chunk_entropy_and_matches(chunk);
    // >= 7.80 bits/byte (1997) with < 25% matches, OR >= 7.65 bits/byte (1958) with < 15% matches:
    // catches MJPEG `.thp` frames even when repeated 600-byte JPEG headers create local matches.
    (h0_q8 >= 1997 && hits < 4000) || (h0_q8 >= 1958 && hits < 2400)
}

/// Automatically select and apply the best reversible GameCube transform for a chunk.
pub fn apply_best_transform(chunk: &[u8]) -> (u8, Vec<u8>) {
    if chunk.len() < 256 {
        return (TRANSFORM_NONE, chunk.to_vec());
    }

    // 1. PowerPC code detection takes priority (keep 4-byte alignment intact for 32-head neural model!)
    if looks_like_ppc_code(chunk) {
        let mut buf = chunk.to_vec();
        encode_ppc_branches(&mut buf);
        return (TRANSFORM_PPC, buf);
    }

    // 2. Fast LZ77-Hybrid pre-transform: activate only on strongly repetitive non-PPC chunks
    //    (>= 42% pre-shrink, e.g. THP skeletons, ASCII maps, sparse tables) -> 3x-15x faster + smaller!
    if let Some(lz) = try_encode_lz_hybrid(chunk) {
        return (TRANSFORM_LZ_HYBRID, lz);
    }

    // 3. Compare raw vs stride-4 delta vs stride-2 delta vs stride-8 split (CMPR / DSP ADPCM)
    let raw_score = smoothness_score(chunk);
    let s4 = encode_stride_delta(chunk, 4);
    let s4_score = smoothness_score(&s4);
    let s2 = encode_stride_delta(chunk, 2);
    let s2_score = smoothness_score(&s2);
    let s8 = encode_stride_split(chunk, 8);
    let s8_score = smoothness_score(&s8);

    let best_score = s4_score.max(s2_score).max(s8_score);
    if best_score * 4 > raw_score * 5 + 2000 {
        if s8_score == best_score {
            (TRANSFORM_STRIDE8_SPLIT, s8)
        } else if s4_score == best_score {
            (TRANSFORM_STRIDE4_DELTA, s4)
        } else {
            (TRANSFORM_STRIDE2_DELTA, s2)
        }
    } else {
        (TRANSFORM_NONE, chunk.to_vec())
    }
}

/// Reverse a transform applied by `apply_best_transform`.
pub fn revert_transform(transform_id: u8, mut data: Vec<u8>) -> Result<Vec<u8>, String> {
    match transform_id {
        TRANSFORM_NONE => Ok(data),
        TRANSFORM_PPC => {
            decode_ppc_branches(&mut data);
            Ok(data)
        }
        TRANSFORM_STRIDE4_DELTA => Ok(decode_stride_delta(&data, 4)),
        TRANSFORM_STRIDE2_DELTA => Ok(decode_stride_delta(&data, 2)),
        TRANSFORM_STRIDE8_SPLIT => Ok(decode_stride_split(&data, 8)),
        TRANSFORM_LZ_HYBRID => decode_lz_hybrid(&data),
        TRANSFORM_PPC_LZ => {
            let mut decoded = decode_lz_hybrid(&data)?;
            decode_ppc_branches(&mut decoded);
            Ok(decoded)
        }
        _ => Err(format!("Unknown asset transform id: {transform_id}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_delta_roundtrip() {
        let mut orig = Vec::with_capacity(4099); // non-multiple of 4 and 2
        for i in 0..4099usize {
            orig.push(((i * 37 + 13) ^ (i >> 3)) as u8);
        }
        for &stride in &[2usize, 4usize] {
            let enc = encode_stride_delta(&orig, stride);
            let dec = decode_stride_delta(&enc, stride);
            assert_eq!(dec, orig, "stride-{stride} delta roundtrip failed");
        }
    }

    #[test]
    fn probe_sunshine_entropy_gate() {
        let path = "testdata/sunshine.iso";
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let hdr = crate::gc_disc::parse_header(&data).unwrap();
        let files = crate::gc_disc::parse_fst(&data, &hdr).unwrap();
        let mut thp_total = 0usize;
        let mut thp_skipped = 0usize;
        let mut thp_h0_min = u32::MAX;
        let mut thp_hits_max = 0usize;
        let mut aw_total = 0usize;
        let mut aw_skipped = 0usize;

        for f in &files {
            if f.offset + f.size > data.len() {
                continue;
            }
            let slice = &data[f.offset..f.offset + f.size];
            if f.path.ends_with(".thp") {
                for ch in slice.chunks(256 * 1024) {
                    if ch.len() < 16384 {
                        continue;
                    }
                    thp_total += 1;
                    let (h0, hits) = chunk_entropy_and_matches(ch);
                    thp_h0_min = thp_h0_min.min(h0);
                    thp_hits_max = thp_hits_max.max(hits);
                    if is_incompressible_fast(ch) {
                        thp_skipped += 1;
                    }
                }
            } else if f.path.ends_with(".aw") {
                for ch in slice.chunks(256 * 1024) {
                    if ch.len() < 16384 {
                        continue;
                    }
                    aw_total += 1;
                    if is_incompressible_fast(ch) {
                        aw_skipped += 1;
                    }
                }
            }
        }
        println!(
            "THP chunks: {thp_skipped}/{thp_total} fast-skipped (min H0={:.2} b/B, max match4={thp_hits_max})",
            thp_h0_min as f64 / 256.0
        );
        println!("AW  chunks: {aw_skipped}/{aw_total} fast-skipped");
    }
}
