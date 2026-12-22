//! Reversible GameCube asset pre-transforms (pure integer, bit-exact).
//!
//! GameCube assets have strong multi-byte alignment structure:
//! - PowerPC 32-bit Big-Endian code (handled via `ppc_filter`)
//! - 32-bit Big-Endian floats / RGBA8 pixels / 32-bit pointer tables -> 4-byte lane transpose + delta
//! - 16-bit Big-Endian PCM audio / RGB5A3 textures / mesh indices -> 2-byte lane transpose + delta

use crate::lz_hybrid::{decode_lz_hybrid, try_encode_lz_hybrid_with, LzWorkspace};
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

#[inline(always)]
fn score_pair(b: u8, prev: u8) -> u64 {
    let mut s = if b == 0 { 3u64 } else { 0u64 };
    let d = b.wrapping_sub(prev) as i8;
    if d == 0 {
        s += 4;
    } else if (-2..=2).contains(&d) {
        s += 2;
    } else if (-8..=8).contains(&d) {
        s += 1;
    }
    s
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
        score += score_pair(data[i], data[i - 1]);
        i += step;
    }
    score
}

/// Zero-allocation in-place smoothness score for `encode_stride_split(data, stride)`.
fn smoothness_score_stride_split(data: &[u8], stride: usize) -> u64 {
    let n = data.len();
    if n < stride * 2 {
        return 0;
    }
    let full = (n / stride) * stride;
    let count = full / stride;
    let step = (n / 32768).max(1);
    let mut score = 0u64;
    let mut idx = step;
    while idx < full {
        let lane = idx / count;
        let pos = idx - lane * count;
        let b = data[pos * stride + lane];
        let prev = if pos > 0 {
            data[(pos - 1) * stride + lane]
        } else {
            data[(count - 1) * stride + (lane - 1)]
        };
        score += score_pair(b, prev);
        idx += step;
    }
    score
}

/// Zero-allocation in-place smoothness score for `encode_stride_delta(data, stride)`.
fn smoothness_score_stride_delta(data: &[u8], stride: usize) -> u64 {
    let n = data.len();
    if n < stride * 2 {
        return 0;
    }
    let full = (n / stride) * stride;
    let count = full / stride;
    let step = (n / 32768).max(1);
    let mut score = 0u64;
    let mut idx = step;
    while idx < full {
        let lane = idx / count;
        let pos = idx - lane * count;
        let cur_delta = if pos > 0 {
            data[pos * stride + lane].wrapping_sub(data[(pos - 1) * stride + lane])
        } else {
            data[lane]
        };
        let prev_delta = if pos > 1 {
            data[(pos - 1) * stride + lane].wrapping_sub(data[(pos - 2) * stride + lane])
        } else if pos == 1 {
            data[lane]
        } else {
            let pl = lane - 1;
            data[(count - 1) * stride + pl].wrapping_sub(data[(count - 2) * stride + pl])
        };
        score += score_pair(cur_delta, prev_delta);
        idx += step;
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

// ARM A32 B/BL uses a signed 24-bit displacement in words. Modular
// addition preserves the opcode and is reversible even for false positives.
fn arm(data: &mut [u8], inverse: bool) {
    for (i, w) in data.chunks_exact_mut(4).enumerate() {
        if w[3] == 0xea || w[3] == 0xeb {
            let x = u32::from_le_bytes(w[..].try_into().unwrap());
            let pc = i as u32 + 2;
            let y = if inverse {
                x.wrapping_sub(pc)
            } else {
                x.wrapping_add(pc)
            };
            w[..3].copy_from_slice(&y.to_le_bytes()[..3]);
        }
    }
}

// ARM64 (AArch64) BL uses opcode 0b100101 (top 6 bits = 0x94..=0x97) with a 26-bit
// signed word displacement. Preserving the top 6 bits makes it 100% bijective.
fn arm64_bl(data: &mut [u8], inverse: bool) {
    for (i, w) in data.chunks_exact_mut(4).enumerate() {
        if (w[3] & 0xFC) == 0x94 {
            let x = u32::from_le_bytes(w[..].try_into().unwrap());
            let disp = x & 0x03FF_FFFF;
            let pc = i as u32;
            let y = if inverse {
                disp.wrapping_sub(pc)
            } else {
                disp.wrapping_add(pc)
            } & 0x03FF_FFFF;
            let out = (x & 0xFC00_0000) | y;
            w.copy_from_slice(&out.to_le_bytes());
        }
    }
}

// x86/x64 relative CALL (0xE8) / JMP (0xE9) filter (4-byte-stride safe? No, x86 is variable-length,
// so we use a strictly bijective two-pass-free rule: only transform when byte `i` is 0xE8/0xE9,
// byte `i+4` is 0x00/0xFF, AND none of the 3 bytes before `i` is 0xE8/0xE9, AND we only modify
// bytes `i+1..i+3` while ensuring neither old nor new bytes in `i+1..i+3` are 0xE8/0xE9 — wait:
// simpler and 100% bijective: use exact XZ/7-Zip `prev_mask` state machine!).
#[inline(always)]
fn x86_test_ms_byte(b: u8) -> bool {
    b == 0x00 || b == 0xFF
}

fn x86_bcj(data: &mut [u8], inverse: bool) {
    const MASK_TO_ALLOWED: [bool; 8] = [true, true, true, false, true, false, false, false];
    const MASK_TO_BIT_NUM: [u8; 8] = [0, 1, 2, 2, 3, 3, 3, 3];
    let n = data.len();
    if n < 5 {
        return;
    }
    let limit = n - 4;
    let mut prev_pos: isize = -1;
    let mut prev_mask: u32 = 0;
    let mut i = 0usize;
    while i < limit {
        if data[i] != 0xE8 && data[i] != 0xE9 {
            i += 1;
            continue;
        }
        let d = (i as isize) - prev_pos;
        prev_pos = i as isize;
        if d > 3 {
            prev_mask = 0;
        } else {
            prev_mask = (prev_mask << (d as u32 - 1)) & 7;
            if prev_mask != 0 {
                let b = data[i + 4 - MASK_TO_BIT_NUM[prev_mask as usize] as usize];
                if !MASK_TO_ALLOWED[prev_mask as usize] || x86_test_ms_byte(b) {
                    prev_mask = (prev_mask << 1) | 1;
                    i += 1;
                    continue;
                }
            }
        }
        if x86_test_ms_byte(data[i + 4]) {
            let mut src = (data[i + 1] as u32)
                | ((data[i + 2] as u32) << 8)
                | ((data[i + 3] as u32) << 16)
                | ((data[i + 4] as u32) << 24);
            let mut dest;
            loop {
                dest = if inverse {
                    src.wrapping_sub((i + 5) as u32)
                } else {
                    src.wrapping_add((i + 5) as u32)
                };
                if prev_mask == 0 {
                    break;
                }
                let index = MASK_TO_BIT_NUM[prev_mask as usize] * 8;
                let b = ((dest >> (24 - index)) & 0xFF) as u8;
                if !x86_test_ms_byte(b) {
                    break;
                }
                src = dest ^ ((1u32 << (32 - index)).wrapping_sub(1));
            }
            data[i + 1] = (dest & 0xFF) as u8;
            data[i + 2] = ((dest >> 8) & 0xFF) as u8;
            data[i + 3] = ((dest >> 16) & 0xFF) as u8;
            data[i + 4] = if ((dest >> 24) & 1) != 0 { 0xFF } else { 0x00 };
            i += 5;
            prev_mask = 0;
        } else {
            prev_mask = (prev_mask << 1) | 1;
            i += 1;
        }
    }
}

fn looks_like_arm32(chunk: &[u8]) -> bool {
    chunk.len() >= 1024
        && chunk
            .chunks_exact(4)
            .filter(|w| matches!(w[3], 0xEA | 0xEB))
            .count()
            * 128
            > chunk.len()
}

fn looks_like_arm64(chunk: &[u8]) -> bool {
    if chunk.len() < 1024 {
        return false;
    }
    let mut bl = 0usize;
    let mut ret_or_adrp = 0usize;
    for w in chunk.chunks_exact(4) {
        if (w[3] & 0xFC) == 0x94 {
            bl += 1;
        } else if w == [0xC0, 0x03, 0x5F, 0xD6] || (w[3] & 0x9F) == 0x90 {
            ret_or_adrp += 1;
        }
    }
    bl * 160 > chunk.len() && ret_or_adrp * 512 > chunk.len()
}

fn looks_like_x86(chunk: &[u8]) -> bool {
    if chunk.len() < 1024 {
        return false;
    }
    let sample = &chunk[..chunk.len().min(32768)];
    let mut calls = 0usize;
    let mut i = 0usize;
    while i + 5 <= sample.len() {
        if (sample[i] == 0xE8 || sample[i] == 0xE9)
            && (sample[i + 4] == 0x00 || sample[i + 4] == 0xFF)
        {
            calls += 1;
            i += 5;
        } else {
            i += 1;
        }
    }
    calls * 200 > sample.len()
}

/// Select only a branch filter (IDs 1 to 4). `NCM` v5 models strides itself, and delta or split
/// filters hide the byte order that its contexts rely on.
pub fn select_code_filter(chunk: &[u8], ctr: bool) -> (u8, Option<Vec<u8>>) {
    if chunk.len() < 512 {
        return (0, None);
    }
    if ctr && looks_like_arm32(chunk) {
        let mut buf = chunk.to_vec();
        arm(&mut buf, false);
        return (2, Some(buf));
    }
    if !ctr && looks_like_ppc_code(chunk) {
        let mut buf = chunk.to_vec();
        encode_ppc_branches(&mut buf);
        return (1, Some(buf));
    }
    if !ctr && looks_like_arm32(chunk) {
        let mut buf = chunk.to_vec();
        arm(&mut buf, false);
        return (2, Some(buf));
    }
    if looks_like_arm64(chunk) {
        let mut buf = chunk.to_vec();
        arm64_bl(&mut buf, false);
        return (3, Some(buf));
    }
    if !ctr && looks_like_x86(chunk) {
        let mut buf = chunk.to_vec();
        x86_bcj(&mut buf, false);
        return (4, Some(buf));
    }
    (0, None)
}

/// Select a universal pre-filter for `LzRange` (Record 10) across any CPU arch or game asset.
/// Filter IDs: 0=None, 1=PPC, 2=ARM32, 3=ARM64, 4=x86 BCJ, 5=Stride4-Delta, 6=Stride2-Delta, 7=Stride4-Split, 8=Stride8-Split.
pub fn select_lzrange_filter(chunk: &[u8], ctr: bool) -> (u8, Option<Vec<u8>>) {
    if chunk.len() < 512 {
        return (0, None);
    }
    let code = select_code_filter(chunk, ctr);
    if code.0 != 0 {
        return code;
    }
    // Check structured numeric/texture/PCM stride only when strongly smoother than raw
    // (LZ already handles repeated structs well, so require a strong +45% smoothness win).
    let raw_score = smoothness_score(chunk);
    let s4_d = smoothness_score_stride_delta(chunk, 4);
    let s2_d = smoothness_score_stride_delta(chunk, 2);
    let s4_s = smoothness_score_stride_split(chunk, 4);
    let s8_s = smoothness_score_stride_split(chunk, 8);
    let best = s4_d.max(s2_d).max(s4_s).max(s8_s);
    if best * 100 > raw_score * 145 + 6000 {
        if s4_d == best {
            return (5, Some(encode_stride_delta(chunk, 4)));
        } else if s2_d == best {
            return (6, Some(encode_stride_delta(chunk, 2)));
        } else if s4_s == best {
            return (7, Some(encode_stride_split(chunk, 4)));
        } else {
            return (8, Some(encode_stride_split(chunk, 8)));
        }
    }
    (0, None)
}

/// Apply a specific Record 10 / Record 19 / Record 20 universal pre-filter by ID.
pub fn apply_lzrange_filter(filter_id: u8, data: &[u8]) -> Result<Vec<u8>, String> {
    match filter_id {
        0 => Ok(data.to_vec()),
        1 => {
            let mut out = data.to_vec();
            encode_ppc_branches(&mut out);
            Ok(out)
        }
        2 => {
            let mut out = data.to_vec();
            arm(&mut out, false);
            Ok(out)
        }
        3 => {
            let mut out = data.to_vec();
            arm64_bl(&mut out, false);
            Ok(out)
        }
        4 => {
            let mut out = data.to_vec();
            x86_bcj(&mut out, false);
            Ok(out)
        }
        5 => Ok(encode_stride_delta(data, 4)),
        6 => Ok(encode_stride_delta(data, 2)),
        7 => Ok(encode_stride_split(data, 4)),
        8 => Ok(encode_stride_split(data, 8)),
        9 => Ok(encode_stride_split(data, 16)),
        10 => Ok(halves(data, false)),
        _ => Err(format!("Unknown LzRange filter id: {filter_id}")),
    }
}

/// Reverse a Record 10 (`LzRange`) universal pre-filter.
pub fn revert_lzrange_filter(filter_id: u8, mut data: Vec<u8>) -> Result<Vec<u8>, String> {
    match filter_id {
        0 => Ok(data),
        1 => {
            decode_ppc_branches(&mut data);
            Ok(data)
        }
        2 => {
            arm(&mut data, true);
            Ok(data)
        }
        3 => {
            arm64_bl(&mut data, true);
            Ok(data)
        }
        4 => {
            x86_bcj(&mut data, true);
            Ok(data)
        }
        5 => Ok(decode_stride_delta(&data, 4)),
        6 => Ok(decode_stride_delta(&data, 2)),
        7 => Ok(decode_stride_split(&data, 4)),
        8 => Ok(decode_stride_split(&data, 8)),
        9 => Ok(decode_stride_split(&data, 16)),
        10 => Ok(halves(&data, true)),
        _ => Err(format!("Unknown LzRange filter id: {filter_id}")),
    }
}

#[test]
fn arm_arm64_x86_roundtrip() {
    let mut x = [255, 255, 255, 235, 0, 0, 0, 234, 1, 2, 3];
    let orig = x;
    arm(&mut x, false);
    assert_ne!(orig, x);
    arm(&mut x, true);
    assert_eq!(orig, x);

    let mut a64 = [
        0x10, 0x00, 0x00, 0x94, 0xFF, 0xFF, 0xFF, 0x97, 0xC0, 0x03, 0x5F, 0xD6,
    ];
    let orig64 = a64;
    arm64_bl(&mut a64, false);
    assert_ne!(orig64, a64);
    arm64_bl(&mut a64, true);
    assert_eq!(orig64, a64);

    let mut x86 = [
        0x90, 0xE8, 0xFC, 0xFF, 0xFF, 0xFF, 0xE9, 0x10, 0x00, 0x00, 0x00, 0xC3,
    ];
    let orig86 = x86;
    x86_bcj(&mut x86, false);
    assert_ne!(orig86, x86);
    x86_bcj(&mut x86, true);
    assert_eq!(orig86, x86);

    // Adversarial fuzz of x86_bcj on dense 0xE8/0xE9/0x00/0xFF soup (must be 100% bijective!)
    let alphabet = [0xE8u8, 0xE9, 0x00, 0xFF, 0x01, 0xFE, 0x90, 0x55];
    let mut seed = 0xDEAD_BEEF_1234_5678u64;
    let mut fuzz = vec![0u8; 65536];
    for b in &mut fuzz {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = alphabet[((seed >> 61) & 7) as usize];
    }
    let orig_fuzz = fuzz.clone();
    x86_bcj(&mut fuzz, false);
    x86_bcj(&mut fuzz, true);
    assert_eq!(fuzz, orig_fuzz, "x86_bcj adversarial fuzz roundtrip failed");
}

/// Automatically select and apply the best reversible transform for a chunk.
pub fn apply_best_transform(chunk: &[u8], ctr: bool) -> (u8, Vec<u8>) {
    apply_best_transform_with(&mut LzWorkspace::default(), chunk, ctr)
}

/// Zero-allocation stride scoring + reusable LZ workspace variant of `apply_best_transform`.
pub fn apply_best_transform_with(ws: &mut LzWorkspace, chunk: &[u8], ctr: bool) -> (u8, Vec<u8>) {
    if chunk.len() < 256 {
        return (TRANSFORM_NONE, chunk.to_vec());
    }

    // 1. Executable branch filters take priority (keep 4-byte alignment intact!)
    if ctr
        && chunk
            .chunks_exact(4)
            .filter(|w| matches!(w[3], 0xea | 0xeb))
            .count()
            * 128
            > chunk.len()
    {
        let mut buf = chunk.to_vec();
        arm(&mut buf, false);
        return (7, buf);
    }
    if !ctr && looks_like_ppc_code(chunk) {
        let mut buf = chunk.to_vec();
        encode_ppc_branches(&mut buf);
        if let Some(lz) = try_encode_lz_hybrid_with(ws, &buf) {
            return (TRANSFORM_PPC_LZ, lz);
        }
        return (TRANSFORM_PPC, buf);
    }

    // 2. Fast LZ77-Hybrid pre-transform: activate on strongly repetitive non-PPC chunks
    if let Some(lz) = try_encode_lz_hybrid_with(ws, chunk) {
        return (TRANSFORM_LZ_HYBRID, lz);
    }

    // 3. Zero-allocation in-place stride scoring; only allocate & transform the single winner!
    let raw_score = smoothness_score(chunk);
    let s4_score = smoothness_score_stride_delta(chunk, 4);
    let s2_score = smoothness_score_stride_delta(chunk, 2);
    let s8_score = smoothness_score_stride_split(chunk, 8);

    let best_score = s4_score.max(s2_score).max(s8_score);
    if ctr {
        // ETC1A4 blocks contain 16 bytes.
        let s16_score = smoothness_score_stride_split(chunk, 16);
        if s16_score > best_score && s16_score * 4 > raw_score * 5 + 2000 {
            return (8, encode_stride_split(chunk, 16));
        }
    }
    if best_score * 4 > raw_score * 5 + 2000 {
        if s8_score == best_score {
            (TRANSFORM_STRIDE8_SPLIT, encode_stride_split(chunk, 8))
        } else if s4_score == best_score {
            (TRANSFORM_STRIDE4_DELTA, encode_stride_delta(chunk, 4))
        } else {
            (TRANSFORM_STRIDE2_DELTA, encode_stride_delta(chunk, 2))
        }
    } else {
        (TRANSFORM_NONE, chunk.to_vec())
    }
}

/// Reverse a transform applied by `apply_best_transform`.
pub fn revert_transform(transform_id: u8, mut data: Vec<u8>) -> Result<Vec<u8>, String> {
    match transform_id {
        7 => {
            arm(&mut data, true);
            Ok(data)
        }
        8 => Ok(decode_stride_split(&data, 16)),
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

// Subfile hints only, never used to reconstruct bytes. Mark pages that
// intersect an aligned RARC, darc, NUTC or CGFX texture payload.
pub fn hints(x: &[u8]) -> Vec<u8> {
    let mut pages = vec![0u8; x.len().div_ceil(4096)];
    let mut marked = [0usize; 3];
    for (i, sig) in x.chunks_exact(4).enumerate() {
        let at = i * 4;
        let Some(h) = x.get(at..at + 16) else { break };
        let (tag, size) = match sig {
            b"RARC" => (1, u32::from_be_bytes(h[4..8].try_into().unwrap())),
            b"darc" if h[4..6] == [255, 254] => {
                (1, u32::from_le_bytes(h[12..16].try_into().unwrap()))
            }
            b"IMAG" => (2, u32::from_le_bytes(h[4..8].try_into().unwrap())),
            b"NUTC" => (2, 65536),
            _ => continue,
        };
        if !(256..=16 << 20).contains(&size) {
            continue;
        }
        let end = (at + size as usize).min(x.len());
        // Ordered signatures allow each page to be visited at most once per class.
        let stop = end.div_ceil(4096);
        let first = (at / 4096).max(marked[tag as usize]);
        if first >= stop {
            continue;
        }
        marked[tag as usize] = stop;
        for p in &mut pages[first..stop] {
            *p = (*p).max(tag)
        }
    }
    pages
}
// Separate adjacent 8-byte subblocks (e.g. opacity and colour), preserving tail bytes.
pub fn halves(x: &[u8], inverse: bool) -> Vec<u8> {
    let mut y = x.to_vec();
    let count = x.len() / 16;
    for i in 0..count {
        for lane in 0..2 {
            let a = 16 * i + 8 * lane;
            let b = 8 * (lane * count + i);
            let (src, dst) = if inverse { (b, a) } else { (a, b) };
            y[dst..dst + 8].copy_from_slice(&x[src..src + 8]);
        }
    }
    y
}
#[test]
fn internal_filters() {
    let mut x: Vec<u8> = (0..1037).map(|i| (i * 7) as u8).collect();
    for n in 0..=x.len() {
        let a = &x[..n];
        assert_eq!(
            revert_lzrange_filter(9, encode_stride_split(a, 16)).unwrap(),
            a
        );

        assert_eq!(revert_lzrange_filter(10, halves(a, false)).unwrap(), a);
    }
    x[..4].copy_from_slice(b"RARC");
    x[4..8].copy_from_slice(&1024u32.to_be_bytes());
    assert_eq!(hints(&x), vec![1]);
    x[16..20].copy_from_slice(b"IMAG");
    x[20..24].copy_from_slice(&1024u32.to_le_bytes());
    assert_eq!(hints(&x), vec![2]);
}
