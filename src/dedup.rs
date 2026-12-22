//! From-scratch deterministic Content-Defined Chunking (FastCDC / Gear hash) deduplicator.
//!
//! GameCube discs frequently contain identical or near-identical assets at shifted byte
//! offsets (e.g. multi-language `.tgc` mini-discs, shared textures/models across levels).
//! Fixed-offset chunking misses shifted duplicates; Gear-hash CDC aligns chunk cuts to
//! data content so identical regions cut at the exact same boundaries regardless of offset.
//!
//! 100% pure integer, zero external crates, zero collision risk (full byte verification).

use std::collections::HashMap;

use crate::format::fnv1a_64;

const MIN_CHUNK: usize = 256;
const NORM_CHUNK: usize = 1024;
const MAX_CHUNK: usize = 4096;

/// Masks in the high bits of the 64-bit Gear fingerprint (`fp = (fp << 1) + GEAR[b]`):
/// high bits integrate ~52 bytes of history, giving uniform content-defined cuts even on
/// structured GameCube binary streams (finer ~1 KiB average catches small shared textures/models!).
const GEAR_MASK_S: u64 = 0xFFE0_0000_0000_0000; // 11 bits (p = 1/2048) between MIN and NORM
const GEAR_MASK_L: u64 = 0xFF80_0000_0000_0000; //  9 bits (p = 1/512)  between NORM and MAX

/// Compile-time deterministic 256-entry Gear hash table via SplitMix64 (pure integer).
const fn build_gear_table() -> [u64; 256] {
    let mut tbl = [0u64; 256];
    let mut state: u64 = 0x4743_4E43_2026_0001; // "GCNC" seed
    let mut i = 0usize;
    while i < 256 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        tbl[i] = z;
        i += 1;
    }
    tbl
}

pub(crate) static GEAR: [u64; 256] = build_gear_table();

/// Find the next content-defined chunk length inside `data`.
#[inline]
fn next_cdc_cut(data: &[u8]) -> usize {
    let len = data.len();
    if len <= MIN_CHUNK {
        return len;
    }
    let max_end = len.min(MAX_CHUNK);
    let norm_end = len.min(NORM_CHUNK);

    let mut fp: u64 = 0;
    let mut i = MIN_CHUNK;

    while i < norm_end {
        fp = (fp << 1).wrapping_add(GEAR[data[i] as usize]);
        if (fp & GEAR_MASK_S) == 0 {
            return i + 1;
        }
        i += 1;
    }

    while i < max_end {
        fp = (fp << 1).wrapping_add(GEAR[data[i] as usize]);
        if (fp & GEAR_MASK_L) == 0 {
            return i + 1;
        }
        i += 1;
    }

    max_end
}

/// Recipe entry for reconstructing the original stream from the deduplicated unique stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupOp {
    /// Emit the next `len` bytes from the unique stream (and register it as the next unique chunk ID).
    Unique(u32),
    /// Repeat previously emitted unique chunk `id`.
    Repeat(u32),
}

pub struct DedupResult {
    pub unique_stream: Vec<u8>,
    pub ops: Vec<DedupOp>,
}

/// Deterministic parallel FastCDC: cuts & hashes 16 MiB stripes across `threads` CPU cores,
/// then merges sequentially into the global dedup index (100% deterministic regardless of `threads`!).
pub fn deduplicate_parallel(data: &[u8], threads: usize) -> DedupResult {
    const STRIPE_SIZE: usize = 16 * 1024 * 1024;
    if data.len() < STRIPE_SIZE * 2 {
        return deduplicate(data);
    }

    let stripes: Vec<(usize, &[u8])> = data
        .chunks(STRIPE_SIZE)
        .enumerate()
        .map(|(i, s)| (i * STRIPE_SIZE, s))
        .collect();

    // Compute `(abs_offset, cut_len, fnv1a_hash)` for every chunk in parallel across stripes
    let stripe_cuts: Vec<Vec<(usize, usize, u64)>> =
        crate::format::parallel_map(stripes.len(), threads, |i| {
            let (base, slice) = stripes[i];
            let mut cuts = Vec::with_capacity(slice.len() / NORM_CHUNK + 8);
            let mut pos = 0usize;
            while pos < slice.len() {
                let cut = next_cdc_cut(&slice[pos..]);
                let h = fnv1a_64(&slice[pos..pos + cut]);
                cuts.push((base + pos, cut, h));
                pos += cut;
            }
            cuts
        });
    let mut unique_stream = Vec::with_capacity(data.len() / 2);
    let mut ops = Vec::with_capacity(data.len() / NORM_CHUNK + 16);
    let mut index: HashMap<(u64, u32), Vec<(u32, usize)>> = HashMap::new();
    let mut unique_chunks = 0u32;

    for cuts in stripe_cuts {
        for (abs_off, cut, hash) in cuts {
            let slice = &data[abs_off..abs_off + cut];
            let key = (hash, cut as u32);
            let mut matched_id: Option<u32> = None;
            if let Some(candidates) = index.get(&key) {
                for &(cid, off) in candidates {
                    if &unique_stream[off..off + cut] == slice {
                        matched_id = Some(cid);
                        break;
                    }
                }
            }
            if let Some(cid) = matched_id {
                ops.push(DedupOp::Repeat(cid));
            } else {
                let cid = unique_chunks;
                let off = unique_stream.len();
                unique_stream.extend_from_slice(slice);
                index.entry(key).or_default().push((cid, off));
                ops.push(DedupOp::Unique(cut as u32));
                unique_chunks += 1;
            }
        }
    }

    DedupResult { unique_stream, ops }
}

/// Deduplicate `data` using deterministic FastCDC with exact byte verification.
pub fn deduplicate(data: &[u8]) -> DedupResult {
    let mut unique_stream = Vec::with_capacity(data.len() / 2);
    let mut ops = Vec::with_capacity(data.len() / NORM_CHUNK + 16);

    // Map `(fnv1a_64, len)` -> list of `(unique_chunk_id, offset_in_unique_stream)`
    let mut index: HashMap<(u64, u32), Vec<(u32, usize)>> = HashMap::new();
    let mut unique_chunks = 0u32;

    let mut pos = 0usize;
    while pos < data.len() {
        let cut = next_cdc_cut(&data[pos..]);
        let slice = &data[pos..pos + cut];
        let hash = fnv1a_64(slice);
        let key = (hash, cut as u32);

        let mut matched_id: Option<u32> = None;
        if let Some(candidates) = index.get(&key) {
            for &(cid, off) in candidates {
                if &unique_stream[off..off + cut] == slice {
                    matched_id = Some(cid);
                    break;
                }
            }
        }

        if let Some(cid) = matched_id {
            ops.push(DedupOp::Repeat(cid));
        } else {
            let cid = unique_chunks;
            let off = unique_stream.len();
            unique_stream.extend_from_slice(slice);
            index.entry(key).or_default().push((cid, off));
            ops.push(DedupOp::Unique(cut as u32));
            unique_chunks += 1;
        }

        pos += cut;
    }

    DedupResult { unique_stream, ops }
}

/// Reconstruct the exact original byte stream from `unique_stream` and `ops`.
pub fn reconstruct(
    unique_stream: &[u8],
    ops: &[DedupOp],
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected_len);
    let mut chunk_spans: Vec<(usize, usize)> = Vec::new();
    let mut u_pos = 0usize;

    for &op in ops {
        match op {
            DedupOp::Unique(len) => {
                let len = len as usize;
                if u_pos + len > unique_stream.len() {
                    return Err("Dedup unique stream truncated".to_string());
                }
                chunk_spans.push((u_pos, len));
                out.extend_from_slice(&unique_stream[u_pos..u_pos + len]);
                u_pos += len;
            }
            DedupOp::Repeat(cid) => {
                let &(off, len) = chunk_spans
                    .get(cid as usize)
                    .ok_or_else(|| format!("Invalid dedup chunk reference: {cid}"))?;
                out.extend_from_slice(&unique_stream[off..off + len]);
            }
        }
    }

    if out.len() != expected_len {
        return Err(format!(
            "Dedup reconstructed length mismatch: expected {expected_len}, got {}",
            out.len()
        ));
    }
    Ok(out)
}

/// Serialize `ops` compactly (1 byte tag + varint-like u32 -> 4 bytes per op:
/// high bit 0 = Unique(len), high bit 1 = Repeat(id)).
pub fn serialize_ops(ops: &[DedupOp]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + ops.len() * 4);
    out.extend_from_slice(&(ops.len() as u32).to_le_bytes());
    for &op in ops {
        let word: u32 = match op {
            DedupOp::Unique(len) => len & 0x7FFF_FFFF,
            DedupOp::Repeat(id) => 0x8000_0000 | (id & 0x7FFF_FFFF),
        };
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

pub fn deserialize_ops(data: &[u8]) -> Result<Vec<DedupOp>, String> {
    if data.len() < 4 {
        return Err("Truncated dedup ops header".to_string());
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    if data.len() < 4 + count * 4 {
        return Err("Truncated dedup ops payload".to_string());
    }
    let mut ops = Vec::with_capacity(count);
    for i in 0..count {
        let off = 4 + i * 4;
        let word = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if (word & 0x8000_0000) == 0 {
            ops.push(DedupOp::Unique(word));
        } else {
            ops.push(DedupOp::Repeat(word & 0x7FFF_FFFF));
        }
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fastcdc_shifted_duplicate_roundtrip() {
        // Build a synthetic stream with a 40 KiB block repeated at a shifted offset (+317 bytes)
        let mut block = Vec::with_capacity(40_000);
        let mut s: u32 = 0x1357_9BDF;
        for _ in 0..40_000 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            block.push((s >> 24) as u8);
        }

        let mut stream = Vec::new();
        stream.extend_from_slice(&block);
        stream.extend_from_slice(&vec![0xAAu8; 317]); // odd shift!
        stream.extend_from_slice(&block);
        stream.extend_from_slice(&vec![0x55u8; 713]); // another odd shift!
        stream.extend_from_slice(&block);

        let res = deduplicate(&stream);
        assert!(
            res.unique_stream.len() < stream.len() / 2,
            "Expected shifted duplicates to collapse: {} -> {}",
            stream.len(),
            res.unique_stream.len()
        );

        let bytes = serialize_ops(&res.ops);
        let ops2 = deserialize_ops(&bytes).unwrap();
        let restored = reconstruct(&res.unique_stream, &ops2, stream.len()).unwrap();
        assert_eq!(restored, stream);
    }
}

#[test]
fn stripes_do_not_depend_on_workers() {
    let x: Vec<_> = (0..33554440u32)
        .map(|i| (i.wrapping_mul(1234567) >> 19) as u8)
        .collect();
    let a = deduplicate_parallel(&x, 1);
    let b = deduplicate_parallel(&x, 3);
    assert_eq!(a.unique_stream, b.unique_stream);
    assert_eq!(serialize_ops(&a.ops), serialize_ops(&b.ops));
}
