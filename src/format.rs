//! GCNC inner frame codec. Reads versions 8 and 9 and writes version 9.
//! Disc transforms, block classification, FastCDC, reversible asset filters,
//! adaptive bit prediction and range coding. See archive.rs for indexing.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use crate::asset_filter::{
    apply_best_transform, decode_stride_split, encode_stride_split, is_incompressible_fast,
    revert_transform,
};
use crate::coder::{RangeDecoder, RangeEncoder};
use crate::dedup::{self, DedupOp};
use crate::gc_disc;
use crate::gc_lfg::{
    detect_lfg_block, lfg_generate_bytes, LFG_BLOCK_SIZE, LFG_SEED_BYTES, LFG_SEED_WORDS,
};
use crate::gc_thp::{
    compress_thp_gop_with, decompress_thp_gop_with, partition_thp_file, reassemble_thp_file,
    ThpGopWorkspace, GOP_SIZE, THP_MAGIC,
};
use crate::gc_yaz0::{encode_token_patch, parse_yaz0, reconstruct_yaz0_from_patch, YAZ0_MAGIC};
use crate::model::GcNeuralModel;

pub const MAGIC: &[u8; 4] = b"GCNC";
pub const VERSION: u16 = 9;
pub const DEFAULT_CHUNK_SIZE: usize = 256 * 1024; // 256 KiB

const FLAG_HAS_BLOCK_LAYER: u16 = 1 << 0;
const FLAG_HAS_DEDUP: u16 = 1 << 1;
const FLAG_HAS_YAZ0: u16 = 1 << 2;
const FLAG_HAS_THP: u16 = 1 << 3;

const BLK_ZERO: u8 = 0;
const BLK_LFG: u8 = 1;
const BLK_DATA: u8 = 2;

const CHUNK_MODE_RAW: u8 = 0;
const CHUNK_MODE_NEURAL: u8 = 1;

/// Detailed compression stage statistics (for CLI diagnostics).
#[derive(Debug, Clone, Default)]
pub struct CompressStats {
    pub profiles: [usize; 5],
    pub ctr_chunks: usize,
    pub thp_frames: usize,
    pub thp_orig_bytes: usize,
    pub thp_comp_bytes: usize,
    pub yaz0_files: usize,
    pub yaz0_orig_bytes: usize,
    pub yaz0_raw_bytes: usize,
    pub yaz0_patch_bytes: usize,
    pub lfg_blocks: usize,
    pub zero_blocks: usize,
    pub real_data_size: usize,
    pub unique_data_size: usize,
    pub dedup_enabled: bool,
    pub neural_chunks: usize,
    pub fast_skip_chunks: usize,
    pub raw_chunks: usize,
    pub ppc_chunks: usize,
    pub lz_chunks: usize,
    pub stride_chunks: usize,
    pub final_size: usize,
}

/// Deterministic 64-bit FNV-1a checksum.
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

pub(crate) fn compress_chunk_neural_with(model: &mut GcNeuralModel, raw: &[u8]) -> Vec<u8> {
    model.reset();
    let mut enc = RangeEncoder::new(raw.len() / 2);

    for &byte in raw {
        for bit_idx in (0..8).rev() {
            let bit = (byte >> bit_idx) & 1;
            let p = model.predict_bit();
            enc.encode_bit(bit, p);
            model.update_bit(bit);
        }
    }
    enc.finish()
}

pub(crate) fn decompress_chunk_neural_with(
    model: &mut GcNeuralModel,
    payload: &[u8],
    raw_len: usize,
) -> Vec<u8> {
    model.reset();
    let mut dec = RangeDecoder::new(payload);
    let mut out = Vec::with_capacity(raw_len);

    for _ in 0..raw_len {
        let mut byte = 0u8;
        for _ in 0..8 {
            let p = model.predict_bit();
            let bit = dec.decode_bit(p);
            model.update_bit(bit);
            byte = (byte << 1) | bit;
        }
        out.push(byte);
    }
    out
}

/// Pure-std deterministic parallel map with reusable per-worker state (`S`) and a lock-free
/// `AtomicUsize` work queue. Eliminates both batch-barrier stragglers AND per-chunk allocations.
pub(crate) fn parallel_map_with_state<S, T, Init, F>(
    count: usize,
    threads: usize,
    init: Init,
    f: F,
) -> Vec<T>
where
    T: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> T + Sync,
{
    if count == 0 {
        return Vec::new();
    }
    let workers = threads.max(1).min(count);
    if workers == 1 {
        let mut state = init();
        return (0..count).map(|i| f(&mut state, i)).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..count).map(|_| Mutex::new(None)).collect();
    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut state = init();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    let val = f(&mut state, idx);
                    *slots[idx].lock().unwrap() = Some(val);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("missing parallel_map slot"))
        .collect()
}

pub(crate) fn parallel_map<T, F>(count: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    parallel_map_with_state(count, threads, || (), |_, idx| f(idx))
}

/// Parallel neural compression reusing one `GcNeuralModel` per worker thread.
/// Output tuple: `(mode, transform_id, orig_chunk_len, neural_dec_len, payload)`.
fn compress_chunks_parallel(
    data: &[u8],
    chunk_size: usize,
    threads: usize,
    allow_fast_skip: bool,
    ctr: bool,
    fast: bool,
) -> (Vec<(u8, u8, u32, u32, Vec<u8>)>, usize) {
    let chunks: Vec<&[u8]> = if data.is_empty() {
        Vec::new()
    } else {
        data.chunks(chunk_size).collect()
    };

    let results = parallel_map_with_state(
        chunks.len(),
        threads,
        || None::<GcNeuralModel>,
        |model_slot, idx| {
            let chunk = chunks[idx];
            let orig_len = chunk.len() as u32;
            if allow_fast_skip && is_incompressible_fast(chunk) {
                return (
                    true,
                    (CHUNK_MODE_RAW, 0, orig_len, orig_len, chunk.to_vec()),
                );
            }
            let (mut tid, mut transformed) = apply_best_transform(chunk, ctr);
            if fast {
                let payload = crate::fast::encode(&transformed);
                return if payload.len() < chunk.len() {
                    (false, (5, tid, orig_len, transformed.len() as u32, payload))
                } else {
                    (
                        false,
                        (CHUNK_MODE_RAW, 0, orig_len, orig_len, chunk.to_vec()),
                    )
                };
            }
            let model = model_slot.get_or_insert_with(GcNeuralModel::new);
            // Compare coded lengths on the same prefix; only the selected
            // profile travels on disk. Avoid pilot work on short metadata.
            let mut mode = 2;
            if transformed.len() >= 65536 {
                let score = |model: &mut GcNeuralModel, x: &[u8], profile: u8| {
                    model.profile = profile;
                    compress_chunk_neural_with(model, &x[..x.len().min(2048)]).len()
                };
                if tid == 8 || tid == 7 {
                    let (old_id, old) = apply_best_transform(chunk, false);
                    let profile = if tid == 7 { 4 } else { 2 };
                    if old.len() < transformed.len()
                        || score(model, &old, 2) <= score(model, &transformed, profile) + 24
                    {
                        tid = old_id;
                        transformed = old;
                    } else {
                        mode = profile;
                    }
                }
                if transformed.len() >= 65536 {
                    let alt = match tid {
                        2..=5 | 8 => 3,
                        _ => 1,
                    };
                    if score(model, &transformed, alt) + 32 < score(model, &transformed, mode) {
                        mode = alt;
                    }
                }
            }
            let dec_len = transformed.len() as u32;
            model.profile = mode;
            let neural = compress_chunk_neural_with(model, &transformed);
            if neural.len() < chunk.len() {
                (false, (mode, tid, orig_len, dec_len, neural))
            } else {
                (
                    false,
                    (CHUNK_MODE_RAW, 0, orig_len, orig_len, chunk.to_vec()),
                )
            }
        },
    );

    let mut encoded = Vec::with_capacity(results.len());
    let mut fast_skips = 0usize;
    for (skipped, rec) in results {
        if skipped {
            fast_skips += 1;
        }
        encoded.push(rec);
    }

    (encoded, fast_skips)
}

fn decompress_chunks_parallel(
    specs: &[(u8, u8, usize, usize, &[u8])],
    total_len: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let decoded = parallel_map_with_state(
        specs.len(),
        threads,
        || None::<GcNeuralModel>,
        |model_slot, idx| {
            let (mode, tid, orig_len, dec_len, payload) = specs[idx];
            match mode {
                CHUNK_MODE_RAW => {
                    if payload.len() != orig_len {
                        Err("Raw chunk length mismatch".to_string())
                    } else {
                        Ok(payload.to_vec())
                    }
                }
                5 => {
                    let raw = revert_transform(tid, crate::fast::decode(payload, dec_len))?;
                    if raw.len() != orig_len {
                        return Err("fast chunk length mismatch".into());
                    }
                    Ok(raw)
                }
                CHUNK_MODE_NEURAL..=4 => {
                    let model = model_slot.get_or_insert_with(GcNeuralModel::new);
                    model.profile = mode;
                    let buf = decompress_chunk_neural_with(model, payload, dec_len);
                    let restored = revert_transform(tid, buf)?;
                    if restored.len() != orig_len {
                        Err(format!(
                            "Chunk transform length mismatch: expected {orig_len}, got {}",
                            restored.len()
                        ))
                    } else {
                        Ok(restored)
                    }
                }
                _ => Err(format!("Unknown chunk mode: {mode}")),
            }
        },
    );

    let mut out = Vec::with_capacity(total_len);
    for res in decoded {
        out.extend_from_slice(&res?);
    }
    Ok(out)
}

/// Simple deterministic RLE for the 32 KiB block tag stream.
fn encode_rle_tags(tags: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < tags.len() {
        let t = tags[i];
        let mut run = 1u32;
        while i + (run as usize) < tags.len() && tags[i + (run as usize)] == t && run < u32::MAX {
            run += 1;
        }
        out.push(t);
        out.extend_from_slice(&run.to_le_bytes());
        i += run as usize;
    }
    out
}

fn decode_rle_tags(data: &[u8], expected_blocks: usize) -> Result<Vec<u8>, String> {
    let mut tags = Vec::with_capacity(expected_blocks);
    let mut pos = 0usize;
    while pos + 5 <= data.len() {
        let t = data[pos];
        let run = u32::from_le_bytes(data[pos + 1..pos + 5].try_into().unwrap()) as usize;
        pos += 5;
        if tags.len().saturating_add(run) > expected_blocks {
            return Err("RLE tag stream exceeds expected block count".to_string());
        }
        tags.resize(tags.len() + run, t);
    }
    if tags.len() != expected_blocks {
        return Err(format!(
            "RLE tag count mismatch: expected {expected_blocks}, got {}",
            tags.len()
        ));
    }
    Ok(tags)
}

/// Stage 0 metadata for one unpacked GameCube Yaz0 (`.szs`) file.
struct Yaz0EntryMeta {
    disc_offset: u32,
    orig_size: u32,
    raw_len: u32,
    patch_len: u32,
    tail_len: u32,
    reserved8: [u8; 8],
}

struct Stage0Yaz0Output {
    entries: Vec<Yaz0EntryMeta>,
    /// Sorted non-overlapping spans `(start, end)` in `input` covered by extracted Yaz0 files
    spans: Vec<(usize, usize)>,
    raw_stream: Vec<u8>,
    patch_tail_stream: Vec<u8>,
    orig_total_bytes: usize,
}

/// Stage 0: Find all valid non-overlapping FST Yaz0 files in a GameCube ISO and unpack in parallel.
fn run_stage0_yaz0(input: &[u8], threads: usize) -> Option<Stage0Yaz0Output> {
    if !gc_disc::is_gc_disc(input) {
        return None;
    }
    let hdr = gc_disc::parse_header(input).ok()?;
    let files = gc_disc::parse_fst(input, &hdr).ok()?;

    // Collect non-overlapping Yaz0 candidates sorted by disc offset
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    let mut last_end = 0usize;
    for f in files {
        if f.size >= 256
            && f.offset >= last_end
            && f.offset + f.size <= input.len()
            && &input[f.offset..f.offset + 4] == YAZ0_MAGIC
        {
            candidates.push((f.offset, f.size));
            last_end = f.offset + f.size;
        }
    }
    if candidates.is_empty() {
        return None;
    }

    // Unpack + compute sparse Nintendo Yaz0 residual patches with dynamic work queue
    let results = parallel_map(candidates.len(), threads, |idx| {
        let (off, sz) = candidates[idx];
        let slice = &input[off..off + sz];
        let parsed = parse_yaz0(slice)?;
        let patch = encode_token_patch(&parsed.raw, &parsed.tokens);
        let meta = Yaz0EntryMeta {
            disc_offset: off as u32,
            orig_size: sz as u32,
            raw_len: parsed.raw.len() as u32,
            patch_len: patch.len() as u32,
            tail_len: parsed.tail.len() as u32,
            reserved8: parsed.reserved8,
        };
        Some((meta, parsed.raw, patch, parsed.tail))
    });

    let mut entries = Vec::new();
    let mut spans = Vec::new();
    let mut raw_stream = Vec::new();
    let mut patch_tail_stream = Vec::new();
    let mut orig_total_bytes = 0usize;

    for item in results.into_iter().flatten() {
        let (meta, raw, patch, tail) = item;
        spans.push((
            meta.disc_offset as usize,
            meta.disc_offset as usize + meta.orig_size as usize,
        ));
        orig_total_bytes += meta.orig_size as usize;
        raw_stream.extend_from_slice(&raw);
        patch_tail_stream.extend_from_slice(&patch);
        patch_tail_stream.extend_from_slice(&tail);
        entries.push(meta);
    }

    if entries.is_empty() {
        return None;
    }

    Some(Stage0Yaz0Output {
        entries,
        spans,
        raw_stream,
        patch_tail_stream,
        orig_total_bytes,
    })
}

struct ThpFileMeta {
    file_offset: u32,
    file_size: u32,
    num_frames: u32,
    audio_len: u32,
    skel_len: u32,
}

struct Stage0ThpOutput {
    /// Whole `.thp` file spans `(file_offset, file_offset + file_size)` masked to zero in Stage 1
    file_spans: Vec<(usize, usize)>,
    file_metas: Vec<ThpFileMeta>,
    /// Serialized per-frame `(vid_start, vid_len, aud_start, aud_len)` table across all THP files
    layout_raw: Vec<u8>,
    /// Contiguous THP ADPCM audio across all THP files
    audio_stream: Vec<u8>,
    /// Contiguous THP headers/padding skeleton across all THP files
    skel_stream: Vec<u8>,
    /// Per-GOP `(frame_count, compressed_gop_bytes)`
    gops: Vec<(u16, Vec<u8>)>,
    total_frames: usize,
    orig_vid_bytes: usize,
    comp_vid_bytes: usize,
}

/// Stage 0B: Partition every `.thp` file in a GameCube ISO into MJPEG video GOPs, contiguous
/// ADPCM audio, and header skeleton — eliminating ALL Stage 1/3 zero-padded shells!
fn run_stage0_thp(input: &[u8], threads: usize) -> Option<Stage0ThpOutput> {
    if !gc_disc::is_gc_disc(input) {
        return None;
    }
    let hdr = gc_disc::parse_header(input).ok()?;
    let files = gc_disc::parse_fst(input, &hdr).ok()?;

    let mut file_spans = Vec::new();
    let mut file_metas = Vec::new();
    let mut layout_raw = Vec::new();
    let mut audio_stream = Vec::new();
    let mut skel_stream = Vec::new();
    let mut gop_jobs: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut total_frames = 0usize;
    let mut orig_vid_bytes = 0usize;
    let mut last_end = 0usize;

    for f in files {
        if f.size >= 48
            && f.offset >= last_end
            && f.offset + f.size <= input.len()
            && &input[f.offset..f.offset + 4] == THP_MAGIC
        {
            if let Some(part) = partition_thp_file(input, f.offset, f.size) {
                file_spans.push((part.file_offset, part.file_offset + part.file_size));
                file_metas.push(ThpFileMeta {
                    file_offset: part.file_offset as u32,
                    file_size: part.file_size as u32,
                    num_frames: part.frame_layout.len() as u32,
                    audio_len: part.audio_bytes.len() as u32,
                    skel_len: part.skeleton_bytes.len() as u32,
                });

                for g in part.frame_layout.chunks(GOP_SIZE) {
                    let abs_group: Vec<(usize, usize)> = g
                        .iter()
                        .map(|&(vs, vl, _, _)| (part.file_offset + vs as usize, vl as usize))
                        .collect();
                    gop_jobs.push(abs_group);
                }

                for &(vs, vl, a_s, al) in &part.frame_layout {
                    layout_raw.extend_from_slice(&vs.to_le_bytes());
                    layout_raw.extend_from_slice(&vl.to_le_bytes());
                    layout_raw.extend_from_slice(&a_s.to_le_bytes());
                    layout_raw.extend_from_slice(&al.to_le_bytes());
                    orig_vid_bytes += vl as usize;
                }
                total_frames += part.frame_layout.len();
                audio_stream.extend_from_slice(&part.audio_bytes);
                skel_stream.extend_from_slice(&part.skeleton_bytes);
                last_end = f.offset + f.size;
            }
        }
    }

    if gop_jobs.is_empty() {
        return None;
    }

    let gops = parallel_map_with_state(gop_jobs.len(), threads, ThpGopWorkspace::new, |ws, idx| {
        let group = &gop_jobs[idx];
        let slices: Vec<&[u8]> = group
            .iter()
            .map(|&(off, len)| &input[off..off + len])
            .collect();
        let payload = compress_thp_gop_with(ws, &slices);
        (group.len() as u16, payload)
    });
    let comp_vid_bytes: usize = gops.iter().map(|(_, p)| p.len()).sum();

    Some(Stage0ThpOutput {
        file_spans,
        file_metas,
        layout_raw,
        audio_stream,
        skel_stream,
        gops,
        total_frames,
        orig_vid_bytes,
        comp_vid_bytes,
    })
}

/// Mask out any bytes in `[blk_start, blk_end)` covered by sorted `yaz0_spans`.
/// Returns `None` if the entire block is covered by Yaz0 spans (becomes `BLK_ZERO`),
/// or `Some(None)` if no Yaz0 span overlaps, or `Some(Some(masked_buf))` if partial overlap.
fn mask_block_with_yaz0(
    slice: &[u8],
    blk_start: usize,
    yaz0_spans: &[(usize, usize)],
) -> Option<Option<Vec<u8>>> {
    if yaz0_spans.is_empty() {
        return Some(None);
    }
    let blk_end = blk_start + slice.len();
    // Binary search for first span whose end > blk_start
    let idx = yaz0_spans.partition_point(|&(_, end)| end <= blk_start);
    if idx >= yaz0_spans.len() || yaz0_spans[idx].0 >= blk_end {
        return Some(None); // no overlap
    }

    // Check if a single span completely covers this block
    if yaz0_spans[idx].0 <= blk_start && yaz0_spans[idx].1 >= blk_end {
        return None; // 100% covered -> treat as BLK_ZERO!
    }

    // Partial overlap: copy block and zero out the Yaz0-covered byte ranges
    let mut masked = slice.to_vec();
    let mut k = idx;
    while k < yaz0_spans.len() && yaz0_spans[k].0 < blk_end {
        let s = yaz0_spans[k].0.max(blk_start) - blk_start;
        let e = yaz0_spans[k].1.min(blk_end) - blk_start;
        masked[s..e].fill(0);
        k += 1;
    }
    if masked.iter().all(|&b| b == 0) {
        None
    } else {
        Some(Some(masked))
    }
}

/// Stage 1: Parallel scan of 32 KiB blocks to strip GameCube LFG junk, zero blocks, and Yaz0 spans.
enum BlockClass {
    Zero,
    Lfg([u32; LFG_SEED_WORDS]),
    Data,
    MaskedData(Vec<u8>),
}

fn run_stage1_block_scan(
    input: &[u8],
    yaz0_spans: &[(usize, usize)],
    threads: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize, usize) {
    let full_blocks = input.len() / LFG_BLOCK_SIZE;
    let tail_offset = full_blocks * LFG_BLOCK_SIZE;

    let workers = if full_blocks < 128 { 1 } else { threads };
    let classes = parallel_map(full_blocks, workers, |b| {
        let blk_start = b * LFG_BLOCK_SIZE;
        let slice = &input[blk_start..blk_start + LFG_BLOCK_SIZE];
        match mask_block_with_yaz0(slice, blk_start, yaz0_spans) {
            None => BlockClass::Zero,
            Some(Some(masked)) => BlockClass::MaskedData(masked),
            Some(None) => {
                if slice.iter().all(|&x| x == 0) {
                    return BlockClass::Zero;
                } else if let Some(seed) = detect_lfg_block(slice) {
                    return BlockClass::Lfg(seed);
                } else {
                    return BlockClass::Data;
                }
            }
        }
    });
    let mut tags = Vec::with_capacity(full_blocks);
    let mut lfg_seeds = Vec::new();
    let mut real_data = Vec::new();
    let mut lfg_count = 0usize;
    let mut zero_count = 0usize;

    for (b, cls) in classes.into_iter().enumerate() {
        match cls {
            BlockClass::Zero => {
                tags.push(BLK_ZERO);
                zero_count += 1;
            }
            BlockClass::Lfg(seed) => {
                tags.push(BLK_LFG);
                for &w in &seed {
                    lfg_seeds.extend_from_slice(&w.to_be_bytes());
                }
                lfg_count += 1;
            }
            BlockClass::Data => {
                tags.push(BLK_DATA);
                let slice = &input[b * LFG_BLOCK_SIZE..(b + 1) * LFG_BLOCK_SIZE];
                real_data.extend_from_slice(slice);
            }
            BlockClass::MaskedData(buf) => {
                tags.push(BLK_DATA);
                real_data.extend_from_slice(&buf);
            }
        }
    }

    if tail_offset < input.len() {
        let tail_slice = &input[tail_offset..];
        match mask_block_with_yaz0(tail_slice, tail_offset, yaz0_spans) {
            None => real_data.resize(real_data.len() + tail_slice.len(), 0),
            Some(Some(masked)) => real_data.extend_from_slice(&masked),
            Some(None) => real_data.extend_from_slice(tail_slice),
        }
    }

    (tags, lfg_seeds, real_data, lfg_count, zero_count)
}

/// Compress `input` into a deterministic `.gcnc` v8/v9 frame using up to `threads` CPU threads.
/// Output bytes are 100% identical regardless of `threads`.
pub fn compress_bytes_with_stats(
    input: &[u8],
    chunk_size: usize,
    threads: usize,
) -> (Vec<u8>, CompressStats) {
    compress_frame(input, chunk_size, threads, is_ctr(input), false)
}

/// Detect 3DS NCSD (.3ds), NCCH (.cxi/.cfa) or unencrypted CIA (.cia) content.
pub fn is_ctr(input: &[u8]) -> bool {
    if matches!(input.get(256..260), Some(b"NCSD" | b"NCCH")) {
        return true;
    }
    crate::assets::cia_content_offset(input)
        .and_then(|off| input.get(off + 256..off + 260))
        .is_some_and(|m| m == b"NCCH")
}

pub fn compress_frame(
    input: &[u8],
    chunk_size: usize,
    threads: usize,
    ctr: bool,
    fast: bool,
) -> (Vec<u8>, CompressStats) {
    let chunk_size = chunk_size.max(4096);
    let threads = threads.max(1);
    let checksum = fnv1a_64(input);
    let mut stats = CompressStats::default();
    let mut flags = 0u16;

    // --- Stage 0A (GameCube FST Yaz0) & Stage 0B (GameCube FST THP MJPEG Video) ---
    let stage0 = run_stage0_yaz0(input, threads);
    let stage0_thp = run_stage0_thp(input, threads);

    // Merge Yaz0 spans + whole THP file spans (sorted, non-overlapping) for Stage 1 zero-masking
    let mut masked_spans: Vec<(usize, usize)> = Vec::new();
    if let Some(ref s0) = stage0 {
        masked_spans.extend_from_slice(&s0.spans);
    }
    if let Some(ref thp) = stage0_thp {
        masked_spans.extend_from_slice(&thp.file_spans);
    }
    masked_spans.sort_unstable_by_key(|&(s, _)| s);

    // --- Stage 1: GameCube 32 KiB LFG & Zero-Block Elimination ---
    let mut stage1_header = Vec::new();
    let mut real_data_owned: Vec<u8>;
    let disc_real_len: usize;
    let use_stage1: bool;

    if input.len() >= LFG_BLOCK_SIZE {
        let (tags, lfg_seeds, extracted, lfg_count, zero_count) =
            run_stage1_block_scan(input, &masked_spans, threads);
        if lfg_count > 0 || zero_count > 0 || stage0.is_some() || stage0_thp.is_some() {
            flags |= FLAG_HAS_BLOCK_LAYER;
            use_stage1 = true;
            stats.lfg_blocks = lfg_count;
            stats.zero_blocks = zero_count;
            let rle_tags = encode_rle_tags(&tags);
            stage1_header.extend_from_slice(&(tags.len() as u32).to_le_bytes());
            stage1_header.extend_from_slice(&(rle_tags.len() as u32).to_le_bytes());
            stage1_header.extend_from_slice(&rle_tags);
            stage1_header.extend_from_slice(&(lfg_seeds.len() as u32).to_le_bytes());
            stage1_header.extend_from_slice(&lfg_seeds);
            disc_real_len = extracted.len();
            real_data_owned = extracted;
        } else {
            use_stage1 = false;
            disc_real_len = input.len();
            real_data_owned = Vec::new();
        }
    } else {
        use_stage1 = false;
        disc_real_len = input.len();
        real_data_owned = Vec::new();
    }

    // Serialize Stage 0B whole-THP section if present
    let mut stage0_thp_header = Vec::new();
    if let Some(thp) = stage0_thp {
        flags |= FLAG_HAS_THP;
        stats.thp_frames = thp.total_frames;
        stats.thp_orig_bytes = thp.orig_vid_bytes;
        stats.thp_comp_bytes = thp.comp_vid_bytes;

        // Compress layout table, contiguous skeleton, and stride-8-split ADPCM audio in parallel!
        // Splitting ADPCM into 8 byte-lanes puts the 1/8 compressible frame headers together and
        // lets the 7/8 noisy 4-bit nibbles fast-skip at >4 GB/s!
        let audio_split = encode_stride_split(&thp.audio_stream, 8);
        let (layout_chunks, _) =
            compress_chunks_parallel(&thp.layout_raw, chunk_size, threads, false, false, fast);
        let (skel_chunks, _) =
            compress_chunks_parallel(&thp.skel_stream, chunk_size, threads, true, false, fast);
        let (audio_chunks, _) =
            compress_chunks_parallel(&audio_split, chunk_size, threads, true, false, fast);

        let write_chunks = |dst: &mut Vec<u8>, chunks: Vec<(u8, u8, u32, u32, Vec<u8>)>| {
            dst.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
            for (mode, tid, raw_len, dec_len, payload) in chunks {
                dst.push(mode);
                dst.push(tid);
                dst.extend_from_slice(&raw_len.to_le_bytes());
                dst.extend_from_slice(&dec_len.to_le_bytes());
                dst.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                dst.extend_from_slice(&payload);
            }
        };

        stage0_thp_header.extend_from_slice(&(thp.file_metas.len() as u32).to_le_bytes());
        for m in &thp.file_metas {
            stage0_thp_header.extend_from_slice(&m.file_offset.to_le_bytes());
            stage0_thp_header.extend_from_slice(&m.file_size.to_le_bytes());
            stage0_thp_header.extend_from_slice(&m.num_frames.to_le_bytes());
            stage0_thp_header.extend_from_slice(&m.audio_len.to_le_bytes());
            stage0_thp_header.extend_from_slice(&m.skel_len.to_le_bytes());
        }
        write_chunks(&mut stage0_thp_header, layout_chunks);
        write_chunks(&mut stage0_thp_header, skel_chunks);
        write_chunks(&mut stage0_thp_header, audio_chunks);

        stage0_thp_header.extend_from_slice(&(thp.gops.len() as u32).to_le_bytes());
        for (fcount, payload) in thp.gops {
            stage0_thp_header.extend_from_slice(&fcount.to_le_bytes());
            stage0_thp_header.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            stage0_thp_header.extend_from_slice(&payload);
        }
    }

    // Serialize Stage 0 Yaz0 header (metadata + neurally compressed patch/tail stream)
    let mut stage0_header = Vec::new();
    if let Some(s0) = stage0 {
        flags |= FLAG_HAS_YAZ0;
        stats.yaz0_files = s0.entries.len();
        stats.yaz0_orig_bytes = s0.orig_total_bytes;
        stats.yaz0_raw_bytes = s0.raw_stream.len();
        stats.yaz0_patch_bytes = s0.patch_tail_stream.len();

        // Append unpacked Yaz0 raw data onto real_data so Stage 2 FastCDC deduplicates everything!
        real_data_owned.extend_from_slice(&s0.raw_stream);

        // Compress the sparse Yaz0 patch+tail stream in parallel
        let (patch_chunks, _) = compress_chunks_parallel(
            &s0.patch_tail_stream,
            chunk_size,
            threads,
            false,
            false,
            fast,
        );

        stage0_header.extend_from_slice(&(disc_real_len as u64).to_le_bytes());
        stage0_header.extend_from_slice(&(s0.entries.len() as u32).to_le_bytes());
        for e in &s0.entries {
            stage0_header.extend_from_slice(&e.disc_offset.to_le_bytes());
            stage0_header.extend_from_slice(&e.orig_size.to_le_bytes());
            stage0_header.extend_from_slice(&e.raw_len.to_le_bytes());
            stage0_header.extend_from_slice(&e.patch_len.to_le_bytes());
            stage0_header.extend_from_slice(&e.tail_len.to_le_bytes());
            stage0_header.extend_from_slice(&e.reserved8);
        }
        stage0_header.extend_from_slice(&(patch_chunks.len() as u32).to_le_bytes());
        for (mode, tid, raw_len, dec_len, payload) in patch_chunks {
            stage0_header.push(mode);
            stage0_header.push(tid);
            stage0_header.extend_from_slice(&raw_len.to_le_bytes());
            stage0_header.extend_from_slice(&dec_len.to_le_bytes());
            stage0_header.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            stage0_header.extend_from_slice(&payload);
        }
    }

    let real_data: &[u8] = if use_stage1 { &real_data_owned } else { input };
    stats.real_data_size = real_data.len();

    // --- Stage 2: Deterministic Content-Defined Chunking (FastCDC) Deduplication ---
    let mut stage2_header = Vec::new();
    let unique_owned: Vec<u8>;
    let neural_input: &[u8];

    if real_data.len() >= 16384 {
        let dedup_res = dedup::deduplicate_parallel(real_data, threads);
        let ops_raw = dedup::serialize_ops(&dedup_res.ops);
        if dedup_res.unique_stream.len() + ops_raw.len() + 4096 < real_data.len() {
            flags |= FLAG_HAS_DEDUP;
            stats.dedup_enabled = true;
            let (ops_chunks, _) =
                compress_chunks_parallel(&ops_raw, chunk_size, threads, false, false, fast);
            stage2_header.extend_from_slice(&(real_data.len() as u64).to_le_bytes());
            stage2_header.extend_from_slice(&(ops_chunks.len() as u32).to_le_bytes());
            for (mode, tid, raw_len, dec_len, payload) in ops_chunks {
                stage2_header.push(mode);
                stage2_header.push(tid);
                stage2_header.extend_from_slice(&raw_len.to_le_bytes());
                stage2_header.extend_from_slice(&dec_len.to_le_bytes());
                stage2_header.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                stage2_header.extend_from_slice(&payload);
            }

            unique_owned = dedup_res.unique_stream;
            neural_input = &unique_owned;
        } else {
            neural_input = real_data;
        }
    } else {
        neural_input = real_data;
    }
    stats.unique_data_size = neural_input.len();

    // --- Stage 3: Parallel Fast-Entropy-Gated, Asset-Filtered Deterministic Neural Compression ---
    let (encoded_chunks, fast_skips) =
        compress_chunks_parallel(neural_input, chunk_size, threads, true, ctr, fast);
    let num_chunks = encoded_chunks.len();
    stats.fast_skip_chunks = fast_skips;

    for &(mode, tid, _, _, _) in &encoded_chunks {
        if mode != CHUNK_MODE_RAW {
            stats.profiles[mode as usize - 1] += 1;
            if tid == 7 || tid == 8 {
                stats.ctr_chunks += 1;
            }
            stats.neural_chunks += 1;
            if tid == crate::asset_filter::TRANSFORM_PPC
                || tid == crate::asset_filter::TRANSFORM_PPC_LZ
            {
                stats.ppc_chunks += 1;
            }
            if tid == crate::asset_filter::TRANSFORM_LZ_HYBRID
                || tid == crate::asset_filter::TRANSFORM_PPC_LZ
            {
                stats.lz_chunks += 1;
            }
            if tid == crate::asset_filter::TRANSFORM_STRIDE4_DELTA
                || tid == crate::asset_filter::TRANSFORM_STRIDE2_DELTA
                || tid == crate::asset_filter::TRANSFORM_STRIDE8_SPLIT
            {
                stats.stride_chunks += 1;
            }
        } else {
            stats.raw_chunks += 1;
        }
    }

    // --- Serialize GCNC v9 frame ---
    let total_chunk_bytes: usize = encoded_chunks
        .iter()
        .map(|(_, _, _, _, p)| 14 + p.len())
        .sum();
    let mut out = Vec::with_capacity(
        32 + stage0_header.len()
            + stage0_thp_header.len()
            + stage1_header.len()
            + stage2_header.len()
            + total_chunk_bytes,
    );

    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());
    out.extend_from_slice(&(chunk_size as u32).to_le_bytes());
    out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());

    out.extend_from_slice(&stage0_header);
    out.extend_from_slice(&stage0_thp_header);
    out.extend_from_slice(&stage1_header);
    out.extend_from_slice(&stage2_header);

    for (mode, tid, raw_len, dec_len, payload) in encoded_chunks {
        out.push(mode);
        out.push(tid);
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&dec_len.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
    }

    stats.final_size = out.len();
    (out, stats)
}

#[cfg(test)]
pub fn compress_bytes(input: &[u8], chunk_size: usize, threads: usize) -> Vec<u8> {
    compress_bytes_with_stats(input, chunk_size, threads).0
}

fn read_chunk_specs<'a>(
    archive: &'a [u8],
    pos: &mut usize,
    count: usize,
) -> Result<(Vec<(u8, u8, usize, usize, &'a [u8])>, usize), String> {
    if count > archive.len().saturating_sub(*pos) / 14 {
        return Err("Invalid chunk count".into());
    }
    let mut specs = Vec::with_capacity(count);
    let mut total_len = 0usize;
    for i in 0..count {
        if *pos + 14 > archive.len() {
            return Err(format!("Truncated chunk header {i}"));
        }
        let mode = archive[*pos];
        let tid = archive[*pos + 1];
        let raw_len = u32::from_le_bytes(archive[*pos + 2..*pos + 6].try_into().unwrap()) as usize;
        let dec_len = u32::from_le_bytes(archive[*pos + 6..*pos + 10].try_into().unwrap()) as usize;
        let payload_len =
            u32::from_le_bytes(archive[*pos + 10..*pos + 14].try_into().unwrap()) as usize;
        *pos += 14;
        if *pos + payload_len > archive.len() {
            return Err(format!("Truncated chunk payload {i}"));
        }
        specs.push((
            mode,
            tid,
            raw_len,
            dec_len,
            &archive[*pos..*pos + payload_len],
        ));
        total_len += raw_len;
        *pos += payload_len;
    }
    Ok((specs, total_len))
}

/// Decompress a `.gcnc` v8/v9 frame and verify its bit-exact FNV-1a integrity checksum.
pub fn decompress_bytes(archive: &[u8], threads: usize) -> Result<Vec<u8>, String> {
    if archive.len() < 32 {
        return Err("Archive too small".to_string());
    }
    if &archive[0..4] != MAGIC {
        return Err("Invalid magic (expected GCNC)".to_string());
    }
    let version = u16::from_le_bytes([archive[4], archive[5]]);
    if version != 8 && version != VERSION {
        return Err(format!(
            "Unsupported GCNC version: {version} (expected {VERSION})"
        ));
    }
    let flags = u16::from_le_bytes([archive[6], archive[7]]);
    let orig_size = usize::try_from(u64::from_le_bytes(archive[8..16].try_into().unwrap()))
        .map_err(|_| "frame too large for this platform")?;
    let _chunk_size = u32::from_le_bytes(archive[16..20].try_into().unwrap()) as usize;
    let num_chunks = u32::from_le_bytes(archive[20..24].try_into().unwrap()) as usize;
    let expected_checksum = u64::from_le_bytes(archive[24..32].try_into().unwrap());

    let threads = threads.max(1);
    let mut pos = 32usize;

    // --- Parse Stage 0 (Yaz0) header if present ---
    let stage0_info = if (flags & FLAG_HAS_YAZ0) != 0 {
        if pos + 12 > archive.len() {
            return Err("Truncated Stage 0 Yaz0 header".to_string());
        }
        let disc_real_len = u64::from_le_bytes(archive[pos..pos + 8].try_into().unwrap()) as usize;
        let num_entries =
            u32::from_le_bytes(archive[pos + 8..pos + 12].try_into().unwrap()) as usize;
        pos += 12;

        let mut entries = Vec::with_capacity(num_entries);
        for _ in 0..num_entries {
            if pos + 28 > archive.len() {
                return Err("Truncated Stage 0 Yaz0 entry".to_string());
            }
            let disc_offset = u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap());
            let orig_size_e = u32::from_le_bytes(archive[pos + 4..pos + 8].try_into().unwrap());
            let raw_len = u32::from_le_bytes(archive[pos + 8..pos + 12].try_into().unwrap());
            let patch_len = u32::from_le_bytes(archive[pos + 12..pos + 16].try_into().unwrap());
            let tail_len = u32::from_le_bytes(archive[pos + 16..pos + 20].try_into().unwrap());
            let mut reserved8 = [0u8; 8];
            reserved8.copy_from_slice(&archive[pos + 20..pos + 28]);
            pos += 28;
            entries.push(Yaz0EntryMeta {
                disc_offset,
                orig_size: orig_size_e,
                raw_len,
                patch_len,
                tail_len,
                reserved8,
            });
        }
        if pos + 4 > archive.len() {
            return Err("Truncated Stage 0 patch chunk count".to_string());
        }
        let patch_chunk_count =
            u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let (patch_specs, patch_total_len) =
            read_chunk_specs(archive, &mut pos, patch_chunk_count)?;
        let patch_tail_stream = decompress_chunks_parallel(&patch_specs, patch_total_len, threads)?;
        Some((disc_real_len, entries, patch_tail_stream))
    } else {
        None
    };

    // --- Parse Stage 0B (Whole-File THP) header if present ---
    let stage0_thp_info = if (flags & FLAG_HAS_THP) != 0 {
        if pos + 4 > archive.len() {
            return Err("Truncated Stage 0B THP header".to_string());
        }
        let num_files = u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + num_files * 20 > archive.len() {
            return Err("Truncated Stage 0B THP file table".to_string());
        }
        let mut file_metas = Vec::with_capacity(num_files);
        for _ in 0..num_files {
            let file_offset = u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap());
            let file_size = u32::from_le_bytes(archive[pos + 4..pos + 8].try_into().unwrap());
            let num_frames = u32::from_le_bytes(archive[pos + 8..pos + 12].try_into().unwrap());
            let audio_len = u32::from_le_bytes(archive[pos + 12..pos + 16].try_into().unwrap());
            let skel_len = u32::from_le_bytes(archive[pos + 16..pos + 20].try_into().unwrap());
            pos += 20;
            file_metas.push(ThpFileMeta {
                file_offset,
                file_size,
                num_frames,
                audio_len,
                skel_len,
            });
        }

        let read_section = |pos: &mut usize| -> Result<Vec<u8>, String> {
            if *pos + 4 > archive.len() {
                return Err("Truncated THP sub-section chunk count".to_string());
            }
            let cnt = u32::from_le_bytes(archive[*pos..*pos + 4].try_into().unwrap()) as usize;
            *pos += 4;
            let (specs, total) = read_chunk_specs(archive, pos, cnt)?;
            decompress_chunks_parallel(&specs, total, threads)
        };

        let layout_raw = read_section(&mut pos)?;
        let skel_stream = read_section(&mut pos)?;
        let audio_split = read_section(&mut pos)?;
        let audio_stream = decode_stride_split(&audio_split, 8);

        if pos + 4 > archive.len() {
            return Err("Truncated Stage 0B THP GOP count".to_string());
        }
        let num_gops = u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut gop_specs: Vec<(usize, &[u8])> = Vec::with_capacity(num_gops);
        for g in 0..num_gops {
            if pos + 6 > archive.len() {
                return Err(format!("Truncated Stage 0B THP GOP header {g}"));
            }
            let fcount = u16::from_le_bytes([archive[pos], archive[pos + 1]]) as usize;
            let plen = u32::from_le_bytes(archive[pos + 2..pos + 6].try_into().unwrap()) as usize;
            pos += 6;
            if pos + plen > archive.len() {
                return Err(format!("Truncated Stage 0B THP GOP payload {g}"));
            }
            gop_specs.push((fcount, &archive[pos..pos + plen]));
            pos += plen;
        }
        Some((file_metas, layout_raw, skel_stream, audio_stream, gop_specs))
    } else {
        None
    };

    // --- Parse Stage 1 (Block/LFG) header if present ---
    let stage1_info = if (flags & FLAG_HAS_BLOCK_LAYER) != 0 {
        if pos + 8 > archive.len() {
            return Err("Truncated Stage 1 block header".to_string());
        }
        let num_blocks = u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap()) as usize;
        let rle_len = u32::from_le_bytes(archive[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + rle_len + 4 > archive.len() {
            return Err("Truncated Stage 1 RLE tags".to_string());
        }
        let tags = decode_rle_tags(&archive[pos..pos + rle_len], num_blocks)?;
        pos += rle_len;
        let seeds_len = u32::from_le_bytes(archive[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + seeds_len > archive.len() {
            return Err("Truncated Stage 1 LFG seeds".to_string());
        }
        let seeds_bytes = &archive[pos..pos + seeds_len];
        pos += seeds_len;
        Some((tags, seeds_bytes))
    } else {
        None
    };

    // --- Parse Stage 2 (Dedup) header if present ---
    let stage2_info: Option<(usize, Vec<DedupOp>)> = if (flags & FLAG_HAS_DEDUP) != 0 {
        if pos + 12 > archive.len() {
            return Err("Truncated Stage 2 dedup header".to_string());
        }
        let real_len = u64::from_le_bytes(archive[pos..pos + 8].try_into().unwrap()) as usize;
        let ops_chunk_count =
            u32::from_le_bytes(archive[pos + 8..pos + 12].try_into().unwrap()) as usize;
        pos += 12;
        let (ops_specs, ops_total_len) = read_chunk_specs(archive, &mut pos, ops_chunk_count)?;
        let ops_bytes = decompress_chunks_parallel(&ops_specs, ops_total_len, threads)?;
        let ops = dedup::deserialize_ops(&ops_bytes)?;
        Some((real_len, ops))
    } else {
        None
    };

    // --- Stage 3: Decode Main Neural/Raw Chunks in Parallel ---
    let (specs, total_unique_len) = read_chunk_specs(archive, &mut pos, num_chunks)?;
    let unique_stream = decompress_chunks_parallel(&specs, total_unique_len, threads)?;

    // --- Reverse Stage 2 (FastCDC Reconstruction) ---
    let real_data = if let Some((real_len, ops)) = stage2_info {
        dedup::reconstruct(&unique_stream, &ops, real_len)?
    } else {
        unique_stream
    };

    // Split `real_data` into `[disc_real_data | yaz0_raw_stream]` if Stage 0 was active
    let (disc_real_slice, yaz0_raw_slice): (&[u8], &[u8]) =
        if let Some((disc_real_len, _, _)) = &stage0_info {
            if *disc_real_len > real_data.len() {
                return Err("Invalid disc_real_len in Stage 0".to_string());
            }
            (&real_data[..*disc_real_len], &real_data[*disc_real_len..])
        } else {
            (&real_data[..], &[])
        };

    // --- Reverse Stage 1 (Parallel GameCube LFG & Zero Block Reconstruction) ---
    let mut final_out = if let Some((tags, seeds_bytes)) = stage1_info {
        let mut out = vec![0u8; orig_size];
        let full_blocks = tags.len();
        let tail_offset = full_blocks * LFG_BLOCK_SIZE;

        let mut block_plan: Vec<(u8, usize)> = Vec::with_capacity(full_blocks);
        let mut seed_cursor = 0usize;
        let mut data_cursor = 0usize;
        for &t in &tags {
            match t {
                BLK_ZERO => block_plan.push((BLK_ZERO, 0)),
                BLK_LFG => {
                    if seed_cursor + LFG_SEED_BYTES > seeds_bytes.len() {
                        return Err("Insufficient LFG seed bytes".to_string());
                    }
                    block_plan.push((BLK_LFG, seed_cursor));
                    seed_cursor += LFG_SEED_BYTES;
                }
                BLK_DATA => {
                    if data_cursor + LFG_BLOCK_SIZE > disc_real_slice.len() {
                        return Err("Insufficient real_data bytes for BLK_DATA".to_string());
                    }
                    block_plan.push((BLK_DATA, data_cursor));
                    data_cursor += LFG_BLOCK_SIZE;
                }
                _ => return Err(format!("Unknown Stage 1 block tag: {t}")),
            }
        }

        if tail_offset < orig_size {
            let tail_len = orig_size - tail_offset;
            if data_cursor + tail_len > disc_real_slice.len() {
                return Err("Insufficient trailing real_data bytes".to_string());
            }
            out[tail_offset..]
                .copy_from_slice(&disc_real_slice[data_cursor..data_cursor + tail_len]);
        }

        let blocks_per_worker = (full_blocks + threads - 1) / threads;
        let bytes_per_worker = blocks_per_worker * LFG_BLOCK_SIZE;
        let main_slice = &mut out[..tail_offset];
        let plan_ref = &block_plan;

        thread::scope(|s| {
            for (w, out_chunk) in main_slice
                .chunks_mut(bytes_per_worker.max(LFG_BLOCK_SIZE))
                .enumerate()
            {
                let start_block = w * blocks_per_worker;
                let block_count = out_chunk.len() / LFG_BLOCK_SIZE;
                s.spawn(move || {
                    for local_b in 0..block_count {
                        let (tag, off) = plan_ref[start_block + local_b];
                        let dst = &mut out_chunk
                            [local_b * LFG_BLOCK_SIZE..(local_b + 1) * LFG_BLOCK_SIZE];
                        match tag {
                            BLK_ZERO => {}
                            BLK_LFG => {
                                let mut seed = [0u32; LFG_SEED_WORDS];
                                for k in 0..LFG_SEED_WORDS {
                                    let so = off + k * 4;
                                    seed[k] = u32::from_be_bytes([
                                        seeds_bytes[so],
                                        seeds_bytes[so + 1],
                                        seeds_bytes[so + 2],
                                        seeds_bytes[so + 3],
                                    ]);
                                }
                                lfg_generate_bytes(&seed, 0, dst);
                            }
                            BLK_DATA => {
                                dst.copy_from_slice(&disc_real_slice[off..off + LFG_BLOCK_SIZE]);
                            }
                            _ => {}
                        }
                    }
                });
            }
        });

        out
    } else {
        disc_real_slice.to_vec()
    };

    // --- Reverse Stage 0 (Parallel Bit-Exact Yaz0 Reconstruction into Disc Image) ---
    if let Some((_, entries, patch_tail_stream)) = stage0_info {
        // Precompute exact slice spans for each Yaz0 file
        let mut jobs: Vec<(usize, usize, [u8; 8], &[u8], &[u8], &[u8])> =
            Vec::with_capacity(entries.len());
        let mut raw_cur = 0usize;
        let mut pt_cur = 0usize;
        for e in &entries {
            let rlen = e.raw_len as usize;
            let plen = e.patch_len as usize;
            let tlen = e.tail_len as usize;
            if raw_cur + rlen > yaz0_raw_slice.len()
                || pt_cur + plen + tlen > patch_tail_stream.len()
            {
                return Err("Truncated Stage 0 Yaz0 reconstruction streams".to_string());
            }
            let raw_s = &yaz0_raw_slice[raw_cur..raw_cur + rlen];
            let patch_s = &patch_tail_stream[pt_cur..pt_cur + plen];
            let tail_s = &patch_tail_stream[pt_cur + plen..pt_cur + plen + tlen];
            raw_cur += rlen;
            pt_cur += plen + tlen;
            jobs.push((
                e.disc_offset as usize,
                e.orig_size as usize,
                e.reserved8,
                raw_s,
                patch_s,
                tail_s,
            ));
        }

        let rebuilt = parallel_map(jobs.len(), threads, |idx| {
            let (off, orig_sz, res8, raw_s, patch_s, tail_s) = jobs[idx];
            let bytes = reconstruct_yaz0_from_patch(raw_s, &res8, patch_s, tail_s)?;
            Ok::<(usize, usize, Vec<u8>), String>((off, orig_sz, bytes))
        });

        for res in rebuilt {
            let (off, orig_sz, bytes) = res?;
            if bytes.len() != orig_sz || off + orig_sz > final_out.len() {
                return Err(format!(
                    "Yaz0 reconstructed size mismatch at {off:#x}: expected {orig_sz}, got {}",
                    bytes.len()
                ));
            }
            final_out[off..off + orig_sz].copy_from_slice(&bytes);
        }
    }

    // --- Reverse Stage 0B (Parallel Bit-Exact Whole-File THP Reconstruction) ---
    if let Some((file_metas, layout_raw, skel_stream, audio_stream, gop_specs)) = stage0_thp_info {
        let decoded_gops =
            parallel_map_with_state(gop_specs.len(), threads, ThpGopWorkspace::new, |ws, idx| {
                let (expected_fcount, payload) = gop_specs[idx];
                let frames = decompress_thp_gop_with(ws, payload)?;
                if frames.len() != expected_fcount {
                    return Err(format!(
                        "THP GOP {idx} frame count mismatch: expected {expected_fcount}, got {}",
                        frames.len()
                    ));
                }
                Ok::<Vec<Vec<u8>>, String>(frames)
            });

        let mut all_frames: Vec<Vec<u8>> = Vec::new();
        for gop_res in decoded_gops {
            all_frames.extend(gop_res?);
        }

        let mut f_cur = 0usize;
        let mut l_cur = 0usize;
        let mut a_cur = 0usize;
        let mut s_cur = 0usize;

        for m in &file_metas {
            let nf = m.num_frames as usize;
            let al = m.audio_len as usize;
            let sl = m.skel_len as usize;
            if f_cur + nf > all_frames.len()
                || l_cur + nf * 16 > layout_raw.len()
                || a_cur + al > audio_stream.len()
                || s_cur + sl > skel_stream.len()
            {
                return Err("Truncated THP reconstruction stream".to_string());
            }

            let mut layout = Vec::with_capacity(nf);
            for _ in 0..nf {
                let vs = u32::from_le_bytes(layout_raw[l_cur..l_cur + 4].try_into().unwrap());
                let vl = u32::from_le_bytes(layout_raw[l_cur + 4..l_cur + 8].try_into().unwrap());
                let a_s = u32::from_le_bytes(layout_raw[l_cur + 8..l_cur + 12].try_into().unwrap());
                let a_l =
                    u32::from_le_bytes(layout_raw[l_cur + 12..l_cur + 16].try_into().unwrap());
                l_cur += 16;
                layout.push((vs, vl, a_s, a_l));
            }

            let rebuilt = reassemble_thp_file(
                m.file_size as usize,
                &layout,
                &all_frames[f_cur..f_cur + nf],
                &audio_stream[a_cur..a_cur + al],
                &skel_stream[s_cur..s_cur + sl],
            )?;
            let off = m.file_offset as usize;
            let sz = m.file_size as usize;
            if off + sz > final_out.len() {
                return Err("THP file out of disc bounds".to_string());
            }
            final_out[off..off + sz].copy_from_slice(&rebuilt);

            f_cur += nf;
            a_cur += al;
            s_cur += sl;
        }
    }

    if final_out.len() != orig_size {
        return Err(format!(
            "Decompressed size mismatch: expected {orig_size}, got {}",
            final_out.len()
        ));
    }

    let actual_checksum = fnv1a_64(&final_out);
    if actual_checksum != expected_checksum {
        return Err(format!(
            "Checksum mismatch: expected {expected_checksum:#018x}, got {actual_checksum:#018x}"
        ));
    }

    Ok(final_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_thread_determinism() {
        let mut data = Vec::with_capacity(40_000);
        for i in 0u32..10_000 {
            let word: u32 = match i % 4 {
                0 => 0x3860_0000 | (i & 0xFF),
                1 => 0x9061_0000 | ((i * 4) & 0xFF),
                2 => 0x8061_0000 | ((i * 4) & 0xFF),
                _ => 0x4E80_0020,
            };
            data.extend_from_slice(&word.to_be_bytes());
        }

        let c1 = compress_bytes(&data, 16_384, 1);
        let c4 = compress_bytes(&data, 16_384, 4);
        assert_eq!(
            c1, c4,
            "Compressed output must be thread-count deterministic"
        );
        assert!(c1.len() < data.len() / 2);

        let d1 = decompress_bytes(&c1, 1).expect("decompress 1-thread failed");
        let d4 = decompress_bytes(&c1, 4).expect("decompress 4-thread failed");
        assert_eq!(d1, data);
        assert_eq!(d4, data);
    }

    #[test]
    fn full_3stage_gc_pipeline_roundtrip() {
        let mut disc = Vec::new();
        let seed1 = [0x1234_5678u32; LFG_SEED_WORDS];
        let mut blk = vec![0u8; LFG_BLOCK_SIZE];
        lfg_generate_bytes(&seed1, 0, &mut blk);
        disc.extend_from_slice(&blk);

        let mut seed2 = seed1;
        seed2[0] = 0x9ABC_DEF0;
        lfg_generate_bytes(&seed2, 0, &mut blk);
        disc.extend_from_slice(&blk);

        disc.extend_from_slice(&vec![0u8; LFG_BLOCK_SIZE]);

        let mut asset = Vec::with_capacity(32_000);
        for i in 0u32..8000 {
            asset.extend_from_slice(&((i * 17) ^ 0x4800_0001).to_be_bytes());
        }
        disc.extend_from_slice(&asset);
        disc.extend_from_slice(&[0x77u8; 503]);
        disc.extend_from_slice(&asset);
        disc.extend_from_slice(&[0x33u8; 211]);

        let (c1, st) = compress_bytes_with_stats(&disc, 32_768, 1);
        let c4 = compress_bytes(&disc, 32_768, 4);
        assert_eq!(c1, c4, "Pipeline must be thread-count deterministic");
        assert_eq!(st.lfg_blocks, 2);
        assert_eq!(st.zero_blocks, 1);
        assert!(
            st.dedup_enabled,
            "FastCDC dedup should activate on shifted copies"
        );
        assert!(
            c1.len() < 12_000,
            "Expected massive compression, got {} bytes",
            c1.len()
        );

        let restored = decompress_bytes(&c1, 4).expect("3-stage decompress failed");
        assert_eq!(restored, disc);
    }
}

#[test]
fn arm_to_lz_fallback_uses_final_length() {
    let x = [17, 0, 0, 235].repeat(32768);
    assert_eq!(apply_best_transform(&x, true).0, 7);
    let (a, _) = compress_chunks_parallel(&x, x.len(), 1, false, true, false);
    let (mode, tid, n, m, data) = &a[0];
    assert_eq!(*tid, 5);
    assert!(*m < *n);
    assert_eq!(
        decompress_chunks_parallel(&[(*mode, *tid, *n as usize, *m as usize, data)], x.len(), 1)
            .unwrap(),
        x
    );
}
