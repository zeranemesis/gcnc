#![allow(dead_code)]
//! From-scratch GameCube Disc (ISO/GCM) header, FST (File System Table), and DOL parser.

pub const GC_DISC_MAGIC: u32 = 0xC233_9F3D;
pub const GC_MAGIC_OFFSET: usize = 0x001C;
pub const GC_DISC_SIZE: usize = 1_459_978_240;

#[derive(Debug, Clone)]
pub struct GcDiscHeader {
    pub game_id: String,
    pub maker_code: String,
    pub disc_number: u8,
    pub disc_version: u8,
    pub title: String,
    pub dol_offset: usize,
    pub fst_offset: usize,
    pub fst_size: usize,
}

#[derive(Debug, Clone)]
pub struct FstFile {
    pub path: String,
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone)]
pub struct DolLayout {
    pub text_sections: Vec<(usize, usize)>, // (file_offset, size)
    pub data_sections: Vec<(usize, usize)>, // (file_offset, size)
    pub total_size: usize,
}

#[inline]
fn read_be_u32(data: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

/// Returns true if `data` begins with a valid GameCube disc header.
pub fn is_gc_disc(data: &[u8]) -> bool {
    data.len() >= 0x440 && read_be_u32(data, GC_MAGIC_OFFSET) == GC_DISC_MAGIC
}

/// Parse the GameCube disc header at offset 0.
pub fn parse_header(data: &[u8]) -> Result<GcDiscHeader, String> {
    if !is_gc_disc(data) {
        return Err("Not a valid GameCube disc image (missing 0xC2339F3D magic)".to_string());
    }
    let game_id = String::from_utf8_lossy(&data[0x00..0x04]).into_owned();
    let maker_code = String::from_utf8_lossy(&data[0x04..0x06]).into_owned();
    let disc_number = data[0x06];
    let disc_version = data[0x07];

    let title_bytes = &data[0x20..0x400];
    let title_end = title_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(title_bytes.len());
    let title = String::from_utf8_lossy(&title_bytes[..title_end]).into_owned();

    let dol_offset = read_be_u32(data, 0x0420) as usize;
    let fst_offset = read_be_u32(data, 0x0424) as usize;
    let fst_size = read_be_u32(data, 0x0428) as usize;

    Ok(GcDiscHeader {
        game_id,
        maker_code,
        disc_number,
        disc_version,
        title,
        dol_offset,
        fst_offset,
        fst_size,
    })
}

/// Parse the `.dol` executable header at `dol_offset` inside `data`.
pub fn parse_dol(data: &[u8], dol_offset: usize) -> Option<DolLayout> {
    if dol_offset + 0x100 > data.len() {
        return None;
    }
    let mut text_sections = Vec::new();
    let mut data_sections = Vec::new();
    let mut max_end = 0x100usize;

    // 7 text sections: offsets at 0x00..0x1C, sizes at 0x90..0xAC
    for i in 0..7 {
        let off = read_be_u32(data, dol_offset + i * 4) as usize;
        let size = read_be_u32(data, dol_offset + 0x90 + i * 4) as usize;
        if size > 0 && dol_offset + off + size <= data.len() {
            text_sections.push((dol_offset + off, size));
            max_end = max_end.max(off + size);
        }
    }

    // 11 data sections: offsets at 0x1C..0x48, sizes at 0xAC..0xD8
    for i in 0..11 {
        let off = read_be_u32(data, dol_offset + 0x1C + i * 4) as usize;
        let size = read_be_u32(data, dol_offset + 0xAC + i * 4) as usize;
        if size > 0 && dol_offset + off + size <= data.len() {
            data_sections.push((dol_offset + off, size));
            max_end = max_end.max(off + size);
        }
    }

    Some(DolLayout {
        text_sections,
        data_sections,
        total_size: max_end,
    })
}

/// Parse all files from the GameCube File System Table (FST).
pub fn parse_fst(data: &[u8], hdr: &GcDiscHeader) -> Result<Vec<FstFile>, String> {
    let fst_off = hdr.fst_offset;
    let fst_end = fst_off.saturating_add(hdr.fst_size);
    if fst_off == 0 || fst_end > data.len() || hdr.fst_size < 12 {
        return Err("Invalid FST bounds".to_string());
    }

    let num_entries = read_be_u32(data, fst_off + 8) as usize;
    let str_table_off = fst_off + num_entries * 12;
    if str_table_off > fst_end {
        return Err("FST entry count exceeds FST size".to_string());
    }

    let mut files = Vec::new();
    // Directory stack: (dir_name, next_entry_after_dir)
    let mut dir_stack: Vec<(String, usize)> = Vec::new();

    for idx in 1..num_entries {
        while let Some(&(_, end_idx)) = dir_stack.last() {
            if idx >= end_idx {
                dir_stack.pop();
            } else {
                break;
            }
        }

        let entry_off = fst_off + idx * 12;
        let flags_and_name = read_be_u32(data, entry_off);
        let is_dir = (flags_and_name >> 24) != 0;
        let name_off = (flags_and_name & 0x00FF_FFFF) as usize;
        let field1 = read_be_u32(data, entry_off + 4) as usize;
        let field2 = read_be_u32(data, entry_off + 8) as usize;

        let name_start = str_table_off + name_off;
        let name = if name_start < fst_end {
            let slice = &data[name_start..fst_end];
            let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            String::from_utf8_lossy(&slice[..nul]).into_owned()
        } else {
            format!("unknown_{idx}")
        };

        if is_dir {
            dir_stack.push((name, field2));
        } else {
            let mut full_path = String::new();
            for (d, _) in &dir_stack {
                full_path.push_str(d);
                full_path.push('/');
            }
            full_path.push_str(&name);
            files.push(FstFile {
                path: full_path,
                offset: field1,
                size: field2,
            });
        }
    }

    files.sort_by_key(|f| f.offset);
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_filter::{chunk_entropy_and_matches, is_incompressible_fast};
    use crate::dedup;
    use crate::gc_lfg::{detect_lfg_block, LFG_BLOCK_SIZE};
    use crate::gc_yaz0::{encode_token_patch, parse_yaz0, YAZ0_MAGIC};
    use std::time::Instant;

    #[test]
    fn deep_profile_sunshine() {
        let path = "testdata/sunshine.iso";
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let hdr = parse_header(&data).unwrap();
        let files = parse_fst(&data, &hdr).unwrap();

        // 1. Inspect THP structure (MJPEG vs ADPCM audio vs headers/padding)
        let mut thp_files = 0usize;
        let mut thp_total_bytes = 0usize;
        let mut thp_video_bytes = 0usize;
        let mut thp_audio_bytes = 0usize;
        let mut thp_frames = 0usize;
        let mut thp_ff00_count = 0usize;

        for f in &files {
            if !f.path.ends_with(".thp") || f.offset + f.size > data.len() || f.size < 48 {
                continue;
            }
            let s = &data[f.offset..f.offset + f.size];
            if &s[0..4] != b"THP\0" {
                continue;
            }
            thp_files += 1;
            thp_total_bytes += s.len();
            let num_frames = read_be_u32(s, 0x14) as usize;
            let first_frame_size = read_be_u32(s, 0x18) as usize;
            let comp_info_off = read_be_u32(s, 0x20) as usize;
            let first_frame_off = read_be_u32(s, 0x28) as usize;

            let has_audio = if comp_info_off + 20 <= s.len() {
                let ncomp = read_be_u32(s, comp_info_off) as usize;
                (0..ncomp.min(16)).any(|k| s[comp_info_off + 4 + k] == 1)
            } else {
                false
            };

            let mut foff = first_frame_off;
            let mut fsize = first_frame_size;
            for _ in 0..num_frames {
                if foff + 16 > s.len() || fsize < 16 || foff + fsize > s.len() {
                    break;
                }
                let next_fsize = read_be_u32(s, foff) as usize;
                let vid_sz = read_be_u32(s, foff + 8) as usize;
                let aud_sz = if has_audio {
                    read_be_u32(s, foff + 12) as usize
                } else {
                    0
                };
                let vid_start = foff + if has_audio { 16 } else { 12 };
                thp_video_bytes += vid_sz;
                thp_audio_bytes += aud_sz;
                thp_frames += 1;
                if vid_start + vid_sz <= s.len() {
                    let v = &s[vid_start..vid_start + vid_sz];
                    for w in v.windows(2) {
                        if w[0] == 0xFF && w[1] == 0x00 {
                            thp_ff00_count += 1;
                        }
                    }
                }
                foff += fsize;
                fsize = next_fsize;
            }
        }

        println!("=== THP VIDEO BREAKDOWN ({thp_files} files, {thp_frames} frames) ===");
        println!(
            "  Total THP:      {:.2} MiB",
            thp_total_bytes as f64 / 1048576.0
        );
        println!(
            "  MJPEG video:    {:.2} MiB ({:.1}%)",
            thp_video_bytes as f64 / 1048576.0,
            thp_video_bytes as f64 * 100.0 / thp_total_bytes.max(1) as f64
        );
        println!(
            "  THP ADPCM aud:  {:.2} MiB ({:.1}%)",
            thp_audio_bytes as f64 / 1048576.0,
            thp_audio_bytes as f64 * 100.0 / thp_total_bytes.max(1) as f64
        );
        println!(
            "  Headers/pad:    {:.2} MiB",
            (thp_total_bytes.saturating_sub(thp_video_bytes + thp_audio_bytes)) as f64 / 1048576.0
        );
        println!(
            "  JPEG FF00 pad:  {:.2} MiB (pure byte-stuffing)",
            thp_ff00_count as f64 / 1048576.0
        );

        // 2. Measure exact timing of Stage 0, Stage 1, Stage 2 (without running Stage 3)
        let t0 = Instant::now();
        let mut yaz0_raw = Vec::new();
        let mut yaz0_patch = 0usize;
        let mut yaz0_count = 0usize;
        let mut spans = Vec::new();
        let mut last_end = 0usize;
        for f in &files {
            if f.size >= 256
                && f.offset >= last_end
                && f.offset + f.size <= data.len()
                && &data[f.offset..f.offset + 4] == YAZ0_MAGIC
            {
                if let Some(p) = parse_yaz0(&data[f.offset..f.offset + f.size]) {
                    let patch = encode_token_patch(&p.raw, &p.tokens);
                    yaz0_patch += patch.len() + p.tail.len();
                    yaz0_raw.extend_from_slice(&p.raw);
                    spans.push((f.offset, f.offset + f.size));
                    yaz0_count += 1;
                    last_end = f.offset + f.size;
                }
            }
        }
        let dt0 = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut lfg = 0usize;
        for b in 0..(data.len() / LFG_BLOCK_SIZE) {
            let slice = &data[b * LFG_BLOCK_SIZE..(b + 1) * LFG_BLOCK_SIZE];
            if detect_lfg_block(slice).is_some() {
                lfg += 1;
            }
        }
        let dt1 = t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let d_yaz = dedup::deduplicate(&yaz0_raw);
        let dt2_yaz = t2.elapsed().as_secs_f64();

        // Check how many non-skipped THP chunks exist and their H0 distribution
        let mut thp_h0_buckets = [0usize; 6]; // <5, 5-6, 6-7, 7-7.4, 7.4-7.65, >=7.65
        let mut thp_nonskip_bytes = 0usize;
        for f in &files {
            if !f.path.ends_with(".thp") || f.offset + f.size > data.len() {
                continue;
            }
            for ch in data[f.offset..f.offset + f.size].chunks(256 * 1024) {
                let (h0, _) = chunk_entropy_and_matches(ch);
                let b = if h0 < 5 * 256 {
                    0
                } else if h0 < 6 * 256 {
                    1
                } else if h0 < 7 * 256 {
                    2
                } else if h0 < (7 * 256 + 102) {
                    3
                } else if h0 < (7 * 256 + 166) {
                    4
                } else {
                    5
                };
                thp_h0_buckets[b] += 1;
                if !is_incompressible_fast(ch) {
                    thp_nonskip_bytes += ch.len();
                }
            }
        }

        // Check unique unpacked .szs chunks compressibility & size
        let mut szs_neural_chunks = 0usize;
        let mut szs_skip_chunks = 0usize;
        for ch in d_yaz.unique_stream.chunks(256 * 1024) {
            if is_incompressible_fast(ch) {
                szs_skip_chunks += 1;
            } else {
                szs_neural_chunks += 1;
            }
        }

        println!("\n=== TIMING & WORKLOAD BREAKDOWN ===");
        println!(
            "  Stage 0 (1T Yaz0 unpack+patch, {yaz0_count} files): {:.2}s (patch {:.2} MiB)",
            dt0,
            yaz0_patch as f64 / 1048576.0
        );
        println!(
            "  Stage 1 (1T LFG scan, {lfg} blocks):                {:.2}s",
            dt1
        );
        println!(
            "  Stage 2 (1T FastCDC on Yaz0 raw {:.2} MiB -> {:.2} MiB): {:.2}s",
            yaz0_raw.len() as f64 / 1048576.0,
            d_yaz.unique_stream.len() as f64 / 1048576.0,
            dt2_yaz
        );
        println!(
            "  THP H0 buckets [<5, 5-6, 6-7, 7-7.4, 7.4-7.65, >=7.65]: {:?}",
            thp_h0_buckets
        );
        println!(
            "  THP chunks sent to neural engine: {:.2} MiB",
            thp_nonskip_bytes as f64 / 1048576.0
        );
        println!("  Unique .szs chunks: {szs_neural_chunks} neural, {szs_skip_chunks} fast-skipped ({:.2} MiB total)", d_yaz.unique_stream.len() as f64 / 1048576.0);
    }

    #[test]
    fn inspect_thp_jpeg_frame() {
        let path = "testdata/sunshine.iso";
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let hdr = parse_header(&data).unwrap();
        let files = parse_fst(&data, &hdr).unwrap();
        for f in &files {
            if !f.path.ends_with(".thp") {
                continue;
            }
            let s = &data[f.offset..f.offset + f.size];
            if &s[0..4] != b"THP\0" {
                continue;
            }
            let num_frames = read_be_u32(s, 0x14) as usize;
            let fsize = read_be_u32(s, 0x18) as usize;
            let comp_off = read_be_u32(s, 0x20) as usize;
            let foff = read_be_u32(s, 0x28) as usize;
            let ncomp = read_be_u32(s, comp_off) as usize;
            let has_audio = (0..ncomp.min(16)).any(|k| s[comp_off + 4 + k] == 1);
            let vid_sz = read_be_u32(s, foff + 8) as usize;
            let vid_start = foff + if has_audio { 16 } else { 12 };
            let vid = &s[vid_start..vid_start + vid_sz];
            println!(
                "THP file: {} ({num_frames} frames, first frame size={fsize}, vid_sz={vid_sz})",
                f.path
            );

            // Parse JPEG markers up to SOS (0xFF 0xDA)
            let mut p = 0usize;
            while p + 2 <= vid.len() {
                if vid[p] != 0xFF {
                    println!("  Non-FF at {p:#x}: {:02x}", vid[p]);
                    break;
                }
                let marker = vid[p + 1];
                p += 2;
                if marker == 0xD8 || marker == 0xD9 {
                    println!("  Marker FF {:02X} @ {:#x}", marker, p - 2);
                    if marker == 0xD9 {
                        break;
                    }
                    continue;
                }
                let seg_len = u16::from_be_bytes([vid[p], vid[p + 1]]) as usize;
                println!("  Marker FF {:02X} @ {:#x}, len={seg_len}", marker, p - 2);
                if marker == 0xC0 && seg_len >= 11 {
                    let prec = vid[p + 2];
                    let h = u16::from_be_bytes([vid[p + 3], vid[p + 4]]);
                    let w = u16::from_be_bytes([vid[p + 5], vid[p + 6]]);
                    let nc = vid[p + 7];
                    print!("    SOF0: {w}x{h}, prec={prec}, comps={nc}: ");
                    for c in 0..nc as usize {
                        let cid = vid[p + 8 + c * 3];
                        let samp = vid[p + 9 + c * 3];
                        let qt = vid[p + 10 + c * 3];
                        print!("(id={cid}, {}x{}, qt={qt}) ", samp >> 4, samp & 0xF);
                    }
                    println!();
                }
                p += seg_len;
                if marker == 0xDA {
                    println!(
                        "  SOS scan starts at {p:#x}, remaining={} bytes, last 8 bytes: {:02x?}",
                        vid.len() - p,
                        &vid[vid.len().saturating_sub(8)..]
                    );
                    let scan = &vid[p..vid.len().saturating_sub(2)];
                    let ff_total = scan.iter().filter(|&&b| b == 0xFF).count();
                    let ff00 = scan
                        .windows(2)
                        .filter(|w| w[0] == 0xFF && w[1] == 0x00)
                        .count();
                    let ffd9 = scan
                        .windows(2)
                        .filter(|w| w[0] == 0xFF && w[1] == 0xD9)
                        .count();
                    println!("  Scan stats: FF_total={ff_total}, FF00={ff00}, FFD9_inside={ffd9}");
                    break;
                }
            }
            break;
        }
    }
}
