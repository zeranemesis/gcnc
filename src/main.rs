use gcnc_core::{archive, collection, default_threads, gc_disc, gc_lfg, reader};
use std::env;
use std::fs;
use std::process;

use std::time::Instant;

use gcnc_core::format::{
    compress_bytes_with_stats, decompress_bytes, fnv1a_64, CompressStats, DEFAULT_CHUNK_SIZE,
};

fn print_usage() {
    eprintln!(
        "Native Neuro v{} - Deterministic pure-integer neural compressor (PC / Android / GC / 3DS / CIA / NDS)",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!();
    eprintln!("Usage:");
    eprintln!("  native-neuro <game1> [game2 ...]                               (1-click automatic 100% pure-neural GC14 -> <game1>.gcnc)");
    eprintln!("  native-neuro auto|compact|hybrid|cuda <input> <output.gcnc> [threads]");
    eprintln!("  native-neuro ncm <output.gcnc> <threads> <game1> [game2 ...]   (100% pure-integer NCM + automatic Yaz0/LZ11/LZ10/zlib/LFG extraction)");
    eprintln!("  native-neuro best|smart|portable|neural|expert|archive|vision|motion|motion2|motion3|assets|shared <output.gcnc> <threads> <game1> [game2 ...]");
    eprintln!("  native-neuro library <output.gcnc> <threads> <game1> <game2> ...");
    eprintln!("  native-neuro list [--json] <library.gcnc>");
    eprintln!("  native-neuro extract <library.gcnc> <output> <game_id> [threads]");
    eprintln!("  native-neuro compress|play <input> <output.gcnc> [chunk_kb] [threads] [frame_MiB]");
    eprintln!("  native-neuro decompress <input.gcnc> <output> [threads]");
    eprintln!("  native-neuro read <input.gcnc> <output> <offset> <length> [threads] [game_id]");
    eprintln!("  native-neuro folder <games folder> <archives folder> [threads]  (groups similar games, resumable)");
    eprintln!("  native-neuro extract-all <archive.gcnc> <folder> [threads]");
    eprintln!("  native-neuro groups <game1> <game2> ...");
    eprintln!("  native-neuro protect-strong <archive> <output.gcr>");
    eprintln!("  native-neuro protect <archive> <output.gcr>");
    eprintln!("  native-neuro repair <archive> <input.gcr> <new.gcnc>");
    eprintln!("  native-neuro verify <archive> [expected_archive_sha256]");
    eprintln!("  native-neuro latency <input.gcnc> [game_id]");
    eprintln!("  native-neuro bench <input> [chunk_kb] [threads]");
    eprintln!("  native-neuro inspect <disc.iso>");
}

fn print_stage_stats(st: &CompressStats) {
    println!(
        "MLP / linear / pooled / ARM / fast = {:?}, CTR transforms {}",
        st.profiles, st.ctr_chunks
    );
    if st.thp_frames > 0 {
        println!(
            "Stage 0B (THP):   {} MJPEG frames losslessly recoded ({:.2} MiB -> {:.2} MiB, -{:.2} MiB saved!)",
            st.thp_frames,
            st.thp_orig_bytes as f64 / 1048576.0,
            st.thp_comp_bytes as f64 / 1048576.0,
            (st.thp_orig_bytes.saturating_sub(st.thp_comp_bytes)) as f64 / 1048576.0
        );
    }
    if st.yaz0_files > 0 {
        println!(
            "Stage 0 (Yaz0):   {} .szs files unpacked ({:.2} MiB Yaz0 -> {:.2} MiB raw, {:.2} MiB sparse patch)",
            st.yaz0_files,
            st.yaz0_orig_bytes as f64 / 1048576.0,
            st.yaz0_raw_bytes as f64 / 1048576.0,
            st.yaz0_patch_bytes as f64 / 1048576.0
        );
    }
    if st.lfg_blocks > 0 || st.zero_blocks > 0 {
        println!(
            "Stage 1 (Disc):   {} LFG blocks ({:.2} MiB -> {:.2} MiB seeds), {} zero/masked blocks -> real data {:.2} MiB",
            st.lfg_blocks,
            (st.lfg_blocks * 32768) as f64 / 1048576.0,
            (st.lfg_blocks * 68) as f64 / 1048576.0,
            st.zero_blocks,
            st.real_data_size as f64 / 1048576.0
        );
    }
    if st.dedup_enabled {
        println!(
            "Stage 2 (Dedup):  {:.2} MiB -> {:.2} MiB unique (-{:.2} MiB duplicates removed)",
            st.real_data_size as f64 / 1048576.0,
            st.unique_data_size as f64 / 1048576.0,
            (st.real_data_size.saturating_sub(st.unique_data_size)) as f64 / 1048576.0
        );
    }
    println!(
        "Stage 3 (Neural): {} neural chunks ({} LZ-hybrid, {} PPC, {} stride), {} fast-skipped, {} other raw",
        st.neural_chunks,
        st.lz_chunks,
        st.ppc_chunks,
        st.stride_chunks,
        st.fast_skip_chunks,
        st.raw_chunks.saturating_sub(st.fast_skip_chunks)
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }
    // 1-click / drag-and-drop automatic mode: `native-neuro <game1> [game2 ...]` -> `<game1>.gcnc` in 100% pure-neural GC14!
    let known_cmd = matches!(
        args[1].as_str(),
        "auto"
            | "compact"
            | "hybrid"
            | "cuda"
            | "ncm"
            | "best"
            | "smart"
            | "portable"
            | "neural"
            | "expert"
            | "archive"
            | "vision"
            | "motion"
            | "motion2"
            | "motion3"
            | "assets"
            | "shared"
            | "library"
            | "list"
            | "extract"
            | "compress"
            | "play"
            | "decompress"
            | "read"
            | "groups"
            | "folder"
            | "extract-all"
            | "protect-strong"
            | "protect"
            | "repair"
            | "verify"
            | "latency"
            | "bench"
            | "inspect"
    );
    if !known_cmd && std::path::Path::new(&args[1]).is_file() {
        let out = format!("{}.gcnc", args[1]);
        let mut synth = vec![
            args[0].clone(),
            "ncm".into(),
            out,
            default_threads().to_string(),
        ];
        synth.extend_from_slice(&args[1..]);
        if let Err(e) = collection::run(&synth) {
            eprintln!("Error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() < 3 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "extract-all" => {
            if let Err(e) = gcnc_core::solid::extract_all(&args[2..]) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "folder" => {
            if let Err(e) = gcnc_core::grouping::folder(&args[2..]) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "groups" => {
            if let Err(e) = gcnc_core::grouping::groups(&args[2..]) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "protect" | "protect-strong" | "repair" => {
            if let Err(e) = gcnc_core::recovery::run(&args) {
                eprintln!("Recovery failed: {e}");
                process::exit(1);
            }
        }
        "verify" => {
            if let Err(e) = gcnc_core::integrity::verify(&args[2], args.get(3).map(String::as_str))
            {
                eprintln!("Verification failed: {e}");
                process::exit(1);
            }
        }
        "latency" => {
            if let Err(e) = reader::bench(&args) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "cuda" | "auto" | "compact" | "hybrid" | "library" | "ncm" | "best" | "smart"
        | "shared" | "assets" | "motion3" | "motion2" | "motion" | "vision" | "archive"
        | "expert" | "neural" | "portable" | "list" => {
            if let Err(e) = collection::run(&args) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "extract" | "compress" | "play" | "read" | "decompress" => {
            if let Err(e) = archive::run(&args) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "bench" => {
            let input_path = &args[2];
            let chunk_size = args
                .get(3)
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|kb| (4..=4096).contains(kb))
                .map(|kb| kb * 1024)
                .unwrap_or(DEFAULT_CHUNK_SIZE);
            let threads = args
                .get(4)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(default_threads)
                .clamp(1, 256);

            let data = fs::read(input_path).unwrap_or_else(|e| {
                eprintln!("Failed to read {input_path}: {e}");
                process::exit(1);
            });

            let t0 = Instant::now();
            let (compressed, stats) = compress_bytes_with_stats(&data, chunk_size, threads);
            let dt_c = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let restored = decompress_bytes(&compressed, threads).unwrap_or_else(|e| {
                eprintln!("Decompression failed: {e}");
                process::exit(1);
            });
            let dt_d = t1.elapsed().as_secs_f64();

            assert_eq!(data, restored, "BIT-EXACT MISMATCH!");

            let ratio = (compressed.len() as f64 / data.len().max(1) as f64) * 100.0;
            let savings = 100.0 - ratio;
            let mb = data.len() as f64 / (1024.0 * 1024.0);
            println!("File:       {input_path}");
            print_stage_stats(&stats);
            println!("Original:   {} bytes ({:.2} MiB)", data.len(), mb);
            println!(
                "Compressed: {} bytes ({:.2} MiB, {:.2}% of original, -{:.2}% saved)",
                compressed.len(),
                compressed.len() as f64 / 1048576.0,
                ratio,
                savings
            );
            println!(
                "Compress:   {:.2}s ({:.2} MiB/s, {} threads, chunk {} KiB)",
                dt_c,
                mb / dt_c.max(1e-9),
                threads,
                chunk_size / 1024
            );
            println!(
                "Decompress: {:.2}s ({:.2} MiB/s, {} threads)",
                dt_d,
                mb / dt_d.max(1e-9),
                threads
            );
            println!(
                "Verify:     BIT-EXACT OK (FNV-1a {:#018x}, archive hash {:#018x})",
                fnv1a_64(&data),
                fnv1a_64(&compressed)
            );
        }
        "inspect" => {
            let input_path = &args[2];
            let data = fs::read(input_path).unwrap_or_else(|e| {
                eprintln!("Failed to read {input_path}: {e}");
                process::exit(1);
            });
            let hdr = gc_disc::parse_header(&data).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            println!("Game ID:    {}{}", hdr.game_id, hdr.maker_code);
            println!("Title:      {}", hdr.title);
            println!(
                "Disc size:  {} bytes ({:.2} MiB)",
                data.len(),
                data.len() as f64 / 1048576.0
            );
            println!("DOL offset: {:#x}", hdr.dol_offset);
            if let Some(dol) = gc_disc::parse_dol(&data, hdr.dol_offset) {
                println!(
                    "DOL size:   {} bytes ({} text, {} data sections)",
                    dol.total_size,
                    dol.text_sections.len(),
                    dol.data_sections.len()
                );
            }
            println!(
                "FST offset: {:#x} (size {} bytes)",
                hdr.fst_offset, hdr.fst_size
            );

            let files = gc_disc::parse_fst(&data, &hdr).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            let total_files_bytes: usize = files.iter().map(|f| f.size).sum();
            println!(
                "FST files:  {} files, total payload = {} bytes ({:.2} MiB, {:.2}% of disc)",
                files.len(),
                total_files_bytes,
                total_files_bytes as f64 / 1048576.0,
                (total_files_bytes as f64 / data.len() as f64) * 100.0
            );

            // Group by extension
            let mut by_ext: std::collections::BTreeMap<String, (usize, usize)> =
                std::collections::BTreeMap::new();
            let mut yaz0_count = 0usize;
            let mut yaz0_bytes = 0usize;
            for f in &files {
                let ext = f
                    .path
                    .rsplit('.')
                    .next()
                    .filter(|_| f.path.contains('.'))
                    .unwrap_or("(none)")
                    .to_ascii_lowercase();
                let e = by_ext.entry(ext).or_insert((0, 0));
                e.0 += 1;
                e.1 += f.size;
                if f.size >= 4
                    && f.offset + 4 <= data.len()
                    && &data[f.offset..f.offset + 4] == b"Yaz0"
                {
                    yaz0_count += 1;
                    yaz0_bytes += f.size;
                }
            }
            let mut ext_vec: Vec<_> = by_ext.into_iter().collect();
            ext_vec.sort_by_key(|a| std::cmp::Reverse(a.1 .1));
            println!("\nTop file types:");
            for (ext, (cnt, sz)) in ext_vec.iter().take(12) {
                println!(
                    "  .{:<8} {:>5} files  {:>10} bytes ({:.2} MiB)",
                    ext,
                    cnt,
                    sz,
                    *sz as f64 / 1048576.0
                );
            }
            println!(
                "Yaz0 compressed files: {} files, {} bytes ({:.2} MiB)",
                yaz0_count,
                yaz0_bytes,
                yaz0_bytes as f64 / 1048576.0
            );
            println!("\nFST listing (first 16):");
            for f in files.iter().take(16) {
                let magic = if f.offset + 4 <= data.len() {
                    format!(
                        "{:02x}{:02x}{:02x}{:02x}",
                        data[f.offset],
                        data[f.offset + 1],
                        data[f.offset + 2],
                        data[f.offset + 3]
                    )
                } else {
                    "----".to_string()
                };
                println!(
                    "  {:#010x} {:>10} bytes [magic {}] {}",
                    f.offset, f.size, magic, f.path
                );
            }

            // Deduplication analysis on non-LFG 4 KiB blocks (and 1 KiB blocks)
            let mut seen_4k = std::collections::HashSet::new();
            let mut total_real_4k = 0usize;
            let mut unique_real_4k = 0usize;
            let mut zero_4k = 0usize;
            for b in 0..(data.len() / 0x8000) {
                let blk = &data[b * 0x8000..(b + 1) * 0x8000];
                if gc_lfg::detect_lfg_block(blk).is_some() {
                    continue;
                }
                for sub in blk.chunks_exact(4096) {
                    total_real_4k += 1;
                    if sub.iter().all(|&x| x == 0) {
                        zero_4k += 1;
                    } else {
                        let h = fnv1a_64(sub);
                        if seen_4k.insert(h) {
                            unique_real_4k += 1;
                        }
                    }
                }
            }
            println!(
                "\nNon-LFG 4 KiB sub-blocks: total={} ({:.2} MiB), zero={} ({:.2} MiB), unique={} ({:.2} MiB), dup_saved={:.2} MiB",
                total_real_4k,
                (total_real_4k * 4096) as f64 / 1048576.0,
                zero_4k,
                (zero_4k * 4096) as f64 / 1048576.0,
                unique_real_4k,
                (unique_real_4k * 4096) as f64 / 1048576.0,
                ((total_real_4k - zero_4k - unique_real_4k) * 4096) as f64 / 1048576.0
            );

            // Find largest gap between FST files to inspect GameCube junk data
            let mut max_gap = (0usize, 0usize);
            let mut prev_end = hdr.fst_offset + hdr.fst_size;
            for f in &files {
                if f.offset > prev_end {
                    let gap = f.offset - prev_end;
                    if gap > max_gap.1 {
                        max_gap = (prev_end, gap);
                    }
                }
                prev_end = prev_end.max(f.offset + f.size);
            }
            if data.len() > prev_end && data.len() - prev_end > max_gap.1 {
                max_gap = (prev_end, data.len() - prev_end);
            }
            println!(
                "\nLargest unused gap: offset {:#x}, size {} bytes ({:.2} MiB)",
                max_gap.0,
                max_gap.1,
                max_gap.1 as f64 / 1048576.0
            );

            // Check LFG recurrence at 32 KiB-aligned boundary inside largest gap
            let aligned = (max_gap.0 + 0x7FFF) & !0x7FFF;
            if aligned + 0x40000 <= max_gap.0 + max_gap.1 {
                let sample = &data[aligned..aligned + 0x10000];
                let words_be: Vec<u32> = sample
                    .chunks_exact(4)
                    .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let mut match_489 = 0usize;
                let mut match_32 = 0usize;
                let mut total = 0usize;
                for i in 521..words_be.len() {
                    total += 1;
                    if words_be[i] == (words_be[i - 521] ^ words_be[i - 489]) {
                        match_489 += 1;
                    }
                    if words_be[i] == (words_be[i - 521] ^ words_be[i - 32]) {
                        match_32 += 1;
                    }
                }
                let zero_bytes = sample.iter().filter(|&&b| b == 0).count();
                println!(
                    "Gap probe @ {:#x}: zero_bytes={}/{}, LFG(521,489)={}/{}, LFG(521,32)={}/{}",
                    aligned,
                    zero_bytes,
                    sample.len(),
                    match_489,
                    total,
                    match_32,
                    total
                );
                print!("First 32 bytes @ {:#x}: ", aligned);
                for b in &sample[..32] {
                    print!("{:02x} ", b);
                }
                println!();
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
