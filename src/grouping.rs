//! Content anchors are advice only. Actual archive references always use SHA-256.
use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn anchors(f: &mut File, set: &mut HashSet<u64>) -> std::io::Result<()> {
    let mut buf = vec![0; 1 << 20];
    let mut fp = 0u64;
    f.rewind()?;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            fp = (fp << 1).wrapping_add(crate::dedup::GEAR[b as usize]);
            if fp >> 50 == 0 {
                set.insert(fp);
            }
        }
        if set.len() >= 65536 {
            break;
        }
    }
    Ok(())
}

/// Anchors and unpacked size of one input, looking inside `.zip`, `.gcz` and `.rvz` files.
fn sketch(path: &Path, tmp: &Path) -> std::result::Result<(HashSet<u64>, u64), String> {
    let run = || -> Result<(HashSet<u64>, u64)> {
        let mut files = match crate::unzip::members(path, tmp)? {
            Some(v) => v.into_iter().map(|(_, f)| f).collect(),
            None => vec![File::open(path)?],
        };
        let (mut set, mut size) = (HashSet::new(), 0);
        for f in &mut files {
            size += f.metadata()?.len();
            anchors(f, &mut set)?;
        }
        Ok((set, size))
    };
    run().map_err(|e| format!("{}: {e}", path.display()))
}

/// Pairs sharing at least 16 anchors and 5% of the smaller set: `(per mille, earlier, later)`.
fn pairs(all: &[HashSet<u64>]) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for (i, s) in all.iter().enumerate() {
        for (j, t) in all.iter().enumerate().take(i) {
            let n = s.intersection(t).count();
            let score = 1000 * n / s.len().min(t.len()).max(1);
            if n >= 16 && score >= 50 {
                out.push((score, j, i));
            }
        }
    }
    out.sort_unstable_by_key(|&(score, j, i)| (std::cmp::Reverse(score), j, i));
    out
}

pub fn groups(paths: &[String]) -> Result<()> {
    if paths.len() < 2 {
        return Err("provide at least two images".into());
    }
    let mut all = Vec::new();
    for p in paths {
        all.push(sketch(Path::new(p), &std::env::temp_dir())?.0);
    }
    let pairs = pairs(&all);
    println!(
        "{} suggested pairs (common anchors relative to smaller set)",
        pairs.len()
    );
    for (score, j, i) in pairs {
        println!(
            "{}.{:01}%  {:?}  {:?}",
            score / 10,
            score % 10,
            paths[j],
            paths[i]
        );
    }
    Ok(())
}

/// Sharing (per mille) that is worth a common archive.
const MIN_SHARED: usize = 150;
const MAX_GAMES: usize = 8;
/// A small archive stays quick to verify and a damaged one costs few games.
const MAX_BYTES: u64 = 2 << 30;

/// Greedy clusters, closest pairs first. Every input appears once, in order.
fn cluster(all: &[HashSet<u64>], sizes: &[u64]) -> Vec<Vec<usize>> {
    let mut of: Vec<usize> = (0..all.len()).collect();
    let mut sets: Vec<Vec<usize>> = (0..all.len()).map(|i| vec![i]).collect();
    for (score, a, b) in pairs(all) {
        let (a, b) = (of[a].min(of[b]), of[a].max(of[b]));
        let bytes: u64 = sets[a].iter().chain(&sets[b]).map(|&i| sizes[i]).sum();
        if score < MIN_SHARED || a == b || bytes > MAX_BYTES || sets[a].len() + sets[b].len() > MAX_GAMES {
            continue;
        }
        let moved = std::mem::take(&mut sets[b]);
        for &i in &moved {
            of[i] = a;
        }
        sets[a].extend(moved);
        sets[a].sort_unstable();
    }
    sets.retain(|s| !s.is_empty());
    sets
}

const GAMES: &[&str] = &[
    "3ds", "bin", "cci", "chd", "cia", "ciso", "cso", "cxi", "dsi", "gb", "gba", "gbc", "gcm", "gcz", "gen",
    "img", "iso", "md", "n64", "nds", "nes", "nro", "nsp", "pbp", "rvz", "sfc", "smc", "srl", "v64", "wad",
    "wbfs", "wia", "xci", "z64", "zip",
];

/// `gcnc folder <games> <archives> [threads]`: one archive per game, or per set of similar games.
/// The games are only read. Existing archives are kept, so an interrupted run can be resumed.
pub fn folder(args: &[String]) -> Result<()> {
    let (Some(src), Some(dst)) = (args.first(), args.get(1)) else {
        return Err("usage: gcnc folder <games folder> <archives folder> [threads]".into());
    };
    let threads = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or_else(crate::default_threads);
    if !(1..=256).contains(&threads) {
        return Err("threads must be 1..256".into());
    }
    let dst = Path::new(dst);
    std::fs::create_dir_all(dst)?;
    let (mut games, mut skipped) = (Vec::<PathBuf>::new(), 0);
    for e in std::fs::read_dir(src)? {
        let p = e?.path();
        let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
        if p.is_file() && ext.is_some_and(|e| GAMES.contains(&e.as_str())) {
            games.push(p);
        } else {
            skipped += 1;
        }
    }
    games.sort();
    println!("{} games, {skipped} other entries ignored; comparing contents...", games.len());
    let mut kept = Vec::new();
    let (mut all, mut sizes) = (Vec::new(), Vec::new());
    for (p, r) in games.iter().zip(crate::format::parallel_map(games.len(), threads, |i| sketch(&games[i], dst))) {
        match r {
            Ok((set, size)) => {
                kept.push(p);
                all.push(set);
                sizes.push(size);
            }
            Err(e) => eprintln!("skipped, {e}"),
        }
    }
    let sets = cluster(&all, &sizes);
    println!("{} archives to write", sets.len());
    let (mut raw, mut files, mut packed, mut failed) = (0u64, 0u64, 0u64, games.len() - kept.len());
    for (k, set) in sets.iter().enumerate() {
        let mut name = kept[set[0]].file_stem().unwrap_or_default().to_os_string();
        if set.len() > 1 {
            name.push(format!(" + {}", set.len() - 1));
        }
        name.push(".gcnc");
        let out = dst.join(name);
        println!("[{}/{}] {}", k + 1, sets.len(), out.display());
        if !out.try_exists()? {
            let mut args = vec!["gcnc".to_string(), "ncm".into(), out.to_string_lossy().into(), threads.to_string()];
            args.extend(set.iter().map(|&i| kept[i].to_string_lossy().into_owned()));
            if let Err(e) = crate::collection::run(&args) {
                eprintln!("failed: {e}");
                failed += set.len();
                continue;
            }
        }
        let index = crate::collection::Index::load(&mut File::open(&out)?)?;
        let held: u64 = (0..index.files.len()).filter_map(|i| index.game_size(i)).sum();
        if held != set.iter().map(|&i| sizes[i]).sum::<u64>() {
            eprintln!("failed: this archive already exists with other games");
            failed += set.len();
            continue;
        }
        packed += out.metadata()?.len();
        for &i in set {
            raw += sizes[i];
            files += kept[i].metadata()?.len();
        }
    }
    let saved = |from: u64| 100.0 - 100.0 * packed as f64 / from.max(1) as f64;
    println!("games {raw} bytes, source files {files} bytes, archives {packed} bytes");
    println!("saved {:.2}% of the games, {:.2}% of the source files", saved(raw), saved(files));
    if failed != 0 {
        return Err(format!("{failed} games were not archived").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_keep_every_game_and_respect_limits() {
        let set = |r: std::ops::Range<u64>| r.collect::<HashSet<u64>>();
        let all = [set(0..100), set(500..600), set(10..110), set(20..120), set(595..700)];
        assert_eq!(cluster(&all, &[1; 5]), [vec![0, 2, 3], vec![1], vec![4]]);
        assert_eq!(cluster(&all, &[MAX_BYTES; 5]).len(), 5);
        let many: Vec<_> = (0..20).map(|_| set(0..64)).collect();
        let c = cluster(&many, &[1; 20]);
        assert!(c.iter().all(|s| s.len() <= MAX_GAMES));
        assert_eq!(c.iter().map(Vec::len).sum::<usize>(), 20);
    }

    #[test]
    fn folder_writes_shared_archives_and_resumes() {
        let dir = tempfile::tempdir().unwrap();
        let (src, dst) = (dir.path().join("in"), dir.path().join("out"));
        std::fs::create_dir(&src).unwrap();
        let mut s = 5u64;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 57) as u8
                })
                .collect()
        };
        let a = noise(1 << 20);
        let mut b = a.clone();
        b[700_000..700_100].fill(1);
        std::fs::write(src.join("Game (Europe).nds"), &a).unwrap();
        std::fs::write(src.join("Game (USA).nds"), &b).unwrap();
        std::fs::write(src.join("Other.z64"), noise(300_000)).unwrap();
        std::fs::write(src.join("cover.png"), b"x").unwrap();
        let args = [src.to_string_lossy().into_owned(), dst.to_string_lossy().into_owned(), "2".into()];
        folder(&args).unwrap();
        let mut names: Vec<_> =
            std::fs::read_dir(&dst).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["Game (Europe) + 1.gcnc", "Other.gcnc"]);
        folder(&args).unwrap();
        let mut f = File::open(dst.join(&names[0])).unwrap();
        for (id, x) in [&a, &b].into_iter().enumerate() {
            let mut out = Vec::new();
            crate::collection::restore(&mut f, &mut out, Some(id), None, 2).unwrap();
            assert!(&out == x);
        }
    }
}
