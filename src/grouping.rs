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

#[derive(Default)]
struct Total {
    raw: u64,
    files: u64,
    packed: u64,
    failed: usize,
}

/// A small game, plain or in a zip.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Small {
    path: PathBuf,
    /// Extension of the game itself.
    kind: String,
    size: u64,
}

/// Games under `dir`, subfolders included, apart from the archives folder.
fn collect(
    dir: &Path,
    archives: &Path,
    games: &mut Vec<PathBuf>,
    small: &mut Vec<Small>,
    skipped: &mut usize,
) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        // Links are not followed, so there is no way around in circles.
        if e.file_type()?.is_dir() {
            if std::fs::canonicalize(&p)? != archives {
                collect(&p, archives, games, small, skipped)?;
            }
            continue;
        }
        let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
        if !p.is_file() {
            *skipped += 1;
        } else if let Some((kind, size)) = crate::solid::small_game(&p) {
            small.push(Small { path: p, kind, size });
        } else if ext.is_some_and(|e| GAMES.contains(&e.as_str())) {
            games.push(p);
        } else {
            *skipped += 1;
        }
    }
    Ok(())
}

/// Uncompressed size of one library archive.
const LIBRARY: u64 = 1 << 30;

/// Put the small games in archives named after the folder.
fn libraries(
    src: &Path,
    dst: &Path,
    mut small: Vec<Small>,
    threads: usize,
    games: &mut Vec<PathBuf>,
    total: &mut Total,
) -> Result<()> {
    small.sort();
    let mut known = Vec::new();
    let found = crate::solid::survey(small.iter().map(|g| g.path.as_path()), threads);
    let mut found = found.into_iter();
    small.retain_mut(|g| match found.next().unwrap() {
        Ok(k) if k.size as u64 == g.size => {
            known.push(k);
            true
        }
        // A damaged zip gets an archive of its own, as it is.
        Ok(_) => {
            games.push(std::mem::take(&mut g.path));
            false
        }
        Err(e) => {
            eprintln!("not in the library, {e}");
            games.push(std::mem::take(&mut g.path));
            false
        }
    });
    let title = std::fs::canonicalize(src)?;
    let title = title.file_name().map_or("Library".into(), |n| n.to_string_lossy().into_owned());
    let mut number = 0;
    while !small.is_empty() {
        let mut bytes = 0;
        let mut n = 0;
        while n < small.len() && (n == 0 || bytes + small[n].size <= LIBRARY) {
            bytes += small[n].size;
            n += 1;
        }
        let part: Vec<_> = small.drain(..n).collect();
        let shared: Vec<_> = known.drain(..n).collect();
        number += 1;
        let out = dst.join(if number == 1 { format!("{title}.gcnc") } else { format!("{title} ({number}).gcnc") });
        println!("library of {n} games: {}", out.display());
        let mut sources = 0;
        let mut names = HashSet::new();
        let mut files: Vec<(String, PathBuf)> = Vec::new();
        for g in part {
            sources += g.path.metadata()?.len();
            let mut name = g.path.strip_prefix(src).unwrap_or(&g.path).with_extension(&g.kind);
            // A game may be there twice, plain and in a zip.
            if !names.insert(name.to_string_lossy().to_lowercase()) {
                name = PathBuf::from(format!("{}.{}", g.path.strip_prefix(src).unwrap_or(&g.path).display(), g.kind));
                names.insert(name.to_string_lossy().to_lowercase());
            }
            files.push((name.to_string_lossy().replace('\\', "/"), g.path));
        }
        if !out.try_exists()? {
            let mut tmp = tempfile::NamedTempFile::new_in(dst)?;
            if let Err(e) = crate::solid::pack(tmp.as_file_mut(), &files, shared, threads) {
                eprintln!("failed: {e}");
                total.failed += n;
                continue;
            }
            tmp.persist_noclobber(&out).map_err(|e| e.error)?;
        }
        let index = crate::collection::Index::load(&mut File::open(&out)?)?;
        let held: u64 = (0..n).filter_map(|i| index.game_size(i)).sum();
        if held != bytes || !index.files.iter().map(|f| &f.0).eq(files.iter().map(|f| &f.0)) {
            eprintln!("failed: this archive already exists with other games");
            total.failed += n;
            continue;
        }
        total.raw += bytes;
        total.files += sources;
        total.packed += out.metadata()?.len();
    }
    Ok(())
}

/// `native-neuro folder <games> <archives> [threads]`: one archive per game, or per set of similar games.
/// The games are only read. Existing archives are kept, so an interrupted run can be resumed.
pub fn folder(args: &[String]) -> Result<()> {
    let (Some(src), Some(dst)) = (args.first(), args.get(1)) else {
        return Err("usage: native-neuro folder <games folder> <archives folder> [threads]".into());
    };
    let threads = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or_else(crate::default_threads);
    if !(1..=256).contains(&threads) {
        return Err("threads must be 1..256".into());
    }
    let dst = Path::new(dst);
    std::fs::create_dir_all(dst)?;
    let src = Path::new(src);
    let (mut games, mut small, mut skipped) = (Vec::new(), Vec::new(), 0);
    collect(src, &std::fs::canonicalize(dst)?, &mut games, &mut small, &mut skipped)?;
    if small.len() < 2 {
        games.extend(small.drain(..).map(|g| g.path));
    }
    println!(
        "{} games, {} small games for a library, {skipped} other entries ignored; comparing contents...",
        games.len(),
        small.len()
    );
    let mut total = Total::default();
    libraries(src, dst, small, threads, &mut games, &mut total)?;
    games.sort();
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
    let Total { mut raw, mut files, mut packed, mut failed } = total;
    failed += games.len() - kept.len();
    for (k, set) in sets.iter().enumerate() {
        let mut name = kept[set[0]].file_stem().unwrap_or_default().to_os_string();
        if set.len() > 1 {
            name.push(format!(" + {}", set.len() - 1));
        }
        name.push(".gcnc");
        // Games of a subfolder go to the same subfolder.
        let sub = kept[set[0]].parent().and_then(|p| p.strip_prefix(src).ok()).unwrap_or(Path::new(""));
        std::fs::create_dir_all(dst.join(sub))?;
        let out = dst.join(sub).join(name);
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

    #[test]
    fn small_games_in_zips_join_the_library() {
        let dir = tempfile::tempdir().unwrap();
        let (src, dst) = (dir.path().join("Snes"), dir.path().join("out"));
        std::fs::create_dir(&src).unwrap();
        let game = |k: u32| -> Vec<u8> { (0..9000u32).map(|i| (i * i / (7 + k) >> 3) as u8).collect() };
        let zip = |name: &str, x: &[u8]| crate::unzip::tests::zip(name, x, x, 0);
        std::fs::write(src.join("A.smc"), game(1)).unwrap();
        std::fs::write(src.join("A.zip"), zip("other.smc", &game(2))).unwrap();
        std::fs::write(src.join("V1.5 (U).zip"), zip("Roms/b.sfc", &game(3))).unwrap();
        // These two are not for a library, but are kept.
        std::fs::write(src.join("C.zip"), zip("read.txt", &game(4))).unwrap();
        let mut bad = zip("d.smc", &game(5));
        bad[50] ^= 1;
        std::fs::write(src.join("D.zip"), &bad).unwrap();
        let args = [src.to_string_lossy().into_owned(), dst.to_string_lossy().into_owned(), "2".into()];
        folder(&args).unwrap();
        folder(&args).unwrap();
        let out = dir.path().join("back");
        let lib = dst.join("Snes.gcnc").to_string_lossy().into_owned();
        crate::solid::extract_all(&[lib, out.to_string_lossy().into_owned()]).unwrap();
        let back = |n: &str| std::fs::read(out.join(n)).unwrap();
        assert_eq!(back("A.smc"), game(1));
        assert_eq!(back("A.zip.smc"), game(2));
        assert_eq!(back("V1.5 (U).sfc"), game(3));
        let mut whole = Vec::new();
        let mut f = File::open(dst.join("D.gcnc")).unwrap();
        crate::collection::restore(&mut f, &mut whole, Some(0), None, 2).unwrap();
        assert!(whole == bad);
        assert!(dst.join("C.gcnc").exists());
    }
}
