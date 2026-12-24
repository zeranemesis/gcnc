//! Libraries of small games (NES, Game Boy, Mega Drive...): similar games are put next to each other in
//! long blocks, so the engine meets a game again in its translations, hacks and regional versions.
//!
//! A long block is an ordinary record that no game lists. Each game is a record of kind 23, a slice of
//! one: `[23, block id (u32 LE), offset (u32 LE)]`. A game with compressed streams (RNC...) is a record of kind
//! 24 instead: its block holds the unpacked data, and the record tells how to pack it again.
use crate::{
    collection::{self, hash_piece, Index},
    format, mix,
    n64::{self, N64Workspace},
    ncm5::{Machine, Ncm5Workspace},
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Games of up to this size go to a library: 4 MiB and a header.
pub(crate) const MAX_GAME: u64 = (4 << 20) + 1024;
/// Longest block: the engine finds matches up to 8 MiB back.
pub(crate) const MAX_BLOCK: usize = (8 << 20) - 4096;

const SMALL: &[&str] = &[
    "a26", "a78", "fds", "gb", "gbc", "gen", "gg", "lnx", "md", "nes", "ngc", "ngp", "pce", "sfc", "smc", "sms",
    "unf", "ws", "wsc",
];

/// Whether a file belongs in a library, from its extension and size.
fn suits(path: &Path, size: u64) -> bool {
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
    (16..=MAX_GAME).contains(&size) && ext.is_some_and(|e| SMALL.contains(&e.as_str()))
}

fn zipped(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip"))
}

/// Extension and size of the small game at `path`, plain or alone in a zip.
pub(crate) fn small_game(path: &Path) -> Option<(String, u64)> {
    let (name, size) = if zipped(path) {
        crate::unzip::single(path)?
    } else {
        (path.to_string_lossy().into_owned(), path.metadata().ok()?.len())
    };
    let name = Path::new(&name);
    suits(name, size).then(|| (name.extension().unwrap().to_string_lossy().into_owned(), size))
}

fn read_game(path: &Path) -> std::result::Result<Vec<u8>, String> {
    let x = if zipped(path) {
        crate::unzip::read_single(path, MAX_GAME)
    } else {
        std::fs::read(path).map_err(Into::into)
    };
    x.map_err(|e| format!("{}: {e}", path.display()))
}

/// Block and offset of a slice record.
pub(crate) fn parse(data: &[u8], rec_id: usize) -> std::result::Result<(usize, usize), String> {
    if data.len() != 9 || data[0] != 23 {
        return Err("invalid slice record".into());
    }
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    if word(1) >= rec_id {
        return Err("invalid slice reference".into());
    }
    Ok((word(1), word(5)))
}

pub(crate) fn slice<'a>(data: &[u8], block: &'a [u8], n: usize) -> std::result::Result<&'a [u8], String> {
    let (_, at) = parse(data, usize::MAX)?;
    at.checked_add(n).and_then(|end| block.get(at..end)).ok_or_else(|| "slice outside its block".into())
}

/// About one 6-byte string in 64, whatever its place.
fn features(x: &[u8]) -> Vec<u32> {
    let mut h = 0u64;
    let mut out = Vec::new();
    for &b in x {
        h = (h << 1).wrapping_add(crate::dedup::GEAR[b as usize]);
        if h >> 58 == 0 {
            out.push((h >> 24) as u32 ^ h as u32);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Shares games out into blocks of `cap` bytes at most, those that have much in common together.
///
/// Families grow along the strongest links first, as long as they fit in a block. The largest then choose their
/// block first: the one that shares most with them.
fn arrange(sizes: &[usize], features: &[Vec<u32>], cap: usize) -> Vec<Vec<usize>> {
    let n = sizes.len();
    let mut holders: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, f) in features.iter().enumerate() {
        for &h in f {
            holders.entry(h).or_default().push(i as u32);
        }
    }
    // Strings that everybody has say nothing and cost time.
    holders.retain(|_, l| (2..500).contains(&l.len()));

    // Share of the strings that two games have in common.
    let mut links: Vec<(u32, u32, u32)> = Vec::new();
    let mut shared = vec![0u32; n];
    let mut near = Vec::new();
    for i in 0..n {
        for &j in features[i].iter().filter_map(|h| holders.get(h)).flatten().filter(|&&j| j as usize > i) {
            if shared[j as usize] == 0 {
                near.push(j);
            }
            shared[j as usize] += 1;
        }
        for j in near.drain(..) {
            let k = std::mem::take(&mut shared[j as usize]);
            if k >= 8 {
                let both = features[i].len() + features[j as usize].len();
                links.push(((u64::from(k) * 100_000 / both as u64) as u32, i as u32, j));
            }
        }
    }
    links.sort_unstable_by_key(|&(k, i, j)| (std::cmp::Reverse(k), i, j));

    // A family is named after its first game. Relatives stay side by side in it.
    let mut family: Vec<usize> = (0..n).collect();
    let mut families: Vec<(usize, Vec<usize>)> = (0..n).map(|i| (sizes[i], vec![i])).collect();
    for (_, i, j) in links {
        let (a, b) = (family[i as usize], family[j as usize]);
        if a != b && families[a].0 + families[b].0 <= cap {
            let (a, b) = (a.min(b), a.max(b));
            let (size, games) = std::mem::take(&mut families[b]);
            games.iter().for_each(|&g| family[g] = a);
            families[a].0 += size;
            families[a].1.extend(games);
        }
    }
    families.retain(|f| !f.1.is_empty());
    families.sort_by_key(|f| std::cmp::Reverse(f.0));

    let mut blocks: Vec<(usize, Vec<usize>, HashSet<u32>)> = Vec::new();
    for (size, games) in families {
        let common: HashSet<u32> =
            games.iter().flat_map(|&g| &features[g]).copied().filter(|h| holders.contains_key(h)).collect();
        let best = (0..blocks.len())
            .filter(|&b| blocks[b].0 + size <= cap)
            .max_by_key(|&b| (common.intersection(&blocks[b].2).count(), std::cmp::Reverse(b)));
        match best {
            Some(b) => {
                blocks[b].0 += size;
                blocks[b].1.extend(games);
                blocks[b].2.extend(common);
            }
            None => blocks.push((size, games, common)),
        }
    }
    blocks.into_iter().map(|b| b.1).collect()
}

/// What a game takes in a block.
pub(crate) struct Known {
    /// Size of the game itself, and of its data in the block.
    pub(crate) size: usize,
    room: usize,
    features: Vec<u32>,
}

/// Unpacked data of a game and the way back, when it has compressed streams.
fn open(ws: &mut N64Workspace, game: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    // The full search costs time, and most games have no stream at all.
    let mark = |w: &[u8]| match w[0] {
        b'R' => w[1] == b'N' && w[2] == b'C' && matches!(w[3], 1 | 2),
        b'P' => w[1..] == [b'K', 3, 4],
        0x1F => w[1..] == [0x8B, 8, 0],
        _ => false,
    };
    if !game.windows(4).any(mark) {
        return None;
    }
    n64::unpack(ws, game, n64::Order::Big).filter(|(raw, _)| raw.len() <= MAX_BLOCK)
}

fn machine<'a>(mut names: impl Iterator<Item = &'a str>) -> Machine {
    let of = |name: &str| match name.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "nes" | "unf" => Machine::Nes,
        "sfc" | "smc" => Machine::Snes,
        _ => Machine::Other,
    };
    let first = names.next().map_or(Machine::Other, of);
    if names.all(|n| of(n) == first) { first } else { Machine::Other }
}

/// Read every game once. Those that cannot be read are not for the library.
pub(crate) fn survey<'a>(
    paths: impl Iterator<Item = &'a Path>,
    threads: usize,
) -> Vec<std::result::Result<Known, String>> {
    let paths: Vec<_> = paths.collect();
    format::parallel_map_with_state(paths.len(), threads, N64Workspace::default, |ws, i| {
        let x = read_game(paths[i])?;
        let size = x.len();
        let raw = open(ws, &x).map_or(x, |o| o.0);
        Ok(Known { size, room: raw.len(), features: features(&raw) })
    })
}

/// Write a library of `files`, `(name, path)`, then check it against them.
pub(crate) fn pack(dst: &mut File, files: &[(String, PathBuf)], known: Vec<Known>, threads: usize) -> Result<()> {
    let read = |i: usize| -> std::result::Result<Vec<u8>, String> {
        let x = read_game(&files[i].1)?;
        if x.is_empty() || x.len() as u64 > MAX_GAME {
            return Err(format!("{}: unsuitable size for a library", files[i].1.display()));
        }
        Ok(x)
    };
    let sizes: Vec<_> = known.iter().map(|k| k.size).collect();
    let (rooms, shared): (Vec<_>, Vec<_>) = known.into_iter().map(|k| (k.room, k.features)).unzip();
    let blocks = arrange(&rooms, &shared, MAX_BLOCK);
    drop(shared);

    let mut writer = collection::Writer::new(dst)?;
    let mut ids = vec![0usize; files.len()];
    let mut known: HashMap<[u8; 32], usize> = HashMap::new();
    for wave in blocks.chunks(threads.max(1) * 4) {
        let state = || (Ncm5Workspace::new(), N64Workspace::default());
        let done = format::parallel_map_with_state(wave.len(), threads, state, |(ws, streams), k| {
            let mut x = Vec::with_capacity(wave[k].iter().map(|&i| rooms[i]).sum());
            let mut keys = Vec::new();
            for &i in &wave[k] {
                let game = read(i)?;
                if game.len() != sizes[i] {
                    return Err("source changed".to_string());
                }
                let key = hash_piece(&game);
                let (raw, patch) = open(streams, &game).map_or((game, None), |(raw, patch)| (raw, Some(patch)));
                if raw.len() != rooms[i] {
                    return Err("source changed".to_string());
                }
                let patch = patch.map(|p| (mix::compress_recipe_patch_ncm(ws, &p), p.len()));
                keys.push((key, patch));
                x.extend(raw);
            }
            let machine = machine(wave[k].iter().map(|&i| files[i].0.as_str()));
            Ok((crate::ncm5::encode_long(ws, &x, machine), hash_piece(&x), x.len(), keys))
        });
        for (block, r) in wave.iter().zip(done) {
            let (data, raw, len, keys) = r?;
            let id = writer.record(&data, len, raw)?;
            let mut at = 0;
            for (&i, (key, patch)) in block.iter().zip(keys) {
                ids[i] = match known.get(&key) {
                    Some(&same) => same,
                    None => {
                        let s = match patch {
                            None => {
                                [&[23], &u32::try_from(id)?.to_le_bytes()[..], &u32::try_from(at)?.to_le_bytes()].concat()
                            }
                            Some((packed, n)) => {
                                let part = mix::Part { id, at, len: rooms[i] };
                                mix::assemble_sliced_recipe(5, rooms[i], n, &packed, &[part])
                            }
                        };
                        writer.record(&s, sizes[i], key)?
                    }
                };
                known.insert(key, ids[i]);
                at += rooms[i];
            }
        }
    }
    let list: Vec<_> = files.iter().zip(&ids).map(|((name, _), &id)| (name.as_str(), vec![id])).collect();
    writer.finish(&list)?;

    dst.sync_all()?;
    let ix = Index::load(dst)?;
    let same = visit(&ix, dst, threads, &|id, x| match read(id) {
        Ok(y) if y == x => Ok(()),
        Ok(_) => Err(format!("{}: source mismatch", files[id].0)),
        Err(e) => Err(e),
    })?;
    if same.len() != files.len() {
        return Err("incomplete library".into());
    }
    println!("archive SHA256 {}", crate::integrity::digest(dst)?);
    Ok(())
}

/// Largest record of a game that `visit` looks into: its data is elsewhere.
const MAX_PATCH: usize = 1 << 20;

type Seen<'a> = &'a (dyn Fn(usize, &[u8]) -> std::result::Result<(), String> + Sync);

/// Decode each long block once and show the games in it. Returns the numbers of these games; the others
/// are left to the caller.
pub(crate) fn visit(ix: &Index, f: &mut File, threads: usize, seen: Seen) -> Result<HashSet<usize>> {
    let mut load = |id: usize| -> Result<Vec<u8>> {
        let r = &ix.records[id];
        let mut data = vec![0; r.size];
        f.seek(SeekFrom::Start(r.at))?;
        f.read_exact(&mut data)?;
        if collection::hash(&data) != r.packed {
            return Err(format!("damaged payload at {}", r.at).into());
        }
        Ok(data)
    };
    let mut games: BTreeMap<usize, Vec<(usize, usize, Vec<u8>)>> = BTreeMap::new();
    for (game, (_, ids)) in ix.files.iter().enumerate() {
        if let [id] = ids[..] {
            if ix.records[id].size <= MAX_PATCH {
                let data = load(id)?;
                let block = match data.first() {
                    Some(23) => parse(&data, id)?.0,
                    Some(24) => match mix::parse_recipe(&data)?.parts[..] {
                        [part] if part.id < id && ix.records[part.id].n <= MAX_BLOCK => part.id,
                        _ => continue,
                    },
                    _ => continue,
                };
                games.entry(block).or_default().push((game, id, data));
            }
        }
    }
    let blocks: Vec<_> = games.iter().collect();
    for wave in blocks.chunks(threads.max(1) * 4) {
        let packed = wave.iter().map(|b| load(*b.0)).collect::<Result<Vec<_>>>()?;
        format::parallel_map_with_state(wave.len(), threads, mix::Workspace::default, |ws, k| {
            let r = &ix.records[*wave[k].0];
            if !matches!(packed[k][0], 0 | 3 | 21) || r.n > MAX_BLOCK {
                return Err("invalid library block".to_string());
            }
            let raw = mix::decode(ws, &packed[k], r.n)?;
            if hash_piece(&raw) != r.raw {
                return Err("raw checksum mismatch".into());
            }
            for (game, id, data) in wave[k].1 {
                let r = &ix.records[*id];
                let rebuilt;
                let x = if data[0] == 24 {
                    let recipe = mix::parse_recipe(data)?;
                    let mut inside = Vec::with_capacity(recipe.raw_len);
                    recipe.append(&mut inside, &recipe.parts[0], &raw)?;
                    rebuilt = mix::finish_recipe(ws, &recipe, &inside, r.n)?;
                    &rebuilt[..]
                } else {
                    slice(data, &raw, r.n)?
                };
                if hash_piece(x) != r.raw {
                    return Err("raw checksum mismatch".into());
                }
                seen(*game, x)?;
            }
            Ok(())
        })
        .into_iter()
        .collect::<std::result::Result<Vec<()>, String>>()?;
    }
    Ok(games.values().flatten().map(|g| g.0).collect())
}

/// Where a stored name goes under a folder. Names come from the archive, so nothing may leave the folder.
fn place(name: &str) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for part in name.split(['/', '\\']) {
        let stem = part.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
        let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || (stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && stem.as_bytes()[3].is_ascii_digit());
        if part.is_empty()
            || device
            || part.ends_with(['.', ' '])
            || part.chars().any(|c| c < ' ' || "<>:\"|?*".contains(c))
        {
            return None;
        }
        out.push(part);
    }
    Some(out)
}

/// `extract-all <archive> <folder> [threads]`: every game of an archive. Existing files are never replaced.
pub fn extract_all(args: &[String]) -> Result<()> {
    let (Some(src), Some(dst)) = (args.first(), args.get(1)) else {
        return Err("usage: native-neuro extract-all <archive> <folder> [threads]".into());
    };
    let threads = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or_else(crate::default_threads);
    if !(1..=256).contains(&threads) {
        return Err("threads must be 1..256".into());
    }
    let mut f = File::open(src)?;
    if !collection::detect(&mut f)? {
        return Err("this archive holds a single game: use decompress".into());
    }
    let ix = Index::load(&mut f)?;
    let dst = Path::new(dst);
    let mut taken = HashSet::new();
    let mut paths = Vec::new();
    for (name, _) in &ix.files {
        let path = place(name).ok_or_else(|| format!("unsafe name in the archive: {name:?}"))?;
        if !taken.insert(path.to_string_lossy().to_lowercase()) {
            return Err(format!("two games are named {name:?}: use extract").into());
        }
        let path = dst.join(path);
        if path.exists() {
            return Err(format!("{} already exists", path.display()).into());
        }
        paths.push(path);
    }
    let save = |id: usize, fill: &mut dyn FnMut(&mut File) -> Result<()>| -> Result<()> {
        let dir = paths[id].parent().unwrap();
        std::fs::create_dir_all(dir)?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        fill(tmp.as_file_mut())?;
        tmp.as_file_mut().flush()?;
        tmp.persist_noclobber(&paths[id])?;
        Ok(())
    };
    let done = visit(&ix, &mut f, threads, &|id, x| {
        save(id, &mut |out| Ok(out.write_all(x)?)).map_err(|e| e.to_string())
    })?;
    for id in (0..paths.len()).filter(|id| !done.contains(id)) {
        save(id, &mut |out| ix.restore(&mut f, out, id, None, threads))?;
    }
    println!("{} games extracted", paths.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 58) as u8
            })
            .collect()
    }

    #[test]
    fn libraries_keep_every_game() {
        let dir = tempfile::tempdir().unwrap();
        let mut games = Vec::new();
        for i in 0..30u64 {
            // Ten games, each with an altered and an identical copy.
            let mut x = noise(i % 10 + 1, 40_000 + 1000 * (i as usize % 10));
            if i / 10 == 1 {
                x[20_000..20_050].fill(9);
            }
            games.push(x);
        }
        games.push(vec![0; 5000]);
        // One with compressed streams inside.
        games.push(crate::n64::tests::streams());
        let mut files = Vec::new();
        for (i, x) in games.iter().enumerate() {
            let p = dir.path().join(format!("{i}.nes"));
            std::fs::write(&p, x).unwrap();
            files.push((format!("Sub/{i}.nes"), p));
        }
        let archive = dir.path().join("lib.gcnc");
        let mut packs = Vec::new();
        for threads in [1, 3] {
            let mut f = File::options().read(true).write(true).create(true).truncate(true).open(&archive).unwrap();
            let known = survey(files.iter().map(|f| f.1.as_path()), threads);
            pack(&mut f, &files, known.into_iter().map(|k| k.unwrap()).collect(), threads).unwrap();
            packs.push(std::fs::read(&archive).unwrap());
        }
        assert!(packs[0] == packs[1]);
        // The copies cost next to nothing.
        assert!(packs[0].len() < 440_000, "{}", packs[0].len());

        let mut f = File::open(&archive).unwrap();
        for id in [0, 17, 30, 31] {
            let mut out = Vec::new();
            collection::restore(&mut f, &mut out, Some(id), None, 2).unwrap();
            assert!(out == games[id]);
            let mut part = Vec::new();
            collection::restore(&mut f, &mut part, Some(id), Some((1000, 3000)), 2).unwrap();
            assert!(part == games[id][1000..4000]);
        }
        let ix = Index::load(&mut f).unwrap();
        let seen = visit(&ix, &mut f, 2, &|_, _| Ok(())).unwrap();
        assert_eq!(seen.len(), games.len(), "a game was left out of the fast path");
        assert!(ix.records.iter().any(|r| r.n > 0) && open(&mut N64Workspace::default(), &games[31]).is_some());
        let path = archive.to_string_lossy().into_owned();
        crate::integrity::verify(&path, None).unwrap();
        let out = dir.path().join("out");
        let args = [path.clone(), out.to_string_lossy().into_owned(), "2".into()];
        extract_all(&args).unwrap();
        for (i, x) in games.iter().enumerate() {
            assert!(std::fs::read(out.join(format!("Sub/{i}.nes"))).unwrap() == *x);
        }
        assert!(extract_all(&args).is_err(), "files must not be replaced");

        // Damage is noticed, and never fatal to the program.
        let good = &packs[0];
        for at in (4..good.len()).step_by(good.len() / 40) {
            let mut bad = good.clone();
            bad[at] ^= 0x55;
            std::fs::write(&archive, &bad).unwrap();
            assert!(crate::integrity::verify(&path, None).is_err(), "{at}");
        }
    }

    #[test]
    fn families_stay_together() {
        // Sixty families of four versions, listed version by version.
        let version = |k: usize| {
            let mut x = noise(k as u64 % 60 + 1, 20_000 + 700 * (k % 60));
            x[5000..5200].copy_from_slice(&noise(1000 + k as u64, 200));
            x
        };
        let games: Vec<_> = (0..240).map(version).collect();
        let sizes: Vec<_> = games.iter().map(Vec::len).collect();
        let strings: Vec<_> = games.iter().map(|x| features(x)).collect();
        let cap = 600_000;
        let blocks = arrange(&sizes, &strings, cap);
        let mut at = vec![usize::MAX; games.len()];
        for (b, block) in blocks.iter().enumerate() {
            assert!(block.iter().map(|&i| sizes[i]).sum::<usize>() <= cap);
            for &i in block {
                assert_eq!(std::mem::replace(&mut at[i], b), usize::MAX, "twice");
            }
        }
        assert!((0..240).all(|i| at[i] == at[i % 60] && at[i] != usize::MAX));
        assert!(blocks.len() <= sizes.iter().sum::<usize>() / cap * 5 / 4 + 1, "{} blocks", blocks.len());
        assert!(arrange(&[], &[], cap).is_empty());
        assert_eq!(arrange(&[5, 7], &[vec![], vec![]], 10).len(), 2);
    }

    #[test]
    fn unsafe_names_are_refused() {
        for bad in ["", "../a", "a/../b", "/a", "C:\\a", "C:a", "a//b", "a/.", "nul", "Com1.nes", "a\0", "a ", "b?"] {
            assert!(place(bad).is_none(), "{bad:?}");
        }
        assert_eq!(place("A/b (USA) [!].nes"), Some(Path::new("A").join("b (USA) [!].nes")));
    }

    #[test]
    fn slices_stay_inside_their_block() {
        let rec = |id: u32, at: u32| [&[23][..], &id.to_le_bytes(), &at.to_le_bytes()].concat();
        assert_eq!(slice(&rec(0, 2), b"abcdef", 3).unwrap(), b"cde");
        assert!(slice(&rec(0, 4), b"abcdef", 3).is_err());
        assert!(slice(&rec(0, u32::MAX), b"abcdef", 3).is_err());
        assert!(parse(&rec(5, 0), 5).is_err());
        assert!(parse(&rec(5, 0)[..8], 6).is_err());
    }
}
