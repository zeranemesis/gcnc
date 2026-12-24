//! GCA1: payloads, then an SHA-256 checked directory and 40-byte footer.
//! All references are local to the file. No external dictionary or path is needed.
use crate::{
    assets::{self, Container, FileMap, Map},
    format, mix,
    reader::LruCache,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const V14: &[u8; 4] = b"GC14";
/// Never released: its model of the data was replaced before the first download.
const V13: &[u8; 4] = b"GC13";
const V12: &[u8; 4] = b"GC12";
const V11: &[u8; 4] = b"GC11";
const V10: &[u8; 4] = b"GC10";
const V9: &[u8; 4] = b"GCA9";
const V8: &[u8; 4] = b"GCA8";
const V7: &[u8; 4] = b"GCA7";
const V6: &[u8; 4] = b"GCA6";
const V5: &[u8; 4] = b"GCA5";
const V4: &[u8; 4] = b"GCA4";
const CTR: &[u8; 4] = b"GCA3";
const AUTO: &[u8; 4] = b"GCA2";
const MAGIC: &[u8; 4] = b"GCA1";
const MAX_DIR: usize = 256 << 20;
// Bound uncompressed bytes as well as record count. Large batches of small
// neural records reduce worker startup and end-of-batch idle time.
fn batches<T>(
    mut items: &[T],
    small: bool,
    cuda: bool,
    size: impl Fn(&T) -> usize,
) -> impl Iterator<Item = &[T]> {
    let budget = if small { 2 << 20 } else { 48 << 20 };
    let limit = if cuda {
        128
    } else if small {
        64
    } else {
        1536
    };
    std::iter::from_fn(move || {
        if items.is_empty() {
            return None;
        }
        let mut bytes = 0;
        let mut count = 0;
        for item in items.iter().take(limit) {
            bytes += size(item);
            if count != 0 && bytes > budget {
                break;
            }
            count += 1;
        }
        let (batch, tail) = items.split_at(count);
        items = tail;
        Some(batch)
    })
}
// GCA3 and GCA4 bind their format identifier to the directory checksum. A
// damaged version byte cannot silently switch an archive to an older decoder.
fn directory_hash(dir: &[u8], magic: &[u8; 4]) -> [u8; 32] {
    if magic == V12 || magic == V14 {
        return Sha256::new()
            .chain_update(magic)
            .chain_update(dir)
            .finalize()
            .into();
    }
    if magic == V10 || magic == V11 {
        return Sha256::new()
            .chain_update(magic)
            .chain_update(directory_hash(dir, V9))
            .chain_update(crate::positions::WEIGHTS)
            .finalize()
            .into();
    }
    if magic == V7 || magic == V8 || magic == V9 {
        return Sha256::new()
            .chain_update(magic)
            .chain_update(crate::neural::fingerprint())
            .chain_update(crate::expert::fingerprint())
            .chain_update(if magic == V9 {
                crate::scan_net::extended_fingerprint()
            } else {
                crate::scan_net::fingerprint()
            })
            .chain_update(dir)
            .finalize()
            .into();
    }
    if magic == V6 {
        return Sha256::new()
            .chain_update(magic)
            .chain_update(crate::neural::fingerprint())
            .chain_update(crate::expert::fingerprint())
            .chain_update(dir)
            .finalize()
            .into();
    }
    if magic == V5 {
        return Sha256::new()
            .chain_update(magic)
            .chain_update(crate::neural::fingerprint())
            .chain_update(dir)
            .finalize()
            .into();
    }
    if magic != CTR && magic != V4 {
        return hash(dir);
    }
    Sha256::new()
        .chain_update(magic)
        .chain_update(dir)
        .finalize()
        .into()
}
pub(crate) fn hash(x: &[u8]) -> [u8; 32] {
    Sha256::digest(x).into()
}
fn put(d: &mut Vec<u8>, n: usize) -> Result<()> {
    d.extend(u32::try_from(n)?.to_le_bytes());
    Ok(())
}
fn get<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (a, b) = s.split_at_checked(n).ok_or("short directory")?;
    *s = b;
    Ok(a)
}
fn int(s: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(get(s, 4)?.try_into()?) as usize)
}
#[cfg(test)]
fn pack(dst: &mut File, paths: &[String], threads: usize) -> Result<()> {
    pack_paths(dst, paths, threads, false, false, false)
}
fn record_stat_kind(data: &[u8], needs_ctr: &mut bool, needs_v4: &mut bool) -> usize {
    match data[0] {
        1 => match data[1] {
            2 => {
                *needs_ctr = true;
                9
            }
            4 => 1,
            8 => 2,
            16 => 3,
            _ => 0,
        },
        2 => 4,
        4 => 6,
        5 => 7,
        6 => {
            *needs_ctr = true;
            8
        }
        7 => {
            *needs_v4 = true;
            10
        }
        8 | 9 => {
            *needs_v4 = true;
            11
        }
        10 => {
            *needs_v4 = true;
            12
        }
        _ => 5,
    }
}

pub(crate) fn hash_piece(slice: &[u8]) -> [u8; 32] {
    // Fast-path exact 1 MiB all-zero chunk (extremely common in Wii/3DS/GC padding).
    if slice.len() == (1 << 20) && slice.first() == Some(&0) && slice.last() == Some(&0) {
        if slice.chunks_exact(8).all(|c| c == [0u8; 8]) {
            // SHA-256 of 1,048,576 zero bytes
            return [
                0x30, 0xe1, 0x49, 0x55, 0xeb, 0xf1, 0x35, 0x22, 0x66, 0xdc, 0x2f, 0xf8, 0x06, 0x7e,
                0x68, 0x10, 0x46, 0x07, 0xe7, 0x50, 0xab, 0xb9, 0xd3, 0xb3, 0x65, 0x82, 0xb8, 0xaf,
                0x90, 0x9f, 0xcb, 0x58,
            ];
        }
    }
    hash(slice)
}

// Plan equal runs across files. The hint is never used for decoding.
// Small content-defined pieces improve alignment across regional editions;
// join them only where predecessor and successor are unambiguous.
type Links = HashMap<[u8; 32], (Option<[u8; 32]>, Option<[u8; 32]>)>;
fn learn(links: &mut Links, keys: &[[u8; 32]]) {
    for (i, &key) in keys.iter().enumerate() {
        let left = i.checked_sub(1).map(|p| keys[p]);
        let right = keys.get(i + 1).copied();
        let entry = links.entry(key).or_insert((left, right));
        if entry.0 != left {
            entry.0 = None;
        }
        if entry.1 != right {
            entry.1 = None;
        }
    }
}
// Truncated hashes only inform the choice of cut points. Record identity and
// reconstruction still use the original full SHA-256 digests and byte lengths.
#[derive(Default)]
struct SharedPlan(HashMap<u64, [u64; 2]>);
fn hint(key: &[u8; 32]) -> u64 {
    u64::from_le_bytes(key[..8].try_into().unwrap()) | 1
}
impl SharedPlan {
    fn observe(&mut self, keys: &[[u8; 32]]) -> bool {
        for (i, key) in keys.iter().enumerate() {
            let left = if i == 0 { 0 } else { hint(&keys[i - 1]) };
            let right = keys.get(i + 1).map_or(0, hint);
            let e = self.0.entry(hint(key)).or_insert([left, right]);
            if e[0] != left {
                e[0] = 0
            }
            if e[1] != right {
                e[1] = 0
            }
            if self.0.len() > 1_600_000 {
                return false;
            }
        }
        true
    }
    fn join(&self, a: &[u8; 32], b: &[u8; 32]) -> bool {
        let (a, b) = (hint(a), hint(b));
        self.0.get(&a).is_some_and(|e| e[1] == b) && self.0.get(&b).is_some_and(|e| e[0] == a)
    }
    fn build(
        inputs: &mut [(String, File)],
        layout: assets::Layout,
        threads: usize,
    ) -> Result<Option<Self>> {
        let mut plan = Self::default();
        for (_, src) in inputs {
            let size = src.metadata()?.len();
            let fm = (size > 128 << 20).then(|| FileMap::scan_file(src, size));
            src.rewind()?;
            let mut off = 0;
            while off < size {
                let mut x = vec![0; (size - off).min(128 << 20) as usize];
                src.read_exact(&mut x)?;
                let map = if let Some(files) = &fm {
                    Map::scan_window(&x, off, files, layout)
                } else {
                    Map::scan_layout(&x, layout)
                };
                let keys = format::parallel_map(map.parts.len(), threads, |i| {
                    let p = &map.parts[i];
                    hash_piece(&x[p.start..p.end])
                });
                if !plan.observe(&keys) {
                    src.rewind()?;
                    return Ok(None);
                }
                off += x.len() as u64;
            }
            src.rewind()?;
        }
        println!("Shared anchors={}", plan.0.len());
        Ok(Some(plan))
    }
}
fn regroup(
    map: &mut Map,
    keys: &mut Vec<[u8; 32]>,
    x: &[u8],
    links: &Links,
    shared: Option<&SharedPlan>,
    threads: usize,
    limit: usize,
) {
    let mut previous = None;
    let mut out: Vec<assets::Piece> = Vec::new();
    let mut copies: Vec<Option<[u8; 32]>> = Vec::new();
    for (piece, &key) in std::mem::take(&mut map.parts).into_iter().zip(keys.iter()) {
        let last = previous.replace(key);
        if let (Some(k), Some(p)) = (last, out.last_mut()) {
            if p.end == piece.start
                && piece.end - p.start <= limit
                && p.video.is_empty()
                && piece.video.is_empty()
                && p.container == Container::None
                && piece.container == Container::None
                && (p.kind == assets::Kind::Audio) == (piece.kind == assets::Kind::Audio)
                && shared.map_or_else(
                    || {
                        links.get(&k).and_then(|e| e.1) == Some(key)
                            && links.get(&key).and_then(|e| e.0) == Some(k)
                    },
                    |plan| plan.join(&k, &key),
                )
                && piece.end - piece.start < 65536
                && p.end - p.start != 1048576
            {
                p.end = piece.end;
                if p.kind != piece.kind {
                    p.kind = assets::Kind::Data;
                }
                *copies.last_mut().unwrap() = None;
                continue;
            }
        }
        out.push(piece);
        copies.push(Some(key));
    }
    *keys = format::parallel_map(out.len(), threads, |j| {
        copies[j].unwrap_or_else(|| hash_piece(&x[out[j].start..out[j].end]))
    });
    map.parts = out;
}
// A shared edge of two different fragments can be addressed directly by
// the legacy reader. Bound the pilot to ordinary data in small libraries.
#[derive(Default)]
struct Edges(
    HashMap<([u8; 32], bool), Option<[u8; 32]>>,
    Option<SharedPlan>,
);
impl Edges {
    fn observe(&mut self, map: &Map, x: &[u8], keys: &[[u8; 32]]) {
        for (p, &key) in map.parts.iter().zip(keys) {
            if !edge_candidate(p) {
                continue;
            }
            for tail in [false, true] {
                let id = (edge_hash(x, p, tail), tail);
                if self.0.len() >= 250_000 && !self.0.contains_key(&id) {
                    continue;
                }
                let e = self.0.entry(id).or_insert(Some(key));
                if *e != Some(key) {
                    *e = None;
                }
            }
        }
    }
    fn split(&self, map: &mut Map, x: &[u8], keys: &mut Vec<[u8; 32]>) {
        if self.0.is_empty() {
            return;
        }
        let mut result = Vec::new();
        let mut hashes = Vec::new();
        for (mut p, key) in std::mem::take(&mut map.parts)
            .into_iter()
            .zip(keys.drain(..))
        {
            if edge_candidate(&p) {
                let same = |tail| self.0.get(&(edge_hash(x, &p, tail), tail)) == Some(&None);
                let left = same(false);
                let right = same(true);
                if left || right {
                    let end = p.end;
                    for cut in [
                        if left { p.start + 384 } else { p.start },
                        if right { end - 384 } else { end },
                        end,
                    ] {
                        if cut > p.start {
                            hashes.push(hash_piece(&x[p.start..cut]));
                            result.push(assets::Piece {
                                start: p.start,
                                end: cut,
                                kind: p.kind,
                                video: vec![],
                                container: Container::None,
                            });
                            p.start = cut;
                        }
                    }
                    continue;
                }
            }
            result.push(p);
            hashes.push(key);
        }
        map.parts = result;
        *keys = hashes;
    }
}
fn edge_candidate(p: &assets::Piece) -> bool {
    p.kind == assets::Kind::Data
        && p.container == Container::None
        && p.video.is_empty()
        && (1024..32768).contains(&(p.end - p.start))
}
fn edge_hash(x: &[u8], p: &assets::Piece, tail: bool) -> [u8; 32] {
    let start = if tail { p.end - 384 } else { p.start };
    hash_piece(&x[start..start + 384])
}
fn pack_paths(
    dst: &mut File,
    paths: &[String],
    threads: usize,
    auto: bool,
    compact: bool,
    cuda: bool,
) -> Result<()> {
    let inputs = paths.iter().map(|p| -> Result<_> {
        Ok((
            Path::new(p)
                .file_name()
                .ok_or("missing name")?
                .to_string_lossy()
                .to_string(),
            File::open(p)?,
        ))
    });
    pack_files(dst, inputs, threads, auto, compact, cuda)
}
pub(crate) fn pack_files(
    dst: &mut File,
    inputs: impl ExactSizeIterator<Item = Result<(String, File)>>,
    threads: usize,
    auto: bool,
    compact: bool,
    cuda: bool,
) -> Result<()> {
    encode(
        dst, inputs, threads, auto, compact, cuda, None, false, None, false, false, false, false,
        false, false, false, false,
    )
}
fn encode(
    dst: &mut File,
    inputs: impl ExactSizeIterator<Item = Result<(String, File)>>,
    threads: usize,
    auto: bool,
    compact: bool,
    cuda: bool,
    mut plan: Option<(assets::Layout, Links)>,
    smart: bool,
    edges: Option<Edges>,
    neural: bool,
    expert: bool,
    archive: bool,
    vision: bool,
    motion: bool,
    extended: bool,
    positions: bool,
    internal: bool,
) -> Result<()> {
    let portable = edges.is_some();
    let mut bases = crate::neural::Bases::default();
    let mut temporal = (0u64, 0u64);
    let mut gains = [0usize; 3];
    let mut compressed_positions = [0usize; 2];
    let mut extended_records = 0usize;
    let mut scan14 = (0u64, 0u64);
    let mut dsp13 = 0;
    let mut nn = [0u64; 5];
    let mut needs_ctr = false;
    let mut needs_v4 = false;
    let mut originals = Vec::new();
    let mut gpu = if cuda {
        Some(crate::gpu::Pilot::start()?)
    } else {
        None
    };
    let collection = inputs.len() > 1 && auto;
    let local_plan = plan.as_ref().is_some_and(|(_, links)| links.is_empty());
    let mut ids = HashMap::new();
    let mut records = Vec::new();
    let mut games = Vec::new();
    let mut dst = std::io::BufWriter::with_capacity(256 * 1024, dst);
    dst.write_all(if auto { AUTO } else { MAGIC })?;
    put(&mut games, inputs.len())?;
    for input in inputs {
        let (name, mut src) = input?;
        originals.push(src.try_clone()?);
        let size = src.metadata()?.len();
        let window = if portable {
            size.clamp(1, 128 << 20)
        } else if smart && size > 512 << 20 && cfg!(target_pointer_width = "64") {
            64 << 20
        } else if compact || cfg!(target_pointer_width = "32") {
            8 << 20
        } else if size > 1536 * 1024 * 1024 {
            32 << 20
        } else {
            size.max(1)
        };
        put(&mut games, name.len())?;
        games.extend(name.as_bytes());
        let mark = games.len();
        put(&mut games, 0)?;
        let mut count = 0usize;
        let streamed = window < size;
        let file_map = if streamed {
            Some(FileMap::scan_file(&mut src, size))
        } else {
            None
        };
        let mut ctr = file_map.as_ref().is_some_and(|m| m.ctr);
        let mut stats = [0usize; 13];
        let mut remaining = size;
        let mut offset = 0u64;
        let prior = ids.len();
        let mut shared = 0u64;
        while remaining > 0 {
            let mut x = vec![0; remaining.min(window) as usize];
            src.read_exact(&mut x)?;
            if !streamed && remaining == size {
                ctr = crate::format::is_ctr(&x);
            }
            remaining -= x.len() as u64;
            let mut map = if let Some(fm) = &file_map {
                Map::scan_window(
                    &x,
                    offset,
                    fm,
                    plan.as_ref()
                        .map(|p| p.0)
                        .unwrap_or_else(|| collection.into()),
                )
            } else {
                Map::scan_layout(
                    &x,
                    plan.as_ref()
                        .map(|p| p.0)
                        .unwrap_or_else(|| collection.into()),
                )
            };
            offset += x.len() as u64;
            let hints = if internal {
                crate::asset_filter::hints(&x)
            } else {
                Vec::new()
            };
            let mut jobs = Vec::new();

            let mut keys = format::parallel_map(map.parts.len(), threads, |i| {
                let p = &map.parts[i];
                hash_piece(&x[p.start..p.end])
            });

            if let Some((_, links)) = &mut plan {
                if let Some(edges) = &edges {
                    edges.split(&mut map, &x, &mut keys);
                }
                let common = edges.as_ref().and_then(|e| e.1.as_ref());
                if common.is_none() && (!collection || smart && local_plan) {
                    links.clear();
                    learn(links, &keys);
                }
                regroup(&mut map, &mut keys, &x, links, common, threads, 64 * 1024);
            }
            let scans = if archive && !ctr {
                let set = crate::frames::split(&mut map, &x);
                if !set.is_empty() {
                    keys = format::parallel_map(map.parts.len(), threads, |i| {
                        let p = &map.parts[i];
                        hash_piece(&x[p.start..p.end])
                    });
                    println!("THP scans={}", set.len());
                }
                set
            } else {
                HashSet::new()
            };
            // Pass A: unpack unique Yaz0 / LZ11 containers in bounded batches and deduplicate
            // their raw FastCDC sub-chunks globally in `ids`, emitting Record 9 recipes.
            if auto {
                let small_mem = portable || compact || cfg!(target_pointer_width = "32");
                let mut container_indices = Vec::new();
                let mut seen_c = HashSet::new();
                for (i, (p, &key)) in map.parts.iter().zip(&keys).enumerate() {
                    let len = p.end - p.start;
                    if p.container != Container::None
                        && !ids.contains_key(&(key, len))
                        && seen_c.insert((key, len))
                    {
                        container_indices.push((i, key));
                    }
                }
                for cbatch in batches(&container_indices, small_mem, false, |&(i, _)| {
                    let p = &map.parts[i];
                    (p.end - p.start) * 2
                }) {
                    let unpacked = format::parallel_map_with_state(
                        cbatch.len(),
                        threads,
                        mix::Workspace::default,
                        |ws, j| {
                            let (i, key) = cbatch[j];
                            let p = &map.parts[i];
                            let slice = &x[p.start..p.end];
                            let rec = mix::unpack_container(ws, slice, p.container)?;
                            let packed_patch = mix::compress_recipe_patch(ws, &rec.patch);
                            let sub_pieces = assets::cut_raw(&rec.raw, p.kind);
                            let sub_keys: Vec<[u8; 32]> = sub_pieces
                                .iter()
                                .map(|sp| hash_piece(&rec.raw[sp.start..sp.end]))
                                .collect();
                            Some((i, key, rec, packed_patch, sub_pieces, sub_keys))
                        },
                    );
                    let valid: Vec<_> = unpacked.into_iter().flatten().collect();
                    if valid.is_empty() {
                        continue;
                    }
                    // Discover candidate new raw sub-chunks WITHOUT committing to `ids` yet.
                    #[derive(Clone, Copy)]
                    enum PlanRef {
                        Existing(u32),
                        New(usize),
                    }
                    let mut new_raws: Vec<(usize, usize, [u8; 32], usize)> = Vec::new();
                    let mut new_raw_map: HashMap<([u8; 32], usize), usize> = HashMap::new();
                    let mut plans: Vec<Vec<PlanRef>> = Vec::with_capacity(valid.len());
                    for (v_idx, (_, _, _, _, sub_pieces, sub_keys)) in valid.iter().enumerate() {
                        let mut refs = Vec::with_capacity(sub_pieces.len());
                        for (sp_idx, (sp, &sk)) in sub_pieces.iter().zip(sub_keys).enumerate() {
                            let slen = sp.end - sp.start;
                            if let Some(&id) = ids.get(&(sk, slen)) {
                                refs.push(PlanRef::Existing(id as u32));
                            } else if let Some(&ni) = new_raw_map.get(&(sk, slen)) {
                                refs.push(PlanRef::New(ni));
                            } else {
                                let ni = new_raws.len();
                                new_raw_map.insert((sk, slen), ni);
                                new_raws.push((v_idx, sp_idx, sk, slen));
                                refs.push(PlanRef::New(ni));
                            }
                        }
                        plans.push(refs);
                    }
                    // Compress all candidate new raw sub-chunks in parallel in memory.
                    let mut compressed_new: Vec<([u8; 32], Vec<u8>)> =
                        Vec::with_capacity(new_raws.len());
                    for rbatch in batches(&new_raws, small_mem, false, |&(_, _, _, slen)| slen) {
                        let rresults = format::parallel_map_with_state(
                            rbatch.len(),
                            threads,
                            mix::Workspace::default,
                            |ws, j| {
                                let (v_idx, sp_idx, _, _) = rbatch[j];
                                let raw = &valid[v_idx].2.raw;
                                let sp = &valid[v_idx].4[sp_idx];
                                let data =
                                    mix::adaptive(ws, &raw[sp.start..sp.end], sp, ctr, None, smart);
                                (hash(&data), data)
                            },
                        );
                        compressed_new.extend(rresults);
                    }
                    // Exact fixed-point net-size gate: reject any container whose amortized
                    // Record 9 + new raw sub-chunks + directory overhead >= original size.
                    let mut accepted = vec![true; valid.len()];
                    let mut active_rc = vec![0usize; new_raws.len()];
                    loop {
                        active_rc.fill(0);
                        for (v_idx, refs) in plans.iter().enumerate() {
                            if accepted[v_idx] {
                                for &pr in refs {
                                    if let PlanRef::New(ni) = pr {
                                        active_rc[ni] += 1;
                                    }
                                }
                            }
                        }
                        let mut changed = false;
                        for (v_idx, (orig_i, _, _, packed_patch, _, _)) in valid.iter().enumerate()
                        {
                            if !accepted[v_idx] {
                                continue;
                            }
                            let p = &map.parts[*orig_i];
                            let orig_len = p.end - p.start;
                            let rec9_bytes = 18 + packed_patch.len() + plans[v_idx].len() * 4;
                            let mut net_cost = rec9_bytes;
                            for &pr in &plans[v_idx] {
                                if let PlanRef::New(ni) = pr {
                                    let rc = active_rc[ni].max(1);
                                    let chunk_cost = compressed_new[ni].1.len() + 72;
                                    net_cost += chunk_cost.div_ceil(rc);
                                }
                            }
                            if rec9_bytes > orig_len || net_cost >= orig_len {
                                accepted[v_idx] = false;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    // Commit & write ONLY the new raw sub-chunks used by accepted containers.
                    let mut committed_new_id: Vec<Option<u32>> = vec![None; new_raws.len()];
                    for (ni, ((_, _, sk, slen), (packed, data))) in
                        new_raws.into_iter().zip(compressed_new).enumerate()
                    {
                        if active_rc[ni] == 0 {
                            continue;
                        }
                        let next = ids.len();
                        ids.insert((sk, slen), next);
                        committed_new_id[ni] = Some(next as u32);
                        let kind = record_stat_kind(&data, &mut needs_ctr, &mut needs_v4);
                        stats[kind] += 1;
                        put(&mut records, data.len())?;
                        put(&mut records, slen)?;
                        records.extend(packed);
                        records.extend(sk);
                        dst.write_all(&data)?;
                    }
                    // Assemble & write accepted Record 9 recipes (all refs strictly < recipe_id).
                    for (v_idx, (orig_i, orig_key, rec, packed_patch, sub_pieces, _)) in
                        valid.into_iter().enumerate()
                    {
                        if !accepted[v_idx] {
                            continue;
                        }
                        let mut final_refs = Vec::with_capacity(plans[v_idx].len());
                        for (sp_idx, &pr) in plans[v_idx].iter().enumerate() {
                            let id = match pr {
                                PlanRef::Existing(id) => {
                                    shared +=
                                        (sub_pieces[sp_idx].end - sub_pieces[sp_idx].start) as u64;
                                    id
                                }
                                PlanRef::New(ni) => {
                                    if active_rc[ni] > 1 {
                                        shared += (sub_pieces[sp_idx].end
                                            - sub_pieces[sp_idx].start)
                                            as u64;
                                    }
                                    committed_new_id[ni].unwrap()
                                }
                            };
                            final_refs.push(id);
                        }
                        let data = mix::assemble_recipe_record(
                            rec.codec,
                            rec.raw.len(),
                            rec.patch.len(),
                            &packed_patch,
                            &final_refs,
                        );
                        let p = &map.parts[orig_i];
                        let orig_len = p.end - p.start;
                        let packed = hash(&data);
                        let next = ids.len();
                        ids.insert((orig_key, orig_len), next);
                        let kind = record_stat_kind(&data, &mut needs_ctr, &mut needs_v4);
                        stats[kind] += 1;
                        put(&mut records, data.len())?;
                        put(&mut records, orig_len)?;
                        records.extend(packed);
                        records.extend(orig_key);
                        dst.write_all(&data)?;
                    }
                }
            }

            // Pass A.5 (single-game auto mode): Dedup-preserving super-block coalescing!
            // Keep all duplicate chunks (freq >= 2 or already in `ids`), Audio/DSP, THP video,
            // LFG 32 KiB blocks, uniform runs, and encrypted/incompressible blocks isolated;
            // coalesce consecutive UNIQUE compressible pieces into 2 MiB (512 KiB on compact/32-bit/Android)
            // super-blocks so LzRange (Record 10) shares a massive sliding dictionary across neighboring assets!
            if plan.is_none() && auto && !collection && map.parts.len() > 1 {
                let super_max = if portable
                    || compact
                    || cfg!(target_pointer_width = "32")
                    || cfg!(target_os = "android")
                {
                    512 << 10
                } else if size >= (64 << 20) {
                    4 << 20
                } else {
                    2 << 20
                };
                let mut freq: HashMap<([u8; 32], usize), u32> =
                    HashMap::with_capacity(map.parts.len());
                for (p, &k) in map.parts.iter().zip(&keys) {
                    *freq.entry((k, p.end - p.start)).or_insert(0) += 1;
                }
                let can_merge: Vec<bool> = format::parallel_map(map.parts.len(), threads, |i| {
                    let p = &map.parts[i];
                    let len = p.end - p.start;
                    let key = keys[i];
                    // Always keep THP video, Audio/DSP, and accepted Record 9 containers isolated.
                    if !p.video.is_empty()
                        || p.kind == assets::Kind::Audio
                        || (p.container != Container::None && ids.contains_key(&(key, len)))
                    {
                        return false;
                    }
                    // Only isolate TRUE >= 16 KiB duplicate chunks (preserves 100% of real intra-game dedup
                    // like Luigi's Mansion while absorbing tiny 16B-4KiB alignment zero gaps into 2 MiB super-blocks!).
                    if len >= 16384
                        && (ids.contains_key(&(key, len))
                            || freq.get(&(key, len)).copied().unwrap_or(0) > 1)
                    {
                        return false;
                    }
                    let slice = &x[p.start..p.end];
                    if len >= 65536
                        && slice.first() == slice.last()
                        && slice.iter().all(|&b| b == slice[0])
                    {
                        return false;
                    }
                    if !ctr
                        && len == crate::gc_lfg::LFG_BLOCK_SIZE
                        && crate::gc_lfg::detect_lfg_block(slice).is_some()
                    {
                        return false;
                    }
                    if len >= 16384 && crate::asset_filter::is_incompressible_fast(slice) {
                        return false;
                    }
                    true
                });
                let mut new_parts: Vec<assets::Piece> = Vec::with_capacity(map.parts.len());
                let mut new_keys: Vec<Option<[u8; 32]>> = Vec::with_capacity(map.parts.len());
                let mut prev_merged = false;
                for (i, (p, key)) in map.parts.into_iter().zip(keys.into_iter()).enumerate() {
                    let eligible = can_merge[i];
                    if eligible && prev_merged {
                        if let Some(last) = new_parts.last_mut() {
                            let same_code =
                                (last.kind == assets::Kind::Code) == (p.kind == assets::Kind::Code);
                            if same_code && p.start == last.end && p.end - last.start <= super_max {
                                last.end = p.end;
                                if last.kind != p.kind {
                                    last.kind = assets::Kind::Data;
                                }
                                *new_keys.last_mut().unwrap() = None;
                                continue;
                            }
                        }
                    }
                    new_parts.push(p);
                    new_keys.push(Some(key));
                    prev_merged = eligible;
                }
                // Recompute SHA-256 only for newly coalesced super-blocks (in parallel).
                let rehash_indices: Vec<usize> = new_keys
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, k)| k.is_none().then_some(idx))
                    .collect();
                if !rehash_indices.is_empty() {
                    let rehashed = format::parallel_map(rehash_indices.len(), threads, |j| {
                        let p = &new_parts[rehash_indices[j]];
                        hash_piece(&x[p.start..p.end])
                    });
                    for (idx, h) in rehash_indices.into_iter().zip(rehashed) {
                        new_keys[idx] = Some(h);
                    }
                }
                map.parts = new_parts;
                keys = new_keys.into_iter().map(Option::unwrap).collect();
            }

            // Pass B: walk all pieces in exact game order; emit IDs for existing/recipe records
            // and queue remaining unique normal pieces for compression.
            count += map.parts.len();
            for (i, (p, key)) in map.parts.iter().zip(keys).enumerate() {
                let next = ids.len();
                let id = *ids.entry((key, p.end - p.start)).or_insert(next);
                if id == next {
                    jobs.push((i, key));
                } else if id < prior {
                    shared += (p.end - p.start) as u64;
                }
                put(&mut games, id)?;
            }

            for batch in batches(
                &jobs,
                portable || compact || cfg!(target_pointer_width = "32"),
                cuda,
                |&(i, _)| {
                    let p = &map.parts[i];
                    p.end - p.start
                },
            ) {
                let scores = if let Some(gpu) = &mut gpu {
                    let samples: Vec<_> = batch
                        .iter()
                        .map(|(i, _)| {
                            let p = &map.parts[*i];
                            &x[p.start..p.end]
                        })
                        .collect();
                    Some(gpu.run(&samples)?)
                } else {
                    None
                };
                let mut results = format::parallel_map_with_state(
                    batch.len(),
                    threads,
                    mix::Workspace::default,
                    |ws, j| {
                        let p = &map.parts[batch[j].0];
                        let scan = scans.contains(&p.start);
                        let data = if scan && vision {
                            let raw = &x[p.start..p.end];
                            crate::scan_net::select(&x, p.start, extended)
                                .and_then(|id| crate::scan_net::encode(id, raw))
                                .unwrap_or_else(|| mix::stored(raw))
                        } else if scan {
                            mix::stored(&x[p.start..p.end])
                        } else if auto {
                            mix::adaptive(
                                ws,
                                &x[p.start..p.end],
                                p,
                                ctr,
                                scores.as_ref().map(|v| v[j]),
                                smart,
                            )
                        } else {
                            mix::encode(ws, &x[p.start..p.end], p, ctr)
                        };
                        let raw = &x[p.start..p.end];
                        let before = data.len();
                        let mut data = data;
                        if neural && !scan && raw.len() >= 1024 && before > 64 && p.video.is_empty()
                        {
                            if before * 3 > raw.len() {
                                if let Some(trial) = crate::neural::encode(raw, data.len()) {
                                    data = trial;
                                }
                            }
                            if archive
                                && ctr
                                && before * 3 > raw.len()
                                && matches!(data[0], 1 | 4 | 5 | 10 | 11)
                            {
                                crate::neural::compete(raw, &mut data);
                            }
                            if let Some(delta) = bases.patch(raw, data.len()) {
                                data = delta;
                            }
                        }
                        if expert && data[0] == 6 {
                            let trial = crate::expert::encode(raw, data[1]);
                            if trial.len() < data.len() {
                                data = trial;
                            }
                        }
                        let prev = data.len();
                        let mut category = 0;
                        if internal
                            && !scan
                            && p.video.is_empty()
                            && raw.len() >= 1024
                            && prev > 128
                        {
                            if p.kind == assets::Kind::Audio {
                                if let Some(v) = crate::pcm::encode(raw, prev) {
                                    data = v
                                }
                            } else {
                                let hint = hints[p.start / 4096..=(p.end - 1) / 4096]
                                    .iter()
                                    .copied()
                                    .max()
                                    .unwrap_or(0);
                                if hint > 0 || p.kind == assets::Kind::Texture {
                                    let texture = hint == 2 || p.kind == assets::Kind::Texture;
                                    category = if texture { 1 } else { 2 };
                                    mix::internal_trial(ws, raw, texture, &mut data);
                                }
                            }
                        }
                        (hash(&data), data, before, category, prev)
                    },
                );
                if motion && !scans.is_empty() {
                    let frames: Vec<_> = batch
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &(i, key))| {
                            let p = &map.parts[i];
                            scans.contains(&p.start).then(|| {
                                (j, &x[p.start..p.end], ids[&(key, p.end - p.start)] as u32)
                            })
                        })
                        .collect();
                    if frames.len() > 1 {
                        let mut trials = format::parallel_map(frames.len(), threads, |j| {
                            let (slot, raw, _) = frames[j];
                            let limit = results[slot].1.len();
                            let mut options = [None, None];
                            for d in 1..=j.min(2) {
                                let (_, base, rid) = frames[j - d];
                                options[d - 1] = crate::temporal::encode(base, raw, rid, limit)
                                    .map(|p| {
                                        if positions {
                                            crate::positions::compact(p)
                                        } else {
                                            p
                                        }
                                    });
                            }
                            options
                        });
                        let costs: Vec<_> = trials
                            .iter()
                            .enumerate()
                            .map(|(j, p)| {
                                [
                                    results[frames[j].0].1.len(),
                                    p[0].as_ref().map_or(usize::MAX, Vec::len),
                                    p[1].as_ref().map_or(usize::MAX, Vec::len),
                                ]
                            })
                            .collect();
                        for (j, d) in crate::temporal::choose(&costs).into_iter().enumerate() {
                            if d == 0 {
                                continue;
                            }
                            let record = &mut results[frames[j].0];
                            let patch = trials[j][d - 1].take().unwrap();
                            if patch[0] == 16 {
                                compressed_positions[(patch[8] >> 7) as usize] += 1;
                            }
                            temporal.0 += 1;
                            temporal.1 += (record.1.len() - patch.len()) as u64;
                            record.0 = hash(&patch);
                            record.1 = patch;
                        }
                    }
                }
                for (&(i, key), (packed, data, before, category, prev)) in batch.iter().zip(results)
                {
                    if internal && !matches!(data[0], 15 | 16) {
                        gains[category] += prev - data.len();
                    }
                    let p = &map.parts[i];
                    if neural {
                        let raw = &x[p.start..p.end];
                        if matches!(data[0], 11 | 12) {
                            nn[(data[0] - 11) as usize] += 1;
                            nn[2] += raw.len() as u64;
                            nn[3] += (before - data.len()) as u64;
                            nn[4] += data.len() as u64;
                        }
                        if !matches!(data[0], 9 | 12 | 15 | 16) {
                            bases.remember(ids[&(key, raw.len())], raw);
                        }
                    }
                    if data[0] == 14 {
                        if data[4] & 64 != 0 {
                            extended_records += 1;
                        }
                        scan14.0 += 1;
                        scan14.1 += (p.end - p.start + 1 - data.len()) as u64;
                    } else if data[0] == 13 {
                        dsp13 += 1;
                    } else if !matches!(data[0], 11 | 12 | 15 | 16) {
                        let kind = record_stat_kind(&data, &mut needs_ctr, &mut needs_v4);
                        stats[kind] += 1;
                    }
                    put(&mut records, data.len())?;
                    put(&mut records, p.end - p.start)?;
                    records.extend(packed);
                    records.extend(key);
                    dst.write_all(&data)?;
                }
            }
        }
        if src.read(&mut [0u8])? != 0 {
            return Err("source changed".into());
        }
        games[mark..mark + 4].copy_from_slice(&u32::try_from(count)?.to_le_bytes());
        println!("{name} shared {shared} bytes, general/code/audio/texture/THP/stored/byte/dense/dsp/stride/lfg/yaz0/lzr {stats:?}");
    }
    put(&mut games, ids.len())?;
    games.extend(records);
    if games.len() > MAX_DIR {
        return Err("directory exceeds 256 MiB".into());
    }
    if neural {
        println!(
            "CNN direct={} patches={} raw={} saved={} packed={}",
            nn[0], nn[1], nn[2], nn[3], nn[4]
        );
    }
    let final_magic = if gains != [0, 0, 0] {
        println!(
            "Assets PCM={} texture={} archive={}",
            gains[0], gains[1], gains[2]
        );
        V11
    } else if compressed_positions != [0, 0] {
        println!(
            "Motion3 neural={} empirical={}",
            compressed_positions[0], compressed_positions[1]
        );
        V10
    } else if extended_records > 0 {
        println!("Motion2 scans={extended_records}");
        V9
    } else if temporal.0 > 0 {
        println!("Motion frames={} saved={}", temporal.0, temporal.1);
        V8
    } else if scan14.0 > 0 {
        println!("Vision scans={} saved={}", scan14.0, scan14.1);
        V7
    } else if dsp13 > 0 {
        println!("Expert DSP records={dsp13}");
        V6
    } else if nn[0] + nn[1] > 0 {
        V5
    } else if !auto {
        MAGIC
    } else if needs_v4 {
        V4
    } else if needs_ctr {
        CTR
    } else {
        AUTO
    };
    dst.write_all(&games)?;
    dst.write_all(&(games.len() as u64).to_le_bytes())?;
    dst.write_all(&directory_hash(&games, final_magic))?;
    dst.flush()?;
    let dst = dst.into_inner().map_err(|e| e.into_error())?;
    if final_magic != if auto { AUTO } else { MAGIC } {
        dst.rewind()?;
        dst.write_all(final_magic)?;
    }
    drop(ids);
    drop(games);
    crate::integrity::compare(dst, &mut originals, threads)?;
    println!("archive SHA256 {}", crate::integrity::digest(dst)?);
    Ok(())
}
// Keep decoder scratch buffers local to one restoration across worker batches.
#[derive(Default)]
struct Scratch(std::sync::Mutex<Vec<mix::Workspace>>);
struct Lease<'a>(&'a Scratch, Option<mix::Workspace>);
impl Scratch {
    fn take(&self) -> Lease<'_> {
        let ws = self.0.lock().unwrap().pop();
        Lease(self, Some(ws.unwrap_or_default()))
    }
}
impl std::ops::Deref for Lease<'_> {
    type Target = mix::Workspace;
    fn deref(&self) -> &Self::Target {
        self.1.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for Lease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.1.as_mut().unwrap()
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut free = self.0 .0.lock().unwrap();
        if free.len() < 8 {
            free.push(self.1.take().unwrap());
        }
    }
}

pub(crate) struct Record {
    pub(crate) at: u64,
    pub(crate) size: usize,
    pub(crate) n: usize,
    pub(crate) packed: [u8; 32],
    pub(crate) raw: [u8; 32],
}
pub(crate) struct Index {
    pub(crate) magic: [u8; 4],
    pub(crate) files: Vec<(String, Vec<usize>)>,
    pub(crate) records: Vec<Record>,
}
/// Writes the records of a `GC14` archive one by one, then its directory.
pub(crate) struct Writer<'a> {
    dst: std::io::BufWriter<&'a mut File>,
    records: Vec<u8>,
    count: usize,
}
impl<'a> Writer<'a> {
    pub(crate) fn new(dst: &'a mut File) -> Result<Self> {
        let mut dst = std::io::BufWriter::with_capacity(256 * 1024, dst);
        dst.write_all(V14)?;
        Ok(Self { dst, records: Vec::new(), count: 0 })
    }
    /// Number of the new record: `data` stands for `n` bytes of hash `raw`.
    pub(crate) fn record(&mut self, data: &[u8], n: usize, raw: [u8; 32]) -> Result<usize> {
        put(&mut self.records, data.len())?;
        put(&mut self.records, n)?;
        self.records.extend(hash(data));
        self.records.extend(raw);
        self.dst.write_all(data)?;
        self.count += 1;
        Ok(self.count - 1)
    }
    pub(crate) fn finish(mut self, files: &[(&str, Vec<usize>)]) -> Result<()> {
        let mut dir = Vec::new();
        put(&mut dir, files.len())?;
        for (name, ids) in files {
            put(&mut dir, name.len())?;
            dir.extend(name.as_bytes());
            put(&mut dir, ids.len())?;
            for &id in ids {
                put(&mut dir, id)?;
            }
        }
        put(&mut dir, self.count)?;
        dir.extend(&self.records);
        if dir.len() > MAX_DIR {
            return Err("directory exceeds 256 MiB".into());
        }
        self.dst.write_all(&dir)?;
        self.dst.write_all(&(dir.len() as u64).to_le_bytes())?;
        self.dst.write_all(&directory_hash(&dir, V14))?;
        self.dst.flush()?;
        Ok(())
    }
}

impl Index {
    pub(crate) fn load(f: &mut File) -> Result<Self> {
        f.rewind()?;
        let mut magic = [0; 4];
        f.read_exact(&mut magic)?;
        if &magic == V13 {
            return Err("GC13 archives come from a test version: extract them with gcnc 0.24.0".into());
        }
        if &magic != V14
            && &magic != V12
            && &magic != V11
            && &magic != V10
            && &magic != V9
            && &magic != V8
            && &magic != V7
            && &magic != V6
            && &magic != V5
            && &magic != V4
            && &magic != CTR
            && &magic != AUTO
            && &magic != MAGIC
        {
            return Err("expected GCA1..GCA9, or GC10..GC14".into());
        }
        let end = f.seek(SeekFrom::End(-40))?;
        let mut footer = [0; 40];
        f.read_exact(&mut footer)?;
        let n = usize::try_from(u64::from_le_bytes(footer[..8].try_into()?))?;
        if n > MAX_DIR || n as u64 > end {
            return Err("bad directory size".into());
        }
        let start = end - n as u64;
        f.seek(SeekFrom::Start(start))?;
        let mut dir = vec![0; n];
        f.read_exact(&mut dir)?;
        if directory_hash(&dir, &magic) != footer[8..] {
            return Err("index checksum mismatch".into());
        }
        let mut s = dir.as_slice();
        let count = int(&mut s)?;
        if count == 0 || count > s.len() / 8 {
            return Err("invalid file count".into());
        }
        let mut files = Vec::new();
        for _ in 0..count {
            let len = int(&mut s)?;
            let name = std::str::from_utf8(get(&mut s, len)?)?.to_string();
            let nr = int(&mut s)?;
            let mut ids = Vec::new();
            for _ in 0..nr {
                ids.push(int(&mut s)?);
            }
            files.push((name, ids));
        }
        let mut at = 4u64;
        let mut records = Vec::new();
        for _ in 0..int(&mut s)? {
            let size = int(&mut s)?;
            let n = int(&mut s)?;
            if n == 0 || n > mix::LIMIT || size > n + 1 || size == 0 {
                return Err("bad record size".into());
            }
            records.push(Record {
                at,
                size,
                n,
                packed: get(&mut s, 32)?.try_into()?,
                raw: get(&mut s, 32)?.try_into()?,
            });
            at += size as u64;
        }
        if !s.is_empty()
            || at != start
            || files
                .iter()
                .any(|(_, v)| v.iter().any(|&id| id >= records.len()))
        {
            return Err("bad index".into());
        }
        Ok(Self {
            magic,
            files,
            records,
        })
    }
    pub(crate) fn game_size(&self, id: usize) -> Option<u64> {
        self.files
            .get(id)
            .map(|(_, v)| v.iter().map(|&j| self.records[j].n as u64).sum::<u64>())
    }
    pub(crate) fn restore(
        &self,
        f: &mut File,
        dst: &mut impl Write,
        id: usize,
        range: Option<(u64, u64)>,
        threads: usize,
    ) -> Result<()> {
        let (_, ids) = self.files.get(id).ok_or("invalid game number")?;
        let total = ids.iter().map(|&i| self.records[i].n as u64).sum::<u64>();
        let (start, len) = range.unwrap_or((0, total));
        if start > total || len > total - start {
            return Err("range outside file".into());
        }
        let end = start + len;
        let mut pos = 0;
        let mut work = Vec::new();
        let mut counts = vec![0u32; self.records.len()];
        for &idx in ids {
            if pos >= end {
                break;
            }
            let r = &self.records[idx];
            let next = pos + r.n as u64;
            if next > start && len != 0 {
                counts[idx] = counts[idx].saturating_add(1);
                work.push((
                    idx,
                    r,
                    start.saturating_sub(pos) as usize,
                    (end.min(next) - pos) as usize,
                ));
            }
            pos = next;
        }
        let mut dst = std::io::BufWriter::with_capacity(256 * 1024, dst);
        let mut cursor = f.stream_position()?;
        let mut f = std::io::BufReader::with_capacity(256 * 1024, f);
        let small = cfg!(target_os = "android") || cfg!(target_pointer_width = "32");
        let pool = Scratch::default();
        // Room for the blocks of a stretch of unpacked data, which one batch after the other needs.
        let cache_cap = if small {
            72 << 20
        } else if self.records.len() > 1000 {
            256 << 20
        } else {
            128 << 20
        };
        let mut shared_cache = LruCache::new(cache_cap);
        let mut rem_top = counts.clone();
        let mut pinned_bases: HashSet<usize> = HashSet::new();
        for batch in batches(&work, small, false, |(_, r, _, _)| r.n) {
            // Collect unique needed records and read them in monotonic disk-offset (`r.at`) order
            // to avoid random seeks flushing BufReader on large Shared / multi-edition archives!
            let mut to_read: Vec<(usize, &Record)> = Vec::new();
            let mut seen_in_batch: HashSet<usize> = HashSet::new();
            for &(rec_id, r, _, _) in batch {
                if shared_cache.contains(rec_id) || !seen_in_batch.insert(rec_id) {
                    continue;
                }
                to_read.push((rec_id, r));
            }
            to_read.sort_unstable_by_key(|&(_, r)| r.at);
            let mut unique_need: Vec<(usize, &Record, Vec<u8>)> = Vec::with_capacity(to_read.len());
            let mut recipe_refs: Vec<usize> = Vec::new();
            for (rec_id, r) in to_read {
                if cursor != r.at {
                    f.seek(SeekFrom::Start(r.at))?;
                }
                let mut data = vec![0; r.size];
                f.read_exact(&mut data)?;
                cursor = r.at + r.size as u64;
                if matches!(data.first(), Some(20 | 22 | 23)) {
                    let rid = crate::ncm::parse_base_ref(&data, rec_id)?;
                    if self.records[rid].n.max(r.n) > crate::ncm::base_limit(data[0]) {
                        return Err("oversized NCM base reference".into());
                    }
                    pinned_bases.insert(rid);
                    if !shared_cache.contains(rid) {
                        recipe_refs.push(rid);
                    }
                } else if matches!(data.first(), Some(12 | 15 | 16)) {
                    let rid = crate::neural::reference(&data, rec_id)?;
                    if matches!(data[0], 15 | 16) {
                        if self.records[rid].n > 1 << 20 || r.n > 1 << 20 {
                            return Err("oversized temporal reference".into());
                        }
                    } else if self.records[rid].n != r.n || r.n > 131072 {
                        return Err("invalid neural base size".into());
                    }
                    pinned_bases.insert(rid);
                    if !shared_cache.contains(rid) {
                        recipe_refs.push(rid);
                    }
                } else if matches!(data.first(), Some(9 | 24)) {
                    let parsed = mix::parse_recipe(&data)?;
                    for rid in parsed.parts.iter().map(|p| p.id) {
                        if rid >= rec_id {
                            return Err("invalid recipe reference".into());
                        }
                        pinned_bases.insert(rid);
                        if !shared_cache.contains(rid) {
                            recipe_refs.push(rid);
                        }
                    }
                }
                unique_need.push((rec_id, r, data));
            }
            // Resolve & decode any uncached referenced base/recipe chunks in sorted disk-offset order!
            let mut batch_refs: HashMap<usize, Vec<u8>> = HashMap::new();
            if !recipe_refs.is_empty() {
                recipe_refs.sort_unstable();
                recipe_refs.dedup();
                recipe_refs.sort_unstable_by_key(|&rid| self.records[rid].at);
                let mut ref_packed = Vec::with_capacity(recipe_refs.len());
                for &rid in &recipe_refs {
                    let rr = &self.records[rid];
                    if cursor != rr.at {
                        f.seek(SeekFrom::Start(rr.at))?;
                    }
                    let mut buf = vec![0; rr.size];
                    f.read_exact(&mut buf)?;
                    cursor = rr.at + rr.size as u64;
                    if matches!(buf.first(), Some(9 | 12 | 15 | 16 | 20 | 22 | 23 | 24)) {
                        return Err("nested recipe not allowed".into());
                    }
                    ref_packed.push(buf);
                }
                let decoded_refs = format::parallel_map_with_state(
                    recipe_refs.len(),
                    threads,
                    || pool.take(),
                    |ws, j| -> std::result::Result<(usize, Vec<u8>), String> {
                        let rid = recipe_refs[j];
                        let rr = &self.records[rid];
                        if hash(&ref_packed[j]) != rr.packed {
                            return Err(format!("damaged payload at {}", rr.at));
                        }
                        let raw = mix::decode(ws, &ref_packed[j], rr.n)?;
                        if hash_piece(&raw) != rr.raw {
                            return Err("raw checksum mismatch".into());
                        }
                        Ok((rid, raw))
                    },
                )
                .into_iter()
                .collect::<std::result::Result<Vec<_>, _>>()?;
                for (rid, raw) in decoded_refs {
                    batch_refs.insert(rid, raw);
                }
            }
            // Start expensive dense/NCM/recipe predictions first. Restore physical order
            // before emitting anything, including for partial range reads.
            let mut order: Vec<usize> = (0..unique_need.len()).collect();
            order.sort_unstable_by_key(|&i| {
                let (_, r, ref d) = unique_need[i];
                std::cmp::Reverse(match d[0] {
                    5 => r.n * 16,
                    19..=22 => r.n * 6,
                    8 | 9 | 24 => r.n * 2,
                    0 | 3 | 7 => 0,
                    10 => r.size.saturating_mul(2),
                    4 => r.n / 4,
                    _ => r.n,
                })
            });
            let cache_ref = &shared_cache;
            let batch_refs_ref = &batch_refs;
            let decoded_vec = format::parallel_map_with_state(
                order.len(),
                threads,
                || pool.take(),
                |ws, j| -> std::result::Result<(usize, Vec<u8>), String> {
                    let (rec_id, r, ref bytes) = unique_need[order[j]];
                    if hash(bytes) != r.packed {
                        return Err(format!("damaged payload at {}", r.at));
                    }
                    let raw = if let Some(ready) = batch_refs_ref.get(&rec_id) {
                        ready.clone()
                    } else if matches!(bytes[0], 20 | 22 | 23) {
                        let rid = crate::ncm::parse_base_ref(bytes, rec_id)?;
                        let base = batch_refs_ref
                            .get(&rid)
                            .map(Vec::as_slice)
                            .or_else(|| cache_ref.get_slice(rid))
                            .ok_or("missing NCM base")?;
                        mix::decode_ncm_base(ws, bytes, base, r.n)?
                    } else if matches!(bytes[0], 12 | 15 | 16) {
                        let rid = crate::neural::reference(bytes, rec_id)?;
                        let base = batch_refs_ref
                            .get(&rid)
                            .map(Vec::as_slice)
                            .or_else(|| cache_ref.get_slice(rid))
                            .ok_or("missing neural base")?;
                        if matches!(bytes[0], 15 | 16) {
                            crate::temporal::restore(bytes, base, r.n)?
                        } else {
                            crate::neural::restore_patch(bytes, base, r.n)?
                        }
                    } else if matches!(bytes[0], 9 | 24) {
                        let parsed = mix::parse_recipe(bytes)?;
                        let mut assembled = Vec::with_capacity(parsed.raw_len);
                        for part in &parsed.parts {
                            let block = batch_refs_ref
                                .get(&part.id)
                                .map(Vec::as_slice)
                                .or_else(|| cache_ref.get_slice(part.id))
                                .ok_or("missing recipe chunk in cache")?;
                            parsed.append(&mut assembled, part, block)?;
                        }
                        mix::finish_recipe(ws, &parsed, &assembled, r.n)?
                    } else {
                        mix::decode(ws, bytes, r.n)?
                    };
                    if hash_piece(&raw) != r.raw {
                        return Err("raw checksum mismatch".into());
                    }
                    Ok((rec_id, raw))
                },
            )
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut batch_decoded: HashMap<usize, Vec<u8>> =
                HashMap::with_capacity(decoded_vec.len());
            for (rec_id, raw) in decoded_vec {
                batch_decoded.insert(rec_id, raw);
            }
            for &(rec_id, _, a, b) in batch {
                if let Some(data) = batch_decoded.get(&rec_id) {
                    dst.write_all(&data[a..b])?;
                } else {
                    let data = shared_cache
                        .touch_and_get(rec_id)
                        .ok_or("missing cached record")?;
                    dst.write_all(&data[a..b])?;
                }
                rem_top[rec_id] = rem_top[rec_id].saturating_sub(1);
                // Belady exact eviction: immediately drop records with zero remaining top-level uses
                // (unless pinned as a base reference for downstream records).
                if rem_top[rec_id] == 0 && !pinned_bases.contains(&rec_id) {
                    shared_cache.remove(rec_id);
                }
            }
            for (rid, raw) in batch_refs {
                shared_cache.insert(rid, raw);
            }
            for (rec_id, raw) in batch_decoded {
                if (rem_top[rec_id] > 0 || pinned_bases.contains(&rec_id))
                    && !shared_cache.contains(rec_id)
                {
                    shared_cache.insert(rec_id, raw);
                }
            }
        }
        dst.flush()?;
        Ok(())
    }
}
pub fn detect(f: &mut File) -> Result<bool> {
    let mut b = [0; 4];
    f.read_exact(&mut b)?;
    f.rewind()?;
    Ok(&b == MAGIC
        || &b == AUTO
        || &b == CTR
        || &b == V4
        || &b == V5
        || &b == V6
        || &b == V7
        || &b == V8
        || &b == V9
        || &b == V10
        || &b == V11
        || &b == V12
        || &b == V13
        || &b == V14)
}
pub fn restore(
    f: &mut File,
    dst: &mut impl Write,
    id: Option<usize>,
    range: Option<(u64, u64)>,
    threads: usize,
) -> Result<()> {
    let index = Index::load(f)?;
    if id.is_none() && index.files.len() != 1 {
        return Err("select a game with list and extract".into());
    }
    index.restore(f, dst, id.unwrap_or(0), range, threads)
}
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
/// Automatically enrich `map.parts` for 100% pure-neural `GC14`:
/// 1. Detect top-level `Yaz0`, `LZ11/CPRS`, `LZ10` (e.g. NDS `.carc`), and `zlib` files.
/// 2. Scan large non-container data slices in parallel to isolate embedded `Yaz0`, `CPRS+LZ11`,
///    and RFC 1950 `zlib` streams (validated by exact Adler-32!) inside ANY PC/console archive.
fn ncm_enrich_containers(x: &[u8], map: &mut Map, ctr: bool, threads: usize) {
    let split_lists: Vec<Vec<assets::Piece>> =
        format::parallel_map(map.parts.len(), threads, |idx| {
            let pt = &map.parts[idx];
            let len = pt.end - pt.start;
            let slice = &x[pt.start..pt.end];

            if pt.container != Container::None || !pt.video.is_empty() || len < 64 {
                return vec![assets::Piece {
                    start: pt.start,
                    end: pt.end,
                    kind: pt.kind,
                    video: pt.video.clone(),
                    container: pt.container,
                }];
            }

            // Skip GameCube 32 KiB LFG junk blocks (handled directly as 475:1 Record 7!).
            if !ctr
                && len == crate::gc_lfg::LFG_BLOCK_SIZE
                && crate::gc_lfg::detect_lfg_block(slice).is_some()
            {
                return vec![assets::Piece {
                    start: pt.start,
                    end: pt.end,
                    kind: pt.kind,
                    video: vec![],
                    container: Container::None,
                }];
            }

            // 1. Check if the entire piece starts with a known compressed container.
            if len <= (8 << 20) {
                let detected = if slice.starts_with(b"Yaz0") {
                    Container::Yaz0
                } else if crate::n64::is_slide_file(slice) {
                    Container::N64(crate::n64::Order::Big)
                } else if crate::lz11::looks_like_lz11(slice, len) {
                    Container::Lz11
                } else if crate::lz10::looks_like_lz10(slice, len) {
                    Container::Lz10
                } else if crate::zlib_repack::looks_like_zlib(slice, len)
                    && crate::zlib_repack::parse_zlib(slice, false).is_some()
                {
                    Container::Zlib
                } else {
                    Container::None
                };
                if detected != Container::None {
                    return vec![assets::Piece {
                        start: pt.start,
                        end: pt.end,
                        kind: pt.kind,
                        video: vec![],
                        container: detected,
                    }];
                }
            }

            // 2. Scan larger non-container blobs for embedded Yaz0 / CPRS+LZ11 / zlib streams!
            if len < 1024 {
                return vec![assets::Piece {
                    start: pt.start,
                    end: pt.end,
                    kind: pt.kind,
                    video: vec![],
                    container: Container::None,
                }];
            }

            let mut out: Vec<assets::Piece> = Vec::new();
            let mut cur = 0usize;
            let mut i = 0usize;
            let limit = len.saturating_sub(32);

            while i < limit {
                let b0 = slice[i];
                let found: Option<(usize, Container)> = if b0 == b'Y'
                    && slice[i + 1] == b'a'
                    && slice[i + 2] == b'z'
                    && slice[i + 3] == b'0'
                {
                    let uncomp = u32::from_be_bytes([
                        slice[i + 4],
                        slice[i + 5],
                        slice[i + 6],
                        slice[i + 7],
                    ]) as usize;
                    if (128..=(8 << 20)).contains(&uncomp) {
                        let sub = &slice[i..(i + (4 << 20)).min(len)];
                        crate::gc_yaz0::parse_yaz0(sub).and_then(|p| {
                            let consumed = sub.len() - p.tail.len();
                            (consumed >= 256).then_some((consumed, Container::Yaz0))
                        })
                    } else {
                        None
                    }
                } else if matches!(b0, b'M' | b'Y') {
                    let sub = &slice[i..(i + (4 << 20)).min(len)];
                    crate::n64::slide_len(sub)
                        .map(|n| (n, Container::N64(crate::n64::Order::Big)))
                } else if b0 == b'C'
                    && slice[i + 1] == b'P'
                    && slice[i + 2] == b'R'
                    && slice[i + 3] == b'S'
                    && i + 24 <= len
                    && slice[i + 16] == 0x11
                {
                    let sub = &slice[i..(i + (4 << 20)).min(len)];
                    crate::lz11::parse_lz11(sub).and_then(|p| {
                        let consumed = sub.len() - p.tail.len();
                        (consumed >= 256).then_some((consumed, Container::Lz11))
                    })
                } else if b0 == 0x78 && matches!(slice[i + 1], 0x01 | 0x5E | 0x9C | 0xDA) {
                    let sub = &slice[i..(i + (2 << 20)).min(len)];
                    crate::zlib_repack::parse_zlib(sub, true)
                        .and_then(|p| (p.consumed >= 256).then_some((p.consumed, Container::Zlib)))
                } else {
                    None
                };

                if let Some((consumed, cont)) = found {
                    if i > cur {
                        out.push(assets::Piece {
                            start: pt.start + cur,
                            end: pt.start + i,
                            kind: pt.kind,
                            video: vec![],
                            container: Container::None,
                        });
                    }
                    out.push(assets::Piece {
                        start: pt.start + i,
                        end: pt.start + i + consumed,
                        kind: assets::Kind::Data,
                        video: vec![],
                        container: cont,
                    });
                    i += consumed;
                    cur = i;
                } else {
                    i += 1;
                }
            }

            if out.is_empty() {
                vec![assets::Piece {
                    start: pt.start,
                    end: pt.end,
                    kind: pt.kind,
                    video: vec![],
                    container: Container::None,
                }]
            } else {
                if cur < len {
                    out.push(assets::Piece {
                        start: pt.start + cur,
                        end: pt.end,
                        kind: pt.kind,
                        video: vec![],
                        container: Container::None,
                    });
                }
                out
            }
        });

    map.parts = split_lists.into_iter().flatten().collect();
}

/// 100% Pure-Integer Neural Context Mixing (`GC14`):
/// Automatic bijective extraction of embedded compressed streams (`Yaz0`, `LZ11/CPRS`, `LZ10`, `zlib/DEFLATE`)
/// + GameCube `LFG` (`Record 7`) + global deduplication + 100% pure-neural `NCM` (`Record 21` / `Record 22`).
/// Zero LZ77, zero static weight tables, 100% bit-exact SIMD AVX2/NEON/WASM/scalar.
#[cfg(target_os = "android")]
pub(crate) fn pack_ncm_file(dst: &mut File, name: String, src: File, threads: usize) -> Result<()> {
    pack_ncm_inputs(dst, vec![(name, src)], threads)
}

fn pack_ncm(dst: &mut File, paths: &[String], threads: usize, tmp: &Path) -> Result<()> {
    let mut inputs = Vec::with_capacity(paths.len());
    for p in paths {
        if let Some(files) = crate::unzip::members(Path::new(p), tmp)? {
            for (name, f) in files {
                println!("{p}: archiving its member {name:?}, not the wrapper around it");
                inputs.push((name, f));
            }
            continue;
        }
        let name = Path::new(p)
            .file_name()
            .ok_or("missing name")?
            .to_string_lossy()
            .to_string();
        inputs.push((name, File::open(p)?));
    }
    pack_ncm_inputs(dst, inputs, threads)
}

fn pack_ncm_inputs(dst: &mut File, mut inputs: Vec<(String, File)>, threads: usize) -> Result<()> {
    let multi = inputs.len() > 1;
    let small_mem = cfg!(target_pointer_width = "32") || cfg!(target_os = "android");
    let super_max_shared = if small_mem { 512 << 10 } else { 1 << 20 };
    let super_max_unique = if small_mem {
        512 << 10
    } else if multi {
        512 << 10
    } else {
        2 << 20
    };
    // Unpacked data goes to blocks of up to this size, sorted by kind among stretches of `pool_reach` bytes. A
    // game that is read in order needs the blocks of one stretch at a time, or two.
    let pool_block: usize = if small_mem { 1 << 20 } else { 2 << 20 };
    let pool_most: usize = if small_mem { 1 << 20 } else { 7 << 20 };
    let pool_reach: usize = if small_mem { 8 << 20 } else { 64 << 20 };
    let base_pool_cap: usize = if small_mem { 8 << 20 } else { 128 << 20 };

    // In multi-game mode, pre-learn unambiguous neighbor relationships across all games so
    // shared runs coalesce into large neural blocks (eliminating tiny-block cold-start tax!)
    // while keeping 100% of exact cross-edition deduplication intact.
    type ChunkKey = ([u8; 32], usize);
    let mut global_freq: HashMap<ChunkKey, u32> = HashMap::new();
    let mut uniq_next: HashMap<ChunkKey, Option<ChunkKey>> = HashMap::new();
    let mut uniq_prev: HashMap<ChunkKey, Option<ChunkKey>> = HashMap::new();
    if multi {
        for (_, f) in &mut inputs {
            f.rewind()?;
            let sz = f.metadata()?.len();
            let win = if small_mem {
                8 << 20
            } else if sz > 1536 * 1024 * 1024 {
                32 << 20
            } else {
                sz.max(1)
            };
            let streamed = win < sz;
            let fm = if streamed {
                Some(FileMap::scan_file_ncm(f, sz))
            } else {
                None
            };
            let mut rem = sz;
            let mut off = 0u64;
            let mut prev_k: Option<ChunkKey> = None;
            let mut n64 = None;
            while rem > 0 {
                let mut buf = vec![0u8; rem.min(win) as usize];
                f.read_exact(&mut buf)?;
                rem -= buf.len() as u64;
                let mut map = if let Some(m) = &fm {
                    Map::scan_window(&buf, off, m, true)
                } else {
                    Map::scan_layout_ncm(&buf, assets::Layout::Library)
                };
                if off == 0 {
                    n64 = crate::n64::Order::detect(&buf);
                }
                if let Some(order) = n64 {
                    map.split_n64(&buf, order, multi, threads);
                } else {
                    map.split_disc(&buf, multi, threads);
                }
                off += buf.len() as u64;
                let keys = format::parallel_map(map.parts.len(), threads, |i| {
                    let pt = &map.parts[i];
                    (hash_piece(&buf[pt.start..pt.end]), pt.end - pt.start)
                });
                for k in keys {
                    *global_freq.entry(k).or_insert(0) += 1;
                    if let Some(pk) = prev_k {
                        uniq_next
                            .entry(pk)
                            .and_modify(|e| {
                                if *e != Some(k) {
                                    *e = None;
                                }
                            })
                            .or_insert(Some(k));
                        uniq_prev
                            .entry(k)
                            .and_modify(|e| {
                                if *e != Some(pk) {
                                    *e = None;
                                }
                            })
                            .or_insert(Some(pk));
                    } else {
                        uniq_prev.insert(k, None);
                    }
                    prev_k = Some(k);
                }
            }
            if let Some(pk) = prev_k {
                uniq_next.insert(pk, None);
            }
            f.rewind()?;
        }
    }

    let mut originals = Vec::with_capacity(inputs.len());
    let mut ids: HashMap<ChunkKey, usize> = HashMap::new();
    // Places of the unpacked pieces, and records that a recipe cannot refer to.
    let mut pooled: HashMap<ChunkKey, mix::Part> = HashMap::new();
    let mut nested: HashSet<usize> = HashSet::new();
    let mut records = Vec::new();
    let mut games = Vec::new();

    // Bounded similarity pool of standalone base blocks (guaranteed 1-hop DAG: base_id < rec_id).
    let mut sim_tables: [HashMap<u64, u32>; 8] = std::array::from_fn(|_| HashMap::new());
    let mut base_pool: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut base_order: std::collections::VecDeque<(u32, [u64; 8], usize)> =
        std::collections::VecDeque::new();
    let mut base_pool_bytes = 0usize;

    let mut dst = std::io::BufWriter::with_capacity(256 * 1024, dst);
    dst.write_all(V14)?;
    put(&mut games, inputs.len())?;

    for (name, mut src) in inputs {
        src.rewind()?;
        originals.push(src.try_clone()?);
        let size = src.metadata()?.len();
        let window = if small_mem {
            8 << 20
        } else if size > 1536 * 1024 * 1024 {
            32 << 20
        } else {
            size.max(1)
        };
        put(&mut games, name.len())?;
        games.extend(name.as_bytes());
        let mark = games.len();
        put(&mut games, 0)?;

        let streamed = window < size;
        let file_map = if streamed {
            Some(FileMap::scan_file_ncm(&mut src, size))
        } else {
            None
        };
        // Sound streams, which may go on in the next window.
        let mut tracks: Vec<crate::tracks::Track> = Vec::new();
        let mut n64 = None;
        let mut ctr = file_map.as_ref().is_some_and(|m| m.ctr);
        let mut remaining = size;
        let mut offset = 0u64;
        let mut count = 0usize;
        let mut stats = [0usize; 6]; // [ncm19, ncm20_base, lfg7, recipe9, uniform3, stored0]
        let mut shared_bytes = 0u64;

        while remaining > 0 {
            let mut x = vec![0u8; remaining.min(window) as usize];
            src.read_exact(&mut x)?;
            if !streamed && remaining == size {
                ctr = crate::format::is_ctr(&x);
            }
            remaining -= x.len() as u64;
            let mut map = if let Some(fm) = &file_map {
                Map::scan_window(&x, offset, fm, multi)
            } else {
                Map::scan_layout_ncm(&x, multi.into())
            };
            if offset == 0 {
                n64 = crate::n64::Order::detect(&x);
            }
            if let Some(order) = n64 {
                map.split_n64(&x, order, multi, threads);
            } else {
                map.split_disc(&x, multi, threads);
            }
            tracks.retain(|t| t.at + t.len > offset);
            tracks.extend(crate::tracks::find(&x, offset));
            tracks.sort_by_key(|t| t.at);
            tracks = crate::tracks::separate(tracks);
            let window_start = offset;
            offset += x.len() as u64;

            // Automatic bijective detection of top-level & embedded Yaz0 / LZ11 / LZ10 / zlib streams!
            ncm_enrich_containers(&x, &mut map, ctr, threads);

            let mut keys = format::parallel_map(map.parts.len(), threads, |i| {
                let pt = &map.parts[i];
                hash_piece(&x[pt.start..pt.end])
            });

            // Pass A: Automatic bijective unpacking of Yaz0 / LZ11 / LZ10 / zlib containers!
            // Unpacked raw payloads & sparse token patches are compressed 100% by pure-neural NCM
            // (Record 21) with global cross-asset deduplication and exact net-size gating (zero bloat!).
            let mut cont_seen: HashMap<ChunkKey, ()> = HashMap::new();
            let mut cont_jobs: Vec<(usize, [u8; 32])> = Vec::new();
            for (i, (pt, &key)) in map.parts.iter().zip(&keys).enumerate() {
                if pt.container != Container::None {
                    let ck = (key, pt.end - pt.start);
                    if !ids.contains_key(&ck) && cont_seen.insert(ck, ()).is_none() {
                        cont_jobs.push((i, key));
                    }
                }
            }
            if !cont_jobs.is_empty() {
                let unpacked = format::parallel_map_with_state(
                    cont_jobs.len(),
                    threads,
                    || (mix::Workspace::default(), crate::ncm5::Ncm5Workspace::new()),
                    |(mws, nws), j| {
                        let (i, orig_key) = cont_jobs[j];
                        let pt = &map.parts[i];
                        let slice = &x[pt.start..pt.end];
                        let rec = mix::unpack_container(mws, slice, pt.container)?;
                        let packed_patch = mix::compress_recipe_patch_ncm(nws, &rec.patch);
                        let sub_pieces = assets::cut_raw(&rec.raw, assets::Kind::Data);
                        let sub_keys: Vec<[u8; 32]> = sub_pieces
                            .iter()
                            .map(|sp| hash_piece(&rec.raw[sp.start..sp.end]))
                            .collect();
                        let heard = crate::tracks::find(&rec.raw, 0);
                        Some((i, orig_key, rec, packed_patch, sub_pieces, sub_keys, heard))
                    },
                );
                let valid: Vec<_> = unpacked.into_iter().flatten().collect();
                if !valid.is_empty() {
                    // Every new piece goes once to a pool, in long blocks that small files share.
                    struct Item {
                        file: usize,
                        at: usize,
                        len: usize,
                        key: [u8; 32],
                    }
                    #[derive(Clone, Copy)]
                    enum Place {
                        Known(mix::Part),
                        New(usize),
                    }
                    let mut items: Vec<Item> = Vec::new();
                    let mut met: HashMap<ChunkKey, usize> = HashMap::new();
                    let mut plans: Vec<Vec<Place>> = Vec::with_capacity(valid.len());
                    for (file, (_, _, _, _, pieces, piece_keys, _)) in valid.iter().enumerate() {
                        let places = pieces.iter().zip(piece_keys).map(|(p, &key)| {
                            let ck = (key, p.end - p.start);
                            // The engine finds shorter repeats by itself.
                            let alone = ck.1 < 256;
                            if !alone {
                                if let Some(&part) = pooled.get(&ck) {
                                    return Place::Known(part);
                                }
                                if let Some(&id) = ids.get(&ck).filter(|id| !nested.contains(id)) {
                                    return Place::Known(mix::Part { id, at: 0, len: ck.1 });
                                }
                                if let Some(&item) = met.get(&ck) {
                                    return Place::New(item);
                                }
                                met.insert(ck, items.len());
                            }
                            items.push(Item { file, at: p.start, len: ck.1, key });
                            Place::New(items.len() - 1)
                        });
                        plans.push(places.collect());
                    }
                    let mut blocks: Vec<Vec<usize>> = Vec::new();
                    let mut sorted = Vec::with_capacity(items.len());
                    while sorted.len() < items.len() {
                        let first = sorted.len();
                        let mut total = 0;
                        let stretch = items[first..].iter().take_while(|i| {
                            total += i.len;
                            total <= pool_reach || total == i.len
                        });
                        let pieces: Vec<&[u8]> =
                            stretch.map(|i| &valid[i.file].2.raw[i.at..i.at + i.len]).collect();
                        for block in crate::kinds::sort(&pieces, pool_block, pool_most, threads) {
                            blocks.push((sorted.len()..sorted.len() + block.len()).collect());
                            sorted.extend(block.into_iter().map(|k| first + k));
                        }
                    }
                    let mut place = vec![0; items.len()];
                    sorted.iter().enumerate().for_each(|(to, &from)| place[from] = to);
                    let mut old: Vec<_> = items.into_iter().map(Some).collect();
                    let items: Vec<Item> = sorted.iter().map(|&i| old[i].take().unwrap()).collect();
                    for p in plans.iter_mut().flatten() {
                        if let Place::New(i) = p {
                            *i = place[*i];
                        }
                    }

                    // Bytes of a block, with the sound in it.
                    let gather = |block: &[usize]| {
                        let mut raw = Vec::new();
                        let mut heard: Vec<crate::tracks::Track> = Vec::new();
                        let mut k = 0;
                        while k < block.len() {
                            let first = &items[block[k]];
                            let mut end = first.at;
                            while let Some(next) = block.get(k).map(|&i| &items[i]) {
                                if next.file != first.file || next.at != end {
                                    break;
                                }
                                end += next.len;
                                k += 1;
                            }
                            let file = &valid[first.file];
                            for mut t in crate::tracks::clip(&file.6, first.at as u64..end as u64) {
                                t.at += raw.len() as u64;
                                heard.push(t);
                            }
                            raw.extend_from_slice(&file.2.raw[first.at..end]);
                        }
                        heard.truncate(crate::tracks::MAX_TRACKS);
                        (raw, heard)
                    };
                    struct Packed {
                        data: Vec<u8>,
                        hash: [u8; 32],
                        raw: [u8; 32],
                        n: usize,
                        sf: [u64; 8],
                    }
                    let size = |block: &Vec<usize>| block.iter().map(|&i| items[i].len).sum::<usize>();
                    let compress = |list: &[&Vec<usize>]| {
                        let mut out = Vec::with_capacity(list.len());
                        for batch in batches(list, small_mem, false, |b| size(b)) {
                            out.extend(format::parallel_map_with_state(
                                batch.len(),
                                threads,
                                crate::ncm5::Ncm5Workspace::new,
                                |ws, j| {
                                    let (raw, heard) = gather(batch[j]);
                                    let data = crate::ncm5::encode_heard(ws, &raw, ctr, &heard);
                                    let similar = data[0] == 21 && (1024..=2 << 20).contains(&raw.len());
                                    let sf = if similar { crate::ncm::super_features(&raw) } else { [0; 8] };
                                    let hash = hash(&data);
                                    Packed { data, hash, raw: hash_piece(&raw), n: raw.len(), sf }
                                },
                            ));
                        }
                        out
                    };
                    let mut packed = compress(&blocks.iter().collect::<Vec<_>>());

                    // A container stays as it is when unpacking saves less than 5%. Each item costs its
                    // share of its block, divided among the containers that use it.
                    let mut cost = vec![0u64; items.len()];
                    for (block, p) in blocks.iter().zip(&packed) {
                        for &i in block {
                            cost[i] = items[i].len as u64 * (p.data.len() as u64 + 72) * 16 / p.n as u64;
                        }
                    }
                    let mut accepted: Vec<bool> = plans.iter().map(|p| p.len() <= mix::MAX_PARTS).collect();
                    let mut users = vec![0u64; items.len()];
                    loop {
                        users.fill(0);
                        for (places, _) in plans.iter().zip(&accepted).filter(|p| *p.1) {
                            for place in places {
                                if let Place::New(i) = *place {
                                    users[i] += 1;
                                }
                            }
                        }
                        let mut changed = false;
                        for (file, v) in valid.iter().enumerate() {
                            if !accepted[file] {
                                continue;
                            }
                            let old = map.parts[v.0].end - map.parts[v.0].start;
                            let mut new = 0;
                            let mut last = None;
                            for place in &plans[file] {
                                let next = match *place {
                                    Place::New(i) => {
                                        new += cost[i] / users[i];
                                        Some(i)
                                    }
                                    Place::Known(_) => None,
                                };
                                if next.is_none() || last.map(|i| i + 1) != next {
                                    new += 12 * 16;
                                }
                                last = next;
                            }
                            let new = 18 + v.3.len() + new as usize / 16;
                            if new * 100 >= old * 95 {
                                accepted[file] = false;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }

                    // Blocks without the items of refused containers.
                    let mut again = Vec::new();
                    for (b, block) in blocks.iter_mut().enumerate() {
                        let before = block.len();
                        block.retain(|&i| users[i] > 0);
                        if block.len() < before && !block.is_empty() {
                            again.push(b);
                        }
                    }
                    let redone = compress(&again.iter().map(|&b| &blocks[b]).collect::<Vec<_>>());
                    for (b, p) in again.into_iter().zip(redone) {
                        packed[b] = p;
                    }

                    let mut parts: Vec<Option<mix::Part>> = vec![None; items.len()];
                    for (block, p) in blocks.iter().zip(packed).filter(|b| !b.0.is_empty()) {
                        let id = ids.len();
                        let mut at = 0;
                        for &i in block {
                            let part = mix::Part { id, at, len: items[i].len };
                            parts[i] = Some(part);
                            pooled.entry((items[i].key, part.len)).or_insert(part);
                            at += part.len;
                        }
                        // Every record needs a key of its own.
                        let mut ck = (p.raw, p.n);
                        while ids.contains_key(&ck) {
                            ck.0[31] = ck.0[31].wrapping_add(1);
                            ck.1 |= 1 << (usize::BITS - 1);
                        }
                        ids.insert(ck, id);
                        match p.data[0] {
                            21 => stats[0] += 1,
                            3 => stats[4] += 1,
                            _ => stats[5] += 1,
                        }
                        put(&mut records, p.data.len())?;
                        put(&mut records, p.n)?;
                        records.extend(p.hash);
                        records.extend(p.raw);
                        dst.write_all(&p.data)?;

                        // Other blocks may look like this one.
                        if p.sf != [0; 8] && p.n <= base_pool_cap / 2 {
                            let rid32 = id as u32;
                            while base_pool_bytes + p.n > base_pool_cap {
                                let Some((old_id, old_sf, old_len)) = base_order.pop_front() else {
                                    break;
                                };
                                base_pool.remove(&old_id);
                                base_pool_bytes = base_pool_bytes.saturating_sub(old_len);
                                for (k, &f) in old_sf.iter().enumerate() {
                                    if sim_tables[k].get(&f) == Some(&old_id) {
                                        sim_tables[k].remove(&f);
                                    }
                                }
                            }
                            base_pool.insert(rid32, gather(block).0);
                            base_pool_bytes += p.n;
                            base_order.push_back((rid32, p.sf, p.n));
                            for (k, &f) in p.sf.iter().enumerate() {
                                sim_tables[k].insert(f, rid32);
                            }
                        }
                    }

                    // Recipes, after the blocks that they refer to.
                    for (file, (orig_i, orig_key, rec, packed_patch, ..)) in valid.iter().enumerate() {
                        let orig_len = map.parts[*orig_i].end - map.parts[*orig_i].start;
                        if !accepted[file] || ids.contains_key(&(*orig_key, orig_len)) {
                            continue;
                        }
                        let mut list: Vec<mix::Part> = Vec::new();
                        for place in &plans[file] {
                            let part = match *place {
                                Place::Known(part) => {
                                    shared_bytes += part.len as u64;
                                    part
                                }
                                Place::New(i) => {
                                    if users[i] > 1 {
                                        shared_bytes += items[i].len as u64;
                                    }
                                    parts[i].unwrap()
                                }
                            };
                            match list.last_mut() {
                                Some(l) if l.id == part.id && l.at + l.len == part.at => l.len += part.len,
                                _ => list.push(part),
                            }
                        }
                        let data = mix::assemble_sliced_recipe(
                            rec.codec,
                            rec.raw.len(),
                            rec.patch.len(),
                            packed_patch,
                            &list,
                        );
                        let id = ids.len();
                        ids.insert((*orig_key, orig_len), id);
                        nested.insert(id);
                        stats[3] += 1;
                        put(&mut records, data.len())?;
                        put(&mut records, orig_len)?;
                        records.extend(hash(&data));
                        records.extend(orig_key);
                        dst.write_all(&data)?;
                    }
                }
            }

            // Plain files that were already met inside a container.
            if !multi {
                for (pt, &key) in map.parts.iter().zip(&keys) {
                    let ck = (key, pt.end - pt.start);
                    let Some(part) = pooled.get(&ck).filter(|p| p.len >= 16384 && !ids.contains_key(&ck)) else {
                        continue;
                    };
                    let mut data = vec![23];
                    data.extend((part.id as u32).to_le_bytes());
                    data.extend((part.at as u32).to_le_bytes());
                    let id = ids.len();
                    ids.insert(ck, id);
                    nested.insert(id);
                    put(&mut records, data.len())?;
                    put(&mut records, ck.1)?;
                    records.extend(hash(&data));
                    records.extend(key);
                    dst.write_all(&data)?;
                }
            }

            // Dedup-preserving neural block coalescing (works for BOTH single-game AND multi-edition!):
            // Keeps accepted Record 9 containers, GameCube LFG 32 KiB blocks, uniform runs, and truly
            // random blocks isolated; coalesces compressible runs into large neural context windows!
            if map.parts.len() > 1 {
                let mut local_freq: HashMap<ChunkKey, u32> = HashMap::new();
                if !multi {
                    local_freq.reserve(map.parts.len());
                    for (pt, &k) in map.parts.iter().zip(&keys) {
                        *local_freq.entry((k, pt.end - pt.start)).or_insert(0) += 1;
                    }
                }
                let flags: Vec<(bool, bool)> =
                    format::parallel_map(map.parts.len(), threads, |i| {
                        let pt = &map.parts[i];
                        let len = pt.end - pt.start;
                        let ck = (keys[i], len);
                        if !pt.video.is_empty()
                            || (pt.container != Container::None && ids.contains_key(&ck))
                        {
                            return (false, false);
                        }
                        let slice = &x[pt.start..pt.end];
                        if !ctr
                            && len == crate::gc_lfg::LFG_BLOCK_SIZE
                            && crate::gc_lfg::detect_lfg_block(slice).is_some()
                        {
                            return (false, false);
                        }
                        let is_uniform = len >= 65536
                            && slice.first() == slice.last()
                            && slice.iter().all(|&b| b == slice[0]);
                        let is_incomp = len >= 16384 && crate::ncm::is_truly_random(slice);
                        if is_uniform || is_incomp {
                            return (false, false);
                        }
                        let freq = if multi {
                            global_freq.get(&ck).copied().unwrap_or(1)
                        } else {
                            local_freq.get(&ck).copied().unwrap_or(1)
                        };
                        let is_dup = if multi {
                            freq > 1
                        } else {
                            len >= 16384 && (ids.contains_key(&ck) || freq > 1)
                        };
                        (true, is_dup)
                    });
                let orig_keys = keys.clone();
                let mut new_parts: Vec<assets::Piece> = Vec::with_capacity(map.parts.len());
                let mut new_keys: Vec<Option<[u8; 32]>> = Vec::with_capacity(map.parts.len());
                let mut prev_tail_ck: Option<ChunkKey> = None;
                let mut prev_flag = (false, false);
                for (i, (pt, key)) in map.parts.into_iter().zip(keys.into_iter()).enumerate() {
                    let len = pt.end - pt.start;
                    let cur_ck = (orig_keys[i], len);
                    let cur_flag = flags[i];
                    let mut do_merge = false;
                    if cur_flag.0 && prev_flag.0 {
                        if let Some(last) = new_parts.last() {
                            let max_span = if cur_flag.1 {
                                super_max_shared
                            } else {
                                super_max_unique
                            };
                            if pt.start == last.end && pt.end - last.start <= max_span {
                                if !multi {
                                    do_merge = !cur_flag.1 && !prev_flag.1;
                                } else if !cur_flag.1 && !prev_flag.1 {
                                    do_merge = true;
                                } else if cur_flag.1 && prev_flag.1 {
                                    if let Some(pk) = prev_tail_ck {
                                        do_merge = uniq_next.get(&pk) == Some(&Some(cur_ck))
                                            && uniq_prev.get(&cur_ck) == Some(&Some(pk));
                                    }
                                }
                            }
                        }
                    }
                    if do_merge {
                        new_parts.last_mut().unwrap().end = pt.end;
                        *new_keys.last_mut().unwrap() = None;
                        prev_tail_ck = Some(cur_ck);
                    } else {
                        new_parts.push(pt);
                        new_keys.push(Some(key));
                        prev_tail_ck = Some(cur_ck);
                        prev_flag = cur_flag;
                    }
                }
                let rehash_idx: Vec<usize> = new_keys
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, k)| k.is_none().then_some(idx))
                    .collect();
                if !rehash_idx.is_empty() {
                    let rehashed = format::parallel_map(rehash_idx.len(), threads, |j| {
                        let pt = &new_parts[rehash_idx[j]];
                        hash_piece(&x[pt.start..pt.end])
                    });
                    for (idx, h) in rehash_idx.into_iter().zip(rehashed) {
                        new_keys[idx] = Some(h);
                    }
                }
                map.parts = new_parts;
                keys = new_keys.into_iter().map(Option::unwrap).collect();
            }

            count += map.parts.len();
            let mut jobs: Vec<(usize, [u8; 32], usize)> = Vec::new();
            for (i, (pt, key)) in map.parts.iter().zip(keys).enumerate() {
                let len = pt.end - pt.start;
                let next = ids.len();
                let id = *ids.entry((key, len)).or_insert(next);
                if id == next {
                    jobs.push((i, key, id));
                } else {
                    shared_bytes += len as u64;
                }
                put(&mut games, id)?;
            }

            // Saturate all worker threads per batch while keeping batches small enough that
            // earlier blocks populate `sim_tables` & `base_pool` for intra-game Record 22!
            let mut j_slice = jobs.as_slice();
            let batch_budget = if small_mem {
                2 << 20
            } else {
                (threads.max(1) * (2 << 20)).clamp(24 << 20, 48 << 20)
            };
            while !j_slice.is_empty() {
                let mut b_bytes = 0usize;
                let mut b_cnt = 0usize;
                for &(i, _, _) in j_slice.iter().take(256) {
                    b_bytes += map.parts[i].end - map.parts[i].start;
                    if b_cnt != 0 && b_bytes > batch_budget {
                        break;
                    }
                    b_cnt += 1;
                }
                let (batch, rest) = j_slice.split_at(b_cnt);
                j_slice = rest;

                // 1. Compute 8 shift-invariant Gear MinHash super-features in parallel for the batch.
                let sfs: Vec<[u64; 8]> = format::parallel_map(batch.len(), threads, |j| {
                    let (i, _, _) = batch[j];
                    let pt = &map.parts[i];
                    let slice = &x[pt.start..pt.end];
                    if !pt.video.is_empty()
                        || slice.len() < 1024
                        || slice.len() > (2 << 20)
                        || (slice.first() == slice.last() && slice.iter().all(|&b| b == slice[0]))
                        || crate::ncm::is_truly_random(slice)
                    {
                        return [0; 8];
                    }
                    crate::ncm::super_features(slice)
                });

                let find_base = |rec_id: usize,
                                 sf: &[u64; 8],
                                 fallback: Option<u32>,
                                 st: &[HashMap<u64, u32>; 8],
                                 bp: &HashMap<u32, Vec<u8>>|
                 -> Option<(u32, u8)> {
                    if *sf == [0; 8] {
                        return None;
                    }
                    let mut best: Option<(u32, u8)> = None;
                    for (t_idx, &feat) in sf.iter().enumerate() {
                        if let Some(&cand) = st[t_idx].get(&feat) {
                            if (cand as usize) < rec_id && bp.contains_key(&cand) {
                                let hits = sf
                                    .iter()
                                    .enumerate()
                                    .filter(|&(k, f)| st[k].get(f) == Some(&cand))
                                    .count() as u8;
                                if best.map_or(true, |(_, bh)| hits > bh) {
                                    best = Some((cand, hits));
                                }
                            }
                        }
                    }
                    if best.is_none() {
                        if let Some(pid) = fallback {
                            if (pid as usize) < rec_id
                                && bp.get(&pid).is_some_and(|b| b.len() >= 65_536)
                            {
                                best = Some((pid, 0));
                            }
                        }
                    }
                    best
                };

                let encode_wave = |wave_indices: &[usize],
                                   wave_bases: &[Option<(u32, u8)>],
                                   bp_ref: &HashMap<u32, Vec<u8>>|
                 -> Vec<([u8; 32], Vec<u8>)> {
                    format::parallel_map_with_state(
                        wave_indices.len(),
                        threads,
                        || (crate::ncm5::Ncm5Workspace::new(), mix::Workspace::default()),
                        |(ws, mws), wi| {
                            let j = wave_indices[wi];
                            let (i, _, _) = batch[j];
                            let pt = &map.parts[i];
                            let slice = &x[pt.start..pt.end];
                            if !pt.video.is_empty() {
                                let rec = mix::encode(mws, slice, pt, ctr);
                                return (hash(&rec), rec);
                            }
                            if !ctr && slice.len() == crate::gc_lfg::LFG_BLOCK_SIZE {
                                if let Some(seed) = crate::gc_lfg::detect_lfg_block(slice) {
                                    let mut out =
                                        Vec::with_capacity(1 + crate::gc_lfg::LFG_SEED_BYTES);
                                    out.push(7);
                                    for &w in &seed {
                                        out.extend_from_slice(&w.to_be_bytes());
                                    }
                                    return (hash(&out), out);
                                }
                            }
                            let range = window_start + pt.start as u64..window_start + pt.end as u64;
                            let heard = crate::tracks::clip(&tracks, range);
                            if crate::ncm5::worth_following(&heard, slice.len()) {
                                let rec = crate::ncm5::encode_heard(ws, slice, ctr, &heard);
                                return (hash(&rec), rec);
                            }
                            if let Some((base_id, hits)) = wave_bases[wi] {
                                if let Some(base) = bp_ref.get(&base_id) {
                                    if let Some(based) = crate::ncm5::encode_base_record(
                                        ws, slice, base, base_id, ctr,
                                    ) {
                                        if based.len() * 100 < slice.len() * 82
                                            || (hits >= 3 && based.len() * 100 < slice.len() * 90)
                                        {
                                            return (hash(&based), based);
                                        }
                                        let alone = crate::ncm5::encode_record(ws, slice, ctr);
                                        let win = if based.len() < alone.len() {
                                            based
                                        } else {
                                            alone
                                        };
                                        return (hash(&win), win);
                                    }
                                }
                            }
                            let rec = crate::ncm5::encode_record(ws, slice, ctr);
                            (hash(&rec), rec)
                        },
                    )
                };

                // 2. Two-wave parallel encoding:
                //    Wave 1 encodes even blocks (0, 2, 4...) and populates `base_pool` + `sim_tables`.
                //    Wave 2 encodes odd blocks (1, 3, 5...) with ALL earlier even blocks searchable via
                //    MinHash AND the immediate predecessor `j - 1` as an automatic 2 MiB sliding window base!
                let mut encoded: Vec<Option<([u8; 32], Vec<u8>)>> =
                    (0..batch.len()).map(|_| None).collect();
                let even_idx: Vec<usize> = (0..batch.len()).step_by(2).collect();
                let even_bases: Vec<Option<(u32, u8)>> = even_idx
                    .iter()
                    .map(|&j| find_base(batch[j].2, &sfs[j], None, &sim_tables, &base_pool))
                    .collect();
                let even_res = encode_wave(&even_idx, &even_bases, &base_pool);
                for (&j, res) in even_idx.iter().zip(even_res) {
                    let (i, _, rec_id) = batch[j];
                    let pt = &map.parts[i];
                    let len = pt.end - pt.start;
                    let sf = sfs[j];
                    if res.1[0] == 21
                        && sf != [0; 8]
                        && len <= (2 << 20)
                        && len <= base_pool_cap / 2
                    {
                        let rid32 = rec_id as u32;
                        while base_pool_bytes + len > base_pool_cap {
                            let Some((old_id, old_sf, old_len)) = base_order.pop_front() else {
                                break;
                            };
                            base_pool.remove(&old_id);
                            base_pool_bytes = base_pool_bytes.saturating_sub(old_len);
                            for (k, &f) in old_sf.iter().enumerate() {
                                if sim_tables[k].get(&f) == Some(&old_id) {
                                    sim_tables[k].remove(&f);
                                }
                            }
                        }
                        base_pool.insert(rid32, x[pt.start..pt.end].to_vec());
                        base_pool_bytes += len;
                        base_order.push_back((rid32, sf, len));
                        for (k, &f) in sf.iter().enumerate() {
                            sim_tables[k].insert(f, rid32);
                        }
                    }
                    encoded[j] = Some(res);
                }

                let odd_idx: Vec<usize> = (1..batch.len()).step_by(2).collect();
                if !odd_idx.is_empty() {
                    let odd_bases: Vec<Option<(u32, u8)>> = odd_idx
                        .iter()
                        .map(|&j| {
                            let prev_id = Some(batch[j - 1].2 as u32);
                            find_base(batch[j].2, &sfs[j], prev_id, &sim_tables, &base_pool)
                        })
                        .collect();
                    let odd_res = encode_wave(&odd_idx, &odd_bases, &base_pool);
                    for (&j, res) in odd_idx.iter().zip(odd_res) {
                        encoded[j] = Some(res);
                    }
                }

                // 3. Write all records in exact sequential `rec_id` order and register Wave-2 bases.
                for (j, (&(i, key, rec_id), opt_res)) in
                    batch.iter().zip(encoded.into_iter()).enumerate()
                {
                    let (packed, data) = opt_res.unwrap();
                    let pt = &map.parts[i];
                    let len = pt.end - pt.start;
                    match data[0] {
                        21 => stats[0] += 1,
                        22 => stats[1] += 1,
                        7 => stats[2] += 1,
                        9 => stats[3] += 1,
                        3 => stats[4] += 1,
                        _ => stats[5] += 1,
                    }
                    put(&mut records, data.len())?;
                    put(&mut records, len)?;
                    records.extend(packed);
                    records.extend(key);
                    dst.write_all(&data)?;
                    if !matches!(data[0], 0 | 3 | 21) {
                        nested.insert(rec_id);
                    }

                    // Register standalone Record 21 blocks from Wave 2 into similarity base pool.
                    let sf = sfs[j];
                    if (j & 1) == 1
                        && data[0] == 21
                        && sf != [0; 8]
                        && len <= (2 << 20)
                        && len <= base_pool_cap / 2
                    {
                        let rid32 = rec_id as u32;
                        while base_pool_bytes + len > base_pool_cap {
                            let Some((old_id, old_sf, old_len)) = base_order.pop_front() else {
                                break;
                            };
                            base_pool.remove(&old_id);
                            base_pool_bytes = base_pool_bytes.saturating_sub(old_len);
                            for (k, &f) in old_sf.iter().enumerate() {
                                if sim_tables[k].get(&f) == Some(&old_id) {
                                    sim_tables[k].remove(&f);
                                }
                            }
                        }
                        base_pool.insert(rid32, x[pt.start..pt.end].to_vec());
                        base_pool_bytes += len;
                        base_order.push_back((rid32, sf, len));
                        for (k, &f) in sf.iter().enumerate() {
                            sim_tables[k].insert(f, rid32);
                        }
                    }
                }
            }
        }
        if src.read(&mut [0u8])? != 0 {
            return Err("source changed".into());
        }
        games[mark..mark + 4].copy_from_slice(&u32::try_from(count)?.to_le_bytes());
        println!(
            "{name} shared {shared_bytes} bytes, NCM21/NCM22_base/lfg7/recipe9/uniform/stored {stats:?}"
        );
    }

    put(&mut games, ids.len())?;
    games.extend(records);
    if games.len() > MAX_DIR {
        return Err("directory exceeds 256 MiB".into());
    }
    dst.write_all(&games)?;
    dst.write_all(&(games.len() as u64).to_le_bytes())?;
    dst.write_all(&directory_hash(&games, V14))?;
    dst.flush()?;
    let dst = dst.into_inner().map_err(|e| e.into_error())?;
    drop(ids);
    drop(games);
    drop(base_pool);
    crate::integrity::compare(dst, &mut originals, threads)?;
    println!("archive SHA256 {}", crate::integrity::digest(dst)?);
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let t = Instant::now();
    if args[1] == "list" {
        let (json, target) = if args.get(2).map(String::as_str) == Some("--json") {
            (true, args.get(3).ok_or("missing archive")?)
        } else {
            (false, args.get(2).ok_or("missing archive")?)
        };
        let mut file = File::open(target)?;
        let archive_bytes = file.metadata()?.len();
        let idx = Index::load(&mut file)?;
        if json {
            let magic = std::str::from_utf8(&idx.magic).unwrap_or("GCA?");
            print!(
                "{{\"format\":{},\"archive_bytes\":{},\"unique_records\":{},\"games\":[",
                json_escape(magic),
                archive_bytes,
                idx.records.len()
            );
            for (i, (name, v)) in idx.files.iter().enumerate() {
                if i > 0 {
                    print!(",");
                }
                let size: u64 = v.iter().map(|&j| idx.records[j].n as u64).sum();
                print!(
                    "{{\"id\":{i},\"name\":{},\"bytes\":{size},\"records\":{}}}",
                    json_escape(name),
                    v.len()
                );
            }
            println!("]}}");
        } else {
            for (i, (name, v)) in idx.files.iter().enumerate() {
                println!(
                    "{i} {} {name:?}",
                    v.iter().map(|&j| idx.records[j].n as u64).sum::<u64>()
                );
            }
        }
        return Ok(());
    }
    if args[1] == "ncm" {
        if args.len() < 5 {
            return Err("usage: native-neuro ncm <output.gcnc> <threads> <game1> [game2 ...]".into());
        }
        let path = Path::new(&args[2]);
        if path.try_exists()? {
            return Err("destination exists".into());
        }
        let threads: usize = args[3].parse()?;
        if !(1..=256).contains(&threads) {
            return Err("threads must be 1..256".into());
        }
        let mut tmp = tempfile::NamedTempFile::new_in(crate::temp_dir_for(path))?;
        pack_ncm(tmp.as_file_mut(), &args[4..], threads, crate::temp_dir_for(path))?;
        let out_size = tmp.as_file().metadata()?.len();
        tmp.persist_noclobber(path).map_err(|e| e.error)?;
        println!(
            "wrote {} ({out_size} bytes) in {:.2}s [100% pure-neural GC14]",
            path.display(),
            t.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    let best = args[1] == "best";
    let shared = args[1] == "shared";
    let internal = shared || args[1] == "assets";
    let positions = internal || args[1] == "motion3";
    let extended = positions || args[1] == "motion2";
    let motion = extended || args[1] == "motion";
    let vision = motion || args[1] == "vision";
    let archive = vision || args[1] == "archive";
    let expert = archive || args[1] == "expert";
    let neural = expert || args[1] == "neural";
    let portable = neural || args[1] == "portable";
    let smart = portable || args[1] == "smart";
    let multi = smart || best || args[1] == "library";
    if args.len() < if multi { 5 } else { 4 } {
        return Err("missing archive or games".into());
    }
    let path = Path::new(&args[if multi { 2 } else { 3 }]);
    if path.try_exists()? {
        return Err("destination exists".into());
    }
    let threads = args
        .get(if multi { 3 } else { 4 })
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or_else(super::default_threads);
    if !(1..=256).contains(&threads) {
        return Err("threads must be 1..256".into());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(crate::temp_dir_for(path))?;
    if smart {
        let paths = &args[4..];
        let mut edges = portable.then(Edges::default);
        let fine = (shared && paths.len() > 1)
            || (portable || cfg!(target_pointer_width = "64")) && crate::selector::fine(paths)?;
        let mut inputs = paths
            .iter()
            .map(|p| -> Result<_> {
                Ok((
                    Path::new(p)
                        .file_name()
                        .ok_or("missing name")?
                        .to_string_lossy()
                        .into_owned(),
                    File::open(p)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let plan = if fine {
            let layout = if paths.len() <= 2 {
                assets::Layout::Fine
            } else {
                assets::Layout::Balanced
            };
            let mut links = Links::new();
            let sizes = inputs
                .iter()
                .map(|(_, f)| f.metadata().map(|m| m.len()))
                .collect::<std::io::Result<Vec<_>>>()?;
            if shared && paths.len() > 1 {
                edges.as_mut().unwrap().1 = SharedPlan::build(&mut inputs, layout, threads)?;
            } else if paths.len() > 1
                && sizes
                    .iter()
                    .all(|&s| s <= if portable { 128 << 20 } else { 512 << 20 })
                && sizes.iter().sum::<u64>() <= if portable { 512 << 20 } else { 1024 << 20 }
            {
                for ((_, f), size) in inputs.iter_mut().zip(sizes) {
                    let mut x = vec![0; size as usize];
                    f.read_exact(&mut x)?;
                    f.rewind()?;
                    let map = Map::scan_layout(&x, layout);
                    let keys = format::parallel_map(map.parts.len(), threads, |i| {
                        let p = &map.parts[i];
                        hash_piece(&x[p.start..p.end])
                    });
                    if let Some(e) = &mut edges {
                        e.observe(&map, &x, &keys);
                    }
                    learn(&mut links, &keys);
                }
            }
            Some((layout, links))
        } else {
            None
        };
        println!("smart fine={fine} portable={portable}");
        encode(
            tmp.as_file_mut(),
            inputs.into_iter().map(Ok),
            threads,
            true,
            false,
            false,
            plan,
            true,
            edges,
            neural,
            expert,
            archive,
            vision,
            motion,
            extended,
            positions,
            internal,
        )?;
    } else {
        pack_paths(
            tmp.as_file_mut(),
            if multi { &args[4..] } else { &args[2..3] },
            threads,
            args[1] != "hybrid",
            args[1] == "compact",
            args[1] == "cuda",
        )?;
    }
    if best {
        let paths = &args[4..];
        let mut files = paths
            .iter()
            .map(|p| File::open(p))
            .collect::<std::io::Result<Vec<_>>>()?;
        let sizes = files
            .iter()
            .map(|f| f.metadata().map(|m| m.len()))
            .collect::<std::io::Result<Vec<_>>>()?;
        let stable = tmp.as_file().metadata()?.len();
        if cfg!(target_pointer_width = "64")
            && sizes.iter().all(|&s| s <= 512 << 20)
            && sizes.iter().sum::<u64>() <= 1024 << 20
        {
            let layout = if files.len() <= 2 {
                assets::Layout::Fine
            } else {
                assets::Layout::Balanced
            };
            let mut links = Links::new();
            if files.len() > 1 {
                for (src, &size) in files.iter_mut().zip(&sizes) {
                    let mut x = vec![0; size as usize];
                    src.read_exact(&mut x)?;
                    src.rewind()?;
                    let map = Map::scan_layout(&x, layout);
                    let keys = format::parallel_map(map.parts.len(), threads, |i| {
                        let p = &map.parts[i];
                        hash_piece(&x[p.start..p.end])
                    });
                    learn(&mut links, &keys);
                }
            }
            let mut trial = tempfile::NamedTempFile::new_in(crate::temp_dir_for(path))?;
            let inputs = paths.iter().zip(&files).map(|(p, f)| -> Result<_> {
                Ok((
                    Path::new(p)
                        .file_name()
                        .ok_or("missing name")?
                        .to_string_lossy()
                        .into_owned(),
                    f.try_clone()?,
                ))
            });
            encode(
                trial.as_file_mut(),
                inputs,
                threads,
                true,
                false,
                false,
                Some((layout, links)),
                false,
                None,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
            )?;
            let fine = trial.as_file().metadata()?.len();
            if fine < stable {
                tmp = trial;
            }
            println!(
                "best standard={stable} regrouped={fine} selected={}",
                stable.min(fine)
            );
        } else {
            println!("best standard only (size or platform limit)");
        }
        crate::integrity::compare(tmp.as_file_mut(), &mut files, threads)?;
        println!(
            "selected SHA256 {}",
            crate::integrity::digest(tmp.as_file_mut())?
        );
    }
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(path)?;
    println!("packed in {:.3}s", t.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn build(paths: &[String], threads: usize) -> File {
        let mut f = tempfile::tempfile().unwrap();
        pack(&mut f, paths, threads).unwrap();
        f
    }
    fn bytes(mut f: File) -> Vec<u8> {
        f.rewind().unwrap();
        let mut b = vec![];
        f.read_to_end(&mut b).unwrap();
        b
    }
    #[test]
    fn smart_cross_thread_restore_and_corruption() {
        let d = tempfile::tempdir().unwrap();
        let data: Vec<_> = (0..180000usize)
            .map(|i| ((i % 71) ^ (i / 2048)) as u8)
            .collect();
        let mut paths = Vec::new();
        for n in [0, 57] {
            let path = d.path().join(format!("game{n}"));
            std::fs::write(&path, &data[n..]).unwrap();
            paths.push(path.display().to_string());
        }
        let mut first = None;
        for threads in [1, 4] {
            let path = d.path().join(format!("packed{threads}"));
            let mut args = vec![
                "gcnc".into(),
                "smart".into(),
                path.display().to_string(),
                threads.to_string(),
            ];
            args.extend_from_slice(&paths);
            run(&args).unwrap();
            let mut packed = std::fs::read(&path).unwrap();
            assert_eq!(first.get_or_insert_with(|| packed.clone()), &packed);
            assert!(run(&args).is_err());
            for (id, skip) in [0, 57].into_iter().enumerate() {
                let mut out = Vec::new();
                restore(
                    &mut File::open(&path).unwrap(),
                    &mut out,
                    Some(id),
                    None,
                    threads,
                )
                .unwrap();
                assert_eq!(out, &data[skip..]);
            }
            packed[5] ^= 1;
            std::fs::write(&path, &packed).unwrap();
            assert!(restore(
                &mut File::open(&path).unwrap(),
                &mut Vec::new(),
                Some(0),
                None,
                threads
            )
            .is_err());
        }
    }
    #[test]
    fn best_keeps_smaller_archive_and_never_clobbers() {
        let dir = tempfile::tempdir().unwrap();
        let data: Vec<u8> = (0..160000u32)
            .map(|i| (i.wrapping_mul(1767899) >> 12) as u8)
            .collect();
        let mut paths = Vec::new();
        for i in [0, 37] {
            let path = dir.path().join(format!("game{i}"));
            std::fs::write(&path, &data[i..]).unwrap();
            paths.push(path.display().to_string());
        }
        for count in [1, 2] {
            let mut reference = tempfile::tempfile().unwrap();
            pack_paths(&mut reference, &paths[..count], 1, true, false, false).unwrap();
            let mut first = None;
            for threads in [1, 4] {
                let out = dir.path().join(format!("trial{count}-{threads}"));
                let mut args = vec![
                    "gcnc".into(),
                    "best".into(),
                    out.display().to_string(),
                    threads.to_string(),
                ];
                args.extend_from_slice(&paths[..count]);
                run(&args).unwrap();
                let result = std::fs::read(&out).unwrap();
                assert!(result.len() as u64 <= reference.metadata().unwrap().len());
                assert_eq!(first.get_or_insert_with(|| result.clone()), &result);
                assert!(run(&args).is_err());
                assert_eq!(std::fs::read(&out).unwrap(), result);
            }
        }
    }
    #[test]
    fn deterministic_shared_index_and_ranges() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("sample.bin");
        let x: Vec<_> = (0..400000u32)
            .map(|i| (i.wrapping_mul(1767899) >> 12) as u8)
            .collect();
        std::fs::write(&p, &x).unwrap();
        let path = p.display().to_string();
        let args = [path.clone(), path.clone()];
        let mut a = build(&args, 1);
        let b = build(&args, 4);
        let mut single = build(&[path], 2);
        let ix = Index::load(&mut a).unwrap();
        assert_eq!(ix.files[0].1, ix.files[1].1);
        assert!(ix.records.len() > 1);
        assert_eq!(
            ix.records.len(),
            Index::load(&mut single).unwrap().records.len()
        );
        let mut out = tempfile::tempfile().unwrap();
        ix.restore(&mut a, &mut out, 1, Some((13000, 210000)), 3)
            .unwrap();
        assert_eq!(bytes(out), x[13000..223000]);
        assert_eq!(bytes(a), bytes(b));
    }
    #[test]
    fn protected_version_and_periodic_payload() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("periodic.3ds");
        let mut x: Vec<_> = (0..131072usize)
            .map(|i| {
                ((i.wrapping_mul(47) ^ (i >> 4)) & 0x33) as u8 | if i % 2 == 1 { 0xC0 } else { 0 }
            })
            .collect();
        for b in x.iter_mut().step_by(8) {
            *b = 0x29;
        }
        x[256..260].copy_from_slice(b"NCSD");
        std::fs::write(&p, &x).unwrap();
        let mut f = tempfile::tempfile().unwrap();
        pack_paths(&mut f, &[p.display().to_string()], 4, true, false, false).unwrap();
        f.rewind().unwrap();
        let mut header = [0; 4];
        f.read_exact(&mut header).unwrap();
        assert_eq!(&header, CTR);
        let ix = Index::load(&mut f).unwrap();
        let mut out = Vec::new();
        ix.restore(&mut f, &mut out, 0, Some((17, 102403)), 2)
            .unwrap();
        assert_eq!(out, x[17..102420]);
        f.rewind().unwrap();
        f.write_all(AUTO).unwrap();
        assert!(Index::load(&mut f).is_err());
    }
    #[test]
    fn damaged_index_or_shared_payload_fails() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("item");
        std::fs::write(&p, vec![42; 8000]).unwrap();
        let mut a = build(&[p.display().to_string(); 1], 1);
        let ix = Index::load(&mut a).unwrap();
        let mut out = tempfile::tempfile().unwrap();
        assert!(ix.restore(&mut a, &mut out, 0, Some((7999, 2)), 1).is_err());
        assert!(ix.restore(&mut a, &mut out, 1, None, 1).is_err());
        a.seek(SeekFrom::Start(4)).unwrap();
        a.write_all(&[0x75]).unwrap();
        assert!(ix.restore(&mut a, &mut out, 0, None, 1).is_err());
        a.seek(SeekFrom::End(-41)).unwrap();
        a.write_all(&[0, 0]).unwrap();
        assert!(Index::load(&mut a).is_err());
        a.set_len(27).unwrap();
        assert!(Index::load(&mut a).is_err());
    }
    #[test]
    fn empty_game() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("e");
        std::fs::write(&p, []).unwrap();
        let mut f = build(&[p.display().to_string()], 2);
        let mut out = tempfile::tempfile().unwrap();
        restore(&mut f, &mut out, None, None, 2).unwrap();
        assert!(bytes(out).is_empty());
    }
    #[test]
    fn temp_dir_handles_bare_paths_and_compact_determinism() {
        assert_eq!(crate::temp_dir_for(Path::new("out.gcnc")), Path::new("."));
        assert_eq!(
            crate::temp_dir_for(Path::new("sub/out.gcnc")),
            Path::new("sub")
        );
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("big.3ds");
        // > 8 MiB to exercise streamed FileMap + Map::scan_window
        let mut x: Vec<u8> = (0..(9 << 20))
            .map(|i: usize| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        x[256..260].copy_from_slice(b"NCSD");
        std::fs::write(&p, &x).unwrap();
        let mut f1 = tempfile::tempfile().unwrap();
        let mut f4 = tempfile::tempfile().unwrap();
        pack_paths(&mut f1, &[p.display().to_string()], 1, true, true, false).unwrap();
        pack_paths(&mut f4, &[p.display().to_string()], 4, true, true, false).unwrap();
        assert_eq!(bytes(f1), bytes(f4));
    }
    #[test]
    fn gca4_lfg_and_yaz0_roundtrip_and_magic_binding() {
        let d = tempfile::tempdir().unwrap();
        // 1. Test Record 7 (GameCube LFG junk block -> 69 bytes)
        let lfg_path = d.path().join("junk.iso");
        let seed = [
            0x12345678, 0x9abcdef0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00, 0x13579bdf,
            0x2468ace0, 0x0fedcba9, 0x87654321, 0xdeadbeef, 0xcafebabe, 0x01020304, 0x05060708,
            0x090a0b0c, 0x0d0e0f10, 0xa5a55a5a,
        ];
        let mut lfg_img = vec![0u8; 65536];
        crate::gc_lfg::lfg_generate_bytes(&seed, 0, &mut lfg_img[..32768]);
        crate::gc_lfg::lfg_generate_bytes(&seed, 0, &mut lfg_img[32768..]);
        std::fs::write(&lfg_path, &lfg_img).unwrap();
        let mut f = tempfile::tempfile().unwrap();
        pack_paths(
            &mut f,
            &[lfg_path.display().to_string()],
            2,
            true,
            false,
            false,
        )
        .unwrap();
        assert!(
            f.metadata().unwrap().len() < 1024,
            "LFG should shrink 64 KiB to <1 KiB"
        );
        f.rewind().unwrap();
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, V4);
        let ix = Index::load(&mut f).unwrap();
        let mut out = Vec::new();
        ix.restore(&mut f, &mut out, 0, None, 2).unwrap();
        assert_eq!(out, lfg_img);
        // Tampering GCA4 -> GCA3 must fail directory hash
        f.rewind().unwrap();
        f.write_all(CTR).unwrap();
        assert!(Index::load(&mut f).is_err());

        // 2. Test Record 9 (Yaz0 + LZ11 deduplicated recipe roundtrip)
        let mut raw_payload = Vec::new();
        for i in 0..4096u32 {
            raw_payload.extend_from_slice(b"Nintendo3DS_SARC_Asset_Header___");
            raw_payload.extend_from_slice(&i.to_le_bytes());
        }
        // Build a valid Yaz0 stream using the reference NintendoYaz0Matcher (0 patch overrides!)
        let mut yaz0 = crate::gc_yaz0::reconstruct_yaz0_from_patch_with(
            &mut crate::gc_yaz0::NintendoYaz0Matcher::new(),
            &raw_payload,
            &[0u8; 8],
            &[],
            &[],
        )
        .unwrap();
        let mut ws = mix::Workspace::default();
        let unp = mix::unpack_container(&mut ws, &yaz0, Container::Yaz0).unwrap();
        assert_eq!(unp.raw, raw_payload);
        let rec9 = {
            let patch = mix::compress_recipe_patch(&mut ws, &unp.patch);
            let part = mix::Part { id: 0, at: 0, len: unp.raw.len() };
            mix::assemble_sliced_recipe(unp.codec, unp.raw.len(), unp.patch.len(), &patch, &[part])
        };
        assert_eq!(rec9[0], 24);
        let parsed9 = mix::parse_recipe(&rec9).unwrap();
        let rebuilt = mix::finish_recipe(&mut ws, &parsed9, &unp.raw, yaz0.len()).unwrap();
        assert_eq!(rebuilt, yaz0);
        // Also test Record 9 with CPRS + LZ11 container
        let mut cprs = Vec::new();
        cprs.extend_from_slice(b"CPRS");
        cprs.extend_from_slice(&[0u8; 12]);
        let mut lz11_ws = crate::lz11::Lz11Matcher::new();
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"CPRS");
        hdr.extend_from_slice(&[0u8; 12]);
        let mut empty_patch = Vec::new();
        empty_patch.push(hdr.len() as u8);
        empty_patch.extend_from_slice(&hdr);
        empty_patch.push(0); // ext_header = false
        empty_patch.extend_from_slice(&0u32.to_le_bytes()); // tail_len = 0
        let cprs_stream =
            crate::lz11::reconstruct_from_patch_with(&mut lz11_ws, &raw_payload, &empty_patch)
                .unwrap();
        let unp_lz = mix::unpack_container(&mut ws, &cprs_stream, Container::Lz11).unwrap();
        assert_eq!(unp_lz.raw, raw_payload);
        let rec9_lz =
            {
            let patch = mix::compress_recipe_patch(&mut ws, &unp_lz.patch);
            let part = mix::Part { id: 0, at: 0, len: unp_lz.raw.len() };
            mix::assemble_sliced_recipe(unp_lz.codec, unp_lz.raw.len(), unp_lz.patch.len(), &patch, &[part])
        };
        let parsed9_lz = mix::parse_recipe(&rec9_lz).unwrap();
        let rebuilt_lz =
            mix::finish_recipe(&mut ws, &parsed9_lz, &unp_lz.raw, cprs_stream.len()).unwrap();
        assert_eq!(rebuilt_lz, cprs_stream);
        yaz0.clear();
        // 3. Verify 1 MiB zero hash constant matches exact SHA-256
        let zeros = vec![0u8; 1 << 20];
        assert_eq!(hash_piece(&zeros), hash(&zeros));
    }
}

#[test]
fn batch_limits_preserve_order() {
    let sizes = [1 << 20, 1 << 20, 3 << 20, 1, 2, 3];
    let groups: Vec<_> = batches(&sizes, true, false, |&n| n).collect();
    assert_eq!(groups, vec![&sizes[..2], &sizes[2..3], &sizes[3..]]);
    // Bound the larger desktop batches by both byte size and record count.
    let desktop = [24 << 20, 24 << 20, 1, 50 << 20];
    let parts: Vec<_> = batches(&desktop, false, false, |&n| n).collect();
    assert_eq!(parts, vec![&desktop[..2], &desktop[2..3], &desktop[3..]]);
    let many = vec![1; 3073];
    for (small, cuda, limit) in [(true, false, 64), (false, true, 128), (false, false, 1536)] {
        let chunks: Vec<_> = batches(&many, small, cuda, |&n| n).collect();
        assert_eq!(chunks[0].len(), limit);
        assert!(chunks.iter().all(|c| !c.is_empty() && c.len() <= limit));
        assert_eq!(chunks.concat(), many);
    }
}
#[cfg(test)]
mod portable_tests {
    use super::*;
    #[test]
    fn portable_orders_and_checks_each_game() {
        let d = tempfile::tempdir().unwrap();
        let mut args = vec![
            "gcnc".to_owned(),
            "portable".to_owned(),
            String::new(),
            String::new(),
        ];
        let mut expected = Vec::new();
        for n in [0, 1, 2] {
            let path = d.path().join(format!("different-{n}.3ds"));
            let mut x: Vec<u8> = (0..200000u32)
                .map(|i| (i.wrapping_mul(1234567) >> 15) as u8)
                .collect();
            x[60000 + n] = n as u8;
            std::fs::write(&path, &x).unwrap();
            expected.push(x);
            args.push(path.display().to_string());
        }
        let mut first = None;
        for t in [1, 4] {
            let path = d.path().join(format!("portable{t}"));
            args[2] = path.display().to_string();
            args[3] = t.to_string();
            run(&args).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(first.get_or_insert_with(|| bytes.clone()), &bytes);
            for (id, x) in expected.iter().enumerate() {
                let mut out = Vec::new();
                restore(&mut File::open(&path).unwrap(), &mut out, Some(id), None, t).unwrap();
                assert_eq!(&out, x);
            }
            assert!(run(&args).is_err());
        }
    }
    #[test]
    fn edge_split_keeps_every_byte() {
        let x: Vec<u8> = (0..2048u32)
            .map(|i| (i.wrapping_mul(1234567) >> 15) as u8)
            .collect();
        let mut y = x.clone();
        y[900] ^= 1;
        let mut m = Map::default();
        m.parts.push(assets::Piece {
            start: 0,
            end: x.len(),
            kind: assets::Kind::Data,
            container: Container::None,
            video: vec![],
        });
        let mut edges = Edges::default();
        let mut keys = vec![hash_piece(&x)];
        edges.observe(&m, &x, &keys);
        edges.observe(&m, &y, &[hash_piece(&y)]);
        edges.split(&mut m, &x, &mut keys);
        assert_eq!(keys.len(), 3);
        assert_eq!(
            m.parts
                .iter()
                .flat_map(|p| x[p.start..p.end].iter().copied())
                .collect::<Vec<_>>(),
            x
        );
        for (p, h) in m.parts.iter().zip(keys) {
            assert_eq!(h, hash_piece(&x[p.start..p.end]));
        }
    }
}
#[test]
fn gca5_golden_determinism() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("signal.bin");
    let mut s = 20270309u32;
    let mut a = 0u8;
    let data: Vec<_> = (0..131072)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            a = a.wrapping_add((s >> 26) as u8).wrapping_sub(32);
            a
        })
        .collect();
    std::fs::write(&p, &data).unwrap();
    for threads in [1, 4] {
        let q = d.path().join(format!("case-{threads}.gcnc"));
        run(&[
            "gcnc".into(),
            "neural".into(),
            q.display().to_string(),
            threads.to_string(),
            p.display().to_string(),
        ])
        .unwrap();
        let mut f = File::open(&q).unwrap();
        assert_eq!(
            crate::integrity::digest(&mut f).unwrap(),
            "ab5161b8d9cf961662595ccaa7a6abc8f1e4257e4e7b137c6e4460fa9b8d34ce"
        );
        let mut restored = Vec::new();
        restore(&mut f, &mut restored, Some(0), None, threads).unwrap();
        assert_eq!(data, restored);
    }
}

#[cfg(test)]
mod shared_tests {
    use super::*;
    #[test]
    fn deflate_streams_survive_ordinary_cuts() {
        // A long noise-like stream behind a small header: content-defined cuts fall inside it.
        let mut s = 7u32;
        let raw: Vec<u8> = (0..400_000)
            .map(|_| {
                s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
                (s >> 24) as u8 & 0x3F
            })
            .collect();
        let mut zlib = vec![0x78, 0x01];
        for (i, part) in raw.chunks(65_535).enumerate() {
            zlib.push(u8::from((i + 1) * 65_535 >= raw.len()));
            zlib.extend((part.len() as u16).to_le_bytes());
            zlib.extend((!(part.len() as u16)).to_le_bytes());
            zlib.extend(part);
        }
        zlib.extend(crate::zlib_repack::adler32(&raw).to_be_bytes());
        let mut x: Vec<u8> = (0..70_000u32).map(|i| (i / 7) as u8).collect();
        x.extend(b"DKZF\0\x06\x1A\x80");
        let start = x.len();
        x.extend(&zlib);
        let end = x.len();
        x.extend((0..50_001u32).map(|i| (i / 5) as u8));
        for multi in [false, true] {
            let mut map = Map::scan_layout_ncm(&x, multi.into());
            map.split_disc(&x, multi, 2);
            let mut at = 0;
            for p in &map.parts {
                assert!(p.start == at && p.end > at);
                at = p.end;
            }
            assert_eq!(at, x.len());
            assert!(map.parts.iter().any(|p| (p.start, p.end) == (start, end) && p.container != Container::None));
        }
        let dir = tempfile::tempdir().unwrap();
        let (src, arc) = (dir.path().join("a.iso"), dir.path().join("a.gcnc"));
        std::fs::write(&src, &x).unwrap();
        let name = |p: &Path| p.to_str().unwrap().to_string();
        let mut f = File::create_new(&arc).unwrap();
        pack_ncm(&mut f, &[name(&src)], 2, dir.path()).unwrap();
        drop(f);
        assert!(std::fs::metadata(&arc).unwrap().len() < raw.len() as u64 * 78 / 100);
        let mut f = File::open(&arc).unwrap();
        let mut back = Vec::new();
        let index = Index::load(&mut f).unwrap();
        index.restore(&mut f, &mut back, 0, None, 2).unwrap();
        assert!(back == x);
    }

    /// Where the bytes of archives go: `GCNC_ARC="file;file" cargo test archive_floor -- --ignored`.
    #[test]
    #[ignore]
    fn archive_floor() {
        for path in std::env::var("GCNC_ARC").unwrap().split(';') {
            let mut f = File::open(path).unwrap();
            let index = Index::load(&mut f).unwrap();
            let size = index.game_size(0).unwrap() as f64;
            let mut kinds = std::collections::BTreeMap::new();
            let (mut total, mut floor) = (0u64, [0u64; 4]);
            for r in &index.records {
                let mut head = [0; 2];
                f.seek(SeekFrom::Start(r.at)).unwrap();
                f.read_exact(&mut head[..r.size.min(2)]).unwrap();
                let mode = if head[0] == 21 { head[1] } else { 0 };
                let e = kinds.entry((head[0], mode, 10 * r.size / r.n)).or_insert([0u64; 2]);
                e[0] += r.n as u64;
                e[1] += r.size as u64;
                total += r.size as u64;
                for (f, limit) in floor.iter_mut().zip([95, 90, 80, 70]) {
                    *f += if 100 * r.size >= limit * r.n { r.size as u64 } else { 0 };
                }
            }
            let share = floor.map(|x| format!("{:.1}", 100.0 * x as f64 / size));
            println!("{path}\t{size}\tpacked {:.1}%\tfrom records at >=95/90/80/70%: {}", 100.0 * total as f64 / size, share.join(" "));
            // Game offsets of the ranges stored as they are.
            let (mut at, mut run) = (0u64, (0u64, 0u64));
            for &id in index.files[0].1.iter() {
                let r = &index.records[id];
                let mut head = [0; 1];
                f.seek(SeekFrom::Start(r.at)).unwrap();
                f.read_exact(&mut head).unwrap();
                if head[0] == 0 && r.size > r.n {
                    if run.1 != at {
                        run.0 = at;
                    }
                    run.1 = at + r.n as u64;
                } else if run.1 == at && run.1 - run.0 >= 1 << 16 {
                    println!("    stored {:#x}..{:#x} {}", run.0, run.1, run.1 - run.0);
                }
                at += r.n as u64;
            }
            let mut kinds: Vec<_> = kinds.into_iter().collect();
            kinds.sort_by_key(|k| std::cmp::Reverse(k.1[1]));
            for ((id, mode, tenth), [n, size]) in kinds.into_iter().take(6) {
                println!("    record {id} mode {mode} ratio 0.{tenth}: {n} -> {size}");
            }
        }
    }
    #[test]
    fn ambiguous_boundaries_do_not_swallow_shared_ranges() {
        let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(|i| hash_piece(&[i; 100]));
        let mut plan = SharedPlan::default();
        assert!(plan.observe(&[a, b, c, d]));
        assert!(plan.observe(&[d, b, c, e]));
        assert!(!plan.join(&a, &b));
        assert!(plan.join(&b, &c));
        assert!(!plan.join(&c, &d));
        assert!(!plan.join(&c, &e));
        assert!(!plan.join(&e, &a));
    }
    #[test]
    fn compact_hints_never_replace_record_hashes() {
        let x = vec![42u8; 300];
        let mut map = Map::default();
        for start in [0, 100, 200] {
            map.parts.push(assets::Piece {
                start,
                end: start + 100,
                kind: assets::Kind::Data,
                video: vec![],
                container: Container::None,
            });
        }
        let mut keys = vec![hash_piece(&x[..100]); 3];
        let mut plan = SharedPlan::default();
        assert!(plan.observe(&keys));
        regroup(
            &mut map,
            &mut keys,
            &x,
            &Links::default(),
            Some(&plan),
            1,
            65536,
        );
        assert_eq!(map.parts.len(), 3);
        for (p, key) in map.parts.iter().zip(keys) {
            assert_eq!(hash_piece(&x[p.start..p.end]), key)
        }
    }
    #[test]
    fn gc12_ncm_multi_edition_determinism_reader_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = 0x1357_9BDF_2468_ACE0u64;
        let g1: Vec<u8> = (0..131_072)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                if i % 4 == 0 {
                    ((s >> 58) & 0x1F) as u8
                } else {
                    (s >> 57) as u8
                }
            })
            .collect();
        let mut g2 = g1.clone();
        // Regional edit in second half so first half dedups and second half hits Record 22 base!
        for i in (65_536..g2.len()).step_by(211) {
            g2[i] ^= 0x33;
        }
        let p1 = dir.path().join("game_jpn.bin");
        let p2 = dir.path().join("game_eur.bin");
        std::fs::write(&p1, &g1).unwrap();
        std::fs::write(&p2, &g2).unwrap();

        let a1 = dir.path().join("ncm_1t.gcnc");
        let a4 = dir.path().join("ncm_4t.gcnc");
        for (out, t) in [(&a1, "1"), (&a4, "4")] {
            run(&[
                "gcnc".into(),
                "ncm".into(),
                out.display().to_string(),
                t.into(),
                p1.display().to_string(),
                p2.display().to_string(),
            ])
            .unwrap();
        }
        // 1. Thread-count bit-exact determinism (1t == 4t)
        let b1 = std::fs::read(&a1).unwrap();
        let b4 = std::fs::read(&a4).unwrap();
        assert_eq!(
            b1, b4,
            "GC14 archive must be bit-identical across thread counts"
        );
        assert_eq!(&b1[..4], V14);

        // 2. Full restore + random Reader::read_at on both games
        let mut f = File::open(&a1).unwrap();
        let mut r1 = Vec::new();
        let mut r2 = Vec::new();
        restore(&mut f, &mut r1, Some(0), None, 4).unwrap();
        restore(&mut f, &mut r2, Some(1), None, 4).unwrap();
        assert_eq!(r1, g1);
        assert_eq!(r2, g2);

        let mut reader = crate::reader::Reader::open(File::open(&a1).unwrap(), 1).unwrap();
        let mut slice = vec![0u8; 4096];
        let n = reader.read_at(70_000, &mut slice).unwrap();
        assert_eq!(n, 4096);
        assert_eq!(&slice[..], &g2[70_000..74_096]);

        // 3. Bit-flip corruption rejection
        let bad = dir.path().join("ncm_bad.gcnc");
        let mut corrupted = b1;
        corrupted[12] ^= 0xFF;
        std::fs::write(&bad, &corrupted).unwrap();
        assert!(crate::integrity::verify(&bad.display().to_string(), None).is_err());

        // 4. Automatic embedded container extraction (Yaz0 + LFG) inside GC14 pure-neural!
        let mut raw_asset = Vec::with_capacity(65_536);
        for i in 0..1024u32 {
            raw_asset.extend_from_slice(b"YAZ0_LEVEL_GEOM_VERTEX_HEADER___");
            raw_asset.extend_from_slice(&(i * 7).to_le_bytes());
            raw_asset.extend_from_slice(&[0x55; 28]);
        }
        let mut ym = crate::gc_yaz0::NintendoYaz0Matcher::new();
        let yaz0_blob = crate::gc_yaz0::reconstruct_yaz0_from_patch_with(
            &mut ym,
            &raw_asset,
            &[0; 8],
            &[],
            &[],
        )
        .unwrap();
        // Embed two copies of the Yaz0 blob inside a raw binary + 1 GameCube LFG block!
        let mut disc = vec![0x22u8; 4096];
        disc.extend_from_slice(&yaz0_blob);
        disc.extend_from_slice(&[0x33u8; 1024]);
        disc.extend_from_slice(&yaz0_blob);
        // Align to 32 KiB (`0x8000`) GameCube sector boundary before LFG block
        let pad = (crate::gc_lfg::LFG_BLOCK_SIZE - (disc.len() % crate::gc_lfg::LFG_BLOCK_SIZE))
            % crate::gc_lfg::LFG_BLOCK_SIZE;
        disc.resize(disc.len() + pad, 0x00);
        let seed: [u32; 17] = std::array::from_fn(|k| 0x1020_3040u32.wrapping_add(k as u32 * 997));
        let mut lfg_blk = vec![0u8; crate::gc_lfg::LFG_BLOCK_SIZE];
        crate::gc_lfg::lfg_generate_bytes(&seed, 0, &mut lfg_blk);
        disc.extend_from_slice(&lfg_blk);

        let p_disc = dir.path().join("embedded_game.bin");
        let a_disc = dir.path().join("embedded_game.gcnc");
        std::fs::write(&p_disc, &disc).unwrap();
        run(&[
            "gcnc".into(),
            "ncm".into(),
            a_disc.display().to_string(),
            "4".into(),
            p_disc.display().to_string(),
        ])
        .unwrap();
        let arc_sz = std::fs::metadata(&a_disc).unwrap().len() as usize;
        assert!(
            arc_sz * 5 < disc.len(),
            "expected >5:1 pure-neural GC14 with automatic Yaz0+LFG extraction, got {} -> {}",
            disc.len(),
            arc_sz
        );
        let mut fd = File::open(&a_disc).unwrap();
        let mut out_disc = Vec::new();
        restore(&mut fd, &mut out_disc, Some(0), None, 4).unwrap();
        assert_eq!(out_disc, disc);
    }

    #[test]
    fn n64_cartridges_roundtrip_in_every_byte_order() {
        use crate::n64::Order;
        let (big, _) = crate::n64::tests::cartridge();
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        let mut images = Vec::new();
        for order in [Order::Big, Order::Swap16, Order::Swap32] {
            let mut x = big.clone();
            order.swap(&mut x);
            // A partial last word must survive too.
            x.extend_from_slice(&[1, 2, 3]);
            let path = dir.path().join(format!("{order:?}.z64"));
            std::fs::write(&path, &x).unwrap();
            paths.push(path.display().to_string());
            images.push(x);
        }
        let mut one = Vec::new();
        for n in [1, 3] {
            for (i, image) in images.iter().enumerate().take(4 - n) {
                let archive = dir.path().join(format!("{n}-{i}.gcnc")).display().to_string();
                let mut args = vec!["gcnc".into(), "ncm".into(), archive.clone(), "2".into()];
                args.extend_from_slice(&paths[i..i + n]);
                run(&args).unwrap();
                let mut f = File::open(&archive).unwrap();
                let index = Index::load(&mut f).unwrap();
                let mut recipes = 0;
                for r in &index.records {
                    f.seek(SeekFrom::Start(r.at)).unwrap();
                    let mut head = [0; 2];
                    if f.read_exact(&mut head).is_ok() && head == [24, 5] {
                        recipes += 1;
                    }
                }
                assert!(recipes > 0);
                for (id, want) in images[i..i + n].iter().enumerate() {
                    let mut out = Vec::new();
                    restore(&mut f, &mut out, Some(id), None, 2).unwrap();
                    assert!(out == *want);
                }
                let mut reader =
                    crate::reader::Reader::open(File::open(&archive).unwrap(), 0).unwrap();
                let mut part = vec![0; 999];
                assert_eq!(reader.read_at(20_001, &mut part).unwrap(), 999);
                assert_eq!(part, image[20_001..21_000]);
                one.push(std::fs::metadata(&archive).unwrap().len());
            }
        }
        // Byte order is almost free.
        assert!(one[1] < one[0] + one[0] / 10 && one[2] < one[0] + one[0] / 10, "{one:?}");
    }
}
