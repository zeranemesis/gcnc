//! Open Dolphin `.rvz` images of GameCube discs. Every field is big-endian.
//!
//! Wii discs keep encrypted partitions whose hashes must be rebuilt: they are refused, and the
//! caller archives the `.rvz` as it is.
use crate::gc_lfg::{lfg_generate_bytes, LFG_SEED_BYTES};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Junk restarts from a new seed at every multiple of this disc offset.
const SECTOR: u64 = 0x8000;
/// Larger than any GameCube disc.
const MAX_DISC: u64 = 2 << 30;

fn sha1(x: &[u8]) -> [u8; 20] {
    let mut h = [0x6745_2301u32, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut m = x.to_vec();
    m.push(0x80);
    m.resize((x.len() + 9).next_multiple_of(64) - 8, 0);
    m.extend((x.len() as u64 * 8).to_be_bytes());
    for part in m.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (w, b) in w.iter_mut().zip(part.chunks_exact(4)) {
            *w = u32::from_be_bytes(b.try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, w) in w.into_iter().enumerate() {
            let (f, k) = match i / 20 {
                0 => ((b & c) | (!b & d), 0x5A82_7999),
                1 => (b ^ c ^ d, 0x6ED9_EBA1),
                2 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (h, v) in h.iter_mut().zip([a, b, c, d, e]) {
            *h = h.wrapping_add(v);
        }
    }
    let mut out = [0; 20];
    for (o, v) in out.chunks_exact_mut(4).zip(h) {
        o.copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn be32(x: &[u8], at: usize) -> u64 {
    u32::from_be_bytes(x[at..at + 4].try_into().unwrap()).into()
}
fn be64(x: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(x[at..at + 8].try_into().unwrap())
}

/// Expand junk runs. `at` is the disc offset of the first byte, `size` the expanded length.
fn expand(x: &[u8], mut at: u64, size: usize) -> std::result::Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(size);
    let mut p = 0;
    while p < x.len() {
        let head = be32(x.get(p..p + 4).ok_or("short RVZ run")?, 0);
        p += 4;
        let n = (head & 0x7FFF_FFFF) as usize;
        if out.len() + n > size {
            return Err("RVZ run too long".into());
        }
        if head >> 31 == 0 {
            out.extend_from_slice(x.get(p..p + n).ok_or("short RVZ run")?);
            p += n;
        } else {
            let seed = x.get(p..p + LFG_SEED_BYTES).ok_or("short RVZ seed")?;
            p += LFG_SEED_BYTES;
            let seed = std::array::from_fn(|i| be32(seed, 4 * i) as u32);
            let from = out.len();
            out.resize(from + n, 0);
            lfg_generate_bytes(&seed, (at % SECTOR) as usize, &mut out[from..]);
        }
        at += n as u64;
    }
    Ok(out)
}

struct Group {
    /// Position in the file and packed length.
    at: u64,
    len: usize,
    zstd: bool,
    /// Length before junk runs are expanded, 0 if there are none.
    runs: usize,
    /// Disc range.
    disc: u64,
    size: usize,
}

fn decode(g: &Group, x: &[u8]) -> std::result::Result<Vec<u8>, String> {
    if g.len == 0 {
        return Ok(vec![0; g.size]);
    }
    let size = if g.runs > 0 { g.runs } else { g.size };
    let unpacked;
    let x = if g.zstd {
        unpacked = crate::zstd::decode(x, size)?;
        &unpacked[..]
    } else {
        x
    };
    if x.len() != size {
        return Err("RVZ group size differs".into());
    }
    let out = if g.runs > 0 { expand(x, g.disc, g.size)? } else { x.to_vec() };
    if out.len() != g.size {
        return Err("RVZ group size differs".into());
    }
    Ok(out)
}

/// Disc image of the `.rvz` file `f`.
pub(crate) fn open(f: &mut File, tmp: &Path) -> Result<File> {
    let file_size = f.metadata()?.len();
    let mut h = [0; 0x48];
    if file_size < 0x48 + 0xDC {
        return Err("short RVZ header".into());
    }
    f.read_exact(&mut h)?;
    let disc_size = be64(&h, 0x24);
    if !h.starts_with(b"RVZ\x01")
        || sha1(&h[..0x34]) != h[0x34..]
        || be32(&h, 8) > 0x0100_0000
        || be64(&h, 0x2C) != file_size
        || !(0x80..=MAX_DISC).contains(&disc_size)
        || !(0xD5..=4096).contains(&be32(&h, 0x0C))
    {
        return Err("not a complete RVZ image of a known version".into());
    }
    let mut d = vec![0; be32(&h, 0x0C) as usize];
    f.read_exact(&mut d)?;
    if sha1(&d) != h[0x10..0x24] {
        return Err("RVZ header checksum differs".into());
    }
    let (codec, chunk) = (be32(&d, 4), be32(&d, 0x0C));
    if be32(&d, 0) != 1 || be32(&d, 0x90) != 0 {
        return Err("only GameCube discs can be opened".into());
    }
    if !matches!(codec, 0 | 5) || !chunk.is_power_of_two() || !(SECTOR..=16 << 20).contains(&chunk) {
        return Err("unsupported RVZ compression".into());
    }
    let mut table = |count: u64, entry: u64, at: u64, len: u64| -> Result<Vec<u8>> {
        let size = count * entry;
        if size > 64 << 20 || at.checked_add(len).is_none_or(|end| end > file_size) {
            return Err("bad RVZ table".into());
        }
        let mut x = vec![0; len as usize];
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(&mut x)?;
        let x = if codec == 5 { crate::zstd::decode(&x, size as usize)? } else { x };
        if x.len() as u64 != size { Err("RVZ table size differs".into()) } else { Ok(x) }
    };
    let areas = table(be32(&d, 0xB4), 0x18, be64(&d, 0xB8), be32(&d, 0xC0))?;
    let entries = table(be32(&d, 0xC4), 0x0C, be64(&d, 0xC8), be32(&d, 0xD0))?;

    let mut groups = Vec::new();
    // The first 0x80 bytes come from the header.
    let mut covered = 0x80;
    for a in areas.chunks_exact(0x18) {
        let (start, size) = (be64(a, 0), be64(a, 8));
        let (first, count) = (be32(a, 0x10), be32(a, 0x14));
        let end = start.checked_add(size).ok_or("bad RVZ area")?;
        let begin = start / SECTOR * SECTOR;
        if start != covered || end > disc_size || (end - begin).div_ceil(chunk) != count {
            return Err("bad RVZ area".into());
        }
        covered = end;
        for i in 0..count {
            let at = ((first + i) * 0x0C) as usize;
            let e = entries.get(at..at + 0x0C).ok_or("bad RVZ group number")?;
            let disc = begin + i * chunk;
            let g = Group {
                at: be32(e, 0) << 2,
                len: (be32(e, 4) & 0x7FFF_FFFF) as usize,
                zstd: codec == 5 && be32(e, 4) >> 31 != 0,
                runs: be32(e, 8) as usize,
                disc,
                size: chunk.min(end - disc) as usize,
            };
            if g.at + g.len as u64 > file_size || g.len.max(g.runs) as u64 > 2 * chunk {
                return Err("bad RVZ group".into());
            }
            groups.push(g);
        }
    }
    if covered != disc_size {
        return Err("RVZ areas do not cover the disc".into());
    }

    let mut out = tempfile::tempfile_in(tmp)?;
    out.set_len(disc_size)?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let step = ((16 << 20) / chunk as usize).max(threads);
    for batch in groups.chunks(step) {
        let mut packed = Vec::with_capacity(batch.len());
        for g in batch {
            let mut x = vec![0; g.len];
            f.seek(SeekFrom::Start(g.at))?;
            f.read_exact(&mut x)?;
            packed.push(x);
        }
        let raw = crate::format::parallel_map(batch.len(), threads, |i| decode(&batch[i], &packed[i]));
        for (g, raw) in batch.iter().zip(raw) {
            out.seek(SeekFrom::Start(g.disc))?;
            out.write_all(&raw?)?;
        }
    }
    out.rewind()?;
    out.write_all(&d[0x10..0x90])?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored_frame(x: &[u8]) -> Vec<u8> {
        let mut z = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0];
        z.extend((x.len() as u32).to_le_bytes());
        for (i, part) in x.chunks(100_000).enumerate() {
            let last = (i + 1) * 100_000 >= x.len();
            z.extend(&((part.len() as u32) << 3 | u32::from(last)).to_le_bytes()[..3]);
            z.extend(part);
        }
        z
    }

    /// An image with one stored, one zero and one junk group, then a short one.
    fn image(codec: u32) -> (Vec<u8>, Vec<u8>) {
        const CHUNK: usize = 0x10000;
        let mut disc: Vec<u8> = (0..3 * CHUNK as u32 + 5000).map(|i| (i * i >> 7) as u8).collect();
        disc[CHUNK..2 * CHUNK].fill(0);
        let seed: [u32; 17] = std::array::from_fn(|i| 0x1234_5678u32.wrapping_mul(2 * i as u32 + 1));
        // Junk from 0x100 bytes into a sector.
        lfg_generate_bytes(&seed, 0x100, &mut disc[2 * CHUNK + 0x100..2 * CHUNK + 0x8000]);
        let mut runs = 0x100u32.to_be_bytes().to_vec();
        runs.extend(&disc[2 * CHUNK..2 * CHUNK + 0x100]);
        runs.extend((0x8000_0000u32 | 0x7F00).to_be_bytes());
        runs.extend(seed.iter().flat_map(|s| s.to_be_bytes()));
        runs.extend(0x8000u32.to_be_bytes());
        runs.extend(&disc[2 * CHUNK + 0x8000..3 * CHUNK]);

        let pack = |x: &[u8]| if codec == 5 { stored_frame(x) } else { x.to_vec() };
        let mut body = Vec::new();
        let base = 0x48 + 0xDC;
        let mut entries = Vec::new();
        for (x, runs) in [(&disc[..CHUNK], 0), (&[], 0), (&runs[..], runs.len()), (&disc[3 * CHUNK..], 0)] {
            let z = if x.is_empty() { vec![] } else { pack(x) };
            entries.extend((((base + body.len()) / 4) as u32).to_be_bytes());
            entries.extend((z.len() as u32 | if codec == 5 { 1 << 31 } else { 0 }).to_be_bytes());
            entries.extend((runs as u32).to_be_bytes());
            body.extend(z);
            body.resize(body.len().next_multiple_of(4), 0);
        }
        let mut area = 0x80u64.to_be_bytes().to_vec();
        area.extend((disc.len() as u64 - 0x80).to_be_bytes());
        area.extend([0, 0, 0, 0, 0, 0, 0, 4]);
        let mut d = Vec::new();
        for v in [1, codec, 5, CHUNK as u32] {
            d.extend(v.to_be_bytes());
        }
        d.extend(&disc[..0x80]);
        d.resize(0xB4, 0);
        for (count, x) in [(1u32, area), (4, entries)] {
            let z = pack(&x);
            d.extend(count.to_be_bytes());
            d.extend(((base + body.len()) as u64).to_be_bytes());
            d.extend((z.len() as u32).to_be_bytes());
            body.extend(z);
        }
        d.resize(0xDC, 0);
        let mut h = b"RVZ\x01\x01\0\0\0\0\x03\0\0\0\0\0\xDC".to_vec();
        h.extend(sha1(&d));
        h.extend((disc.len() as u64).to_be_bytes());
        h.extend(((base + body.len()) as u64).to_be_bytes());
        h.extend(sha1(&h));
        // Bytes that the header replaces.
        body[if codec == 5 { 12 + 0x20 } else { 0x20 }] ^= 0xFF;
        ([h, d, body].concat(), disc)
    }

    #[test]
    fn sha1_reference_value() {
        assert_eq!(sha1(b"abc")[..4], [0xA9, 0x99, 0x3E, 0x36]);
    }

    #[test]
    fn images_are_restored_and_damage_is_refused_or_harmless() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rvz");
        let read = |x: &[u8]| -> Option<Vec<u8>> {
            std::fs::write(&path, x).unwrap();
            let mut out = open(&mut File::open(&path).unwrap(), dir.path()).ok()?;
            let mut got = Vec::new();
            out.rewind().unwrap();
            out.read_to_end(&mut got).unwrap();
            Some(got)
        };
        for codec in [0, 5] {
            let (x, disc) = image(codec);
            assert!(read(&x).unwrap() == disc);
            assert!(read(&x[..x.len() - 1]).is_none());
            for i in 0..0x48 + 0xDC {
                let mut bad = x.clone();
                bad[i] ^= 0x10;
                assert!(read(&bad).is_none(), "{i}");
            }
            for i in (0x48 + 0xDC..x.len()).step_by(x.len() / 60).chain(x.len() - 130..x.len()) {
                let mut bad = x.clone();
                bad[i] ^= 0x91;
                let _ = read(&bad);
            }
        }
    }

    /// First 16 seed words Nintendo's mastering tools give to a sector of the disc `id`.
    fn official_seed(id: &[u8], disc: u8, sector: u32) -> [u32; 16] {
        let c = |i: usize| u32::from(id[i]);
        let key = (c(2) << 8 | c(1)) << 16 | (c(3) + c(2)) << 8 | (c(0) + c(1));
        let mut b = ((key ^ u32::from(disc)).wrapping_mul(0x0260_BCD5)) ^ sector.wrapping_mul(0x1EF2_9123);
        std::array::from_fn(|_| {
            (0..32).fold(0, |s, _| {
                b = b.wrapping_mul(0x5D58_8B65).wrapping_add(1);
                s >> 1 | b & 0x8000_0000
            })
        })
    }

    /// Junk of a real disc against the official seeds: `GCNC_DISC="file;file" cargo test real_junk -- --ignored`.
    #[test]
    #[ignore]
    fn real_junk() {
        let dir = tempfile::tempdir().unwrap();
        for path in std::env::var("GCNC_DISC").unwrap().split(';') {
            let t = std::time::Instant::now();
            let (name, mut f) = crate::unzip::members(Path::new(path), dir.path()).unwrap().unwrap().remove(0);
            let opened = t.elapsed();
            f.rewind().unwrap();
            let (mut x, mut id, mut sector) = (vec![0; SECTOR as usize], [0; 8], 0u32);
            let (mut junk, mut official, mut size) = (0, 0, 0u64);
            while f.read_exact(&mut x).is_ok() {
                if sector == 0 {
                    id.copy_from_slice(&x[..8]);
                }
                if let Some(seed) = crate::gc_lfg::detect_lfg_block(&x) {
                    let want = official_seed(&id, id[6], sector);
                    junk += 1;
                    // Bits 16 and 17 of the first word never reach the output.
                    let first = (seed[0] ^ want[0]) & !0x0003_0000 == 0;
                    official += u32::from(first && seed[1..16] == want[1..]);
                }
                sector += 1;
                size += SECTOR;
            }
            println!("{name}: {size} bytes opened in {opened:?}, junk sectors {junk}, with the official seed {official}");
        }
    }
}
