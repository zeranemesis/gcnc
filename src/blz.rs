//! Bit-exact reversible unpacking of `BLZ`, the "bottom LZ" of DS and 3DS program code.
//!
//! The stream is read from its last byte down, so that code can be unpacked in place. Layout:
//! a plain prefix, the reversed tokens, padding, then an 8-byte footer (packed size including the
//! footer, footer size, growth). Seen backwards it is an LZ10 body with distances from 3 to 4098.
use crate::mio0::{self, Layout, SlideMatcher};

/// Largest program accepted.
const MAX_RAW: usize = 16 << 20;

struct Shape {
    prefix: usize,
    /// End of the tokens.
    body: usize,
    raw: usize,
}

/// Whether `x` ends like a packed program.
pub fn is_packed(x: &[u8]) -> bool {
    shape(x).is_some()
}

fn shape(x: &[u8]) -> Option<Shape> {
    let n = x.len();
    let foot = x.get(n.checked_sub(8)?..)?;
    let v = u32::from_le_bytes(foot[..4].try_into().ok()?) as usize;
    let grow = u32::from_le_bytes(foot[4..].try_into().ok()?) as usize;
    let (packed, foot) = (v & 0xFF_FFFF, v >> 24);
    if !(8..=11).contains(&foot) || packed > n || packed < foot + 64 || grow == 0 || grow > MAX_RAW {
        return None;
    }
    Some(Shape {
        prefix: n - packed,
        body: n - foot,
        raw: packed + grow,
    })
}

/// Unpack a whole program file into `(raw, patch)`; the caller checks the way back.
/// Patch: prefix length (u32), padding bytes of the footer, then the token patch.
pub fn unpack(m: &mut SlideMatcher, x: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let s = shape(x)?;
    let mut body = x[s.prefix..s.body].to_vec();
    body.reverse();
    let p = mio0::parse_blz(&body, s.raw)?;
    let mut patch = (s.prefix as u32).to_le_bytes().to_vec();
    let padding = &x[s.body..x.len() - 8];
    patch.push(padding.len() as u8);
    patch.extend_from_slice(padding);
    patch.extend(mio0::encode_patch(m, &p, &mut { mio0::Style::Blz }));
    let mut raw = x[..s.prefix].to_vec();
    raw.extend(p.raw.iter().rev());
    Some((raw, patch))
}

pub fn rebuild(m: &mut SlideMatcher, raw: &[u8], patch: &[u8]) -> Result<Vec<u8>, String> {
    let (head, rest) = patch.split_at_checked(5).ok_or("short BLZ patch")?;
    let prefix = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
    let (padding, tokens) = rest
        .split_at_checked(usize::from(head[4]))
        .filter(|p| p.0.len() < 4)
        .ok_or("bad BLZ padding")?;
    let (plain, tail) = raw.split_at_checked(prefix).ok_or("bad BLZ prefix")?;
    let mut back = tail.to_vec();
    back.reverse();
    let mut body = mio0::reconstruct(m, Layout::Blz, &back, tokens)?;
    body.reverse();
    let foot = padding.len() + 8;
    let packed = body.len() + foot;
    let grow = tail.len().checked_sub(packed).ok_or("bad BLZ size")?;
    if packed >> 24 != 0 {
        return Err("BLZ stream too long".into());
    }
    let mut out = plain.to_vec();
    out.extend(body);
    out.extend_from_slice(padding);
    out.extend_from_slice(&((foot << 24 | packed) as u32).to_le_bytes());
    out.extend_from_slice(&(grow as u32).to_le_bytes());
    Ok(out)
}

/// Packed programs of a DS image: ARM9, ARM7 and the overlays, sorted and disjoint.
pub fn programs(x: &[u8]) -> Vec<(usize, usize)> {
    let word = |at: usize| -> Option<usize> {
        Some(u32::from_le_bytes(x.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize)
    };
    if x.get(0x15C..0x15E) != Some(&[0x56, 0xCF]) {
        return vec![];
    }
    let mut out = Vec::new();
    let mut add = |start: usize, end: usize| {
        if x.get(start..end).and_then(shape).is_some() {
            out.push((start, end));
        }
    };
    for at in [0x20, 0x30] {
        if let (Some(s), Some(n)) = (word(at), word(at + 12)) {
            add(s, s.saturating_add(n));
        }
    }
    let fat = word(0x48).unwrap_or(0);
    for at in [0x50, 0x58] {
        let (Some(table), Some(n)) = (word(at), word(at + 4)) else {
            continue;
        };
        for i in 0..(n / 32).min(4096) {
            let entry = table.saturating_add(i * 32);
            let (Some(id), Some(flags)) =
                (word(entry.saturating_add(24)), word(entry.saturating_add(28)))
            else {
                break;
            };
            let file = fat.saturating_add(id.saturating_mul(8));
            if let (true, Some(s), Some(e)) = (flags >> 24 & 1 != 0, word(file), word(file.saturating_add(4))) {
                add(s, e);
            }
        }
    }
    disjoint(out)
}

/// Packed files in the `BG4` archives of an image (AlphaDream, on 3DS), sorted and disjoint.
pub fn archives(x: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    // The archive is aligned in the image.
    for at in (0..x.len()).step_by(4) {
        if x[at..].starts_with(b"BG4\0") {
            out.extend(files(&x[at..]).into_iter().map(|(s, e)| (at + s, at + e)));
        }
    }
    disjoint(out)
}

/// Packed files of the archive at the start of `x`.
///
/// After `BG4\0` come the version, the number of files and the size of the directory. A file has its place, with the
/// high bit set when it is packed, its size, the hash of its name and the place of its name.
fn files(x: &[u8]) -> Vec<(usize, usize)> {
    let Some((head, table)) = x.split_at_checked(16) else { return vec![] };
    let count = usize::from(u16::from_le_bytes([head[6], head[7]]));
    let first = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
    if first < 16 + count * 14 {
        return vec![];
    }
    let file = |e: &[u8]| {
        let word = |at: usize| u32::from_le_bytes(e[at..at + 4].try_into().unwrap()) as usize;
        let (start, n) = (word(0) & 0x7FFF_FFFF, word(4));
        let end = start.checked_add(n)?;
        let packed = word(0) >> 31 != 0 && start >= first && x.get(start..end).and_then(shape).is_some();
        packed.then_some((start, end))
    };
    table.chunks_exact(14).take(count).filter_map(file).collect()
}

fn disjoint(mut out: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    out.sort_unstable();
    let mut end = 0;
    out.retain(|&(s, e)| {
        let keep = s >= end;
        if keep {
            end = e;
        }
        keep
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the `BG4` archives of a file hold, or a packed program: `GCNC_BG4=<file> cargo test survey_bg4 -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn survey_bg4() {
        let x = std::fs::read(std::env::var("GCNC_BG4").unwrap()).unwrap();
        let mut list = archives(&x);
        if is_packed(&x) {
            list = vec![(0, x.len())];
        }
        let done = crate::format::parallel_map_with_state(list.len(), 4, SlideMatcher::new, |m, i| {
            let y = &x[list[i].0..list[i].1];
            let (raw, patch) = unpack(m, y)?;
            assert!(patch.len() * 2 >= y.len() || rebuild(m, &raw, &patch).unwrap() == y);
            Some((y.len(), raw.len(), patch.len()))
        });
        let sum = |f: fn(&(usize, usize, usize)) -> usize| done.iter().flatten().map(f).sum::<usize>();
        println!("{} files, {} unpacked: {} -> {}, patches {}", list.len(), done.iter().flatten().count(), sum(|d| d.0), sum(|d| d.1), sum(|d| d.2));
    }

    #[test]
    fn programs_roundtrip_and_bad_patches_fail() {
        let mut m = SlideMatcher::new();
        let mut s = 7u32;
        let raw: Vec<u8> = (0..60_000u32)
            .flat_map(|i| {
                s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
                [(s >> 28) as u8, (i >> 5) as u8, 0, 0xE5]
            })
            .collect();
        for prefix in [0u32, 0x4000] {
            for (style, padding) in [(16u8, 0u8), (17, 1), (20, 2), (21, 3), (22, 0), (23, 1), (24, 0)] {
                let mut patch = prefix.to_le_bytes().to_vec();
                patch.push(padding);
                patch.extend(vec![0xFF; padding.into()]);
                patch.push(style);
                let x = rebuild(&mut m, &raw, &patch).unwrap();
                assert!(x.len() < raw.len() * 3 / 4);
                let (y, again) = unpack(&mut m, &x).unwrap();
                assert!(y == raw);
                assert_eq!(again, patch);
                assert!(rebuild(&mut m, &y, &again).unwrap() == x);
                let mut image = vec![0u8; 0x4000];
                image[0x15C..0x15E].copy_from_slice(&[0x56, 0xCF]);
                image[0x20..0x24].copy_from_slice(&0x4000u32.to_le_bytes());
                image[0x2C..0x30].copy_from_slice(&(x.len() as u32).to_le_bytes());
                image.extend(&x);
                assert_eq!(programs(&image), [(0x4000, image.len())]);
                for i in 0..x.len().min(64) {
                    let mut bad = x.clone();
                    let at = x.len() - 1 - i;
                    bad[at] ^= 0x81;
                    if let Some((r, p)) = unpack(&mut m, &bad) {
                        let _ = rebuild(&mut m, &r, &p);
                    }
                }
                for i in 0..patch.len() {
                    let mut bad = patch.clone();
                    bad[i] ^= 0x2A;
                    let _ = rebuild(&mut m, &raw, &bad);
                }
            }
        }
        assert!(unpack(&mut m, &raw).is_none());
    }

    #[test]
    fn archives_give_their_packed_files() {
        let mut m = SlideMatcher::new();
        let raw: Vec<u8> = (0..9_000u32).flat_map(|i| [(i >> 5) as u8, (i * i >> 9) as u8 & 7, 0]).collect();
        let y = rebuild(&mut m, &raw, &[0, 0, 0, 0, 0, 24]).unwrap();
        let mut x = vec![7u8; 100];
        let at = x.len();
        let first = 16 + 3 * 14 + 6;
        x.extend(b"BG4\0\x04\x01\x03\0");
        x.extend((first as u32).to_le_bytes());
        x.extend([0; 4]);
        // A plain file, a packed one and an empty entry.
        for (start, n) in [(first, 32), (first + 32 | 1 << 31, y.len()), (1 << 31, 0)] {
            x.extend((start as u32).to_le_bytes());
            x.extend((n as u32).to_le_bytes());
            x.extend([0; 6]);
        }
        x.extend([1; 6 + 32]);
        let start = x.len();
        assert_eq!(start, at + first + 32);
        x.extend(&y);
        assert_eq!(archives(&x), [(start, x.len())]);
        for n in at..x.len() {
            assert!(archives(&x[..n]).is_empty());
        }
    }
}
