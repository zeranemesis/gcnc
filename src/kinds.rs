//! Which pieces of data go together in a block: those that repeat each other, then those of the same kind.
use crate::format::parallel_map;
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

/// About one 6-byte string in 64, whatever its place.
pub(crate) fn features(x: &[u8]) -> Vec<u32> {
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

struct Family {
    size: usize,
    members: Vec<usize>,
}

/// Families of members that share strings, of `cap` bytes at most, and the strings that several members have.
///
/// They grow along the strongest links first. A link is the share of their strings that two members have in common,
/// at least `least` out of 100,000.
fn families(sizes: &[usize], features: &[Vec<u32>], cap: usize, least: u32) -> (Vec<Family>, HashSet<u32>) {
    let n = sizes.len();
    let mut holders: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, f) in features.iter().enumerate() {
        for &h in f {
            holders.entry(h).or_default().push(i as u32);
        }
    }
    // Strings that everybody has say nothing and cost time.
    holders.retain(|_, l| (2..500).contains(&l.len()));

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
            let both = features[i].len() + features[j as usize].len();
            let link = (u64::from(k) * 100_000 / both as u64) as u32;
            if k >= 8 && link >= least {
                links.push((link, i as u32, j));
            }
        }
    }
    links.sort_unstable_by_key(|&(k, i, j)| (Reverse(k), i, j));

    // A family is named after its first member. Relatives stay side by side in it.
    let mut name: Vec<usize> = (0..n).collect();
    let mut all: Vec<_> = (0..n).map(|i| Family { size: sizes[i], members: vec![i] }).collect();
    for (_, i, j) in links {
        let (a, b) = (name[i as usize], name[j as usize]);
        if a != b && all[a].size + all[b].size <= cap {
            let (a, b) = (a.min(b), a.max(b));
            let more = std::mem::replace(&mut all[b], Family { size: 0, members: Vec::new() });
            more.members.iter().for_each(|&m| name[m] = a);
            all[a].size += more.size;
            all[a].members.extend(more.members);
        }
    }
    all.retain(|f| !f.members.is_empty());
    (all, holders.into_keys().collect())
}

/// Shares games out into blocks of `cap` bytes at most, those that have much in common together.
///
/// The largest families choose their block first: the one that shares most with them.
pub(crate) fn blocks(sizes: &[usize], features: &[Vec<u32>], cap: usize) -> Vec<Vec<usize>> {
    let (mut all, common) = families(sizes, features, cap, 0);
    all.sort_by_key(|f| Reverse(f.size));
    let mut blocks: Vec<(Family, HashSet<u32>)> = Vec::new();
    for f in all {
        let strings: HashSet<u32> =
            f.members.iter().flat_map(|&g| &features[g]).copied().filter(|h| common.contains(h)).collect();
        let best = blocks
            .iter_mut()
            .enumerate()
            .filter(|(_, b)| b.0.size + f.size <= cap)
            .max_by_key(|(i, b)| (strings.intersection(&b.1).count(), Reverse(*i)));
        match best {
            Some((_, b)) => {
                b.0.size += f.size;
                b.0.members.extend(f.members);
                b.1.extend(strings);
            }
            None => blocks.push((f, strings)),
        }
    }
    blocks.into_iter().map(|b| b.0.members).collect()
}

/// Bytes after the high half of the one before.
const PAIRS: usize = 16 * 256;
/// Data of the same kind, on average.
const KIND: usize = 2 << 20;
const FAMILY: usize = 1 << 20;
/// A block goes on when one byte in this many was already in it.
const REPEATS: usize = 24;

/// Logarithm in base 2, in 1/256.
fn log(x: u64) -> u64 {
    let top = u64::from(x.ilog2());
    // Between two powers, a parabola is right to about 0.01.
    let part = if top >= 8 { (x >> (top - 8)) & 255 } else { (x << (8 - top)) & 255 };
    top * 256 + part + part * (256 - part) * 88 / 65536
}

/// Shares pieces of files out into blocks, with those of the same kind side by side.
///
/// A block holds `usual` bytes, or up to `most` when what follows repeats it. A larger piece has its own.
pub(crate) fn sort(pieces: &[&[u8]], usual: usize, most: usize, threads: usize) -> Vec<Vec<usize>> {
    let strings = parallel_map(pieces.len(), threads, |i| features(pieces[i]));
    let order = order(pieces, &strings, threads);
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    let (mut size, mut room) = (0, 0);
    for (at, &i) in order.iter().enumerate() {
        let n = pieces[i].len();
        if blocks.is_empty() || n > room {
            // Bytes that come next, and those already met.
            let (mut next, mut met) = (0, 0);
            for &j in &order[at..] {
                next += pieces[j].len();
                met += strings[j].iter().filter(|h| seen.contains(*h)).count() * 64;
                if next >= usual / 2 {
                    break;
                }
            }
            let longer = (size + next).min(most);
            if size > 0 && size + n <= longer && met * REPEATS >= next {
                room = longer - size;
            } else {
                blocks.push(Vec::new());
                seen.clear();
                size = 0;
                room = usual.max(n);
            }
        }
        blocks.last_mut().unwrap().push(i);
        seen.extend(&strings[i]);
        size += n;
        room -= n;
    }
    blocks
}

/// An order for pieces that puts those of the same kind side by side.
///
/// Families of similar pieces go to the kind that would code them best, by simple statistics, until nothing moves.
fn order(pieces: &[&[u8]], strings: &[Vec<u32>], threads: usize) -> Vec<usize> {
    let total: usize = pieces.iter().map(|p| p.len()).sum();
    let sizes: Vec<_> = pieces.iter().map(|p| p.len()).collect();
    let (mut all, common) = families(&sizes, strings, FAMILY, 10_000);
    all.iter_mut().for_each(|f| f.members.sort_unstable());
    let k = (total / KIND).min(all.len());
    if k < 2 {
        return all.into_iter().flat_map(|f| f.members).collect();
    }

    struct Profile {
        pairs: Vec<(u16, u32)>,
        strings: Vec<u32>,
    }
    let profiles = parallel_map(all.len(), threads, |i| {
        let mut count = vec![0u32; PAIRS];
        for &m in &all[i].members {
            pieces[m].windows(2).for_each(|w| count[usize::from(w[0] >> 4) << 8 | usize::from(w[1])] += 1);
        }
        let pairs = count.iter().enumerate().filter(|c| *c.1 > 0).map(|(p, &c)| (p as u16, c)).collect();
        let mut strings: Vec<u32> =
            all[i].members.iter().flat_map(|&m| &strings[m]).copied().filter(|h| common.contains(h)).collect();
        strings.sort_unstable();
        strings.dedup();
        Profile { pairs, strings }
    });

    // At first, a kind is a stretch of the data.
    let mut kind = Vec::with_capacity(all.len());
    let mut before = 0;
    for f in &all {
        kind.push((before as u64 * k as u64 / total as u64) as usize);
        before += f.size;
    }
    let count = |kind: &[usize]| {
        let mut sums = vec![[0u32; PAIRS]; k];
        for (p, &c) in profiles.iter().zip(kind) {
            p.pairs.iter().for_each(|&(pair, n)| sums[c][usize::from(pair)] += n);
        }
        sums
    };
    // Bits of each pair in each kind, in 1/256.
    let price = |sums: &[[u32; PAIRS]]| {
        parallel_map(k, threads, |c| {
            let mut bits = vec![0u32; PAIRS];
            for (row, out) in sums[c].chunks_exact(256).zip(bits.chunks_exact_mut(256)) {
                let weight = |n: u32| u64::from(n) * 64 + 1;
                let whole = log(row.iter().map(|&n| weight(n)).sum());
                row.iter().zip(out).for_each(|(&n, o)| *o = (whole - log(weight(n))) as u32);
            }
            bits
        })
    };
    let cost = |p: &Profile, bits: &[u32]| {
        p.pairs.iter().map(|&(pair, n)| u64::from(n) * u64::from(bits[usize::from(pair)])).sum::<u64>()
    };
    let mut last = u64::MAX;
    for _ in 0..12 {
        let bits = price(&count(&kind));
        // How many families of each kind have a string.
        let mut known: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for (p, &c) in profiles.iter().zip(&kind) {
            for &h in &p.strings {
                let list = known.entry(h).or_default();
                match list.iter_mut().find(|e| e.0 == c as u32) {
                    Some(e) => e.1 += 1,
                    None => list.push((c as u32, 1)),
                }
            }
        }
        let best = parallel_map(all.len(), threads, |i| {
            let mut met = vec![0u64; k];
            for h in &profiles[i].strings {
                for &(c, n) in &known[h] {
                    met[c as usize] += u64::from(n > 1 || c as usize != kind[i]);
                }
            }
            // A string that the kind already has stands for 64 bytes that cost next to nothing.
            let size = all[i].size as u64;
            let new = |c: usize| (size * 20).saturating_sub(met[c] * 64 * 20).max(size);
            (0..k).map(|c| (cost(&profiles[i], &bits[c]) / 256 * new(c) / (size * 20), c)).min().unwrap()
        });
        let sum = best.iter().map(|b| b.0).sum::<u64>();
        kind.iter_mut().zip(&best).for_each(|(c, b)| *c = b.1);
        if sum >= last - last / 2000 {
            break;
        }
        last = sum;
    }

    // After each kind, the one that it codes best.
    let sums = count(&kind);
    let bits = price(&sums);
    let mut left: Vec<usize> = (0..k).filter(|c| kind.contains(c)).collect();
    let mut rank = vec![0; k];
    let mut now = left.remove(0);
    for r in 1..=left.len() {
        let distance = |c: usize| {
            let bytes = sums[c].iter().map(|&n| u64::from(n)).sum::<u64>().max(1);
            sums[c].iter().zip(&bits[now]).map(|(&n, &b)| u64::from(n) * u64::from(b)).sum::<u64>() / bytes
        };
        let next = (0..left.len()).min_by_key(|&i| distance(left[i])).unwrap();
        now = left.remove(next);
        rank[now] = r;
    }
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by_key(|&i| (rank[kind[i]], i));
    order.into_iter().flat_map(|i| std::mem::take(&mut all[i].members)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        };
        (0..n).map(|_| next()).collect()
    }

    #[test]
    fn logarithms_are_close() {
        for x in (1..5000).chain([1 << 20, 3 << 30, 12_345_678_901]) {
            assert!((log(x) as f64 / 256. - (x as f64).log2()).abs() < 0.02, "{x}");
        }
        assert!((1..100_000).all(|x| log(x) <= log(x + 1)));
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
        let list = blocks(&sizes, &strings, cap);
        let mut at = vec![usize::MAX; games.len()];
        for (b, block) in list.iter().enumerate() {
            assert!(block.iter().map(|&i| sizes[i]).sum::<usize>() <= cap);
            for &i in block {
                assert_eq!(std::mem::replace(&mut at[i], b), usize::MAX, "twice");
            }
        }
        assert!((0..240).all(|i| at[i] == at[i % 60] && at[i] != usize::MAX));
        assert!(list.len() <= sizes.iter().sum::<usize>() / cap * 5 / 4 + 1, "{} blocks", list.len());
        assert!(blocks(&[], &[], cap).is_empty());
        assert_eq!(blocks(&[5, 7], &[vec![], vec![]], 10).len(), 2);
    }

    #[test]
    fn kinds_come_one_after_the_other() {
        // Three kinds of data in long runs; the seventh and the last piece are nearly the same.
        let kind = |i: usize| [0, 1, 0, 2, 1, 2][i / 50];
        let mut pieces: Vec<Vec<u8>> = (0..300)
            .map(|i| {
                let mask = [0x0F, 0xF0, 0xFF][kind(i)];
                noise(i as u64 + 1, 30_000).iter().map(|b| b & mask).collect()
            })
            .collect();
        pieces[299] = pieces[6].clone();
        pieces[299][77] ^= 1;
        let list: Vec<&[u8]> = pieces.iter().map(|p| &p[..]).collect();
        let out = sort(&list, 1 << 20, 4 << 20, 3);
        assert_eq!(out, sort(&list, 1 << 20, 4 << 20, 1));
        assert!(out.iter().all(|b| b.iter().map(|&i| pieces[i].len()).sum::<usize>() <= 1 << 20));
        let out = out.concat();
        let mut sorted = out.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..300));
        let place = |i| out.iter().position(|&o| o == i).unwrap();
        assert_eq!(place(6).abs_diff(place(299)), 1);
        let turns = out.iter().filter(|&&i| i != 299).collect::<Vec<_>>();
        assert!(turns.windows(2).filter(|w| kind(*w[0]) != kind(*w[1])).count() <= 4);
        assert!(sort(&[], 10, 20, 2).is_empty());
        assert_eq!(sort(&[&[][..], b"a"], 10, 20, 2), [[0, 1]]);
    }

    #[test]
    fn blocks_go_on_while_data_repeats() {
        let size = |b: &Vec<usize>| b.len() * 10_000;
        // Each piece is half new and half known.
        let known = noise(7, 5_000);
        let half: Vec<_> = (0..100).map(|i| [&noise(i + 10, 5_000)[..], &known].concat()).collect();
        let half: Vec<&[u8]> = half.iter().map(|p| &p[..]).collect();
        let out = sort(&half, 200_000, 500_000, 2);
        assert_eq!(out.iter().map(size).collect::<Vec<_>>(), [500_000, 500_000]);
        let new: Vec<_> = (0..100).map(|i| noise(i + 10, 10_000)).collect();
        let new: Vec<&[u8]> = new.iter().map(|p| &p[..]).collect();
        let out = sort(&new, 200_000, 500_000, 2);
        assert!(out.iter().all(|b| size(b) == 200_000));
        // A piece larger than a block has its own.
        let large = noise(1, 700_000);
        assert_eq!(sort(&[new[0], &large, new[1]], 200_000, 500_000, 2).len(), 3);
    }
}
