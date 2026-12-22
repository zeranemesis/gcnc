//! GCA5 model 1. Precompute the 4096 possible CNN outputs, sorted by
//! decreasing logits. The rank of the actual next byte is the residual.
//! Four interleaved byte-rANS states. All arithmetic on disk is integer LE.
use std::sync::OnceLock;
type Result<T> = std::result::Result<T, String>;
const BINS: &[u8; 256] = include_bytes!("../training/bins1.bin");
const RANKS: &[u8; 1048576] = include_bytes!("../training/rank1.bin");
const SCALE: u32 = 4096;
const L: u32 = 1 << 23;
const STRIDES: [usize; 6] = [1, 2, 4, 8, 16, 32];
pub fn fingerprint() -> &'static [u8; 32] {
    use sha2::{Digest, Sha256};
    static ID: OnceLock<[u8; 32]> = OnceLock::new();
    ID.get_or_init(|| {
        Sha256::new()
            .chain_update(BINS)
            .chain_update(RANKS)
            .finalize()
            .into()
    })
}
fn inverse() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut v = vec![0; RANKS.len()];
        for (row, inv) in RANKS.chunks_exact(256).zip(v.chunks_exact_mut(256)) {
            for (i, &d) in row.iter().enumerate() {
                inv[d as usize] = i as u8;
            }
        }
        v
    })
}
#[inline(always)]
fn context(x: &[u8], i: usize, s: usize) -> (usize, u8) {
    let get = |j| if i >= j { x[i - j] } else { 0u8 };
    let a = get(s);
    let b = get(s * 2);
    let c = get(s * 3);
    let row = ((a as usize >> 4) << 8)
        | ((BINS[a.wrapping_sub(b) as usize] as usize) << 4)
        | BINS[b.wrapping_sub(c) as usize] as usize;
    (row << 8, a)
}
#[inline(always)]
fn rank(x: &[u8], i: usize, s: usize, inv: &[u8]) -> u8 {
    let (r, a) = context(x, i, s);
    inv[r + x[i].wrapping_sub(a) as usize]
}
// Compare strides on distributed short spans. Cheap pilot only; final choice uses actual bytes.
fn choose(x: &[u8], inv: &[u8]) -> usize {
    let mut best = (0, 1);
    for s in STRIDES {
        let mut score = 0u32;
        for j in 0..4 {
            let p = j * (x.len() - 128) / 3;
            for i in p..p + 128 {
                score += (rank(x, i, s, inv) as u32 + 1).leading_zeros();
            }
        }
        if score > best.0 {
            best = (score, s);
        }
    }
    best.1
}
fn normalise(counts: &[u32; 256], n: usize) -> [u32; 256] {
    let mut freq = [0u32; 256];
    let mut sum = 0;
    let budget = SCALE - counts.iter().filter(|&&c| c != 0).count() as u32;
    let mut top = 0;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        freq[i] = 1 + (c as u64 * budget as u64 / n as u64) as u32;
        sum += freq[i];
        if c > counts[top] {
            top = i;
        }
    }
    freq[top] += SCALE - sum;
    freq
}
pub fn encode(x: &[u8], limit: usize) -> Option<Vec<u8>> {
    if x.len() < 512 || limit < 64 || x.len() > crate::mix::LIMIT {
        return None;
    }
    let inv = inverse();
    encode_at(x, limit, choose(x, inv), inv)
}

/// Try every existing CNN receptive field for structured CTR data. The decoder
/// still sees a single model and one stride. Ties keep the incumbent.
pub fn compete(x: &[u8], best: &mut Vec<u8>) {
    if !(1024..=crate::mix::LIMIT).contains(&x.len()) || best.len() < 64 {
        return;
    }
    let inv = inverse();
    let pilot = choose(x, inv);
    for stride in STRIDES {
        if stride != pilot {
            if let Some(trial) = encode_at(x, best.len(), stride, inv) {
                *best = trial;
            }
        }
    }
}
fn encode_at(x: &[u8], limit: usize, stride: usize, inv: &[u8]) -> Option<Vec<u8>> {
    let mut cnt = [0u32; 256];
    let mut ranks = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let sym = rank(x, i, stride, inv);
        cnt[sym as usize] += 1;
        ranks.push(sym);
    }
    let freq = normalise(&cnt, x.len());
    let mut start = [0; 256];
    let mut sum = 0;
    let mut out = vec![11, 1, stride as u8];
    out.resize(35, 0);
    for (i, &f) in freq.iter().enumerate() {
        if f == 0 {
            continue;
        }
        out[3 + i / 8] |= 1 << (i % 8);
        out.extend((f as u16).to_le_bytes());
        start[i] = sum;
        sum += f;
    }
    // Reject if even the rounded-down ideal costs exceed the incumbent.
    let floor: u64 = freq
        .iter()
        .zip(cnt)
        .filter(|(f, _)| **f > 0)
        .map(|(&f, c)| u64::from(12 - (f.next_power_of_two().ilog2())) * u64::from(c))
        .sum();
    if out.len() + 16 >= limit || floor / 8 > limit as u64 {
        return None;
    }
    let base = out.len();
    out.resize(base + 16, 0);
    let mut state = [L; 4];
    for (i, &r) in ranks.iter().enumerate().rev() {
        let k = r as usize;
        let f = freq[k];
        let z = &mut state[i & 3];
        while *z >= ((L >> 12) << 8) * f {
            out.push(*z as u8);
            *z >>= 8;
        }
        *z = (*z / f) * SCALE + (*z % f) + start[k];
        if out.len() >= limit {
            return None;
        }
    }
    out[base + 16..].reverse();
    for (i, v) in state.iter().enumerate() {
        out[base + 4 * i..base + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    Some(out)
}
pub fn decode(data: &[u8], n: usize) -> Result<Vec<u8>> {
    if n < 512
        || n > crate::mix::LIMIT
        || data.len() < 52
        || data[0] != 1
        || !STRIDES.contains(&(data[1] as usize))
    {
        return Err("invalid neural header".into());
    }
    let s = data[1] as usize;
    let mut pos = 34;
    let mut sum = 0usize;
    let mut lut = [0u8; 4096];
    let mut start = [0u32; 256];
    let mut freq = [0u32; 256];
    for i in 0..256 {
        if data[2 + i / 8] & (1 << (i % 8)) == 0 {
            continue;
        }
        let f = u16::from_le_bytes(
            data.get(pos..pos + 2)
                .ok_or("short neural frequencies")?
                .try_into()
                .unwrap(),
        ) as usize;
        pos += 2;
        if f == 0 || sum + f > 4096 {
            return Err("bad neural frequencies".into());
        }
        lut[sum..sum + f].fill(i as u8);
        start[i] = sum as u32;
        freq[i] = f as u32;
        sum += f;
    }
    if sum != 4096 {
        return Err("bad rANS total".into());
    }
    let mut states = [0u32; 4];
    for z in &mut states {
        *z = u32::from_le_bytes(
            data.get(pos..pos + 4)
                .ok_or("short rANS state")?
                .try_into()
                .unwrap(),
        );
        if !(L..L * 256).contains(z) {
            return Err("invalid rANS state".into());
        }
        pos += 4;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let z = &mut states[i & 3];
        let slot = *z & 4095;
        let k = lut[slot as usize] as usize;
        *z = freq[k] * (*z >> 12) + (slot - start[k]);
        while *z < L {
            *z = (*z << 8) | u32::from(*data.get(pos).ok_or("short rANS stream")?);
            pos += 1;
        }
        let (row, a) = context(&out, i, s);
        out.push(a.wrapping_add(RANKS[row + k]));
    }
    if states != [L; 4] || pos != data.len() {
        return Err("nonterminal rANS stream".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_predictions_are_bijective() {
        for (i, &d) in RANKS.iter().enumerate() {
            assert_eq!(inverse()[(i & !255) + d as usize], i as u8);
        }
    }
    #[test]
    fn terminal_and_round_trip() {
        for len in [512usize, 4097, 65536, 65539] {
            let data: Vec<_> = (0..len)
                .map(|i| (i.wrapping_mul(12347) ^ (i >> 3)) as u8)
                .collect();
            let p = encode(&data, len * 3).unwrap();
            assert_eq!(decode(&p[1..], len).unwrap(), data);
            for j in [1, 3, 33, 45, p.len() - 1] {
                assert!(decode(&p[1..j], len).is_err());
            }
            let mut extra = p.clone();
            extra.push(0);
            assert!(decode(&extra[1..], len).is_err());
        }
    }
}
// A bounded dictionary of earlier, independent records. No reference chains.
#[derive(Default)]
pub struct Bases {
    ids: std::collections::HashMap<(usize, u64, bool), usize>,
    blocks: std::collections::HashMap<usize, Vec<u8>>,
    used: usize,
}
fn anchor(x: &[u8], tail: bool) -> (usize, u64, bool) {
    let p = if tail { x.len() - 8 } else { 0 };
    (
        x.len(),
        u64::from_le_bytes(x[p..p + 8].try_into().unwrap()),
        tail,
    )
}
impl Bases {
    pub fn remember(&mut self, id: usize, x: &[u8]) {
        if !(1024..=131072).contains(&x.len())
            || self.used + x.len() > 32 << 20
            || x.iter().all(|&b| b == x[0])
        {
            return;
        }
        self.used += x.len();
        self.blocks.insert(id, x.to_vec());
        for tail in [true, false] {
            self.ids.insert(anchor(x, tail), id);
        }
    }
    pub fn patch(&self, x: &[u8], limit: usize) -> Option<Vec<u8>> {
        if !(1024..=131072).contains(&x.len()) || limit <= 64 {
            return None;
        }
        let (id, base) = [false, true]
            .into_iter()
            .filter_map(|t| self.ids.get(&anchor(x, t)))
            .map(|id| (*id, &self.blocks[id]))
            .find(|(_, b)| {
                x.iter()
                    .zip(b.iter())
                    .step_by(31)
                    .filter(|(a, c)| a == c)
                    .count()
                    * 62
                    >= x.len()
            })?;
        let diff: Vec<_> = x
            .iter()
            .zip(base)
            .map(|(&a, &b)| a.wrapping_sub(b))
            .collect();
        let mut out = encode(&diff, limit - 4)?;
        out[0] = 12;
        out.splice(1..1, (id as u32).to_le_bytes());
        Some(out)
    }
}
pub fn reference(data: &[u8], id: usize) -> Result<usize> {
    let rid = u32::from_le_bytes(
        data.get(1..5)
            .ok_or("short neural reference")?
            .try_into()
            .unwrap(),
    ) as usize;
    if rid >= id {
        return Err("invalid neural reference".into());
    }
    Ok(rid)
}
pub fn restore_patch(data: &[u8], base: &[u8], n: usize) -> Result<Vec<u8>> {
    if n != base.len() || n > 131072 {
        return Err("wrong neural base size".into());
    }
    let mut out = decode(data.get(5..).ok_or("short neural patch")?, n)?;
    for (v, b) in out.iter_mut().zip(base) {
        *v = v.wrapping_add(*b);
    }
    Ok(out)
}
#[test]
fn patch_roundtrip() {
    let x: Vec<_> = (0..65536u32)
        .map(|i| (i.wrapping_mul(123456789) >> 16) as u8)
        .collect();
    let mut y = x.clone();
    y[100..167].fill(42);
    let mut b = Bases::default();
    b.remember(4, &x);
    let patch = b.patch(&y, x.len()).unwrap();
    assert_eq!(reference(&patch, 5).unwrap(), 4);
    assert!(reference(&patch, 4).is_err());
    assert_eq!(restore_patch(&patch, &x, x.len()).unwrap(), y);
}
#[test]
fn frozen_v1_tables() {
    let value = fingerprint()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(
        value,
        "b779e8634ce95033261567b983666799c2e8db65439ac30e18d4131756f7fce3"
    );
}
#[test]
fn stride_competition() {
    let x: Vec<u8> = (0..32768)
        .map(|i| ((i % 16) * 13 + i / 1024) as u8)
        .collect();
    let mut best = encode(&x, x.len() * 2).unwrap();
    let before = best.len();
    compete(&x, &mut best);
    assert!(best.len() <= before);
    assert_eq!(decode(&best[1..], x.len()).unwrap(), x);
}
