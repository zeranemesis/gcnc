//! GCA6 record 13. Frozen causal neural rankings for 14 signed nibbles per packet.
//! The first byte is predicted separately. No audio conversion or rounding.
use crate::coder::{RangeDecoder, RangeEncoder};
use std::sync::OnceLock;
const MODEL: &[u8; 4096 * 17 + 240] = include_bytes!("../training/dsp96.bin");
const L: u32 = 1 << 23;
const S: usize = 1024;
pub fn fingerprint() -> &'static [u8; 32] {
    use sha2::{Digest, Sha256};
    static ID: OnceLock<[u8; 32]> = OnceLock::new();
    ID.get_or_init(|| Sha256::digest(MODEL).into())
}
fn inverse() -> &'static [u8] {
    static INV: OnceLock<Vec<u8>> = OnceLock::new();
    INV.get_or_init(|| {
        let mut v = vec![0; 4096 * 16];
        for (row, dst) in MODEL[..4096 * 17]
            .chunks_exact(17)
            .zip(v.chunks_exact_mut(16))
        {
            for (i, &val) in row[1..].iter().enumerate() {
                dst[val as usize] = row[0] * 16 + i as u8;
            }
        }
        v
    })
}
fn headers(
    n: usize,
    mut next: impl FnMut(usize, u32, usize) -> u8,
    mut emit: impl FnMut(usize, u8),
) {
    let mut base = [0; 256];
    let mut trans = vec![[0; 256]; 256];
    let mut last = 0;
    for i in 0..n {
        let h = crate::dsp::symbol::<8>(&mut base, &mut trans[last], |p, s| next(i, p, s));
        emit(i, h);
        last = h as usize;
    }
}
#[inline(always)]
fn update(peak: usize, v: usize) -> usize {
    peak.max(v.min(16 - v).min(7))
}
pub fn encode(x: &[u8], phase: u8) -> Vec<u8> {
    let p = phase as usize;
    let packets = (x.len() - p) / 8;
    let mut out = vec![13, phase];
    out.extend(&x[..p]);
    out.extend(&x[p + packets * 8..]);
    let mut coder = RangeEncoder::new(packets);
    headers(
        packets,
        |i, prob, s| {
            let b = (x[p + i * 8] >> s) & 1;
            coder.encode_bit(b, prob);
            b
        },
        |_, _| {},
    );
    let bytes = coder.finish();
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(bytes);
    let inv = inverse();
    let mut ranks = Vec::with_capacity(packets * 14);
    let mut counts = [0u32; 128];
    for packet in x[p..].chunks_exact(8) {
        let flag = usize::from(packet[0] & 15 == 0) * 2048;
        let (mut peak, mut prev) = (0, 0);
        for j in 0..14 {
            let val = ((packet[1 + j / 2] >> (4 - 4 * (j % 2))) & 15) as usize;
            let ctx = flag + peak * 256 + j * 16 + prev;
            let rank = inv[ctx * 16 + val];
            ranks.push(rank);
            counts[rank as usize] += 1;
            prev = val;
            peak = update(peak, val);
        }
    }
    let mut fixed = [(0, 0); 128];
    for (g, row) in MODEL[4096 * 17..].chunks_exact(30).enumerate() {
        let mut start = 0;
        for j in 0..16 {
            let end = if j == 15 {
                S as u32
            } else {
                u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]) as u32
            };
            fixed[g * 16 + j] = (start, end - start);
            start = end;
        }
    }
    let mut payload = pack(&ranks, &fixed);
    let mut local = Vec::new();
    let mut table = [(0, 0); 128];
    for (g, row) in counts.chunks_exact(16).enumerate() {
        let sum: u32 = row.iter().sum();
        let mut acc = 0u64;
        let mut start = 0;
        for (j, &c) in row.iter().enumerate() {
            acc += c as u64;
            let end = if sum == 0 {
                (j + 1) as u32 * 64
            } else {
                (acc * (S - 16) as u64 / sum as u64) as u32 + j as u32 + 1
            };
            table[g * 16 + j] = (start, end - start);
            if j < 15 {
                local.extend((end as u16).to_le_bytes());
            }
            start = end;
        }
    }
    local.extend(pack(&ranks, &table));
    if local.len() < payload.len() {
        out[1] |= 8;
        payload = local;
    }
    out.extend(payload);
    out
}
fn pack(ranks: &[u8], table: &[(u32, u32); 128]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ranks.len() / 2 + 4);
    let mut state = L;
    for &r in ranks.iter().rev() {
        let (start, f) = table[r as usize];
        while state >= ((L >> 10) << 8) * f {
            out.push(state as u8);
            state >>= 8;
        }
        state = ((state / f) << 10) + state % f + start;
    }
    out.extend(state.to_be_bytes());
    out.reverse();
    out
}
pub fn decode(mut data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    fn take<'a>(d: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
        let (v, t) = d.split_at_checked(n).ok_or("short DSP13")?;
        *d = t;
        Ok(v)
    }
    let flags = take(&mut data, 1)?[0];
    let p = (flags & !8) as usize;
    if p > 7 || !(4096..=crate::mix::LIMIT).contains(&n) {
        return Err("invalid DSP13 size".into());
    }
    let packets = (n - p) / 8;
    let end = p + packets * 8;
    let edges = take(&mut data, n - packets * 8)?;
    let len = u32::from_le_bytes(take(&mut data, 4)?.try_into().unwrap()) as usize;
    if len < 4 {
        return Err("short DSP13 headers".into());
    }
    let mut coder = RangeDecoder::new(take(&mut data, len)?);
    let mut cdf = if flags & 8 != 0 {
        take(&mut data, 240)?
    } else {
        &MODEL[4096 * 17..]
    };
    let mut lut = vec![(0u16, 0u16, 0u8); 8 * S];
    for group in lut.chunks_exact_mut(S) {
        let mut start = 0;
        for j in 0..16 {
            let stop = if j == 15 {
                S
            } else {
                u16::from_le_bytes(take(&mut cdf, 2)?.try_into().unwrap()) as usize
            };
            if stop <= start || stop > S {
                return Err("invalid DSP13 CDF".into());
            }
            group[start..stop].fill((start as u16, (stop - start) as u16, j));
            start = stop;
        }
    }
    let mut state = u32::from_le_bytes(take(&mut data, 4)?.try_into().unwrap());
    if !(L..L * 256).contains(&state) {
        return Err("bad DSP13 state".into());
    }
    let mut out = vec![0; n];
    out[..p].copy_from_slice(&edges[..p]);
    out[end..].copy_from_slice(&edges[p..]);
    headers(
        packets,
        |_, prob, _| coder.decode_bit(prob),
        |i, h| out[p + i * 8] = h,
    );
    for packet in out[p..end].chunks_exact_mut(8) {
        let flag = usize::from(packet[0] & 15 == 0) * 2048;
        let (mut peak, mut prev) = (0, 0);
        for j in 0..14 {
            let ctx = flag + peak * 256 + j * 16 + prev;
            let slot = state & 1023;
            let (start, f, r) = lut[MODEL[ctx * 17] as usize * S + slot as usize];
            state = (state >> 10) * f as u32 + (slot - start as u32);
            while state < L {
                state = (state << 8) | take(&mut data, 1)?[0] as u32;
            }
            let val = MODEL[ctx * 17 + 1 + r as usize];
            packet[1 + j / 2] |= val << (4 - 4 * (j % 2));
            prev = val as usize;
            peak = update(peak, prev);
        }
    }
    if !data.is_empty() || state != L {
        return Err("invalid DSP13 end".into());
    }
    Ok(out)
}
#[test]
fn roundtrip() {
    for p in 0..8 {
        for tail in 0..8 {
            let x: Vec<_> = (0..4096 + p + tail)
                .map(|i| (i * i + i / 23) as u8)
                .collect();
            let mut y = encode(&x, p as u8);
            assert_eq!(decode(&y[1..], x.len()).unwrap(), x);
            y.pop();
            assert!(decode(&y[1..], x.len()).is_err());
        }
    }
}
#[test]
fn frozen_model() {
    assert_eq!(
        fingerprint()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "c84d7a28013547e135dea2153d3f72e1bbca7a4f0be36dbc5b6b2cc3aaf9da13"
    );
    for row in MODEL[..4096 * 17].chunks_exact(17) {
        assert!(row[0] < 8);
        let mut v = row[1..].to_vec();
        v.sort_unstable();
        assert!(v.into_iter().eq(0..16));
    }
}
