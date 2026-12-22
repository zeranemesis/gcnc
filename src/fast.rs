//! Sparse logistic predictor. Each bit activates three one-hot features:
//! byte prefix within a word lane, previous byte, and a hashed byte pair.
//! Updating just their weights avoids the dense model's table scans and MLP.
use crate::{
    coder::{RangeDecoder, RangeEncoder},
    fixed::sigmoid_q12,
};

#[derive(Default)]
pub struct FastWorkspace {
    prev: Vec<i16>,
    pair: Vec<i16>,
    aligned: Vec<i16>,
    prev_dirty: [u64; 4],
    pair_dirty: [u64; 4],
    aligned_dirty: [u64; 4],
    full_dirty: bool,
    aligned_full_dirty: bool,
}

#[inline(always)]
fn mark_dirty(mask: &mut [u64; 4], row: usize) {
    mask[row >> 6] |= 1u64 << (row & 63);
}

fn clear_dirty(buf: &mut [i16], mask: &mut [u64; 4], full: &mut bool) {
    if *full {
        buf.fill(0);
        *full = false;
        *mask = [0; 4];
        return;
    }
    for (w_idx, bits) in mask.iter_mut().enumerate() {
        let mut m = *bits;
        *bits = 0;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            let row = (w_idx << 6) | tz;
            let start = row << 8;
            buf[start..start + 256].fill(0);
            m &= m - 1;
        }
    }
}

impl FastWorkspace {
    fn prepare(&mut self, need_aligned: bool) {
        if self.prev.len() != 65536 {
            self.prev.resize(65536, 0);
            self.prev_dirty = [0; 4];
            self.full_dirty = false;
        } else {
            let mut f = self.full_dirty;
            clear_dirty(&mut self.prev, &mut self.prev_dirty, &mut f);
        }
        if self.pair.len() != 65536 {
            self.pair.resize(65536, 0);
            self.pair_dirty = [0; 4];
            self.full_dirty = false;
        } else {
            clear_dirty(&mut self.pair, &mut self.pair_dirty, &mut self.full_dirty);
        }
        if need_aligned {
            if self.aligned.len() != 65536 {
                self.aligned.resize(65536, 0);
                self.aligned_dirty = [0; 4];
                self.aligned_full_dirty = false;
            } else {
                clear_dirty(
                    &mut self.aligned,
                    &mut self.aligned_dirty,
                    &mut self.aligned_full_dirty,
                );
            }
        }
    }
}

#[inline]
fn process<const LAG: usize>(
    ws: &mut FastWorkspace,
    n: usize,
    next: impl FnMut(usize, u8, u32) -> u8,
    emit: impl FnMut(u8),
) {
    ws.prepare(LAG > 2);
    if n <= 4096 {
        process_inner::<LAG, true>(ws, n, next, emit);
    } else {
        ws.full_dirty = true;
        if LAG > 2 {
            ws.aligned_full_dirty = true;
        }
        process_inner::<LAG, false>(ws, n, next, emit);
    }
}

#[inline]
fn process_inner<const LAG: usize, const TRACK: bool>(
    ws: &mut FastWorkspace,
    n: usize,
    mut next: impl FnMut(usize, u8, u32) -> u8,
    mut emit: impl FnMut(u8),
) {
    let mut lane = [0i16; 1024];
    let prev: &mut [i16; 65536] = (&mut ws.prev[..65536]).try_into().unwrap();
    let pair: &mut [i16; 65536] = (&mut ws.pair[..65536]).try_into().unwrap();
    let aligned_slice = &mut ws.aligned;
    let prev_dirty = &mut ws.prev_dirty;
    let pair_dirty = &mut ws.pair_dirty;
    let aligned_dirty = &mut ws.aligned_dirty;
    let mut hist = 0u32;
    let mut ring = [0u8; 16];
    // Profile 2 replaces the hashed context with the byte eight positions
    // back and learns a common prefix bias using a lower update rate.
    // Profile 1 shares a prefix bias across lanes. Profiles 4, 8, 16 add
    // an aligned byte. Profile zero is the v9 predictor, kept bit-exact.
    let mut bias = [0i16; 256];
    for i in 0..n {
        let row = (i & 3) << 8;
        let a_row = (hist & 255) as usize;
        let a = a_row << 8;
        let b = (hist.wrapping_mul(0x9e3779b1) >> 16) as usize;
        let lag_row = ring[i & 15] as usize;
        let lag = lag_row << 8;
        if TRACK {
            mark_dirty(prev_dirty, a_row);
            mark_dirty(pair_dirty, if LAG == 2 { lag_row } else { b >> 8 });
            if LAG > 2 {
                mark_dirty(aligned_dirty, lag_row);
            }
        }
        let mut path = 1u8;
        for shift in (0..8).rev() {
            // The leading sentinel shifts out exactly at the eighth bit.
            let prefix = path as usize;
            let l = &mut lane[row | prefix];
            let u = &mut prev[a | prefix];
            let v = &mut pair[if LAG == 2 { lag | prefix } else { b ^ prefix }];
            let extra = if LAG > 2 {
                aligned_slice[lag | prefix] as i32
            } else {
                bias[prefix] as i32
            };
            let p = sigmoid_q12(*l as i32 + *u as i32 + *v as i32 + extra);
            let bit = next(i, shift, p);
            // Probabilities are strictly between 0 and 4096. Only a zero
            // bit has a negative gradient, so fold its rounding correction
            // into the bit coefficient without a sign test.
            let step = ((i32::from(bit) * 4097 + 63 - p as i32) >> 7) as i16;
            if LAG == 2 {
                bias[prefix] = (bias[prefix] + step / 2).clamp(-2048, 2048);
                *l = (*l + step / 2).clamp(-1536, 1536);
                *u = (*u + step).clamp(-1536, 1536);
                *v = (*v + step).clamp(-1536, 1536);
            } else if LAG == 1 {
                bias[prefix] = (bias[prefix] + step / 2).clamp(-1536, 1536);
                *l = (*l + step).clamp(-1536, 1536);
                *u = (*u + step * 3).clamp(-1536, 1536);
                *v = (*v + step * 2).clamp(-1024, 1024);
            } else {
                *l = (*l + step / 3).clamp(-1536, 1536);
                *u = (*u + step).clamp(-1536, 1536);
                *v = (*v + step / 2).clamp(-1024, 1024);
            }
            if LAG > 2 {
                aligned_slice[lag | prefix] = (extra as i16 + step).clamp(-1536, 1536);
            }
            path = (path << 1) | bit;
        }
        let byte = path;
        hist = ((hist << 8) | byte as u32) & 65535;
        if LAG > 1 {
            let distance = if LAG == 2 { 8 } else { LAG };
            ring[(i + distance) & 15] = byte;
        }
        emit(byte);
    }
}
pub fn encode(x: &[u8]) -> Vec<u8> {
    encode_lag_with::<0>(&mut FastWorkspace::default(), x)
}
#[cfg(test)]
pub fn encode_lag<const LAG: usize>(x: &[u8]) -> Vec<u8> {
    encode_lag_with::<LAG>(&mut FastWorkspace::default(), x)
}
pub fn encode_lag_with<const LAG: usize>(ws: &mut FastWorkspace, x: &[u8]) -> Vec<u8> {
    let mut enc = RangeEncoder::new(x.len());
    process::<LAG>(
        ws,
        x.len(),
        |i, s, p| {
            let b = (x[i] >> s) & 1;
            enc.encode_bit(b, p);
            b
        },
        |_| {},
    );
    enc.finish()
}
pub fn decode(x: &[u8], n: usize) -> Vec<u8> {
    decode_lag_with::<0>(&mut FastWorkspace::default(), x, n)
}
#[cfg(test)]
pub fn decode_lag<const LAG: usize>(x: &[u8], n: usize) -> Vec<u8> {
    decode_lag_with::<LAG>(&mut FastWorkspace::default(), x, n)
}
pub fn decode_lag_with<const LAG: usize>(ws: &mut FastWorkspace, x: &[u8], n: usize) -> Vec<u8> {
    let mut dec = RangeDecoder::new(x);
    let mut out = Vec::with_capacity(n);
    process::<LAG>(ws, n, |_, _, p| dec.decode_bit(p), |b| out.push(b));
    out
}
#[test]
fn roundtrip() {
    let x: Vec<_> = (0..100003u32)
        .map(|i| (i.wrapping_mul(0x71234567) >> 13) as u8)
        .collect();
    assert_eq!(decode(&encode(&x), x.len()), x);
}

#[test]
fn legacy_012_streams() {
    use sha2::{Digest, Sha256};
    let data: Vec<_> = (0..32769u32)
        .map(|i| ((i.wrapping_mul(1234567) >> (i % 13)) ^ (i / 32)) as u8)
        .collect();
    fn check<const LAG: usize>(data: &[u8], expected: &str) {
        let packed = encode_lag::<LAG>(data);
        assert_eq!(format!("{:x}", Sha256::digest(&packed)), expected);
        assert_eq!(decode_lag::<LAG>(&packed, data.len()), data);
    }
    // Reference digests produced by the 0.12 source distribution.
    check::<0>(
        &data,
        "5df68286cd481420e64a2171a693c8021e06406205e603cb0053a48d12a886b3",
    );
    check::<1>(
        &data,
        "72e11f988a4df51ab735fbc465e22bc765223b674d2a1f22c333713e757a2a1b",
    );
    check::<4>(
        &data,
        "7e0af72687f30bb29d9634bee38e96f39ddfb11389c70f4c92f5fc4d12fca993",
    );
    check::<8>(
        &data,
        "96a1afefbd5396919bf4d23eed89017a01c96ef5f5cf44d323d737f8fdf7152f",
    );
    check::<16>(
        &data,
        "a95b64951c159b77c3cdcc5fa606b4124c30b6dde3bd644282b7950db2fc57a6",
    );
}
