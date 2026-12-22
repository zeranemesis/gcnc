//! Sparse online logistic predictor for 3DS blocks with a periodic header
//! and 14 packed four-bit values per eight bytes. No audio decoding occurs.
//! The phase is explicit, so detection never runs on the decoder.
use crate::{
    coder::{RangeDecoder, RangeEncoder},
    fixed::sigmoid_q12,
};

pub fn phase(x: &[u8]) -> Option<u8> {
    if x.len() < 4096 {
        return None;
    }
    let mut freq = [[0u16; 256]; 8];
    let mut high = 0;
    let mut extreme = 0;
    for (i, &b) in x[..2048].iter().enumerate() {
        freq[i & 7][b as usize] += 1;
        high += usize::from(b >= 128);
        extreme += usize::from(b == 0 || b == 255);
    }
    if high <= 500 || extreme >= 120 {
        return None;
    }
    let (score, idx) = freq
        .iter()
        .enumerate()
        .map(|(i, f)| (f.iter().map(|&v| u32::from(v).pow(2)).sum::<u32>(), i))
        .max()?;
    let invalid: u16 = freq[idx]
        .iter()
        .enumerate()
        .filter(|(b, _)| *b >= 128 || b % 16 > 12)
        .map(|(_, n)| *n)
        .sum();
    (score > 1600 && invalid < 15).then_some(idx as u8)
}

#[inline(always)]
pub(crate) fn symbol<const BITS: usize>(
    base: &mut [i16],
    context: &mut [i16],
    mut next: impl FnMut(u32, usize) -> u8,
) -> u8 {
    let mut path = 1u8;
    for shift in (0..BITS).rev() {
        let a = &mut base[path as usize];
        let b = &mut context[path as usize];
        let p = sigmoid_q12(i32::from(*a + *b));
        let bit = next(p, shift);
        let step = ((i32::from(bit) * 4097 + 63 - p as i32) >> 7) as i16;
        let delta = if BITS == 4 { step / 4 } else { step };
        *a = (*a + delta).clamp(-2048, 2048);
        *b = (*b + delta).clamp(-1536, 1536);
        path = (path << 1) | bit;
    }
    path & (u8::MAX >> (8 - BITS))
}
#[derive(Default)]
pub struct DspWorkspace {
    transitions: Vec<[i16; 256]>,
    dirty: [u64; 4],
}

impl DspWorkspace {
    fn reset(&mut self) {
        if self.transitions.len() != 256 {
            self.transitions.resize(256, [0i16; 256]);
            self.dirty = [0; 4];
            return;
        }
        for (w_idx, bits) in self.dirty.iter_mut().enumerate() {
            let mut m = *bits;
            *bits = 0;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                self.transitions[(w_idx << 6) | tz] = [0i16; 256];
                m &= m - 1;
            }
        }
    }
}

#[inline]
fn process(
    ws: &mut DspWorkspace,
    n: usize,
    phase: u8,
    mut bit: impl FnMut(usize, u32, usize) -> u8,
    mut emit: impl FnMut(u8),
) {
    ws.reset();
    let mut header = [0i16; 256];
    let transitions: &mut [[i16; 256]; 256] = (&mut ws.transitions[..256]).try_into().unwrap();
    let dirty = &mut ws.dirty;
    let mut shared = [0i16; 16];
    let mut pair = [[0i16; 16]; 16];
    let mut previous = 0usize;
    let mut last_header = 0usize;
    for i in 0..n {
        let byte = if i & 7 == phase as usize {
            dirty[last_header >> 6] |= 1u64 << (last_header & 63);
            let h = symbol::<8>(&mut header, &mut transitions[last_header], |p, s| {
                bit(i, p, s)
            });
            last_header = h as usize;
            h
        } else {
            let hi = symbol::<4>(&mut shared, &mut pair[previous], |p, s| bit(i, p, s + 4));
            let lo = symbol::<4>(&mut shared, &mut pair[hi as usize], |p, s| bit(i, p, s));
            hi << 4 | lo
        };
        previous = (byte & 15) as usize;
        emit(byte);
    }
}
#[cfg(test)]
pub fn encode(x: &[u8], phase: u8) -> Vec<u8> {
    encode_with(&mut DspWorkspace::default(), x, phase)
}
pub fn encode_with(ws: &mut DspWorkspace, x: &[u8], phase: u8) -> Vec<u8> {
    let mut coder = RangeEncoder::new(x.len());
    process(
        ws,
        x.len(),
        phase,
        |i, p, s| {
            let bit = (x[i] >> s) & 1;
            coder.encode_bit(bit, p);
            bit
        },
        |_| {},
    );
    let mut out = vec![6, phase];
    out.extend(coder.finish());
    out
}
#[cfg(test)]
pub fn decode(bytes: &[u8], n: usize) -> Result<Vec<u8>, String> {
    decode_with(&mut DspWorkspace::default(), bytes, n)
}
pub fn decode_with(ws: &mut DspWorkspace, bytes: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if bytes.len() < 5 || bytes[0] > 7 || n < 4096 || n > crate::mix::LIMIT {
        return Err("invalid 3DS record".into());
    }
    let mut coder = RangeDecoder::new(&bytes[1..]);
    let mut out = Vec::with_capacity(n);
    process(
        ws,
        n,
        bytes[0],
        |_, p, _| coder.decode_bit(p),
        |b| out.push(b),
    );
    Ok(out)
}
#[test]
fn phases_and_tails() {
    for phase in 0..8u8 {
        let mut x: Vec<_> = (0..8192 + phase as usize)
            .map(|i| (i.wrapping_mul(97) ^ (i >> 3)) as u8)
            .collect();
        for b in x.iter_mut().skip(phase as usize).step_by(8) {
            *b = 0x29;
        }
        assert_eq!(self::phase(&x), Some(phase));
        let y = encode(&x, phase);
        assert_eq!(decode(&y[1..], x.len()).unwrap(), x);
    }
    assert!(decode(&[8; 5], 4096).is_err());
    assert!(decode(&[0; 4], 4096).is_err());
    assert_eq!(phase(&[0; 4096]), None);
}
