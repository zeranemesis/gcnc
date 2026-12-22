//! Byte prediction for GCA2. A logistic gate estimates whether the last
//! successor of a two-byte context will repeat. Only misses use eight
//! more range decisions. All updates are reproduced by the decoder.
use crate::{
    coder::{RangeDecoder, RangeEncoder},
    fixed::sigmoid_q12,
};

#[derive(Default)]
pub struct PredictWorkspace {
    table: Vec<u16>,
    dirty: [u64; 4],
    full_dirty: bool,
}

impl PredictWorkspace {
    fn reset(&mut self) {
        if self.table.len() != 65536 {
            self.table.resize(65536, 0);
            self.dirty = [0; 4];
            self.full_dirty = false;
            return;
        }
        if self.full_dirty {
            self.table.fill(0);
            self.full_dirty = false;
            self.dirty = [0; 4];
            return;
        }
        for (w_idx, bits) in self.dirty.iter_mut().enumerate() {
            let mut m = *bits;
            *bits = 0;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let start = ((w_idx << 6) | tz) << 8;
                self.table[start..start + 256].fill(0);
                m &= m - 1;
            }
        }
    }
}

fn process(
    ws: &mut PredictWorkspace,
    n: usize,
    next: impl FnMut(usize, u32, u8, u8) -> u8,
    emit: impl FnMut(u8),
) {
    ws.reset();
    if n <= 4096 {
        process_inner::<true>(ws, n, next, emit);
    } else {
        ws.full_dirty = true;
        process_inner::<false>(ws, n, next, emit);
    }
}

fn process_inner<const TRACK: bool>(
    ws: &mut PredictWorkspace,
    n: usize,
    mut next: impl FnMut(usize, u32, u8, u8) -> u8,
    mut emit: impl FnMut(u8),
) {
    let table: &mut [u16; 65536] = (&mut ws.table[..65536]).try_into().unwrap();
    let dirty = &mut ws.dirty;
    let mut rate = [0i32; 256];
    let mut by_byte = [0i32; 256];
    let mut by_run = [0i32; 16];
    let mut literal = [0i32; 1024];
    let mut key = 0usize;
    let mut run = 0usize;
    for i in 0..n {
        let v = table[key];
        let guess = v as u8;
        let strength = (v >> 8) as usize;
        let a = key & 255;
        let p = sigmoid_q12(rate[strength] + by_byte[a] + by_run[run]);
        let hit = next(i, p, guess, 8);
        let error = hit as i32 * 4096 - p as i32;
        rate[strength] = (rate[strength] + error / 32).clamp(-2048, 2048);
        by_byte[a] = (by_byte[a] + error / 64).clamp(-1024, 1024);
        by_run[run] = (by_run[run] + error / 64).clamp(-1024, 1024);
        let byte = if hit == 1 {
            guess
        } else {
            let mut prefix = 1usize;
            for shift in (0..8).rev() {
                let w = &mut literal[(i & 3) * 256 + prefix];
                let prob = sigmoid_q12(*w);
                let bit = next(i, prob, 0, shift);
                *w = (*w + (bit as i32 * 4096 - prob as i32) / 48).clamp(-2048, 2048);
                prefix = prefix * 2 + bit as usize;
            }
            prefix as u8
        };
        run = if hit != 0 { (run + 1).min(15) } else { 0 };
        if TRACK {
            let row = key >> 8;
            dirty[row >> 6] |= 1u64 << (row & 63);
        }
        table[key] = byte as u16
            | if hit != 0 {
                ((strength + 1).min(255) as u16) << 8
            } else {
                0
            };
        key = (a << 8) | byte as usize;
        emit(byte);
    }
}
pub fn encode(x: &[u8]) -> Vec<u8> {
    encode_with(&mut PredictWorkspace::default(), x)
}
pub fn encode_with(ws: &mut PredictWorkspace, x: &[u8]) -> Vec<u8> {
    let mut enc = RangeEncoder::new(x.len());
    process(
        ws,
        x.len(),
        |i, p, b, s| {
            let v = if s == 8 {
                u8::from(x[i] == b)
            } else {
                (x[i] >> s) & 1
            };
            enc.encode_bit(v, p);
            v
        },
        |_| {},
    );
    enc.finish()
}
#[cfg(test)]
pub fn decode(x: &[u8], n: usize) -> Vec<u8> {
    decode_with(&mut PredictWorkspace::default(), x, n)
}
pub fn decode_with(ws: &mut PredictWorkspace, x: &[u8], n: usize) -> Vec<u8> {
    let mut dec = RangeDecoder::new(x);
    let mut out = Vec::with_capacity(n);
    process(ws, n, |_, p, _, _| dec.decode_bit(p), |b| out.push(b));
    out
}
#[test]
fn byte_round_trip() {
    for x in [
        vec![0; 65537],
        (0..200003u32)
            .map(|i| (i.wrapping_mul(901273) >> 13) as u8)
            .collect(),
    ] {
        assert_eq!(decode(&encode(&x), x.len()), x);
    }
}
