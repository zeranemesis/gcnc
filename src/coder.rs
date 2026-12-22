//! From-scratch deterministic binary carryless range coder.
//! Operates strictly on 32-bit unsigned integers with 12-bit probabilities `p in [1, 4095]`.

const TOP: u32 = 1 << 24;
const BOTTOM: u32 = 1 << 16;

/// Binary range encoder.
pub struct RangeEncoder {
    low: u32,
    range: u32,
    out: Vec<u8>,
}

impl RangeEncoder {
    pub fn new(capacity_hint: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            out: Vec::with_capacity(capacity_hint),
        }
    }

    /// Encode a single bit (`0` or `1`) given `prob_one` in `1..=4095` representing `P(bit == 1) = prob_one / 4096`.
    #[inline(always)]
    pub fn encode_bit(&mut self, bit: u8, prob_one: u32) {
        debug_assert!((1..=4095).contains(&prob_one));
        let bound = (self.range >> 12) * prob_one;
        let offset = if bit == 0 { bound } else { 0 };
        self.low = self.low.wrapping_add(offset);
        self.range = if bit == 0 { self.range - bound } else { bound };

        while (self.low ^ self.low.wrapping_add(self.range)) < TOP
            || (self.range < BOTTOM && {
                self.range = self.low.wrapping_neg() & (BOTTOM - 1);
                true
            })
        {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
            self.range <<= 8;
        }
    }

    /// Current compressed byte length emitted so far (for fast early-bailout on random blobs).
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.out.len()
    }

    /// Finalize encoding and return the compressed byte buffer.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

/// Binary range decoder.
pub struct RangeDecoder<'a> {
    low: u32,
    range: u32,
    code: u32,
    data: &'a [u8],
    pos: usize,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            low: 0,
            range: u32::MAX,
            code: 0,
            data,
            pos: 0,
        };
        for _ in 0..4 {
            dec.code = (dec.code << 8) | (dec.read_byte() as u32);
        }
        dec
    }

    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    /// Decode a single bit (`0` or `1`) given `prob_one` in `1..=4095`.
    #[inline(always)]
    pub fn decode_bit(&mut self, prob_one: u32) -> u8 {
        debug_assert!((1..=4095).contains(&prob_one));
        let bound = (self.range >> 12) * prob_one;
        let diff = self.code.wrapping_sub(self.low);
        let bit = u8::from(diff < bound);
        let offset = if bit == 0 { bound } else { 0 };
        self.low = self.low.wrapping_add(offset);
        self.range = if bit == 0 { self.range - bound } else { bound };

        while (self.low ^ self.low.wrapping_add(self.range)) < TOP
            || (self.range < BOTTOM && {
                self.range = self.low.wrapping_neg() & (BOTTOM - 1);
                true
            })
        {
            self.code = (self.code << 8) | (self.read_byte() as u32);
            self.low <<= 8;
            self.range <<= 8;
        }
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_adversarial_probabilities() {
        // Deterministic LCG for pseudo-random bits and extreme probabilities
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let n = 100_000;
        let mut bits = Vec::with_capacity(n);
        let mut probs = Vec::with_capacity(n);

        for i in 0..n {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bit = ((seed >> 63) & 1) as u8;
            let p = match i % 7 {
                0 => 1,
                1 => 4095,
                2 => 2,
                3 => 4094,
                4 => 2048,
                _ => (((seed >> 32) % 4095) + 1) as u32,
            };
            bits.push(bit);
            probs.push(p);
        }

        let mut enc = RangeEncoder::new(n / 8);
        for (&b, &p) in bits.iter().zip(probs.iter()) {
            enc.encode_bit(b, p);
        }
        let encoded = enc.finish();

        let mut dec = RangeDecoder::new(&encoded);
        for (i, (&expected, &p)) in bits.iter().zip(probs.iter()).enumerate() {
            let got = dec.decode_bit(p);
            assert_eq!(got, expected, "mismatch at bit {i}");
        }
    }
}
