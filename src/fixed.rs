//! 100% integer, bit-exact deterministic fixed-point math.
//! Zero floating-point (`f32` / `f64`) anywhere in this module.

/// Probability scale: 12-bit probabilities in `[1, 4095]` representing `p / 4096`.
pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: i32 = 1 << PROB_BITS; // 4096

/// Logit fixed-point scale: Q8 (`256` = 1.0).
pub const LOGIT_BITS: u32 = 8;
pub const LOGIT_SCALE: i32 = 1 << LOGIT_BITS; // 256

/// Maximum magnitude for Q8 logits in the sigmoid LUT: `[-8.0, +8.0]` => `[-2048, +2048]`.
pub const SIGMOID_MAX_X: i32 = 8 * LOGIT_SCALE; // 2048
const SIGMOID_LUT_LEN: usize = (SIGMOID_MAX_X as usize) + 1; // 2049 entries for x in [0, 2048]

/// Compile-time pure-integer `exp(-x)` in Q24 for `x` in Q24 (`0 <= x <= 8 * 2^24`).
/// Uses range reduction `exp(-x) = (exp(-x / 32))^32` and a 10-term alternating Taylor series.
const fn exp_neg_q24(x_q24: u64) -> u64 {
    const ONE: i128 = 1 << 24;
    let u = (x_q24 >> 5) as i128; // x / 32 <= 0.25 in Q24

    // Taylor: sum_{k=0..=10} (-u)^k / k!
    let mut sum: i128 = ONE;
    let mut term: i128 = ONE;
    let mut k: i128 = 1;
    while k <= 10 {
        term = -(term * u) / (k * ONE);
        sum += term;
        k += 1;
    }

    // Square 5 times: (exp(-x/32))^32 = exp(-x)
    let mut val = if sum < 0 { 0 } else { sum as u128 };
    let mut i = 0;
    while i < 5 {
        val = (val * val + (1u128 << 23)) >> 24;
        i += 1;
    }
    val as u64
}

/// Build the compile-time deterministic sigmoid LUT for `x_q8 in 0..=2048`.
/// Output is `round(4096 / (1 + exp(-x)))` clamped to `[2048, 4095]`.
const fn build_sigmoid_lut() -> [u16; SIGMOID_LUT_LEN] {
    let mut lut = [2048u16; SIGMOID_LUT_LEN];
    let mut i = 0usize;
    while i < SIGMOID_LUT_LEN {
        // x_q8 = i, convert to Q24 by shifting left by 16
        let x_q24 = (i as u64) << 16;
        let e_neg_x = exp_neg_q24(x_q24); // in Q24
        let denom = (1u64 << 24) + e_neg_x; // (1 + exp(-x)) in Q24
                                            // p = round(4096 * 2^24 / denom)
        let num = (4096u128 << 24) + (denom as u128 / 2);
        let mut p = (num / (denom as u128)) as u16;
        if p < 2048 {
            p = 2048;
        }
        if p > 4095 {
            p = 4095;
        }
        lut[i] = p;
        i += 1;
    }
    lut
}

// Mirror the original positive half once at compile time. Both signs then
// use the same saturating lookup in every bit of every neural profile.
const MID: usize = SIGMOID_MAX_X as usize;
static SIGNED_SIGMOID: [u16; 2 * MID + 1] = {
    let half = build_sigmoid_lut();
    let mut table = [0; 2 * MID + 1];
    let mut i = 0;
    while i <= MID {
        table[MID - i] = 4096 - half[i];
        table[MID + i] = half[i];
        i += 1;
    }
    table
};

/// Build the compile-time inverse sigmoid (stretch / logit) LUT for `p in 0..=4096`.
/// Maps `p in [1, 4095]` to `x_q8 in [-2048, +2048]` such that `sigmoid_q12(x_q8) ~= p`.
const fn build_stretch_lut() -> [i16; 4097] {
    let mut lut = [0i16; 4097];
    let sig = build_sigmoid_lut();
    let mut p = 1usize;
    while p <= 2047 {
        // p < 2048 => negative logit, symmetric with 4096 - p
        let target = (4096 - p) as u16;
        // Binary search in sig[0..=2048]
        let mut lo = 0usize;
        let mut hi = SIGMOID_MAX_X as usize;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if sig[mid] < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lut[p] = -(lo as i16);
        lut[4096 - p] = lo as i16;
        p += 1;
    }
    lut[0] = -(SIGMOID_MAX_X as i16);
    lut[2048] = 0;
    lut[4096] = SIGMOID_MAX_X as i16;
    lut
}

static STRETCH_LUT: [i16; 4097] = build_stretch_lut();

/// Deterministic integer sigmoid: `x_q8` (Q8 fixed-point) -> `p` in `1..=4095` (Q12).
#[inline(always)]
pub fn sigmoid_q12(x_q8: i32) -> u32 {
    let index = x_q8.clamp(-SIGMOID_MAX_X, SIGMOID_MAX_X) + SIGMOID_MAX_X;
    SIGNED_SIGMOID[index as usize] as u32
}

/// Deterministic integer `tanh`: `x_q8` (Q8) -> `y_q12` in `[-4094, +4094]` (Q12).
/// Uses identity `tanh(x) = 2 * sigmoid(2x) - 1`.
#[inline(always)]
pub fn tanh_q12(x_q8: i32) -> i32 {
    let s = sigmoid_q12(x_q8.saturating_mul(2)) as i32;
    (s << 1) - PROB_SCALE
}

/// Deterministic integer logit (`stretch`): `p` in `1..=4095` -> `x_q8` in `[-2048, +2048]`.
#[inline(always)]
pub fn stretch_q8(p_q12: u32) -> i32 {
    let idx = p_q12.clamp(1, 4095) as usize;
    STRETCH_LUT[idx] as i32
}

/// Clamp `v` to `[lo, hi]`.
#[inline(always)]
pub fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_properties() {
        assert_eq!(sigmoid_q12(0), 2048);
        assert_eq!(sigmoid_q12(10000), 4095);
        assert_eq!(sigmoid_q12(-10000), 1);
        // Symmetry: sigmoid(x) + sigmoid(-x) == 4096
        for x in 0..=2048 {
            assert_eq!(sigmoid_q12(x) + sigmoid_q12(-x), 4096);
        }
        // Monotonicity
        let mut prev = 0;
        for x in -2048..=2048 {
            let cur = sigmoid_q12(x);
            assert!(cur >= prev);
            prev = cur;
        }
        // sigmoid(1.0) = 4096 / (1 + e^-1) ~= 2994.4
        let s1 = sigmoid_q12(256);
        assert!((2993..=2996).contains(&s1), "sigmoid(1.0)={s1}");
    }

    #[test]
    fn tanh_and_stretch_properties() {
        assert_eq!(tanh_q12(0), 0);
        assert!(tanh_q12(256) > 3100 && tanh_q12(256) < 3130); // 4096 * 0.76159 = 3119
        assert_eq!(tanh_q12(-256), -tanh_q12(256));
        assert_eq!(stretch_q8(2048), 0);
        assert_eq!(stretch_q8(1000), -stretch_q8(3096));
    }
}

#[test]
fn signed_matches_legacy() {
    let half = build_sigmoid_lut();
    for x in (-32768i32..=32767).chain([i32::MIN, i32::MAX]) {
        let v = half[(x.unsigned_abs() as usize).min(MID)] as u32;
        assert_eq!(sigmoid_q12(x), if x < 0 { (4096 - v).max(1) } else { v });
    }
}
