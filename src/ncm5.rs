//! Pure-integer online neural context mixing, fifth generation (`NCM` v5, Record 21/22).
//!
//! No floating point and no static trained weights. One generic routine drives both directions, so the
//! encoder and the decoder cannot drift apart, and the same source is compiled twice on x86_64
//! (AVX2 and baseline), so every target computes identical integers.
//!
//! Differences from v4:
//! 1. 16-bit probabilities from the state maps to the 64-bit binary arithmetic coder.
//! 2. Hashed context rows carry an 8-bit check and a two-way replacement policy.
//! 3. Bit histories discount stale evidence, so they follow local statistics.
//! 4. Each history feeds two mixer inputs (logit and centred probability) through 16-lane `i16` dot products.
//! 5. The match gate is itself mixed from several contexts, and is skipped when a hit is unlikely.
//! 6. All tables scale with the block length, which removes the reset cost on small blocks.

use crate::model::simd_enabled;

/// Mixer inputs with a logit: `H` hashed contexts plus two direct ones.
const M: usize = H + 2;
/// Hashed context models.
const H: usize = 6;
/// Mixer lanes.
const N: usize = 16;

// ---------------------------------------------------------------------------------------------
// Fixed-point tables
// ---------------------------------------------------------------------------------------------

/// Logit clamp in Q8 (11.996 ~= probability 1 - 2^-17).
const LIM: i32 = 2047 + 1024;

const fn exp_neg_q32(x_q32: u64) -> u64 {
    const ONE: i128 = 1 << 32;
    let u = (x_q32 >> 6) as i128;
    let mut sum: i128 = ONE;
    let mut term: i128 = ONE;
    let mut k: i128 = 1;
    while k <= 12 {
        term = -(term * u) / (k * ONE);
        sum += term;
        k += 1;
    }
    let mut v = sum as u128;
    let mut i = 0;
    while i < 6 {
        v = (v * v + (1 << 31)) >> 32;
        i += 1;
    }
    v as u64
}

/// `65536 / (1 + exp(-x))` for `x` in Q8, index `x + LIM`.
static SQUASH: [u16; 2 * LIM as usize + 1] = {
    let mut t = [0u16; 2 * LIM as usize + 1];
    let mut i = 0usize;
    while i <= LIM as usize {
        let e = exp_neg_q32((i as u64) << 24);
        let d = (1u128 << 32) + e as u128;
        let mut p = (((65536u128) << 32) + d / 2) / d;
        if p > 65535 {
            p = 65535;
        }
        t[LIM as usize + i] = p as u16;
        t[LIM as usize - i] = (65536 - p) as u16;
        i += 1;
    }
    t
};

/// Inverse of `SQUASH` on 12-bit probabilities (centre of each bucket).
static STRETCH: [i16; 4096] = {
    let mut t = [0i16; 4096];
    let mut x = 0usize;
    let mut i = 0usize;
    while i < 4096 {
        let target = (i as u32) * 16 + 8;
        while x < 2 * LIM as usize && (SQUASH[x] as u32) < target {
            x += 1;
        }
        t[i] = (x as i32 - LIM) as i16;
        i += 1;
    }
    t
};

#[inline(always)]
fn squash(x: i32) -> u32 {
    SQUASH[(x.clamp(-LIM, LIM) + LIM) as usize] as u32
}
#[inline(always)]
fn stretch(p16: u32) -> i32 {
    STRETCH[(p16 >> 4) as usize & 4095] as i32
}

// ---------------------------------------------------------------------------------------------
// Bit histories: (n1 << 4 | n0) with discounting of the opposite count
// ---------------------------------------------------------------------------------------------

const fn discount(n: usize) -> usize {
    // Keep weak evidence, quickly forget strong contradicted evidence.
    const D: [usize; 16] = [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7];
    D[n]
}
static NEXT: [[u8; 2]; 256] = {
    let mut t = [[0u8; 2]; 256];
    let mut s = 0usize;
    while s < 256 {
        let (n0, n1) = (s & 15, s >> 4);
        let up0 = if n0 < 15 { n0 + 1 } else { 15 };
        let up1 = if n1 < 15 { n1 + 1 } else { 15 };
        t[s][0] = ((discount(n1) << 4) | up0) as u8;
        t[s][1] = ((up1 << 4) | discount(n0)) as u8;
        s += 1;
    }
    t
};
static INIT_MAP: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut s = 0usize;
    while s < 256 {
        let (n0, n1) = ((s & 15) as u64, (s >> 4) as u64);
        // (n1 + 0.4) / (n0 + n1 + 0.8) in 22 bits, count 0 in the low 10 bits
        let p = ((n1 * 10 + 4) << 16) / ((n0 + n1) * 10 + 8);
        t[s] = p as u16;
        s += 1;
    }
    t
};
static RECIP: [u32; 1024] = {
    let mut t = [0u32; 1024];
    let mut i = 0usize;
    while i < 1024 {
        t[i] = 65536 / (i as u32 + 2);
        i += 1;
    }
    t
};

/// Adaptive probability in 22 bits plus a 10-bit hit count.
#[inline(always)]
fn adapt(e: &mut u32, bit: u32, limit: u32) {
    let v = *e;
    let c = v & 1023;
    let p = (v >> 10) as i32;
    let t = ((bit << 22) as i32) - (bit as i32);
    let d = (((t - p) >> 3) as i64 * RECIP[c as usize] as i64) >> 13;
    let np = (p as i64 + d) as u32;
    *e = (np << 10) | (c + u32::from(c < limit));
}

// ---------------------------------------------------------------------------------------------
// Mixer
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
#[repr(align(32))]
struct Lanes([i16; N]);

/// Sixteen `i16` lanes, with identical integer results on every implementation.
trait Simd {
    type V: Copy;
    fn make(a: [i16; 8], b: [i16; 8]) -> Self::V;
    fn dot(w: &Lanes, x: Self::V) -> i32;
    fn train(w: &mut Lanes, x: Self::V, err: i32);
    /// Move eight 16-bit probabilities toward `bit` by `rate / 65536` of the distance.
    fn nudge(p: [u16; 8], bit: u32, rate: [u16; 8]) -> [u16; 8];
}

struct Plain;
impl Simd for Plain {
    type V = Lanes;
    #[inline(always)]
    fn make(a: [i16; 8], b: [i16; 8]) -> Lanes {
        let mut x = Lanes([0; N]);
        x.0[..8].copy_from_slice(&a);
        x.0[8..].copy_from_slice(&b);
        x
    }
    #[inline(always)]
    fn dot(w: &Lanes, x: Lanes) -> i32 {
        let mut s = 0i32;
        for i in 0..N {
            s = s.wrapping_add(w.0[i] as i32 * x.0[i] as i32);
        }
        s
    }
    #[inline(always)]
    fn train(w: &mut Lanes, x: Lanes, err: i32) {
        let e = err.clamp(-32767, 32767);
        for i in 0..N {
            let g = (((x.0[i] as i32 * e) >> 14) + 1) >> 1;
            w.0[i] = w.0[i].saturating_add(g as i16);
        }
    }
    #[inline(always)]
    fn nudge(p: [u16; 8], bit: u32, rate: [u16; 8]) -> [u16; 8] {
        let m = if bit != 0 { 0xFFFFu16 } else { 0 };
        std::array::from_fn(|i| {
            let q = p[i] ^ m;
            (q - ((q as u32 * rate[i] as u32) >> 16) as u16) ^ m
        })
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2;
#[cfg(target_arch = "x86_64")]
impl Simd for Avx2 {
    type V = std::arch::x86_64::__m256i;
    #[inline(always)]
    fn make(a: [i16; 8], b: [i16; 8]) -> Self::V {
        use std::arch::x86_64::*;
        // SAFETY: this type is only used below `run_avx2`, after feature detection.
        unsafe {
            _mm256_setr_epi16(
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            )
        }
    }
    #[inline(always)]
    fn dot(w: &Lanes, x: Self::V) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: as above, and `Lanes` is 32-byte aligned.
        unsafe {
            let p = _mm256_madd_epi16(_mm256_load_si256(w.0.as_ptr() as *const __m256i), x);
            let s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
            _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
        }
    }
    #[inline(always)]
    fn train(w: &mut Lanes, x: Self::V, err: i32) {
        use std::arch::x86_64::*;
        // SAFETY: as above.
        unsafe {
            let e = _mm256_set1_epi16(err.clamp(-32767, 32767) as i16);
            let at = w.0.as_mut_ptr() as *mut __m256i;
            _mm256_store_si256(at, _mm256_adds_epi16(_mm256_load_si256(at), _mm256_mulhrs_epi16(x, e)));
        }
    }
    #[inline(always)]
    fn nudge(p: [u16; 8], bit: u32, rate: [u16; 8]) -> [u16; 8] {
        use std::arch::x86_64::*;
        // SAFETY: as above; both array types are 16 bytes.
        unsafe {
            let m = _mm_set1_epi16((bit as i16).wrapping_neg());
            let q = _mm_xor_si128(
                _mm_setr_epi16(p[0] as i16, p[1] as i16, p[2] as i16, p[3] as i16, p[4] as i16, p[5] as i16, p[6] as i16, p[7] as i16),
                m,
            );
            let r = _mm_xor_si128(_mm_sub_epi16(q, _mm_mulhi_epu16(q, std::mem::transmute(rate))), m);
            std::mem::transmute(r)
        }
    }
}

#[cfg(target_arch = "aarch64")]
struct Neon;
#[cfg(target_arch = "aarch64")]
impl Simd for Neon {
    type V = std::arch::aarch64::int16x8x2_t;
    #[inline(always)]
    fn make(a: [i16; 8], b: [i16; 8]) -> Self::V {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64 and both arrays hold eight lanes.
        unsafe { int16x8x2_t(vld1q_s16(a.as_ptr()), vld1q_s16(b.as_ptr())) }
    }
    #[inline(always)]
    fn dot(w: &Lanes, x: Self::V) -> i32 {
        use std::arch::aarch64::*;
        // SAFETY: as above, `Lanes` holds sixteen lanes.
        unsafe {
            let (a, b) = (vld1q_s16(w.0.as_ptr()), vld1q_s16(w.0.as_ptr().add(8)));
            let s = vmull_s16(vget_low_s16(a), vget_low_s16(x.0));
            let s = vmlal_high_s16(s, a, x.0);
            let s = vmlal_s16(s, vget_low_s16(b), vget_low_s16(x.1));
            vaddvq_s32(vmlal_high_s16(s, b, x.1))
        }
    }
    #[inline(always)]
    fn train(w: &mut Lanes, x: Self::V, err: i32) {
        use std::arch::aarch64::*;
        // SAFETY: as above. `vqrdmulh` rounds exactly like the scalar `((a * b >> 14) + 1) >> 1`.
        unsafe {
            let e = vdupq_n_s16(err.clamp(-32767, 32767) as i16);
            let p = w.0.as_mut_ptr();
            vst1q_s16(p, vqaddq_s16(vld1q_s16(p), vqrdmulhq_s16(x.0, e)));
            let p = p.add(8);
            vst1q_s16(p, vqaddq_s16(vld1q_s16(p), vqrdmulhq_s16(x.1, e)));
        }
    }
    #[inline(always)]
    fn nudge(p: [u16; 8], bit: u32, rate: [u16; 8]) -> [u16; 8] {
        Plain::nudge(p, bit, rate)
    }
}

// ---------------------------------------------------------------------------------------------
// 64-bit carryless arithmetic coder
// ---------------------------------------------------------------------------------------------

trait Io {
    const ENC: bool;
    /// Code one bit with `P(1) = p / 65536`, `p` in `1..=65535`.
    fn bit(&mut self, bit: u32, p: u32) -> u32;
    fn len(&self) -> usize;
}

struct Enc {
    lo: u64,
    hi: u64,
    out: Vec<u8>,
}
impl Io for Enc {
    const ENC: bool = true;
    #[inline(always)]
    fn bit(&mut self, bit: u32, p: u32) -> u32 {
        let mid = self.lo + ((self.hi - self.lo) >> 16) * p as u64;
        if bit != 0 {
            self.hi = mid;
        } else {
            self.lo = mid + 1;
        }
        while (self.lo ^ self.hi) >> 56 == 0 {
            self.out.push((self.hi >> 56) as u8);
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 255;
        }
        bit
    }
    fn len(&self) -> usize {
        self.out.len()
    }
}
impl Enc {
    fn finish(mut self) -> Vec<u8> {
        // The first bytes differ, so `first(lo) + 1` followed by implied zeros lies in the interval.
        self.out.push((self.lo >> 56) as u8 + 1);
        self.out
    }
}

struct Dec<'a> {
    lo: u64,
    hi: u64,
    code: u64,
    src: &'a [u8],
    at: usize,
}
impl<'a> Dec<'a> {
    fn new(src: &'a [u8]) -> Self {
        let mut d = Dec { lo: 0, hi: u64::MAX, code: 0, src, at: 0 };
        for _ in 0..8 {
            d.code = (d.code << 8) | d.next();
        }
        d
    }
    #[inline(always)]
    fn next(&mut self) -> u64 {
        let b = self.src.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        b as u64
    }
}
impl Io for Dec<'_> {
    const ENC: bool = false;
    #[inline(always)]
    fn bit(&mut self, _: u32, p: u32) -> u32 {
        let mid = self.lo + ((self.hi - self.lo) >> 16) * p as u64;
        let bit = u32::from(self.code <= mid);
        if bit != 0 {
            self.hi = mid;
        } else {
            self.lo = mid + 1;
        }
        while (self.lo ^ self.hi) >> 56 == 0 {
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 255;
            self.code = (self.code << 8) | self.next();
        }
        bit
    }
    fn len(&self) -> usize {
        0
    }
}

// ---------------------------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[allow(dead_code)] [u8; 64]);

/// Cache-line aligned byte table whose active size is a power of two.
struct Rows {
    v: Vec<Line>,
}
impl Rows {
    fn ensure(&mut self, lines: usize) {
        if self.v.len() < lines {
            self.v = vec![Line([0; 64]); lines];
        } else {
            self.v[..lines].fill(Line([0; 64]));
        }
    }
    #[inline(always)]
    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `Line` is 64 plain bytes with no padding.
        unsafe { std::slice::from_raw_parts_mut(self.v.as_mut_ptr() as *mut u8, self.v.len() * 64) }
    }
}

/// Record sizes that the stride detector knows; on a tie, the first one wins.
const STRIDES: [usize; 24] = [
    2, 3, 4, 6, 8, 9, 12, 16, 18, 20, 24, 32, 36, 48, 64, 128, 5, 7, 10, 14, 15, 28, 30, 40,
];
const MIX_A: usize = 5 * 16 * 8;
const MIX_B: usize = 256 * 8;
const SSE_BINS: usize = 25;
const SSE_CTX: usize = 1024;

pub struct Ncm5Workspace {
    simd: bool,
    rows: [Rows; H],
    /// Order-1 then order-0 probabilities, indexed by the partial byte.
    direct: Vec<u16>,
    maps: Box<[[u16; 256]; H]>,
    /// Expected-byte maps: (length bucket, bit position, expected bit)
    emap: [u32; 256],
    mix_a: Vec<Lanes>,
    mix_b: Vec<Lanes>,
    sse: Vec<u16>,
    gate: [u32; 256],
    gate_byte: Vec<u32>,
    gate_mix: [[i32; 4]; 8],
    burst: [[u32; 16]; 3],
    scores: [u32; 24],
    stride: usize,
    stride_id: usize,
    long: Vec<[u32; 4]>,
    short: Vec<[u32; 4]>,
    tiny: Vec<u32>,
    /// Probabilities from the pixels around, for `Mode::Tiles`.
    pixels: Vec<u16>,
    /// Sound streams of the block.
    tracks: Vec<crate::tracks::Track>,
    buf: Vec<u8>,
}

impl Default for Ncm5Workspace {
    fn default() -> Self {
        Self::new()
    }
}

/// log2 sizes chosen from the block and history lengths.
struct Dims {
    row: u32,
    hash: u32,
}
fn dims(n: usize, total: usize) -> Dims {
    // Long blocks hold a library of small games and deserve larger tables.
    let most = if n > 2 << 20 { 23 } else { 21 };
    let lg = |x: usize| usize::BITS - x.max(1).leading_zeros();
    Dims {
        row: lg(n).clamp(12, most) - 5, // rows of 16 bytes
        hash: lg(total).clamp(12, most.max(22)) - 5, // buckets of 4
    }
}

const K0: u32 = 0x9E37_79B1;
const K1: u32 = 0x85EB_CA6B;
const K2: u32 = 0xC2B2_AE3D;

/// Start of the order-0 part of `direct`.
const ORDER0: usize = 65536;

/// Hash of one context, distinct per model.
#[inline(always)]
fn mix_ctx(id: u32, a: u32, b: u32) -> u32 {
    let x = a.wrapping_add(id << 26).wrapping_mul(K0) ^ b.wrapping_add(77).wrapping_mul(K2);
    let y = x.wrapping_mul(K1);
    y ^ (y >> 15)
}


/// Locate the 16-byte nibble row for hash `h`: byte 0 is the check, 1..16 the histories.
#[inline(always)]
fn find(t: &mut [u8], mask: usize, h: u32) -> usize {
    let chk = (h >> 24) as u8;
    let i = (h as usize & mask) << 4;
    if t[i] == chk {
        return i;
    }
    let j = i ^ 16;
    if t[j] == chk {
        return j;
    }
    let total = |s: u8| (s & 15) + (s >> 4);
    let r = if total(t[i + 1]) <= total(t[j + 1]) { i } else { j };
    t[r..r + 16].fill(0);
    t[r] = chk;
    r
}

#[inline(always)]
fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
#[inline(always)]
fn rd64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

const POS: u32 = (1 << 23) - 1;

impl Ncm5Workspace {
    pub fn new() -> Self {
        Self {
            simd: simd_enabled(),
            rows: std::array::from_fn(|_| Rows { v: Vec::new() }),
            direct: vec![0; ORDER0 + 256],
            maps: Box::new([INIT_MAP; H]),
            emap: [0; 256],
            mix_a: vec![Lanes([0; N]); MIX_A],
            mix_b: vec![Lanes([0; N]); MIX_B],
            sse: vec![0; SSE_CTX * SSE_BINS],
            gate: [0; 256],
            gate_byte: vec![0; 2048],
            gate_mix: [[0; 4]; 8],
            burst: [[0; 16]; 3],
            scores: [0; 24],
            stride: 4,
            stride_id: 2,
            long: Vec::new(),
            short: Vec::new(),
            tiny: Vec::new(),
            pixels: Vec::new(),
            tracks: Vec::new(),
            buf: Vec::new(),
        }
    }

    fn reset(&mut self, d: &Dims) {
        for r in &mut self.rows {
            r.ensure(1 << (d.row - 2));
        }
        self.direct.fill(32768);
        *self.maps = [INIT_MAP; H];
        for (i, e) in self.emap.iter_mut().enumerate() {
            let p: u32 = if i & 1 == 1 { 3 << 20 } else { 1 << 20 };
            *e = (p << 10) | 4;
        }
        let mut w = Lanes([0; N]);
        for i in 0..M {
            w.0[i] = W0;
        }
        w.0[14] = W0;
        self.mix_a.fill(w);
        self.mix_b.fill(w);
        for c in 0..SSE_CTX {
            for b in 0..SSE_BINS {
                self.sse[c * SSE_BINS + b] = squash((b as i32 - 12) * 256).clamp(32, 65503) as u16;
            }
        }
        for (i, g) in self.gate.iter_mut().enumerate() {
            let p = (2400 + (i as u32 >> 5) * 180 + ((i as u32 >> 2) & 7) * 140).min(4048);
            *g = (p << 20) | 6;
        }
        self.gate_byte.fill((3000 << 20) | 2);
        self.gate_mix = [[22000; 4]; 8];
        for b in &mut self.burst {
            for (i, g) in b.iter_mut().enumerate() {
                *g = ((2400 + (i as u32 >> 1) * 220).min(4000) << 20) | 6;
            }
        }
        self.scores = [0; 24];
        self.stride = 4;
        self.stride_id = 2;
        let sz = 1usize << d.hash;
        for t in [&mut self.long, &mut self.short] {
            if t.len() < sz {
                *t = vec![[0; 4]; sz];
            } else {
                t[..sz].fill([0; 4]);
            }
        }
        self.tiny.resize(1 << 16, 0);
        self.tiny.fill(0);
    }
}

/// Initial mixer weight, 0.305 in Q14.
const W0: i16 = 5000;

#[inline(always)]
fn hash_long(b: &[u8], p: usize) -> u64 {
    // last 7 bytes
    (rd64(b, p - 8) >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}
#[inline(always)]
fn hash_short(b: &[u8], p: usize) -> u32 {
    let h = rd32(b, p - 4).wrapping_mul(K0);
    h ^ (h >> 15)
}
#[inline(always)]
fn push(s: &mut [u32; 4], v: u32) {
    if (s[0] & POS) + 1 == (v & POS) {
        s[0] = v;
    } else {
        *s = [v, s[0], s[1], s[2]];
    }
}

#[inline(always)]
fn common_back(b: &[u8], mut a: usize, mut p: usize, max: usize) -> usize {
    let mut k = 0;
    while k + 8 <= max && a >= 8 {
        let x = rd64(b, a - 8) ^ rd64(b, p - 8);
        if x != 0 {
            return k + (x.leading_zeros() >> 3) as usize;
        }
        a -= 8;
        p -= 8;
        k += 8;
    }
    while k < max && a > 0 && b[a - 1] == b[p - 1] {
        a -= 1;
        p -= 1;
        k += 1;
    }
    k
}

/// Insert position `p` and, when `want`, return the best earlier `(position, length)`.
#[inline(always)]
fn probe(ws: &mut Ncm5Workspace, buf: &[u8], p: usize, sh: u32, want: bool) -> (usize, usize) {
    if p < 8 {
        return (0, 0);
    }
    let mut best = (0usize, 0usize);
    let hl = hash_long(buf, p);
    let il = (hl >> (64 - sh)) as usize;
    let tl = (hl as u32) & !POS;
    let hs = hash_short(buf, p);
    let is = (hs >> (32 - sh)) as usize;
    let ts = hs << 23;
    if want {
        for &c in &ws.long[il] {
            let q = (c & POS) as usize;
            if c & !POS == tl && q != 0 {
                let l = common_back(buf, q, p, 32);
                if l > best.1 && l >= 6 {
                    best = (q, l);
                    if l >= 24 {
                        break;
                    }
                }
            }
        }
        if best.1 < 7 {
            for &c in &ws.short[is] {
                let q = (c & POS) as usize;
                if c & !POS == ts && q != 0 {
                    let l = common_back(buf, q, p, 16);
                    if l > best.1 && l >= 4 {
                        best = (q, l);
                    }
                }
            }
        }
    }
    let it = ((rd32(buf, p - 4) >> 8).wrapping_mul(K1) >> 16) as usize;
    if want && best.1 == 0 {
        let q = ws.tiny[it] as usize;
        if q >= 3 && p - q <= 65536 && buf[q - 3..q] == buf[p - 3..p] {
            best = (q, 3);
        }
    }
    ws.tiny[it] = p as u32;
    push(&mut ws.long[il], tl | p as u32);
    push(&mut ws.short[is], ts | p as u32);
    best
}

#[inline(always)]
fn len_bucket(l: usize) -> usize {
    match l {
        0..=3 => 0,
        4 => 1,
        5 => 2,
        6..=7 => 3,
        8..=11 => 4,
        12..=19 => 5,
        20..=31 => 6,
        _ => 7,
    }
}
#[inline(always)]
fn streak_bucket(s: usize) -> usize {
    ((usize::BITS - s.leading_zeros()) as usize).min(7)
}

// ---------------------------------------------------------------------------------------------
// Sound
// ---------------------------------------------------------------------------------------------

/// What a block holds. Sound replaces the contexts that only help other data, so the speed is
/// the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Plain,
    /// 4-bit IMA ADPCM, one stream of nibbles, high first (the caller swaps them for the DS).
    Ima,
    /// Prediction errors of plain samples.
    Pcm(Layout),
    Voice(Codec),
    /// Streams with known tables, listed in the workspace.
    Dsp,
    /// Cartridges whose pictures lie in bit planes, and sound streams like `Dsp`.
    Tiles(Planes),
}

/// Where the bit planes of an 8x8 tile are. A pixel has one bit in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Planes {
    /// Super Nintendo, Game Boy, PC Engine: two planes in turn, one byte per row; the next two 16 bytes later.
    Pairs,
    /// NES: 8 bytes of a plane, then 8 of the other.
    Apart,
}
impl Planes {
    /// Bits of `picture`.
    const BITS: usize = 15;
    /// Known pixels around bit `7 - bp` of the next byte: `c0` holds the pixels on the left, `b` the bytes at
    /// `back`, with the row above and the other planes of the same pixels.
    #[inline(always)]
    fn picture(self, b: &[u32; 5], c0: u32, bp: u32, rel: usize) -> usize {
        let sh = 7 - bp;
        let one = |v: u32| v >> sh & 1;
        let two = |v: u32| v >> sh & 3;
        let three = |v: u32| v << 1 >> sh & 7;
        let left = c0 & 3;
        let [b1, b2, ..] = *b;
        (match self {
            Self::Pairs => {
                let [_, _, c, d, e] = *b;
                (left | two(b1) << 2 | three(b2) << 4 | one(c) << 7 | two(d) << 8 | two(e) << 10 | (rel as u32 & 1) << 12)
                    as usize
            }
            Self::Apart => {
                let [_, _, c, d, e] = *b;
                (left | three(b1) << 2 | one(b2) << 5 | three(c) << 6 | one(d) << 9 | one(e) << 10 | (rel as u32 & 15) << 11)
                    as usize
            }
        }) & ((1 << Self::BITS) - 1)
    }
    fn back(self) -> [usize; 5] {
        match self {
            Self::Pairs => [1, 2, 15, 16, 17],
            Self::Apart => [1, 2, 8, 9, 16],
        }
    }
}

/// Bytes in the longest ADPCM frame.
const FRAME: usize = 32;
const TAPS: usize = 32;

/// Quantizer steps of IMA ADPCM, growing by about 10% each.
pub(crate) const STEPS: [i32; 89] = {
    let mut t = [0i32; 89];
    // 7 * 1.1^i in Q16.
    let mut v: u64 = 7 << 16;
    let mut i = 0;
    while i < 89 {
        t[i] = (v >> 16) as i32;
        v = v * 11 / 10;
        i += 1;
    }
    t
};

/// Tracks the decoder of an IMA stream, and predicts the next change with a tiny linear filter
/// trained as it goes. A wrong start does not matter: only ratios to the step are used, and the
/// step synchronizes itself in silence.
#[derive(Default)]
#[repr(align(32))]
struct Wave {
    index: i32,
    /// Last changes, newest first.
    past: [i16; TAPS],
    taps: [i16; TAPS],
    guess: i32,
    /// Contexts of the next nibble: expected value in eighths of a step, last nibble.
    expect: i32,
    last: u32,
    before: u32,
}

impl Wave {
    #[inline(always)]
    fn push(&mut self, nibble: u32) {
        let m = (nibble & 7) as i32;
        let step = STEPS[self.index as usize];
        let size = (step * (2 * m + 1)) >> 3;
        let change = if nibble & 8 != 0 { -size } else { size };
        // Sign-sign LMS: no scale to track, and only small integers.
        let turn = (change - self.guess).signum() as i16 * WAVE_RATE;
        for i in 0..TAPS {
            self.taps[i] = self.taps[i].saturating_add(self.past[i].signum() * turn);
        }
        self.past.copy_within(0..TAPS - 1, 1);
        self.past[0] = change.clamp(-32767, 32767) as i16;
        self.index = (self.index + [-1, -1, -1, -1, 2, 4, 6, 8][m as usize]).clamp(0, 88);
        self.before = self.last;
        self.last = nibble;
        let mut sum = 0i32;
        for i in 0..TAPS {
            sum = sum.wrapping_add(i32::from(self.past[i]) * i32::from(self.taps[i]));
        }
        self.guess = sum >> 14;
        self.expect = (self.guess * 8 / STEPS[self.index as usize]).clamp(-20, 20);
    }
    #[inline(always)]
    fn contexts(&self) -> [u32; 4] {
        let e = (self.expect + 32) as u32;
        let ratio = (i32::from(self.past[0]) * 4 / STEPS[self.index as usize]).clamp(-15, 15);
        [
            mix_ctx(2, e | 1 << 8, 0),
            mix_ctx(3, e | (self.index as u32 >> 2) << 8, 0),
            mix_ctx(4, e >> 1 | self.last << 8 | self.before << 12, 0),
            mix_ctx(5, (ratio + 16) as u32 | self.last << 8 | (self.index as u32 >> 3) << 12, 0),
        ]
    }
}
const WAVE_RATE: i16 = 24;

/// Finds the header column of ADPCM frames, which moves whenever a new sound starts.
struct Frames {
    size: usize,
    scores: [i32; FRAME],
    /// Column of the next byte.
    col: usize,
    /// Column of the headers.
    head: usize,
}
impl Frames {
    fn new(size: usize) -> Self {
        Self { size, scores: [0; FRAME], col: 0, head: 0 }
    }
    #[inline(always)]
    fn step(&mut self, hit: bool) {
        let s = &mut self.scores[self.col];
        *s += ((i32::from(hit) << 12) - *s) >> 4;
        if *s > self.scores[self.head] + 512 {
            self.head = self.col;
        }
        self.col = if self.col + 1 == self.size { 0 } else { self.col + 1 };
    }
    /// Place of the next byte in its frame, 0 for the header.
    #[inline(always)]
    fn place(&self) -> usize {
        if self.col >= self.head {
            self.col - self.head
        } else {
            self.col + self.size - self.head
        }
    }
}

/// Layout of plain samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// 16-bit samples rather than 8-bit.
    wide: bool,
    little: bool,
    /// Interleaved channels, 1 or 2.
    channels: u8,
    /// Whether a byte precedes the first whole sample.
    skip: bool,
}

/// Normalized LMS filter: a linear neuron trained on every sample. 32-bit integers keep it exact on
/// every machine and quick with vectors.
struct Neuron<const T: usize> {
    /// Whether the inputs after the first 32 are in use.
    all: bool,
    w: [i32; T],
    x: [i32; T],
    power: i64,
}
impl<const T: usize> Neuron<T> {
    fn new() -> Self {
        Self { all: true, w: [0; T], x: [0; T], power: 0 }
    }
    #[inline(always)]
    fn guess(&self) -> i32 {
        let mut s = 0i32;
        for i in 0..T.min(32) {
            s = s.wrapping_add((self.w[i] >> 3).wrapping_mul(self.x[i]) >> 7);
        }
        if self.all {
            for i in 32..T {
                s = s.wrapping_add((self.w[i] >> 3).wrapping_mul(self.x[i]) >> 7);
            }
        }
        (s >> 6).clamp(-65536, 65536)
    }
    #[inline(always)]
    fn learn(&mut self, err: i32, rate: i64) {
        // `rate * err / power`, as a 15-bit mantissa and a shift.
        let g = ((i64::from(err) * rate) << 24) / (self.power + 64 * T as i64);
        let e = (50 - g.unsigned_abs().leading_zeros() as i32).clamp(0, 17);
        let m = (g >> e).clamp(-32767, 32767) as i32;
        let down = 18 - e;
        let turn = |w: i32, x: i32| (w + (m.wrapping_mul(x) >> down)).clamp(-(1 << 17), (1 << 17) - 1);
        for i in 0..T.min(32) {
            self.w[i] = turn(self.w[i], self.x[i]);
        }
        if self.all {
            for i in 32..T {
                self.w[i] = turn(self.w[i], self.x[i]);
            }
        }
    }
    #[inline(always)]
    fn push(&mut self, v: i32) {
        let v = v.clamp(-32767, 32767);
        let old = i64::from(self.x[T - 1]);
        self.power += i64::from(v) * i64::from(v) - old * old;
        self.x.copy_within(0..T - 1, 1);
        self.x[0] = v;
    }
}

/// Replace samples by what a cascade of two neurons failed to predict (high byte first), or back.
fn whiten(x: &[u8], l: Layout, inverse: bool) -> Vec<u8> {
    let mut out = x.to_vec();
    let ch = usize::from(l.channels);
    let mut last = [0i32; 2];
    let mut long: [Neuron<32>; 2] = [Neuron::new(), Neuron::new()];
    let mut short: [Neuron<16>; 2] = [Neuron::new(), Neuron::new()];
    let width = 1 + usize::from(l.wide);
    let mut c = 0;
    for b in out[usize::from(l.skip).min(x.len())..].chunks_exact_mut(width) {
        let base = last[c] - (last[c] >> 5);
        let p1 = long[c].guess();
        let p2 = short[c].guess();
        let (low, high) = if l.wide { (-32768, 32767) } else { (-128, 127) };
        let p = (base + p1 + p2).clamp(low, high);
        let read = |b: &[u8], little: bool| {
            if !l.wide {
                i32::from(b[0] as i8)
            } else if little {
                i32::from(i16::from_le_bytes([b[0], b[1]]))
            } else {
                i32::from(i16::from_be_bytes([b[0], b[1]]))
            }
        };
        let s = if inverse {
            let s = p + read(b, false) + if l.wide { 32768 } else { 128 };
            let s = if l.wide { i32::from(s as i16) } else { i32::from(s as i8) };
            if !l.wide {
                b[0] = s as u8;
            } else if l.little {
                b.copy_from_slice(&(s as i16).to_le_bytes());
            } else {
                b.copy_from_slice(&(s as i16).to_be_bytes());
            }
            s
        } else {
            let s = read(b, l.little);
            if l.wide {
                b.copy_from_slice(&((s - p + 32768) as i16).to_be_bytes());
            } else {
                b[0] = (s - p + 128) as u8;
            }
            s
        };
        let d = s - base;
        long[c].learn(d - p1, 32);
        short[c].learn(d - p1 - p2, 32);
        for k in 0..ch {
            long[k].push(d);
        }
        short[c].push(d - p1);
        last[c] = s;
        c = (c + 1) % ch;
    }
    out
}

/// Size of recent prediction errors, in quarters of a power of two.
#[inline(always)]
fn volume(v: u32) -> u32 {
    let v = v + 4;
    let l = 31 - v.leading_zeros();
    l * 4 + (v >> (l - 2) & 3)
}

/// Kinds of ADPCM in frames, a scale in front of each. Following the decoder lets a neuron predict the
/// next sample, hence the next nibble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Codec {
    /// CRI ADX: frames of 18 bytes, a 16-bit scale then 32 nibbles; one or two channels in turn.
    Adx { stereo: bool },
    /// GameCube disc streams (DTK, `.adp`): frames of 32 bytes, 4 of header, then one nibble of
    /// each channel per byte.
    Dtk,
    /// Frames of N64 and JAudio (9 bytes) and DSP sound (8 bytes). Their prediction tables are
    /// stored elsewhere, so only the size of the steps is known.
    Blind { size: u8 },
}
impl Codec {
    /// Whether `b` looks like the byte that marks a frame, given the one a frame earlier and the last
    /// four, newest first.
    #[inline(always)]
    fn starts(self, b: u8, before: u8, tail: [u8; 4]) -> bool {
        match self {
            Self::Adx { .. } => b < 32 && b.abs_diff(before) < 2,
            Self::Dtk => b == tail[1] && tail[0] == tail[2] && b >> 4 < 4 && b & 15 < 13,
            Self::Blind { .. } => {
                let (a, b) = ((b >> 4).abs_diff(before >> 4), (b & 15).abs_diff(before & 15));
                a + b < 2
            }
        }
    }
    #[inline(always)]
    fn frame(self) -> usize {
        match self {
            Self::Adx { .. } => 18,
            Self::Dtk => 32,
            Self::Blind { size } => size.into(),
        }
    }
}

/// Inputs of the neuron: samples of the same channel, then of the other one.
const OWN: usize = 32;
const SIDE: usize = 16;

/// Follows the decoder of a stream and predicts each nibble with a linear neuron.
struct Voice {
    codec: Codec,
    frames: Frames,
    /// Last bytes, newest first.
    tail: [u8; 4],
    /// Header, step and predictor of each channel.
    heads: [u32; 2],
    scale: [i32; 2],
    filter: [usize; 2],
    /// Channel of the next nibble.
    ch: usize,
    neuron: [Neuron<{ OWN + SIDE }>; 2],
    /// Predicts what the first one missed.
    second: [Neuron<16>; 2],
    /// Last two decoded samples of each channel.
    out: [[i32; 2]; 2],
    /// Prediction of the first neuron, and of everything together.
    first: i32,
    guess: i32,
    /// Decoded samples of each channel after pre-emphasis, newest first.
    past: [[i32; 40]; 2],
    /// What the decoder itself predicts, and the expected nibble in quarters of a step.
    base: i32,
    expect: i32,
    /// Recent errors in steps, last nibble of each channel.
    miss: [i32; 2],
    last: [u32; 2],
    /// Largest nibble of this frame, place of the next byte and nibble in it.
    peak: u32,
    place: usize,
    inside: usize,
}

impl Voice {
    fn new(codec: Codec) -> Self {
        let wide = matches!(codec, Codec::Dtk | Codec::Adx { stereo: true });
        let neuron = || Neuron { all: wide, ..Neuron::new() };
        Self {
            codec,
            frames: Frames::new(codec.frame()),
            tail: [0; 4],
            heads: [0; 2],
            scale: [1; 2],
            filter: [0; 2],
            ch: 0,
            neuron: [neuron(), neuron()],
            second: [Neuron::new(), Neuron::new()],
            first: 0,
            out: [[0; 2]; 2],
            past: [[0; 40]; 2],
            guess: 0,
            base: 0,
            expect: 0,
            miss: [64; 2],
            last: [0; 2],
            peak: 0,
            place: 0,
            inside: 0,
        }
    }
    #[inline(always)]
    fn header(&self) -> bool {
        self.place
            < match self.codec {
                Codec::Adx { .. } => 2,
                Codec::Dtk => 4,
                Codec::Blind { .. } => 1,
            }
    }
    /// Predict the next nibble of the current channel.
    #[inline(always)]
    fn aim(&mut self) {
        let c = self.ch;
        let h = &self.out[c];
        self.base = match self.codec {
            Codec::Adx { .. } | Codec::Blind { .. } => 0,
            Codec::Dtk => {
                let (a, b) = [(0, 0), (60, 0), (115, -52), (98, -55)][self.filter[c] & 3];
                (h[0] * a + h[1] * b + 32) >> 6
            }
        };
        let n = &mut self.neuron[c];
        n.x[..OWN].copy_from_slice(&self.past[c][..OWN]);
        let o = &self.past[1 - c];
        // Samples of the other channel around the same instant.
        match self.codec {
            Codec::Adx { stereo: true } => {
                for i in 0..SIDE {
                    let back = 31 - self.inside as i32 + i as i32 - 7;
                    n.x[OWN + i] = if (0..40).contains(&back) { o[back as usize] } else { 0 };
                }
            }
            Codec::Dtk => n.x[OWN..].copy_from_slice(&o[..SIDE]),
            _ => {}
        }
        let sum = |s: i32, &v: &i32| s.wrapping_add(v.wrapping_mul(v) >> 7);
        n.power = i64::from(n.x.iter().fold(0, sum)) << 7;
        self.first = n.guess();
        self.guess = self.first + self.second[c].guess() + self.flat(c);
        self.expect = ((self.guess - self.base) * 4 / self.scale[c]).clamp(-36, 36);
    }
    /// Part of the next sample that pre-emphasis removes. ADX noise is flat enough already.
    #[inline(always)]
    fn flat(&self, c: usize) -> i32 {
        match self.codec {
            Codec::Dtk => self.out[c][0] * 15 >> 4,
            _ => 0,
        }
    }
    #[inline(always)]
    fn nibble(&mut self, v: u32) {
        let c = self.ch;
        let signed = (v as i32 ^ 8) - 8;
        let s = (self.base + signed * self.scale[c]).clamp(-32768 * 4, 32767 * 4);
        let e = s - self.guess;
        let d = s - self.flat(c);
        self.miss[c] += ((e.abs() * 16 / self.scale[c]).min(512) * 4 - self.miss[c]) >> 4;
        self.neuron[c].learn(d - self.first, 48);
        self.second[c].learn(e, 32);
        self.second[c].push(d - self.first);
        self.past[c].copy_within(0..39, 1);
        self.past[c][0] = d.clamp(-32767, 32767);
        self.out[c] = [s, self.out[c][0]];
        self.last[c] = v;
        self.peak = self.peak.max(signed.unsigned_abs());
        self.inside += 1;
        if self.codec == Codec::Dtk {
            self.ch ^= 1;
        }
        self.aim();
    }
    /// Account for a whole byte, `half` telling that its high nibble was already given.
    #[inline(always)]
    fn byte(&mut self, b: u8, before: u8, half: bool) {
        if self.header() {
            let v = u32::from(b);
            match self.codec {
                Codec::Adx { stereo } => {
                    if self.place == 0 {
                        self.ch ^= usize::from(stereo);
                        self.heads[self.ch] = v << 8;
                    } else {
                        self.heads[self.ch] |= v;
                        self.scale[self.ch] = self.heads[self.ch] as i32 % 8192 + 1;
                    }
                }
                Codec::Dtk => {
                    // Left is the low nibble and the first byte.
                    let c = 1 - (self.place & 1);
                    self.heads[c] = v;
                    self.scale[c] = 4096 >> (v & 15).min(12);
                    self.filter[c] = (v >> 4) as usize;
                    self.ch = 0;
                }
                Codec::Blind { size } => {
                    self.heads[0] = v;
                    let (s, f) = if size == 8 { (v & 15, v >> 4) } else { (v >> 4, v & 15) };
                    self.scale[0] = 1 << s.min(12);
                    self.filter[0] = f as usize;
                }
            }
            self.inside = 0;
            self.peak = 0;
            self.aim();
        } else {
            if !half {
                self.nibble(u32::from(b) >> 4);
            }
            self.nibble(u32::from(b) & 15);
        }
        let hit = self.codec.starts(b, before, self.tail);
        self.tail = [b, self.tail[0], self.tail[1], self.tail[2]];
        self.frames.step(hit);
        self.place = self.frames.place();
        if self.codec == Codec::Dtk {
            // The second pair of header bytes is the one that repeats another.
            self.place = (self.place + 3) % 32;
        }
    }
    /// Contexts of the next nibble (or header byte), and the two weight sets.
    #[inline(always)]
    fn contexts(&self) -> ([u32; H], usize, usize) {
        if self.header() {
            let p = self.place as u32 | 1 << 8;
            let (a, b) = match self.codec {
                Codec::Adx { stereo } => (
                    self.heads[self.ch ^ usize::from(stereo && self.place == 0)],
                    self.heads[self.ch ^ usize::from(self.place != 0)],
                ),
                Codec::Dtk if self.place < 2 => {
                    (self.heads[1 - self.place], self.heads[self.place])
                }
                Codec::Dtk => (self.heads[1 - (self.place & 1)], u32::from(self.tail[1])),
                Codec::Blind { .. } => (self.heads[0], u32::from(self.tail[0])),
            };
            let t = u32::from(self.tail[0]);
            let m = (self.miss[self.ch] as u32 >> 5) << 24;
            let ctx = [
                mix_ctx(0, p, a),
                mix_ctx(1, p | t << 16, a),
                mix_ctx(2, p | t << 16, b),
                mix_ctx(3, p, a >> 4 | b << 16),
                mix_ctx(4, p | t << 16, a >> 8),
                mix_ctx(5, p | m, a >> 6),
            ];
            return (ctx, 0, 7 << 8);
        }
        let c = self.ch;
        let e = (self.expect + 40) as u32;
        let m = volume(self.miss[c] as u32).min(47);
        let s = volume(self.scale[c] as u32);
        let first = (self.first + self.flat(c) - self.base) * 4 / self.scale[c];
        let first = (first.clamp(-36, 36) + 40) as u32;
        let ctx = [
            mix_ctx(0, e | m >> 1 << 8, 0),
            mix_ctx(1, e | s >> 1 << 8, 0),
            mix_ctx(2, e >> 1 | first >> 1 << 8 | (m >> 2) << 16, 0),
            mix_ctx(3, e >> 2 | self.last[c] << 8 | self.last[1 - c] << 12, 0),
            mix_ctx(4, e >> 2 | self.peak << 8 | (self.inside as u32 >> 1) << 12, 0),
            mix_ctx(5, e >> 1 | m << 8 | s >> 2 << 16, 0),
        ];
        (ctx, (e as usize / 5).min(15), (m as usize / 4).min(6) << 8)
    }
}

/// Shared model. `buf[..start]` is history, `buf[start..]` the block (already present when encoding).
/// Returns `false` when the encoder gives up on incompressible input.
#[inline(always)]
fn run<I: Io, S: Simd>(ws: &mut Ncm5Workspace, buf: &mut [u8], start: usize, mode: Mode, io: &mut I) -> bool {
    let end = buf.len();
    let n = end - start;
    let d = dims(n, end);
    ws.reset(&d);
    let sh = d.hash;
    let mask = (1usize << d.row) - 1;
    {
        let step = if start > (2 << 20) { 2 } else { 1 };
        let mut p = 8;
        while p <= start {
            probe(ws, buf, p, sh, false);
            p += step;
        }
    }
    let mut lits = 0u32;
    let mut seen = 0usize;
    let mut mpos = 0usize; // predicted source position, 0 = none
    let mut mlen = 0usize;
    let mut streak = 0usize;
    let mut miss = 0u32; // recent misses of the current source
    let mut no_burst = 0usize; // burst scales disabled until the next miss
    let mut pos = start;
    let mut wave = Wave::default();
    let mut voice = match mode {
        Mode::Voice(codec) => Some(Voice::new(codec)),
        _ => None,
    };
    let mut follow = match mode {
        Mode::Dsp | Mode::Tiles(_) => Some(crate::follow::Follow::new(std::mem::take(&mut ws.tracks))),
        _ => None,
    };
    let tiles = match mode {
        Mode::Tiles(planes) => {
            ws.pixels.clear();
            ws.pixels.resize(1 << Planes::BITS, 32768);
            Some((planes, planes.back()))
        }
        _ => None,
    };
    let sse_rate = if tiles.is_some() { 5 } else { 6 };
    let (mut fast, mut calm, mut just) = (0u32, 0u32, 0u32); // sizes of the last errors
    let mut heard = start; // bytes before this one went through `wave` or `voice`

    while pos < end {
        let rel = pos - start;
        if I::ENC && n <= 2 << 20 && ((rel == 16_384 && n >= 32_768) || (rel == 65_536 && n >= 131_072)) {
            if io.len() * 100 >= rel * 99
                && (rel == 65_536 || crate::asset_filter::is_incompressible_fast(&buf[pos..]))
            {
                return false;
            }
        }
        let align = rel & 3;
        let mut expected: Option<u8> = None;
        let mut excluded = false;
        if mpos != 0 {
            // 1. Bursts: one decision for 64, 16 or 4 bytes.
            let mut hit = false;
            for (k, (len, need)) in [(64usize, 96usize), (16, 32), (4, 8)].into_iter().enumerate() {
                if no_burst <= k && streak >= need && pos + len <= end && mpos + len <= pos {
                    let g = ((streak / need).min(7) << 1) | usize::from(align == 0);
                    let p = (ws.burst[k][g] >> 16).clamp(64, 65472);
                    let same = I::ENC && buf[mpos..mpos + len] == buf[pos..pos + len];
                    let b = io.bit(same as u32, p);
                    adapt(&mut ws.burst[k][g], b, 127);
                    if b != 0 {
                        if !I::ENC {
                            buf.copy_within(mpos..mpos + len, pos);
                        }
                        let gap = len.min(16).max(4);
                        let mut q = gap;
                        while q <= len {
                            probe(ws, &buf[..pos + q], pos + q, sh, false);
                            q += gap;
                        }
                        mpos += len;
                        pos += len;
                        mlen = (mlen + len).min(4096);
                        streak = (streak + len).min(4096);
                        hit = true;
                        break;
                    }
                    no_burst = k + 1;
                }
            }
            if hit {
                continue;
            }
            // 2. Single-byte gate mixed from three contexts.
            let e = buf[mpos];
            expected = Some(e);
            let lb = len_bucket(mlen);
            let g0 = (lb << 5) | (streak_bucket(streak) << 2) | (miss.min(3) as usize);
            let g1 = (lb.min(3) << 8) | e as usize;
            let g2 = 1024 + (((buf[pos - 1] as usize) << 2) | align);
            let x = [
                stretch(ws.gate[g0] >> 16),
                stretch(ws.gate_byte[g1] >> 16),
                stretch(ws.gate_byte[g2] >> 16),
            ];
            let w = &mut ws.gate_mix[lb];
            let l = (x[0] * w[0] + x[1] * w[1] + x[2] * w[2]) >> 16;
            let p = squash(l);
            if p >= GATE_MIN {
                let same = I::ENC && buf[pos] == e;
                let b = io.bit(same as u32, p.clamp(32, 65504));
                let err = ((b << 16) as i32 - p as i32) >> 4;
                for i in 0..3 {
                    w[i] += (x[i] * err) >> 11;
                }
                adapt(&mut ws.gate[g0], b, 255);
                adapt(&mut ws.gate_byte[g1], b, 127);
                adapt(&mut ws.gate_byte[g2], b, 127);
                if b != 0 {
                    if !I::ENC {
                        buf[pos] = e;
                    }
                    pos += 1;
                    mpos += 1;
                    mlen = (mlen + 1).min(4096);
                    streak += 1;
                    if streak <= 16 {
                        probe(ws, &buf[..pos], pos, sh, false);
                    }
                    continue;
                }
                excluded = true;
            }
        }

        // 3. Literal through the mixer.
        let back = |k: usize| if rel >= k { buf[pos - k] as u32 } else { 0 };
        let (b1, b2, b3) = (back(1), back(2), back(3));
        let (b4, b5, b6) = (back(4), back(5), back(6));
        let st = ws.stride;
        let (s1, s2) = (back(st), back(2 * st));
        let tag = (ws.stride_id as u32) << 2 | (rel % st) as u32 & 3;
        let c3 = b1 | b2 << 8 | b3 << 16;
        let mut ctx: [u32; H] = [
            mix_ctx(0, c3 & 0xFFFF, 0),                       // order 2
            mix_ctx(1, c3, 0),                                // order 3
            mix_ctx(2, b2 | b4 << 8, 0),                      // columns of two bytes
            mix_ctx(3, c3 | b4 << 24, b5 | b6 << 8),          // order 6
            mix_ctx(4, s1 | s2 << 8 | tag << 16, 0),          // column of the detected stride
            mix_ctx(5, b1 >> 4 | b2 & 0xF0, 0),               // high nibbles
        ];
        let el = if expected.is_some() { len_bucket(mlen) } else { 0 };
        let mut ebyte = expected.map_or(0, |e| e as u32 | 256);
        let mut turned = false;
        let mut c0 = 1u32;
        let mut phase = (b1 >> 4) as usize;
        let mut column = (s1 as usize >> 6 | (rel & 1) << 2) << 8;
        let mut sound = false;
        match mode {
            Mode::Plain => {}
            Mode::Dsp | Mode::Tiles(_) => {
                if let Some((planes, _)) = tiles {
                    let plane = if planes == Planes::Pairs { rel } else { rel >> 3 };
                    column = (b2 as usize >> 6 | (plane & 1) << 2) << 8;
                }
                let f = follow.as_mut().unwrap();
                f.catch_up(&buf[start..], rel);
                sound = f.seek(rel);
                if sound {
                    turned = f.low_first();
                    if turned {
                        ebyte = expected.map_or(0, |e| u32::from(e.rotate_left(4)) | 256);
                    }
                    if !f.header() {
                        f.aim();
                    }
                    (ctx, phase, column) = f.contexts(mix_ctx, volume);
                }
            }
            Mode::Ima => {
                heard = heard.max(pos.saturating_sub(64));
                while heard < pos {
                    wave.push(u32::from(buf[heard]) >> 4);
                    wave.push(u32::from(buf[heard]) & 15);
                    heard += 1;
                }
                ctx[2..].copy_from_slice(&wave.contexts());
                phase = (wave.expect + 20) as usize * 16 / 41;
                column = (wave.index as usize / 12) << 8;
            }
            Mode::Pcm(l) => {
                let at = rel.wrapping_sub(usize::from(l.skip));
                let off = at & usize::from(l.wide);
                let side = (at >> usize::from(l.wide)) as u32 & u32::from(l.channels - 1);
                if off == 0 {
                    let e = if l.wide {
                        (b2 << 8 | b1) as i32 - 32768
                    } else {
                        (b1 as i32 - 128) * 16
                    };
                    let e = e.unsigned_abs().min(32767);
                    fast = fast - (fast >> 3) + e * 2;
                    calm = calm - (calm >> 6) + e;
                    just = volume(e);
                }
                let (f, s) = (volume(fast >> 4), volume(calm >> 6));
                let k = off as u32 * (256 | b1) | side << 10;
                ctx = [
                    mix_ctx(0, f | k << 8, 0),
                    mix_ctx(1, s | k << 8, 0),
                    mix_ctx(2, f >> 1 | (s >> 1) << 8 | k << 16, 0),
                    mix_ctx(3, (f + s) >> 1 | (just >> 2) << 8 | k << 16, 0),
                    mix_ctx(4, just >> 1 | s << 8 | k << 16, 0),
                    mix_ctx(5, (f * 3 + s * 2 + just) / 6 | k << 8, 0),
                ];
                phase = (s / 4).min(15) as usize;
                column = (off * 4 | (f as usize / 4 & 3)) << 8;
            }
            Mode::Voice(codec) => {
                heard = heard.max(pos.saturating_sub(4 * FRAME));
                let v = voice.as_mut().unwrap();
                let size = codec.frame();
                while heard < pos {
                    let before = if heard >= start + size { buf[heard - size] } else { 0 };
                    v.byte(buf[heard], before, false);
                    heard += 1;
                }
                (ctx, phase, column) = v.contexts();
            }
        }
        let cal = match (&voice, &follow) {
            (Some(v), _) => ((v.expect + 40) as usize / 20).min(3) << 8,
            (_, Some(f)) if sound => ((f.expect + 40) as usize / 20).min(3) << 8,
            _ => (b1 as usize >> 6) << 8,
        };
        lits += 1;
        let rate_of = |shift: u32, limit: u32| (65536 / ((lits >> shift) + 6).min(limit)) as u16;
        let (slow, r1, r0) = (rate_of(5, 256), rate_of(3, 16), rate_of(2, 16));
        let r7 = if tiles.is_some() { PIXEL_RATE } else { r0 };
        let rates = [r1, slow, slow, slow, slow, slow, slow, r7];
        let around = tiles.map(|(planes, at)| (planes, at.map(back)));
        let d1 = (b1 as usize) << 8;
        let turn = if turned { 4 } else { 0 };
        let sym = if I::ENC { u32::from(buf[pos].rotate_left(turn)) } else { 0 };
        for low in 0..2u32 {
            if low == 1 {
                if let Some(v) = voice.as_mut().filter(|v| !v.header()) {
                    v.nibble(c0 & 15);
                    (ctx, phase, column) = v.contexts();
                }
            }
            if low == 1 && sound {
                let f = follow.as_mut().unwrap();
                if !f.header() {
                    f.nibble(c0 & 15);
                    f.aim();
                    (ctx, phase, column) = f.contexts(mix_ctx, volume);
                }
            }
            if low == 1 && mode == Mode::Ima {
                wave.push(c0 & 15);
                ctx[2..].copy_from_slice(&wave.contexts());
                phase = (wave.expect + 20) as usize * 16 / 41;
            }
            // Work on local copies of the six 16-byte rows for the four bits of this nibble.
            let mut at = [0usize; H];
            let mut row = [[0u8; 16]; H];
            for i in 0..H {
                let h = if low == 0 {
                    ctx[i]
                } else {
                    let y = (ctx[i] ^ c0.wrapping_mul(0x0101_6B2F)).wrapping_mul(K2);
                    y ^ (y >> 13)
                };
                let t = ws.rows[i].bytes();
                at[i] = find(t, mask, h);
                row[i].copy_from_slice(&t[at[i]..at[i] + 16]);
            }
            let mut nib = 1usize;
            for k in 0..4u32 {
                let bp = (low * 4 + k) as usize;
                let c = c0 as usize & 255;
                // Lanes 1..=6 come from bit histories, 0 and 7 are direct probabilities.
                let mut s = [0u8; H];
                let mut ps = [0u16; 8];
                ps[0] = ws.direct[d1 | c];
                // Order 0 says little in long blocks.
                let near = around.map(|(planes, b)| planes.picture(&b, c0, bp as u32, rel));
                ps[7] = match near {
                    Some(i) => ws.pixels[i],
                    None => ws.direct[ORDER0 | c],
                };
                for i in 0..H {
                    s[i] = row[i][nib & 15];
                    ps[i + 1] = ws.maps[i][s[i] as usize];
                }
                let xa: [i16; 8] = std::array::from_fn(|i| STRETCH[ps[i] as usize >> 4]);
                let mut xb = [0i16; 8];
                for i in 0..6 {
                    xb[i] = (ps[i] >> 4) as i16 - 2048;
                }
                let alive = ebyte >> 8 == 1;
                let want = (ebyte >> (7 - bp)) & 1;
                let ei = usize::from(excluded) << 7 | el << 4 | bp << 1 | want as usize;
                if alive {
                    xb[6] = stretch(ws.emap[ei] >> 16) as i16;
                }
                xb[7] = 256;
                let x = S::make(xa, xb);
                let state = if alive { 1 + usize::from(!excluded) + 2 * usize::from(el >= 4) } else { 0 };
                let ma = (state * 16 + phase) * 8 + bp;
                let mb = c | column;
                let la = (S::dot(&ws.mix_a[ma], x) >> 14).clamp(-LIM, LIM);
                let lb = (S::dot(&ws.mix_b[mb], x) >> 14).clamp(-LIM, LIM);
                let l = (la + lb) >> 1;
                let p = squash(l);

                // Interpolated calibration on the partial byte and the top of the previous one.
                let z = (l + 12 * 256) as usize;
                let (bin, frac) = (z >> 8, (z & 255) as u32);
                let si = (c | cal) * SSE_BINS + bin;
                let q = (ws.sse[si] as u32 * (256 - frac) + ws.sse[si + 1] as u32 * frac) >> 8;
                let bit = io.bit((sym >> (7 - bp)) & 1, ((p * 5 + q * 3) >> 3).clamp(32, 65504));

                let t = (bit << 16) as i32;
                S::train(&mut ws.mix_a[ma], x, ((t - squash(la) as i32) * 3) >> 4);
                S::train(&mut ws.mix_b[mb], x, ((t - squash(lb) as i32) * 3) >> 4);
                let bin = si + usize::from(frac >= 128);
                let v = ws.sse[bin] as i32;
                ws.sse[bin] = (v + ((t - bit as i32 - v) >> sse_rate)) as u16;
                let np = S::nudge(ps, bit, rates);
                ws.direct[d1 | c] = np[0];
                match near {
                    Some(i) => ws.pixels[i] = np[7],
                    None => ws.direct[ORDER0 | c] = np[7],
                }
                for i in 0..H {
                    ws.maps[i][s[i] as usize] = np[i + 1];
                    row[i][nib & 15] = NEXT[s[i] as usize][bit as usize];
                }
                if alive {
                    adapt(&mut ws.emap[ei], bit, 255);
                    if want != bit {
                        ebyte = 0;
                    }
                }
                nib = nib << 1 | bit as usize;
                c0 = c0 << 1 | bit;
            }
            for i in 0..H {
                ws.rows[i].bytes()[at[i]..at[i] + 16].copy_from_slice(&row[i]);
            }
        }
        let byte = (c0 as u8).rotate_left(turn);
        if let Some(v) = voice.as_mut() {
            v.byte(byte, back(v.codec.frame()) as u8, true);
            heard = pos + 1;
        }
        if let Some(f) = follow.as_mut() {
            if sound {
                if f.header() {
                    f.head(byte);
                } else {
                    f.nibble(c0 & 15);
                }
            }
            f.done();
        }
        if mode == Mode::Ima {
            wave.push(c0 & 15);
            heard = pos + 1;
        }
        if !I::ENC {
            buf[pos] = byte;
        }

        // 4. Stride detector on a diagonal sample, so that every column of odd strides is seen.
        if rel >= 128 && (rel ^ rel >> 3) & 7 == 0 {
            for (score, &s) in ws.scores.iter_mut().zip(&STRIDES) {
                let d = buf[pos - s].abs_diff(byte);
                *score += if d == 0 { 4 } else { u32::from(d <= 4) };
            }
            if rel >> 8 != seen {
                seen = rel >> 8;
                let mut best = 2;
                for k in 0..STRIDES.len() {
                    if ws.scores[k] > ws.scores[best] {
                        best = k;
                    }
                }
                ws.stride_id = best;
                ws.stride = STRIDES[best];
                for s in &mut ws.scores {
                    *s = *s * 3 >> 2;
                }
            }
        }

        pos += 1;
        // 5. Follow, recover or replace the match source.
        no_burst = 0;
        if let Some(e) = expected {
            mpos += 1;
            if e == byte {
                mlen = (mlen + 1).min(4096);
                streak += 1;
            } else {
                miss += 1;
                streak = 0;
                mlen = if mlen >= 16 { mlen / 4 } else { 0 };
                if miss > 8 {
                    mlen = 0;
                }
            }
        }
        // Repeated sound starts with a frame, and short repeats are chance.
        let (np, nl) = match &follow {
            Some(f) if sound && !f.ends() => (0, 0),
            Some(_) if sound => Some(probe(ws, &buf[..pos], pos, sh, mlen < 16)).filter(|m| m.1 >= 12).unwrap_or((0, 0)),
            _ => probe(ws, &buf[..pos], pos, sh, mlen < 16),
        };
        if nl > mlen || (nl != 0 && mlen == 0) {
            mpos = np;
            mlen = nl;
            streak = 0;
            miss = 0;
        } else if mlen == 0 && miss > 8 {
            mpos = 0;
            miss = 0;
        }
    }
    true
}

/// 1/20 of 65536.
const PIXEL_RATE: u16 = 3277;

/// Below this hit probability the expected byte only feeds the mixer.
const GATE_MIN: u32 = 65536 / 4;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn run_avx2<I: Io>(ws: &mut Ncm5Workspace, buf: &mut [u8], start: usize, mode: Mode, io: &mut I) -> bool {
    run::<I, Avx2>(ws, buf, start, mode, io)
}

fn dispatch<I: Io>(ws: &mut Ncm5Workspace, buf: &mut [u8], start: usize, mode: Mode, io: &mut I) -> bool {
    #[cfg(target_arch = "x86_64")]
    if ws.simd
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
    {
        // SAFETY: `simd` implies AVX2, the other features were just checked.
        return unsafe { run_avx2(ws, buf, start, mode, io) };
    }
    #[cfg(target_arch = "aarch64")]
    if ws.simd {
        return run::<I, Neon>(ws, buf, start, mode, io);
    }
    run::<I, Plain>(ws, buf, start, mode, io)
}

/// Encode `x` with `base` as history. Empty output means the block is not worth coding.
pub fn encode_with_base(ws: &mut Ncm5Workspace, x: &[u8], base: &[u8]) -> Vec<u8> {
    encode_as(ws, x, base, Mode::Plain)
}

fn encode_as(ws: &mut Ncm5Workspace, x: &[u8], base: &[u8], mode: Mode) -> Vec<u8> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut buf = std::mem::take(&mut ws.buf);
    buf.clear();
    buf.extend_from_slice(base);
    buf.extend_from_slice(x);
    let mut io = Enc { lo: 0, hi: u64::MAX, out: Vec::with_capacity(x.len() / 2 + 64) };
    let ok = dispatch(ws, &mut buf, base.len(), mode, &mut io);
    ws.buf = buf;
    if ok {
        io.finish()
    } else {
        Vec::new()
    }
}

/// Decode `n` bytes with the same history as the encoder.
pub fn decode_with_base(ws: &mut Ncm5Workspace, src: &[u8], n: usize, base: &[u8]) -> Vec<u8> {
    decode_as(ws, src, n, base, Mode::Plain)
}

fn decode_as(ws: &mut Ncm5Workspace, src: &[u8], n: usize, base: &[u8], mode: Mode) -> Vec<u8> {
    let mut buf = std::mem::take(&mut ws.buf);
    buf.clear();
    buf.extend_from_slice(base);
    buf.resize(base.len() + n, 0);
    let mut io = Dec::new(src);
    dispatch(ws, &mut buf, base.len(), mode, &mut io);
    let out = buf[base.len()..].to_vec();
    ws.buf = buf;
    out
}
impl Mode {
    /// Value of the filter byte; 1 to 4 are code filters.
    fn id(self) -> u8 {
        match self {
            Self::Plain => 0,
            Self::Ima => 16,
            Self::Pcm(l) => {
                64 | u8::from(l.wide)
                    | u8::from(l.little) << 1
                    | (l.channels - 1) << 2
                    | u8::from(l.skip) << 3
            }
            Self::Voice(Codec::Adx { stereo }) => 96 + u8::from(stereo),
            Self::Voice(Codec::Dtk) => 98,
            Self::Dsp => 99,
            Self::Tiles(Planes::Pairs) => 102,
            Self::Tiles(Planes::Apart) => 103,
            Self::Voice(Codec::Blind { size }) => 92 + size,
        }
    }
    fn from_id(id: u8) -> Option<Self> {
        match id {
            16 => Some(Self::Ima),
            64..=79 => Some(Self::Pcm(Layout {
                wide: id & 1 != 0,
                little: id & 2 != 0,
                channels: 1 + (id >> 2 & 1),
                skip: id & 8 != 0,
            })),
            96 | 97 => Some(Self::Voice(Codec::Adx { stereo: id == 97 })),
            98 => Some(Self::Voice(Codec::Dtk)),
            99 => Some(Self::Dsp),
            102 => Some(Self::Tiles(Planes::Pairs)),
            103 => Some(Self::Tiles(Planes::Apart)),
            100 | 101 => Some(Self::Voice(Codec::Blind { size: id - 92 })),
            _ => None,
        }
    }
    /// Bytes the way the model wants them, or back.
    fn arrange(self, x: &[u8], inverse: bool) -> Option<Vec<u8>> {
        match self {
            Self::Ima => Some(x.iter().map(|b| b.rotate_left(4)).collect()),
            Self::Pcm(l) => Some(whiten(x, l, inverse)),
            _ => None,
        }
    }
}

/// Smallest block worth a sound test, and the part of it that is tried.
const MIN_SOUND: usize = 4096;
const TRIAL: usize = 48 << 10;

/// Best layout of plain samples, when neighbours look alike.
fn detect_pcm(x: &[u8]) -> Mode {
    let x = &x[..x.len().min(8192)];
    let mut best = (750, Mode::Plain);
    for (wide, little, skip) in [
        (true, false, false),
        (true, false, true),
        (true, true, false),
        (true, true, true),
        (false, false, false),
    ] {
        let get = |i: usize| {
            if !wide {
                return i32::from(x[i] as i8);
            }
            let at = 2 * i + usize::from(skip);
            let (a, b) = (x[at], x[at + 1]);
            i32::from(i16::from_be_bytes(if little { [b, a] } else { [a, b] }))
        };
        let n = if wide { x.len() / 2 - 1 } else { x.len() };
        let mean = (0..n).map(|i| i64::from(get(i))).sum::<i64>() / n as i64;
        let size: u64 = (0..n).map(|i| (i64::from(get(i)) - mean).unsigned_abs()).sum();
        // Near silence is easy for the plain model too.
        if size <= n as u64 * if wide { 64 } else { 3 } {
            continue;
        }
        for channels in [1, 2] {
            let step = |i: usize| u64::from(get(i).abs_diff(get(i - channels)));
            let score = (channels..n).map(step).sum::<u64>() * 1000 / (size + 1);
            if score < best.0 {
                let channels = channels as u8;
                best = (score, Mode::Pcm(Layout { wide, little, channels, skip }));
            }
        }
    }
    best.1
}

/// Pieces of a block that are representative of it, one after the other.
fn sample(x: &[u8]) -> Vec<u8> {
    let part = TRIAL / 3 / FRAME * FRAME;
    if x.len() <= TRIAL {
        return x.to_vec();
    }
    let window = |k: usize| &x[(x.len() - part) * k / 6 & !1..][..part];
    [window(1), window(3), window(5)].concat()
}

/// How badly the neurons of `codec` predict `x`.
fn misses(codec: Codec, x: &[u8]) -> i64 {
    let mut v = Voice::new(codec);
    let size = codec.frame();
    let mut sum = 0i64;
    for (i, &b) in x.iter().enumerate() {
        v.byte(b, if i >= size { x[i - size] } else { 0 }, false);
        sum += i64::from(v.miss[v.ch]);
    }
    sum
}

/// Recognize sound: cheap statistics pick a candidate, a trial on a sample confirms it.
fn detect_sound(ws: &mut Ncm5Workspace, x: &[u8]) -> Mode {
    if x.len() < MIN_SOUND {
        return Mode::Plain;
    }
    let part = sample(x);
    let kinds = [
        Codec::Adx { stereo: true },
        Codec::Dtk,
        Codec::Blind { size: 8 },
        Codec::Blind { size: 9 },
    ];
    // Headers come back at the same place of each frame, and nowhere else.
    let mut found = (0, None);
    for codec in kinds {
        let size = codec.frame();
        let mut frames = Frames::new(size);
        let mut hits = [0usize; FRAME];
        for i in size..part.len() {
            let tail = [part[i - 1], part[i - 2], part[i - 3], part[i - 4]];
            let hit = codec.starts(part[i], part[i - size], tail);
            hits[frames.place()] += usize::from(hit);
            frames.step(hit);
        }
        let n = part.len() / size;
        let right = hits[0] * 1000 / n;
        let other = hits[1..].iter().sum::<usize>() * 1000 / (n * (size - 1));
        // The high bytes of stereo samples come back twice per 8 bytes.
        let once = hits[size / 2] * 2 < hits[0];
        if once && right > other + 200 && right > other * 2 && right - other > found.0 {
            found = (right - other, Some(codec));
        }
    }
    let candidate = match found.1 {
        Some(Codec::Adx { .. }) => {
            let x = &part[..part.len().min(TRIAL / 3)];
            let [mono, stereo] = [false, true].map(|stereo| misses(Codec::Adx { stereo }, x));
            Mode::Voice(Codec::Adx { stereo: stereo <= mono })
        }
        Some(codec) => Mode::Voice(codec),
        None if part.chunks((part.len() / 3).max(MIN_SOUND / 3)).any(hears_ima) => Mode::Ima,
        None => detect_pcm(&part),
    };
    // Such clear frames need no trial.
    if candidate == Mode::Plain || found.0 > 400 {
        return candidate;
    }
    let mut plain = None;
    // Some samples pass for ADPCM.
    for mode in [candidate, detect_pcm(&part)] {
        if mode == Mode::Plain || (plain.is_some() && mode == candidate) {
            break;
        }
        let plain =
            *plain.get_or_insert_with(|| encode_as(ws, &part, &[], Mode::Plain).len());
        let arranged = mode.arrange(&part, false);
        let sound = encode_as(ws, arranged.as_deref().unwrap_or(&part), &[], mode).len();
        if sound != 0 && (plain == 0 || sound * 200 < plain * 199) {
            return mode;
        }
    }
    Mode::Plain
}

/// Code filter for `x`, if any. Samples can hold the bytes of branches by chance.
fn code_filter(ws: &mut Ncm5Workspace, x: &[u8], ctr: bool) -> (u8, Option<Vec<u8>>, Mode) {
    let (id, buf) = crate::asset_filter::select_code_filter(x, ctr);
    let mode = if id == 0 || (x.len() >= MIN_SOUND && detect_pcm(&sample(x)) != Mode::Plain) {
        detect_sound(ws, x)
    } else {
        Mode::Plain
    };
    if mode == Mode::Plain {
        (id, buf, mode)
    } else {
        (mode.id(), mode.arrange(x, false), mode)
    }
}

/// IMA: the filter guesses the sign of clear changes far better than chance.
fn hears_ima(x: &[u8]) -> bool {
    let mut wave = Wave::default();
    let (mut sure, mut right) = (0u32, 0u32);
    for &b in &x[..x.len().min(8 << 10)] {
        for nibble in [u32::from(b) & 15, u32::from(b) >> 4] {
            if wave.expect.abs() >= 3 {
                sure += 1;
                right += u32::from((wave.expect < 0) == (nibble & 8 != 0));
            }
            wave.push(nibble);
        }
    }
    sure >= 128 && right * 100 >= sure * 80
}

/// Encode Record 21 (`[21, filter, payload]`), or Record 3 (uniform) / Record 0 (stored).
pub fn encode_record(ws: &mut Ncm5Workspace, x: &[u8], ctr: bool) -> Vec<u8> {
    encode_heard(ws, x, ctr, &[])
}

/// Whether the sound streams make up enough of a block of `n` bytes to follow them.
pub fn worth_following(tracks: &[crate::tracks::Track], n: usize) -> bool {
    let sound = tracks.iter().map(|t| t.len).sum::<u64>();
    sound >= 2048 && sound * 8 >= n as u64
}

/// The same, with the sound streams found in `x`.
pub fn encode_heard(ws: &mut Ncm5Workspace, x: &[u8], ctr: bool, tracks: &[crate::tracks::Track]) -> Vec<u8> {
    let stored = || {
        let mut s = Vec::with_capacity(x.len() + 1);
        s.push(0);
        s.extend_from_slice(x);
        s
    };
    if x.is_empty() {
        return vec![0];
    }
    if x.iter().all(|&b| b == x[0]) {
        return vec![3, x[0]];
    }
    if x.len() < 64 || crate::ncm::is_truly_random(x) {
        return stored();
    }
    if worth_following(tracks, x.len()) {
        ws.tracks = tracks.to_vec();
        let payload = encode_as(ws, x, &[], Mode::Dsp);
        let notes = crate::tracks::write(tracks);
        if !payload.is_empty() && payload.len() + notes.len() + 2 < x.len() {
            return [&[21, Mode::Dsp.id()], &notes[..], &payload].concat();
        }
    }
    let (filter, buf, mode) = code_filter(ws, x, ctr);
    let payload = encode_as(ws, buf.as_deref().unwrap_or(x), &[], mode);
    if payload.is_empty()
        || payload.len() + 2 >= x.len()
        || (x.len() >= 32_768 && payload.len() * 100 >= x.len() * 99)
    {
        return stored();
    }
    let mut out = Vec::with_capacity(payload.len() + 2);
    out.extend_from_slice(&[21, filter]);
    out.extend_from_slice(&payload);
    out
}

/// Console of a block of cartridges: it tells how pictures and sound are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Machine {
    Nes,
    Snes,
    Other,
}

/// Encode a block of cartridges of up to 8 MiB as Record 21 or 0.
pub fn encode_long(ws: &mut Ncm5Workspace, x: &[u8], machine: Machine) -> Vec<u8> {
    ws.tracks.clear();
    let mode = match machine {
        Machine::Nes => Mode::Tiles(Planes::Apart),
        Machine::Snes => Mode::Tiles(Planes::Pairs),
        Machine::Other => detect_tiles(ws, x),
    };
    let notes = match mode {
        Mode::Plain => Vec::new(),
        _ => {
            if machine == Machine::Snes {
                ws.tracks = crate::tracks::find_brr(x);
            }
            crate::tracks::write(&ws.tracks)
        }
    };
    let payload = encode_as(ws, x, &[], mode);
    if payload.is_empty() || payload.len() + notes.len() + 2 >= x.len() {
        return [&[0], x].concat();
    }
    [&[21, mode.id()], &notes[..], &payload].concat()
}

/// How pictures are stored, from eight windows of a block.
fn detect_tiles(ws: &mut Ncm5Workspace, x: &[u8]) -> Mode {
    const WINDOW: usize = 16 << 10;
    let part = if x.len() <= 8 * WINDOW {
        x.to_vec()
    } else {
        // Tiles keep their alignment.
        (0..8).flat_map(|k| &x[((x.len() - WINDOW) * (2 * k + 1) / 16) & !31..][..WINDOW]).copied().collect()
    };
    let modes = [Mode::Plain, Mode::Tiles(Planes::Pairs), Mode::Tiles(Planes::Apart)];
    let sizes = modes.map(|mode| match encode_as(ws, &part, &[], mode).len() {
        0 => part.len(),
        n => n,
    });
    modes[(0..3).min_by_key(|&i| sizes[i]).unwrap()]
}

/// Encode Record 22 (`[22, base_id (u32 LE), filter, payload]`) with `base` as history.
pub fn encode_base_record(
    ws: &mut Ncm5Workspace,
    x: &[u8],
    base: &[u8],
    base_id: u32,
    ctr: bool,
) -> Option<Vec<u8>> {
    if x.len() < 256 || base.len() < 256 || x.len() > MAX_BASED || base.len() > MAX_BASED {
        return None;
    }
    // Both sides go through the filter, so shared code stays aligned.
    let (id, buf, mode) = code_filter(ws, x, ctr);
    let filtered = buf.and_then(|b| {
        let h = match mode {
            Mode::Plain => crate::asset_filter::apply_lzrange_filter(id, base).ok()?,
            _ => mode.arrange(base, false)?,
        };
        Some((id, b, h))
    });
    let payload = match &filtered {
        Some((_, b, h)) => encode_as(ws, b, h, mode),
        None => encode_as(ws, x, base, mode),
    };
    if payload.is_empty() || payload.len() + 6 >= x.len() {
        return None;
    }
    let mut out = Vec::with_capacity(payload.len() + 6);
    out.push(22);
    out.extend_from_slice(&base_id.to_le_bytes());
    out.push(filtered.map_or(mode.id(), |f| f.0));
    out.extend_from_slice(&payload);
    Some(out)
}

const MAX_BASED: usize = 2 << 20;

/// Decode the body of Record 21 (after the kind byte).
pub fn decode_record(ws: &mut Ncm5Workspace, data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    let (&filter, mut payload) = data.split_first().ok_or("short NCM5 record")?;
    ws.tracks.clear();
    if matches!(Mode::from_id(filter), Some(Mode::Dsp | Mode::Tiles(_))) {
        let (tracks, size) = crate::tracks::read(payload, n).ok_or("bad sound streams")?;
        ws.tracks = tracks;
        payload = &payload[size..];
    }
    finish(filter, payload, n, |p, mode| decode_as(ws, p, n, &[], mode))
}

/// Decode a whole Record 22 with its decoded base.
pub fn decode_base_record(
    ws: &mut Ncm5Workspace,
    data: &[u8],
    base: &[u8],
    n: usize,
) -> Result<Vec<u8>, String> {
    if data.len() < 7 || data[0] != 22 || n > MAX_BASED || base.len() > MAX_BASED {
        return Err("bad NCM5 base record".into());
    }
    ws.tracks.clear();
    let filtered = match (data[5], Mode::from_id(data[5])) {
        (0, _) => None,
        (_, Some(mode)) => mode.arrange(base, false),
        (id, None) => Some(crate::asset_filter::apply_lzrange_filter(id, base)?),
    };
    let hist = filtered.as_deref().unwrap_or(base);
    finish(data[5], &data[6..], n, |p, mode| decode_as(ws, p, n, hist, mode))
}

fn finish(
    filter: u8,
    payload: &[u8],
    n: usize,
    decode: impl FnOnce(&[u8], Mode) -> Vec<u8>,
) -> Result<Vec<u8>, String> {
    if n == 0 || payload.is_empty() {
        return Err("short NCM5 payload".into());
    }
    let out = match Mode::from_id(filter) {
        Some(mode) => {
            let out = decode(payload, mode);
            mode.arrange(&out, true).unwrap_or(out)
        }
        None => crate::asset_filter::revert_lzrange_filter(filter, decode(payload, Mode::Plain))?,
    };
    if out.len() != n {
        return Err("bad NCM5 length".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(i: usize) -> i32 {
        let r = (i as u32).wrapping_mul(0x9E37_79B1);
        let hiss = ((r ^ r >> 15).wrapping_mul(K1) >> 24) as i32;
        let tri = |p: usize, a: i32| (i as i32 % p as i32 - p as i32 / 2).abs() * a;
        tri(97, 140) + tri(61, 60) + tri(1009, 9) - 9000 + hiss
    }
    /// IMA ADPCM, low nibble first as on the DS.
    fn ima(n: usize) -> Vec<u8> {
        let (mut index, mut value) = (0i32, 0i32);
        let mut nibble = |i: usize| {
            let step = STEPS[index as usize];
            let d = tone(i) - value;
            let m = (d.abs() * 4 / step).min(7);
            let size = (step * (2 * m + 1)) >> 3;
            value += if d < 0 { -size } else { size };
            index = (index + [-1, -1, -1, -1, 2, 4, 6, 8][m as usize]).clamp(0, 88);
            (m | if d < 0 { 8 } else { 0 }) as u8
        };
        (0..n).map(|i| nibble(2 * i) | nibble(2 * i + 1) << 4).collect()
    }
    /// Frames of `codec` that hold the tone, louder and softer in turn.
    fn frames(codec: Codec, n: usize) -> Vec<u8> {
        let size = codec.frame();
        let mut out = Vec::new();
        let mut at = [0usize; 2];
        let mut past = [[0i32; 2]; 2];
        for f in 0..n / size {
            let volume = 2 + (f / 40 % 4) as i32;
            let mut nibble = |ch: usize, base: i32, scale: i32| {
                let s = tone(at[ch] + 7 * ch) * volume / 5;
                at[ch] += 1;
                let base = if base == 1 { past[ch][0] * 60 + 32 >> 6 } else { 0 };
                let v = ((s - base) as f32 / scale as f32).round().clamp(-8.0, 7.0) as i32;
                past[ch] = [base + v * scale, past[ch][0]];
                (v & 15) as u8
            };
            match codec {
                Codec::Adx { stereo } => {
                    let ch = f & usize::from(stereo);
                    let scale = 380 * volume;
                    out.extend_from_slice(&(scale as u16 - 1).to_be_bytes());
                    out.extend((0..16).map(|_| nibble(ch, 0, scale) << 4 | nibble(ch, 0, scale)));
                }
                Codec::Dtk => {
                    let head = 0x10 | (4 - volume.ilog2()) as u8;
                    let scale = 4096 >> (head & 15);
                    out.extend_from_slice(&[head; 4]);
                    out.extend((0..28).map(|_| nibble(0, 1, scale) | nibble(1, 1, scale) << 4));
                }
                Codec::Blind { size } => {
                    let shift = 9 + volume.ilog2() as u8;
                    out.push(if size == 8 { shift | 0x20 } else { shift << 4 | 2 });
                    let scale = 1 << shift;
                    out.extend((1..size).map(|_| nibble(0, 0, scale) << 4 | nibble(0, 0, scale)));
                }
            }
        }
        out
    }

    #[test]
    fn sound_is_recognized_and_roundtrips() {
        let mut ws = Ncm5Workspace::new();
        let pcm = |little: bool, step: usize| -> Vec<u8> {
            let bytes = |i: usize| {
                let b = ((tone(i / step) / (1 + i as i32 % step as i32)) as i16).to_be_bytes();
                if little { [b[1], b[0]] } else { b }
            };
            (0..30_000).flat_map(bytes).collect()
        };
        let small: Vec<u8> = (0..60_000).map(|i| (tone(i) / 80) as u8).collect();
        let layout = |wide, little, channels, skip| {
            Mode::Pcm(Layout { wide, little, channels, skip })
        };
        let voice = |codec| (frames(codec, 60_000), Mode::Voice(codec));
        let mut all = vec![
            (ima(60_000), Mode::Ima),
            voice(Codec::Adx { stereo: false }),
            voice(Codec::Adx { stereo: true }),
            voice(Codec::Dtk),
            voice(Codec::Blind { size: 8 }),
            voice(Codec::Blind { size: 9 }),
            (pcm(false, 1), layout(true, false, 1, false)),
            (pcm(true, 1), layout(true, true, 1, false)),
            (pcm(true, 1)[1..].to_vec(), layout(true, true, 1, true)),
            (pcm(false, 2), layout(true, false, 2, false)),
            (small, layout(false, false, 1, false)),
        ];
        // A stream that starts in the middle of a frame.
        for i in 1..6 {
            all.push((all[i].0[5..].to_vec(), all[i].1));
        }
        for (x, mode) in &all {
            assert_eq!(Mode::from_id(mode.id()), Some(*mode));
            let rec = encode_record(&mut ws, x, false);
            assert_eq!(rec[..2], [21, mode.id()], "{mode:?}");
            let plain = encode_as(&mut ws, x, &[], Mode::Plain);
            assert!(rec.len() < plain.len(), "{mode:?} {} {}", rec.len(), plain.len());
            assert!(decode_record(&mut ws, &rec[1..], x.len()).unwrap() == *x, "{mode:?}");
            let simd = std::mem::replace(&mut ws.simd, false);
            assert!(encode_record(&mut ws, x, false) == rec, "{mode:?}");
            ws.simd = simd;
            let base = &x[..x.len() / 2];
            let rec = encode_base_record(&mut ws, x, base, 5, false).unwrap();
            assert!(decode_base_record(&mut ws, &rec, base, x.len()).unwrap() == *x);
        }
    }

    /// Any data in any mode, as a damaged archive asks for.
    #[test]
    fn every_mode_survives_any_data() {
        let mut ws = Ncm5Workspace::new();
        let mut seed = 5;
        let mut x = sample(20_000);
        x.extend((0..6000).map(|i| if i % 700 < 350 { 0x80 } else { noise(&mut seed) | 0x70 }));
        for mode in (1..=255).filter_map(Mode::from_id).filter(|m| !matches!(m, Mode::Dsp | Mode::Tiles(_))) {
            for n in [1, 2, 3, 26_000] {
                let y = mode.arrange(&x[..n], false);
                let packed = encode_as(&mut ws, y.as_deref().unwrap_or(&x[..n]), &[], mode);
                if !packed.is_empty() {
                    let data = [&[mode.id()], &packed[..]].concat();
                    assert!(decode_record(&mut ws, &data, n).unwrap() == x[..n], "{mode:?} {n}");
                }
            }
            let mut junk = vec![mode.id()];
            junk.extend((0..3000).map(|_| noise(&mut seed)));
            decode_record(&mut ws, &junk, 9000).unwrap();
        }
        // Sound streams that were announced where there is no sound.
        use crate::tracks::{Kind, Track};
        let table: [i16; 16] = std::array::from_fn(|i| (i as i16 * 4001).wrapping_mul(if i % 2 == 0 { 1 } else { -1 }));
        let track = |at, len, phase, step, kind| Track { at, len, phase, step, kind };
        let tracks = [
            track(100, 9000, 3, 9000, Kind::Dsp(vec![table])),
            track(9101, 7000, 5, 512, Kind::Dsp(vec![table, [i16::MIN; 16]])),
            track(17_000, 7999, 1, 64, Kind::Ima { channels: 2 }),
            track(25_000, 900, 4, 9000, Kind::Brr),
        ];
        for keep in 0..=4 {
            let heads = [Planes::Pairs, Planes::Apart].map(|p| {
                let mode = Mode::Tiles(p);
                ws.tracks = tracks[..keep].to_vec();
                let packed = encode_as(&mut ws, &x, &[], mode);
                let head = [&[mode.id()], &crate::tracks::write(&tracks[..keep])[..]].concat();
                assert!(decode_record(&mut ws, &[&head[..], &packed].concat(), x.len()).unwrap() == x, "{mode:?}");
                head
            });
            for mut junk in heads {
                junk.extend((0..3000).map(|_| noise(&mut seed)));
                decode_record(&mut ws, &junk, x.len()).unwrap();
            }
            let rec = encode_heard(&mut ws, &x, false, &tracks[..keep]);
            assert!(rec[0] == 0 || decode_record(&mut ws, &rec[1..], x.len()).unwrap() == x);
            let mut junk = vec![Mode::Dsp.id()];
            junk.extend(crate::tracks::write(&tracks[..keep]));
            junk.extend((0..3000).map(|_| noise(&mut seed)));
            decode_record(&mut ws, &junk, x.len()).unwrap();
        }
    }

    /// Super Nintendo samples: every filter, sounds of several lengths, noise between them.
    fn cartridge(seed: &mut u64) -> (Vec<u8>, usize) {
        let (mut x, mut sound) = (Vec::new(), 0);
        for k in 0..40 {
            let n = 20 + k * 3;
            let mut past = [0i32; 2];
            for f in 0..n {
                let filter = f / 4 % 4;
                let shift = 8 + (f / 10 % 2) as i32;
                let flags = if f + 1 == n { 1 } else { 0 } | (k % 2 * 2) as u8;
                x.push((shift << 4) as u8 | (filter << 2) as u8 | flags);
                let mut nibble = |i: usize| {
                    let (a, b) = [(0, 0), (1920, 0), (3904, -1920), (3680, -1664)][filter];
                    let base = past[0] * a + past[1] * b >> 11;
                    let v = (tone(f * 16 + i) / 3 - base + (1 << shift >> 1) >> shift).clamp(-8, 7);
                    past = [(base + (v << shift)).clamp(-32768, 32767), past[0]];
                    (v & 15) as u8
                };
                x.extend((0..8).map(|i| nibble(2 * i) << 4 | nibble(2 * i + 1)));
            }
            sound += n * 9;
            x.extend((0..300).map(|_| noise(seed) | 1));
        }
        (x, sound)
    }

    #[test]
    fn cartridges_keep_pictures_and_sound() {
        let mut ws = Ncm5Workspace::new();
        let mut seed = 9;
        let (sounds, size) = cartridge(&mut seed);
        let found = crate::tracks::find_brr(&sounds);
        let bytes = found.iter().map(|t| t.len as usize).sum::<usize>();
        assert!(bytes >= size && bytes < size + size / 10, "{bytes} of {size}");
        // Round shapes of four colours, stored in both ways, with a little noise.
        let mut pictures = |apart: bool| -> Vec<u8> {
            (0..6000usize)
                .flat_map(|t| {
                    let mut tile = [0u8; 16];
                    for y in 0..8 {
                        for c in 0..8 {
                            let (dx, dy) = ((t % 16 * 8 + c) as i32 - 64, (t / 16 * 8 + y) as i32 % 97 - 48);
                            let far = dx * dx + dy * dy + i32::from(noise(&mut seed) >> 1) * 3;
                            let colour = (far / 700 + t as i32 / 160) as usize & 3;
                            for p in 0..2 {
                                let at = if apart { y + 8 * p } else { 2 * y + p };
                                tile[at] |= ((colour >> p & 1) << (7 - c)) as u8;
                            }
                        }
                    }
                    tile
                })
                .collect()
        };
        let (pairs, apart) = (pictures(false), pictures(true));
        let all = [
            ([&sounds[..], &pairs].concat(), Machine::Snes, 102),
            (apart.clone(), Machine::Nes, 103),
            (pairs, Machine::Other, 102),
            (apart, Machine::Other, 103),
        ];
        for (x, machine, id) in &all {
            let rec = encode_long(&mut ws, x, *machine);
            assert_eq!(rec[..2], [21, *id], "{machine:?}");
            let plain = encode_as(&mut ws, x, &[], Mode::Plain).len();
            assert!(rec.len() * 100 < plain * 98, "{machine:?} {} {plain}", rec.len());
            assert!(decode_record(&mut ws, &rec[1..], x.len()).unwrap() == *x, "{machine:?}");
            let simd = std::mem::replace(&mut ws.simd, false);
            assert!(encode_long(&mut ws, x, *machine) == rec, "{machine:?}");
            assert!(decode_record(&mut ws, &rec[1..], x.len()).unwrap() == *x, "{machine:?}");
            ws.simd = simd;
        }
        // Anything else loses next to nothing.
        let x = sample(200_000);
        let plain = encode_as(&mut ws, &x, &[], Mode::Plain).len();
        assert!(encode_long(&mut ws, &x, Machine::Other).len() * 100 < plain * 101);
        assert_eq!(encode_long(&mut ws, &[7], Machine::Snes), [0, 7]);
    }

    #[test]
    fn unknown_modes_fail() {
        let mut ws = Ncm5Workspace::new();
        for id in 0..=255u8 {
            let ok = matches!(id, 0..=16 | 64..=79 | 96..=98 | 100..=103);
            let y = decode_record(&mut ws, &[id, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 64);
            assert!(ok || y.is_err(), "{id}");
        }
    }

    /// Detection and gain on real blocks: `GCNC_BLK="file file" cargo test sound_detect -- --ignored`.
    #[test]
    #[ignore]
    fn sound_detect() {
        let mut ws = Ncm5Workspace::new();
        for path in std::env::var("GCNC_BLK").unwrap().split_whitespace() {
            let x = std::fs::read(path).unwrap();
            let mode = detect_sound(&mut ws, &x);
            let plain = encode_as(&mut ws, &x, &[], Mode::Plain).len();
            let rec = encode_record(&mut ws, &x, false);
            assert!(rec[0] != 21 || decode_record(&mut ws, &rec[1..], x.len()).unwrap() == x);
            println!("{path} {} {plain} {} {mode:?}", x.len(), rec.len());
        }
    }

    fn noise(seed: &mut u64) -> u8 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 56) as u8
    }
    /// Text, 9-byte audio-like frames, a gradient and noise.
    fn sample(n: usize) -> Vec<u8> {
        let mut s = 7;
        let mut v = Vec::with_capacity(n + 16);
        while v.len() < n {
            let i = v.len();
            match (i >> 13) & 3 {
                0 => v.extend_from_slice(format!("vtx {} {};", i / 40, i & 63).as_bytes()),
                1 => {
                    v.push(0x31);
                    for _ in 0..8 {
                        v.push(noise(&mut s) & 0x37);
                    }
                }
                2 => v.push((i >> 3) as u8),
                _ => v.push(noise(&mut s)),
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn every_length_round_trips_and_workspaces_carry_no_state() {
        let x = sample(300_000);
        let mut used = Ncm5Workspace::new();
        for n in [1, 2, 3, 7, 8, 9, 63, 64, 65, 255, 4096, 70_001, 300_000, 5] {
            let a = encode_with_base(&mut used, &x[..n], &[]);
            assert_eq!(a, encode_with_base(&mut Ncm5Workspace::new(), &x[..n], &[]), "{n}");
            assert_eq!(decode_with_base(&mut used, &a, n, &[]), &x[..n], "{n}");
        }
    }

    #[test]
    fn scalar_and_vector_paths_agree() {
        let x = sample(150_000);
        let (mut v, mut s) = (Ncm5Workspace::new(), Ncm5Workspace::new());
        s.simd = false;
        let a = encode_with_base(&mut v, &x[50_000..], &x[..50_000]);
        assert_eq!(a, encode_with_base(&mut s, &x[50_000..], &x[..50_000]));
        assert_eq!(decode_with_base(&mut s, &a, 100_000, &x[..50_000]), &x[50_000..]);
    }

    #[test]
    fn format_is_pinned() {
        // Changing this value means that existing GC14 archives can no longer be read.
        let x = sample(100_000);
        let a = encode_with_base(&mut Ncm5Workspace::new(), &x, &[]);
        assert_eq!((a.len(), crate::format::fnv1a_64(&a)), (41_904, 6_019_758_703_860_328_437));
    }

    #[test]
    fn records_with_and_without_base() {
        let mut ws = Ncm5Workspace::new();
        let base = sample(120_000);
        let mut x = base.clone();
        x.splice(500..500, *b"regional edition");
        for i in (900..x.len()).step_by(701) {
            x[i] ^= 0x15;
        }
        let alone = encode_record(&mut ws, &x, false);
        assert_eq!(alone[0], 21);
        assert_eq!(decode_record(&mut ws, &alone[1..], x.len()).unwrap(), x);
        let based = encode_base_record(&mut ws, &x, &base, 3, false).unwrap();
        assert!(based.len() * 4 < alone.len(), "{} vs {}", based.len(), alone.len());
        assert_eq!(decode_base_record(&mut ws, &based, &base, x.len()).unwrap(), x);
    }

    #[test]
    fn damaged_payloads_never_panic() {
        let mut ws = Ncm5Workspace::new();
        let x = sample(20_000);
        let good = encode_record(&mut ws, &x, false);
        let mut seed = 99;
        for i in 0..60 {
            let mut bad = good.clone();
            bad.truncate(2 + (good.len() - 2) * (i % 7) / 6);
            for _ in 0..3 {
                let at = noise(&mut seed) as usize * 97 % bad.len();
                bad[at] ^= noise(&mut seed);
            }
            let _ = decode_record(&mut ws, &bad[1..], x.len());
        }
        assert!(decode_record(&mut ws, &[], 10).is_err());
        assert!(decode_base_record(&mut ws, &[22, 0, 0], &x, 10).is_err());
    }
}
