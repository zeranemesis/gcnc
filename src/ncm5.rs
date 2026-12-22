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

const STRIDES: [usize; 16] = [2, 3, 4, 6, 8, 9, 12, 16, 18, 20, 24, 32, 36, 48, 64, 128];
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
    scores: [u32; 16],
    stride: usize,
    stride_id: usize,
    long: Vec<[u32; 4]>,
    short: Vec<[u32; 4]>,
    tiny: Vec<u32>,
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
    let lg = |x: usize| usize::BITS - x.max(1).leading_zeros();
    Dims {
        row: lg(n).clamp(12, 21) - 5, // rows of 16 bytes
        hash: lg(total).clamp(12, 22) - 5, // buckets of 4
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
            scores: [0; 16],
            stride: 4,
            stride_id: 2,
            long: Vec::new(),
            short: Vec::new(),
            tiny: Vec::new(),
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
        self.scores = [0; 16];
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
    /// GameCube DSP ADPCM: frames of 8 bytes, the first one holds predictor and scale. The block
    /// starts `phase` bytes into a frame.
    Dsp { phase: u8 },
}

/// Bytes in a DSP frame.
const FRAME: usize = 8;
const TAPS: usize = 32;

/// Quantizer steps of IMA ADPCM, growing by about 10% each.
static STEPS: [i32; 89] = {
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
    let mut heard = start; // bytes before this one went through `wave`

    while pos < end {
        let rel = pos - start;
        if I::ENC && ((rel == 16_384 && n >= 32_768) || (rel == 65_536 && n >= 131_072)) {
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
            mix_ctx(2, b2 | b3 << 8, 0),                      // orders 2 and 3 without the last byte
            mix_ctx(3, c3 | b4 << 24, b5 | b6 << 8),          // order 6
            mix_ctx(4, s1 | s2 << 8 | tag << 16, 0),          // column of the detected stride
            mix_ctx(5, b1 >> 4 | b2 & 0xF0, 0),               // high nibbles
        ];
        let el = if expected.is_some() { len_bucket(mlen) } else { 0 };
        let mut ebyte = expected.map_or(0, |e| e as u32 | 256);
        let mut c0 = 1u32;
        let mut phase = (b1 >> 4) as usize;
        let mut column = (s1 as usize >> 5) << 8;
        match mode {
            Mode::Plain => {}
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
            Mode::Dsp { phase: skip } => {
                let col = (rel + usize::from(skip)) % FRAME;
                if col == 0 {
                    let (h1, h2) = (back(FRAME), back(2 * FRAME));
                    ctx[2] = mix_ctx(2, h1 | 1 << 20, 0);
                    ctx[3] = mix_ctx(3, h1 | h2 << 8 | 1 << 20, 0);
                    ctx[4] = mix_ctx(4, h1 | (b1 >> 4) << 8 | (b2 >> 4) << 12 | 1 << 20, 0);
                    ctx[5] = mix_ctx(5, h1 & 15 | (h2 & 15) << 4 | 1 << 20, 0);
                    phase = (h1 >> 4) as usize;
                    column = 7 << 8;
                } else {
                    let head = back(col);
                    let near = if col > 1 { b1 } else { back(2) };
                    let far = if col > 2 { b2 } else { back(3) };
                    let loud = |b: u32| (b >> 4 ^ (b >> 7).wrapping_neg() & 15) + (b & 15 ^ (b >> 3 & 1).wrapping_neg() & 15);
                    ctx[0] = mix_ctx(0, head | (near & 15) << 8, 0);
                    ctx[1] = mix_ctx(1, head | (near & 0xCC) << 8 | (far & 0xCC) << 16, 0);
                    ctx[2] = mix_ctx(2, head | near << 8, 0);
                    ctx[3] = mix_ctx(3, head >> 4 | near << 8 | (far & 15) << 16, 0);
                    ctx[4] = mix_ctx(4, head | (loud(near) + loud(far)) << 8 | (near & 8) << 16, 0);
                    ctx[5] = mix_ctx(5, head | (col as u32) << 8, 0);
                    phase = (head & 15) as usize;
                    column = (col.min(6)) << 8;
                }
            }
        }
        let cal = (b1 as usize >> 6) << 8;
        lits += 1;
        let slow = (65536 / ((lits >> 5) + 6).min(256)) as u16;
        let r1 = (65536 / ((lits >> 3) + 6).min(16)) as u16;
        let r0 = (65536 / ((lits >> 2) + 6).min(16)) as u16;
        let rates = [r1, slow, slow, slow, slow, slow, slow, r0];
        let d1 = (b1 as usize) << 8;
        let sym = if I::ENC { buf[pos] as u32 } else { 0 };
        for low in 0..2u32 {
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
                ps[7] = ws.direct[ORDER0 | c];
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
                let bit = io.bit((sym >> (7 - bp)) & 1, ((p + q * 3) >> 2).clamp(32, 65504));

                let t = (bit << 16) as i32;
                S::train(&mut ws.mix_a[ma], x, ((t - squash(la) as i32) * 3) >> 4);
                S::train(&mut ws.mix_b[mb], x, ((t - squash(lb) as i32) * 3) >> 4);
                let near = si + usize::from(frac >= 128);
                let v = ws.sse[near] as i32;
                ws.sse[near] = (v + ((t - bit as i32 - v) >> 5)) as u16;
                let np = S::nudge(ps, bit, rates);
                ws.direct[d1 | c] = np[0];
                ws.direct[ORDER0 | c] = np[7];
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
        let byte = c0 as u8;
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
        let (np, nl) = probe(ws, &buf[..pos], pos, sh, mlen < 16);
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
            Self::Dsp { phase } => 32 + phase,
        }
    }
    fn from_id(id: u8) -> Option<Self> {
        match id {
            16 => Some(Self::Ima),
            32..=39 => Some(Self::Dsp { phase: id - 32 }),
            _ => None,
        }
    }
    /// Bytes in the order the model wants. Its own inverse.
    fn arrange(self, x: &[u8]) -> Option<Vec<u8>> {
        (self == Self::Ima).then(|| x.iter().map(|b| b.rotate_left(4)).collect())
    }
}

/// Smallest block worth a sound test, and the part of it that is tried.
const MIN_SOUND: usize = 4096;
const TRIAL: usize = 48 << 10;

/// Recognize sound: a cheap statistic picks a candidate, a trial on a sample confirms it.
fn detect_sound(ws: &mut Ncm5Workspace, x: &[u8]) -> Mode {
    if x.len() < MIN_SOUND {
        return Mode::Plain;
    }
    let part = &x[(x.len() - x.len().min(TRIAL)) / 2..][..x.len().min(TRIAL)];
    let skipped = (x.len() - part.len()) / 2;
    // Both kinds look like noise, except for the DSP frame headers: a column of repeated values.
    let mut counts = [[0u32; 256]; FRAME];
    for row in part.chunks_exact(FRAME) {
        for (c, &b) in counts.iter_mut().zip(row) {
            c[usize::from(b)] += 1;
        }
    }
    let rows = (part.len() / FRAME) as u64;
    let same = counts.map(|c| c.iter().map(|&n| u64::from(n) * u64::from(n)).sum::<u64>());
    let (at, &top) = same.iter().enumerate().max_by_key(|s| s.1).unwrap();
    let rest = (same.iter().sum::<u64>() - top) / (FRAME as u64 - 1);
    if rest * 256 > rows * (rows * 6 + 512) {
        return Mode::Plain;
    }
    let mut candidate = Mode::Plain;
    if top > rest * 4 {
        let phase = (FRAME - (at + skipped) % FRAME) % FRAME;
        candidate = Mode::Dsp { phase: phase as u8 };
    } else {
        // IMA: the filter guesses the sign of clear changes far better than chance.
        let mut wave = Wave::default();
        let (mut sure, mut right) = (0u32, 0u32);
        for &b in &part[..part.len().min(16 << 10)] {
            for nibble in [u32::from(b) & 15, u32::from(b) >> 4] {
                if wave.expect.abs() >= 3 {
                    sure += 1;
                    right += u32::from((wave.expect < 0) == (nibble & 8 != 0));
                }
                wave.push(nibble);
            }
        }
        if sure >= 256 && right * 100 >= sure * 80 {
            candidate = Mode::Ima;
        }
    }
    let shifted = match candidate {
        Mode::Plain => return Mode::Plain,
        Mode::Ima => Mode::Ima,
        Mode::Dsp { phase } => Mode::Dsp { phase: ((usize::from(phase) + skipped) % FRAME) as u8 },
    };
    let plain = encode_as(ws, part, &[], Mode::Plain).len();
    let arranged = shifted.arrange(part);
    let sound = encode_as(ws, arranged.as_deref().unwrap_or(part), &[], shifted).len();
    if sound != 0 && (plain == 0 || sound * 200 < plain * 199) {
        candidate
    } else {
        Mode::Plain
    }
}

/// Encode Record 21 (`[21, filter, payload]`), or Record 3 (uniform) / Record 0 (stored).
pub fn encode_record(ws: &mut Ncm5Workspace, x: &[u8], ctr: bool) -> Vec<u8> {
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
    let (mut filter, mut buf) = crate::asset_filter::select_code_filter(x, ctr);
    let mut mode = Mode::Plain;
    if filter == 0 {
        mode = detect_sound(ws, x);
        filter = mode.id();
        buf = mode.arrange(x);
    }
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
    let (id, buf) = crate::asset_filter::select_code_filter(x, ctr);
    let mut mode = Mode::Plain;
    let filtered = match (id, buf) {
        (0, _) | (_, None) => {
            mode = detect_sound(ws, x);
            mode.arrange(x).zip(mode.arrange(base)).map(|(b, h)| (mode.id(), b, h))
        }
        (id, Some(b)) => crate::asset_filter::apply_lzrange_filter(id, base).ok().map(|h| (id, b, h)),
    };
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
    let (&filter, payload) = data.split_first().ok_or("short NCM5 record")?;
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
    let filtered = match (data[5], Mode::from_id(data[5])) {
        (0, _) => None,
        (_, Some(mode)) => mode.arrange(base),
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
            mode.arrange(&out).unwrap_or(out)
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

    /// Synthetic tone coded like the DS and GameCube encoders do.
    fn sound(n: usize) -> (Vec<u8>, Vec<u8>) {
        let wave = |i: usize| {
            let r = (i as u32).wrapping_mul(0x9E37_79B1);
            let hiss = ((r ^ r >> 15).wrapping_mul(K1) >> 24) as i32;
            let tri = |p: usize, a: i32| (i as i32 % p as i32 - p as i32 / 2).abs() * a;
            tri(97, 140) + tri(61, 60) + tri(1009, 9) - 9000 + hiss
        };
        let (mut ima, mut dsp) = (Vec::new(), Vec::new());
        let (mut index, mut value) = (0i32, 0i32);
        let mut nibble = |i: usize| {
            let step = STEPS[index as usize];
            let d = wave(i) - value;
            let m = (d.abs() * 4 / step).min(7);
            let size = (step * (2 * m + 1)) >> 3;
            value += if d < 0 { -size } else { size };
            index = (index + [-1, -1, -1, -1, 2, 4, 6, 8][m as usize]).clamp(0, 88);
            (m | if d < 0 { 8 } else { 0 }) as u8
        };
        let mut s = 99u32;
        for i in 0..n {
            ima.push(nibble(2 * i) | nibble(2 * i + 1) << 4);
            s = s.wrapping_mul(0x41C6_4E6D).wrapping_add(12345);
            let r = (s >> 20) as u8;
            let loud = (i / 8 / 40) % 6;
            dsp.push(if i % 8 == 3 { (loud * 17 % 128) as u8 } else { r & [0x33, 0xFF, 0x77, 0xFF, 0x77, 0xFF][loud] });
        }
        (ima, dsp)
    }

    #[test]
    fn sound_is_recognized_and_roundtrips() {
        let mut ws = Ncm5Workspace::new();
        let (ima, dsp) = sound(60_000);
        assert_eq!(detect_sound(&mut ws, &ima), Mode::Ima);
        for (x, want) in [(&ima[..], 16), (&ima[1..5000], 16), (&dsp[..], 37), (&dsp[2..], 39)] {
            let rec = encode_record(&mut ws, x, false);
            let y = decode_record(&mut ws, &rec[1..], x.len()).unwrap();
            assert!(y == x);
            assert_eq!(rec[0], 21);
            if x.len() > 10_000 {
                assert_eq!(rec[1], want);
            }
            let simd = std::mem::replace(&mut ws.simd, false);
            assert!(encode_record(&mut ws, x, false) == rec);
            ws.simd = simd;
            let base = &x[..x.len() / 2];
            let rec = encode_base_record(&mut ws, x, base, 5, false).unwrap();
            assert!(decode_base_record(&mut ws, &rec, base, x.len()).unwrap() == x);
            assert!(rec.len() < x.len() / 2 + 2000);
        }
    }

    #[test]
    fn unknown_modes_fail() {
        let mut ws = Ncm5Workspace::new();
        for id in 0..=255u8 {
            let ok = matches!(id, 0..=16 | 32..=39);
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
        // Changing this value means that existing GC13 archives can no longer be read.
        let x = sample(100_000);
        let a = encode_with_base(&mut Ncm5Workspace::new(), &x, &[]);
        assert_eq!((a.len(), crate::format::fnv1a_64(&a)), (41_844, 11_778_993_937_444_456_152));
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
        assert_eq!(crate::ncm::parse_base_ref(&based, 4).unwrap(), 3);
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
