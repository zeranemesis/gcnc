//! 100% Pure-Integer Online Neural Context Mixing + Full-Horizon Associative Match-Attention (`NCM` v4, Record 19/20).
//!
//! Zero external crates, zero floating-point, zero static trained weight tables (`0` bytes in binary/APK),
//! 100% bit-exact deterministic across x86_64 AVX2, aarch64 ARM NEON, wasm32 SIMD128, x86, and `GCNC_SCALAR=1`.
//!
//! Architecture (v4):
//! 1. **Full-Horizon 4 MiB Associative Match-Attention Memory**:
//!    - 2-way `h3` (131K slots, <= 64 KiB), 4-way `h4` (1M slots), 2-way `h6` (262K slots), 4-way `h8` (1M slots)
//!    - Covers a full 2 MiB block + 2 MiB sliding/cross-edition base without eviction!
//!    - Sparse indexing during burst streaks keeps repeated regions searchable for future partial repeats.
//! 2. **Hierarchical 4-Scale Neural Match Gates (`64B -> 16B -> 4B -> 1B`) + Instant 1-Bit `resume_gate`**:
//!    - Skips long matches in 1 neural bit per 64 bytes; re-syncs after 1-byte point edits in 1 bit!
//! 3. **8-Input Orthogonal Contiguous Nibble-Row Neural Context Heads** (16-byte cache lines):
//!    - M0: O0 + Period-8 (`pos & 7`)
//!    - M1: O1 (exact, zero collisions)
//!    - M2: O2 `(b2, b1)`
//!    - M3: O3 `(b3, b2, b1)`
//!    - M4: O4 `(b4, b3, b2, b1)`
//!    - M5: **Online Adaptive Auto-Stride 2D/Pixel Head** (`stride` auto-selected from `[2,3,4,6,8,12,16,24,32,48,64,128]`!)
//!    - M6: Order-3 Indirect Context Model (`icm[hash(b3, b2, b1)]` + `b1`)
//!    - M7: Associative Mismatch Guidance (or Stride-2/4 gradient `(pos & 3, b4, b2, b1 - b2)`)
//! 4. **2-Stage Parallel SIMD Logistic Mixer + Pre-Stretched StateMap + 128-Context Interpolated SSE**:
//!    - Mixer A (256 heads): `(align, b1 >> 6, bit_pos, mismatch)`
//!    - Mixer B (256 heads): `(b1 >> 3, bit_pos)`
//!    - Online learned 2nd-stage integer blend -> 128-context interpolated SSE.

use crate::{
    coder::{RangeDecoder, RangeEncoder},
    fixed::{clamp_i32, sigmoid_q12, stretch_q8},
    model::{dot8_i32, simd_enabled, update8_weights_i32},
};

const NUM_MODELS: usize = 8;

// 16-byte aligned nibble-tree rows (nodes 1..16 live in one single cache line!).
const M0_ROWS: usize = 1 << 8; // 4 KiB exact (pos&7, is_low, hi_nib)
const M1_ROWS: usize = 1 << 13; // 128 KiB exact (b1, is_low, hi_nib)
const HASH_ROWS: usize = 1 << 14; // 256 KiB per hashed model (16,384 × 16-byte rows)
const HASH_MASK: usize = HASH_ROWS - 1;

const ICM_SIZE: usize = 1 << 16; // 64 KiB order-3 indirect byte table
const ICM_MASK: usize = ICM_SIZE - 1;

// Full-horizon 4 MiB associative match memory (~9.5 MiB total, bit-exact across PC & Android)
const H3_BUCKETS: usize = 1 << 16; // 2-way × 65,536 = 512 KiB
const H3_MASK: usize = H3_BUCKETS - 1;
const H4_BUCKETS: usize = 1 << 18; // 4-way × 262,144 = 4 MiB (1M slots!)
const H4_MASK: usize = H4_BUCKETS - 1;
const H6_BUCKETS: usize = 1 << 17; // 2-way × 131,072 = 1 MiB (262K slots!)
const H6_MASK: usize = H6_BUCKETS - 1;
const H8_BUCKETS: usize = 1 << 18; // 4-way × 262,144 = 4 MiB (1M slots!)
const H8_MASK: usize = H8_BUCKETS - 1;

const SSE_CTX: usize = 128; // (bit_pos 0..8) << 4 | (b1 >> 4)
const SSE_BINS: usize = 33; // logit in [-2048, +2048] -> 32 intervals + endpoint

const CAND_STRIDES: [usize; 12] = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128];

const fn build_state_next() -> [[u8; 2]; 256] {
    let mut lut = [[0u8; 2]; 256];
    let mut s = 0usize;
    while s < 256 {
        let mut bit = 0usize;
        while bit < 2 {
            let mut n0 = (s & 0x0F) as u8;
            let mut n1 = (s >> 4) as u8;
            if bit == 0 {
                if n0 < 15 {
                    n0 += 1;
                } else {
                    n0 = 10;
                    n1 >>= 1;
                }
            } else if n1 < 15 {
                n1 += 1;
            } else {
                n1 = 10;
                n0 >>= 1;
            }
            lut[s][bit] = (n1 << 4) | n0;
            bit += 1;
        }
        s += 1;
    }
    lut
}
static STATE_NEXT: [[u8; 2]; 256] = build_state_next();

const fn build_init_statemap() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut s = 0usize;
    while s < 256 {
        let n0 = (s & 0x0F) as u32;
        let n1 = (s >> 4) as u32;
        let mut p = ((2 * n1 + 1) * 4096) / (2 * (n0 + n1) + 2);
        if p < 1 {
            p = 1;
        } else if p > 4095 {
            p = 4095;
        }
        t[s] = p << 10;
        s += 1;
    }
    t
}
static INIT_STATEMAP: [u32; 256] = build_init_statemap();

const fn build_recip_lut(shift: u32, add: u32, len: usize) -> [i32; 512] {
    let mut lut = [0i32; 512];
    let mut c = 0usize;
    while c < len {
        let denom = ((c as u32 >> shift) + add) as i32;
        lut[c] = (65536 + denom / 2) / denom;
        c += 1;
    }
    lut
}
static SM_RECIP: [i32; 512] = build_recip_lut(2, 3, 512);
static SSE_RECIP: [i32; 512] = build_recip_lut(2, 4, 256);

#[inline(always)]
fn hash_u32(mut x: u32) -> usize {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x as usize
}

/// Strict pure-integer test for genuinely random / encrypted / already-zlib/JPEG data
/// (`H0 >= 7.953 bits/byte` AND `< 1.8%` 4-byte matches), so structured high-H0 game assets
/// (DSP ADPCM audio, ETC1 textures, packed meshes in `7.65..7.95 bpb`) still enter NCM!
pub fn is_truly_random(chunk: &[u8]) -> bool {
    if chunk.len() < 16_384 {
        return false;
    }
    let (h0_q8, hits) = crate::asset_filter::chunk_entropy_and_matches(chunk);
    h0_q8 >= 2036 && hits < 300
}

struct StateMap {
    /// Packed `(prob_q12 << 10) | count_0_to_511`
    t: [u32; 256],
    /// Cached `stretch_q8(prob_q12)` to avoid 64 stretch lookups per literal byte!
    s_q8: [i16; 256],
}

impl StateMap {
    fn new() -> Self {
        let mut sm = Self {
            t: INIT_STATEMAP,
            s_q8: [0; 256],
        };
        sm.sync_stretch();
        sm
    }
    fn sync_stretch(&mut self) {
        for (dst, &entry) in self.s_q8.iter_mut().zip(&self.t) {
            *dst = stretch_q8((entry >> 10).clamp(1, 4095)) as i16;
        }
    }
    fn reset(&mut self) {
        self.t = INIT_STATEMAP;
        self.sync_stretch();
    }
    #[inline(always)]
    fn predict_stretch(&self, state: u8) -> i32 {
        self.s_q8[state as usize] as i32
    }
    #[inline(always)]
    fn update(&mut self, state: u8, bit: u8) {
        let idx = state as usize;
        let e = self.t[idx];
        let p = (e >> 10) as i32;
        let c = (e & 0x3FF) as usize;
        let err = ((bit as i32) << 12) - p;
        let recip = SM_RECIP[c.min(511)];
        let new_p = clamp_i32(p + ((err * recip) >> 16), 1, 4095) as u32;
        let new_c = (c + 1).min(511) as u32;
        self.t[idx] = (new_p << 10) | new_c;
        self.s_q8[idx] = stretch_q8(new_p) as i16;
    }
}

struct MixerHead {
    w: [i32; NUM_MODELS],
    bias: i32,
    count: u16,
}

impl MixerHead {
    fn new() -> Self {
        Self {
            w: [512; NUM_MODELS],
            bias: 0,
            count: 0,
        }
    }
    fn reset(&mut self) {
        self.w = [512; NUM_MODELS];
        self.bias = 0;
        self.count = 0;
    }
    #[inline(always)]
    fn forward(&self, x: &[i32; NUM_MODELS], use_simd: bool) -> i32 {
        (dot8_i32(&self.w, x, use_simd) >> 12) + self.bias
    }
    #[inline(always)]
    fn update(&mut self, x: &[i32; NUM_MODELS], err_q12: i32, use_simd: bool) {
        let (scaled_err, bias_shift) = if self.count < 16 {
            (err_q12 << 2, 5)
        } else if self.count < 64 {
            (err_q12 << 1, 6)
        } else {
            (err_q12, 7)
        };
        if self.count < 64 {
            self.count += 1;
        }
        self.bias = clamp_i32(self.bias + (err_q12 >> bias_shift), -2048, 2048);
        update8_weights_i32::<15>(&mut self.w, x, scaled_err, use_simd);
    }
}

struct SseTable {
    /// Packed `(prob_q12 << 8) | count_0_to_255`
    t: Vec<u32>,
}

impl SseTable {
    fn new() -> Self {
        let mut s = Self {
            t: vec![0u32; SSE_CTX * SSE_BINS],
        };
        s.reset();
        s
    }
    fn reset(&mut self) {
        for ctx in 0..SSE_CTX {
            let base = ctx * SSE_BINS;
            for b in 0..SSE_BINS {
                let logit = -2048 + (b as i32) * 128;
                let p = sigmoid_q12(logit);
                self.t[base + b] = (p << 8) | 8;
            }
        }
    }
    #[inline(always)]
    fn predict(&self, ctx: usize, logit_q8: i32) -> (u32, usize, u32) {
        let shifted = (logit_q8.clamp(-2048, 2047) + 2048) as usize;
        let bin = shifted >> 7;
        let frac = (shifted & 127) as u32;
        let idx = ctx * SSE_BINS + bin;
        let p0 = self.t[idx] >> 8;
        let p1 = self.t[idx + 1] >> 8;
        let p = ((p0 * (128 - frac) + p1 * frac + 64) >> 7).clamp(1, 4095);
        (p, idx, frac)
    }
    #[inline(always)]
    fn update(&mut self, idx: usize, frac: u32, bit: u8) {
        let target = idx + usize::from(frac >= 64);
        let e = self.t[target];
        let p = (e >> 8) as i32;
        let c = (e & 0xFF) as usize;
        let err = ((bit as i32) << 12) - p;
        let recip = SSE_RECIP[c.min(255)];
        let new_p = clamp_i32(p + ((err * recip) >> 16), 1, 4095) as u32;
        let new_c = (c + 1).min(255) as u32;
        self.t[target] = (new_p << 8) | new_c;
    }
}

/// Online adaptive 2D / pixel / struct stride detector (100% pure integer, zero header bytes!).
/// Automatically locks onto RGB565 (2), RGB888 (3/6/12), RGBA8/code (4), ETC1/DSP (8),
/// ETC1A4 (16), or 2D tile/row strides (24/32/48/64/128) mid-block.
struct StrideTracker {
    scores: [u16; 12],
    best_idx: usize,
    best_stride: usize,
}

impl StrideTracker {
    fn new() -> Self {
        Self {
            scores: [0; 12],
            best_idx: 2,
            best_stride: 4,
        }
    }
    fn reset(&mut self) {
        self.scores = [0; 12];
        self.best_idx = 2;
        self.best_stride = 4;
    }
    #[inline(always)]
    fn observe(&mut self, cur: &[u8], pos: usize, byte: u8) {
        if pos < 128 || (pos & 7) != 0 {
            return;
        }
        for (k, &s) in CAND_STRIDES.iter().enumerate() {
            let prev = cur[pos - s];
            if prev == byte {
                self.scores[k] = self.scores[k].saturating_add(4);
            } else if prev.abs_diff(byte) <= 4 {
                self.scores[k] = self.scores[k].saturating_add(1);
            }
        }
        if (pos & 255) == 0 {
            let mut bi = 2usize;
            let mut bs = self.scores[2];
            for (k, sc) in self.scores.iter_mut().enumerate() {
                if *sc > bs {
                    bs = *sc;
                    bi = k;
                }
                *sc = (*sc * 3) >> 2;
            }
            self.best_idx = bi;
            self.best_stride = CAND_STRIDES[bi];
        }
    }
}

#[inline(always)]
fn update_gate_entry(entry: &mut u32, hit: u8) {
    let e = *entry;
    let p = (e >> 8) as i32;
    let c = (e & 0xFF) as usize;
    let err = ((hit as i32) << 12) - p;
    let recip = SSE_RECIP[c.min(255)];
    let new_p = clamp_i32(p + ((err * recip) >> 16), 1, 4095) as u32;
    let new_c = (c + 1).min(255) as u32;
    *entry = (new_p << 8) | new_c;
}

/// Reusable workspace for 100% Pure-Integer Neural Context Mixing (`NCM` v4).
/// ~11.5 MiB per worker thread (full 4 MiB associative horizon), zero per-block heap allocations.
pub struct NcmWorkspace {
    use_simd: bool,
    // 16-byte aligned nibble-tree state tables
    t0: Vec<u8>,  // M0_ROWS * 16 = 4 KiB
    t1: Vec<u8>,  // M1_ROWS * 16 = 128 KiB
    t2: Vec<u8>,  // HASH_ROWS * 16 = 256 KiB
    t3: Vec<u8>,  // HASH_ROWS * 16 = 256 KiB
    t4: Vec<u8>,  // HASH_ROWS * 16 = 256 KiB
    t5: Vec<u8>,  // Adaptive 2D/pixel auto-stride = 256 KiB
    t6: Vec<u8>,  // Order-3 ICM = 256 KiB
    t7: Vec<u8>,  // Stride-2/4 gradient / Mismatch = 256 KiB
    icm: Vec<u8>, // 64 KiB order-3 indirect table
    maps: [StateMap; NUM_MODELS],
    // 2-Stage Parallel SIMD Logistic Mixers
    mix_a: Vec<MixerHead>, // 256 heads: (align 0..4) << 6 | (b1 >> 6) << 4 | (bit_pos 0..8) << 1 | mismatch
    mix_b: Vec<MixerHead>, // 256 heads: (b1 >> 3) << 3 | bit_pos
    blend_w: [i16; 64],    // Learned 2nd-stage blend weight in 16..=240 (Q8)
    sse: SseTable,
    stride: StrideTracker,
    // Full-Horizon 4 MiB Associative Match-Attention memory
    h3: Vec<[u32; 2]>,
    h4: Vec<[u32; 4]>,
    h6: Vec<[u32; 2]>,
    h8: Vec<[u32; 4]>,
    // Hierarchical 4-Scale Neural Match Gates (64B -> 16B -> 4B -> 1B) + 1-bit Resume Gate
    match_gate: [u32; 128],
    resume_gate: [u32; 16],
    gate4: [u32; 16],
    gate16: [u32; 16],
    gate64: [u32; 16],
}

impl Default for NcmWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl NcmWorkspace {
    pub fn new() -> Self {
        let mut ws = Self {
            use_simd: simd_enabled(),
            t0: vec![0u8; M0_ROWS * 16],
            t1: vec![0u8; M1_ROWS * 16],
            t2: vec![0u8; HASH_ROWS * 16],
            t3: vec![0u8; HASH_ROWS * 16],
            t4: vec![0u8; HASH_ROWS * 16],
            t5: vec![0u8; HASH_ROWS * 16],
            t6: vec![0u8; HASH_ROWS * 16],
            t7: vec![0u8; HASH_ROWS * 16],
            icm: vec![0u8; ICM_SIZE],
            maps: std::array::from_fn(|_| StateMap::new()),
            mix_a: (0..256).map(|_| MixerHead::new()).collect(),
            mix_b: (0..256).map(|_| MixerHead::new()).collect(),
            blend_w: [128; 64],
            sse: SseTable::new(),
            stride: StrideTracker::new(),
            h3: vec![[0u32; 2]; H3_BUCKETS],
            h4: vec![[0u32; 4]; H4_BUCKETS],
            h6: vec![[0u32; 2]; H6_BUCKETS],
            h8: vec![[0u32; 4]; H8_BUCKETS],
            match_gate: [0u32; 128],
            resume_gate: [0u32; 16],
            gate4: [0u32; 16],
            gate16: [0u32; 16],
            gate64: [0u32; 16],
        };
        ws.reset_match_gates();
        ws
    }

    fn reset_match_gates(&mut self) {
        for (i, slot) in self.match_gate.iter_mut().enumerate() {
            let len_b = i >> 4;
            let streak_b = (i >> 1) & 7;
            let init_p = (2400 + len_b * 180 + streak_b * 140).min(4048) as u32;
            *slot = (init_p << 8) | 6;
        }
        for i in 0..16 {
            let sb = i >> 1;
            let pr = (1600 + sb * 220).min(3600) as u32;
            let p4 = (2600 + sb * 200).min(4020) as u32;
            let p16 = (2400 + sb * 220).min(4000) as u32;
            let p64 = (2200 + sb * 230).min(3980) as u32;
            self.resume_gate[i] = (pr << 8) | 6;
            self.gate4[i] = (p4 << 8) | 6;
            self.gate16[i] = (p16 << 8) | 6;
            self.gate64[i] = (p64 << 8) | 6;
        }
    }

    fn reset(&mut self) {
        self.t0.fill(0);
        self.t1.fill(0);
        self.t2.fill(0);
        self.t3.fill(0);
        self.t4.fill(0);
        self.t5.fill(0);
        self.t6.fill(0);
        self.t7.fill(0);
        self.icm.fill(0);
        for m in &mut self.maps {
            m.reset();
        }
        for h in &mut self.mix_a {
            h.reset();
        }
        for h in &mut self.mix_b {
            h.reset();
        }
        self.blend_w.fill(128);
        self.sse.reset();
        self.stride.reset();
        self.h3.fill([0; 2]);
        self.h4.fill([0; 4]);
        self.h6.fill([0; 2]);
        self.h8.fill([0; 4]);
        self.reset_match_gates();
    }

    #[inline(always)]
    fn gate_index(match_len: usize, streak: usize, align: usize) -> usize {
        let lb = match match_len {
            0..=3 => 0,
            4 => 1,
            5..=6 => 2,
            7..=10 => 3,
            11..=18 => 4,
            19..=34 => 5,
            35..=66 => 6,
            _ => 7,
        };
        let sb = match streak {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            8..=15 => 4,
            16..=31 => 5,
            32..=63 => 6,
            _ => 7,
        };
        (lb << 4) | (sb << 1) | usize::from(align == 0)
    }

    #[inline(always)]
    fn gate_predict(&self, idx: usize) -> u32 {
        (self.match_gate[idx] >> 8).clamp(1, 4095)
    }
    #[inline(always)]
    fn gate_update(&mut self, idx: usize, hit: u8) {
        update_gate_entry(&mut self.match_gate[idx], hit);
    }
    #[inline(always)]
    fn resume_predict(&self, idx: usize) -> u32 {
        (self.resume_gate[idx] >> 8).clamp(1, 4095)
    }
    #[inline(always)]
    fn resume_update(&mut self, idx: usize, hit: u8) {
        update_gate_entry(&mut self.resume_gate[idx], hit);
    }
    #[inline(always)]
    fn gate4_predict(&self, idx: usize) -> u32 {
        (self.gate4[idx] >> 8).clamp(1, 4095)
    }
    #[inline(always)]
    fn gate4_update(&mut self, idx: usize, hit: u8) {
        update_gate_entry(&mut self.gate4[idx], hit);
    }
    #[inline(always)]
    fn gate16_predict(&self, idx: usize) -> u32 {
        (self.gate16[idx] >> 8).clamp(1, 4095)
    }
    #[inline(always)]
    fn gate16_update(&mut self, idx: usize, hit: u8) {
        update_gate_entry(&mut self.gate16[idx], hit);
    }
    #[inline(always)]
    fn gate64_predict(&self, idx: usize) -> u32 {
        (self.gate64[idx] >> 8).clamp(1, 4095)
    }
    #[inline(always)]
    fn gate64_update(&mut self, idx: usize, hit: u8) {
        update_gate_entry(&mut self.gate64[idx], hit);
    }

    /// Pre-index a reference base block (sliding predecessor or cross-edition EUR/USA/JPN!)
    /// into full-horizon `h4`/`h6`/`h8` associative memory.
    fn preindex_base(&mut self, base: &[u8]) {
        if base.len() < 8 {
            return;
        }
        let step = if base.len() > (2 << 20) { 2 } else { 1 };
        let mut p = 4usize;
        while p <= base.len() {
            let k4 = u32::from_be_bytes([base[p - 4], base[p - 3], base[p - 2], base[p - 1]]);
            let s4 = hash_u32(k4) & H4_MASK;
            push_way4(&mut self.h4[s4], p as u32);
            if p >= 6 {
                let k2_hi = ((base[p - 6] as u32) << 8) | (base[p - 5] as u32);
                let k6 = k4 ^ (hash_u32(k2_hi) as u32);
                let s6 = hash_u32(k6) & H6_MASK;
                push_way2(&mut self.h6[s6], p as u32);
            }
            if p >= 8 {
                let k4_hi =
                    u32::from_be_bytes([base[p - 8], base[p - 7], base[p - 6], base[p - 5]]);
                let k8 = k4 ^ (hash_u32(k4_hi) as u32);
                let s8 = hash_u32(k8) & H8_MASK;
                push_way4(&mut self.h8[s8], p as u32);
            }
            p += step;
        }
    }
}

#[inline(always)]
fn push_way2(slot: &mut [u32; 2], pos: u32) {
    if slot[0] != 0 && pos.wrapping_sub(slot[0]) <= 1 {
        slot[0] = pos;
    } else {
        slot[1] = slot[0];
        slot[0] = pos;
    }
}

#[inline(always)]
fn push_way4(slot: &mut [u32; 4], pos: u32) {
    if slot[0] != 0 && pos.wrapping_sub(slot[0]) <= 1 {
        slot[0] = pos;
    } else {
        slot[3] = slot[2];
        slot[2] = slot[1];
        slot[1] = slot[0];
        slot[0] = pos;
    }
}

/// Unified read view over `[base | cur]` so intra-block and sliding/cross-edition base-block
/// associative matches share one single branchless address space!
#[inline(always)]
fn hist_byte(base: &[u8], cur: &[u8], abs_pos: usize) -> u8 {
    let blen = base.len();
    if abs_pos < blen {
        base[abs_pos]
    } else {
        cur[abs_pos - blen]
    }
}

#[inline(always)]
fn hist_u32_back(base: &[u8], cur: &[u8], abs_pos: usize) -> u32 {
    let b1 = hist_byte(base, cur, abs_pos - 1) as u32;
    let b2 = hist_byte(base, cur, abs_pos - 2) as u32;
    let b3 = hist_byte(base, cur, abs_pos - 3) as u32;
    let b4 = hist_byte(base, cur, abs_pos - 4) as u32;
    (b4 << 24) | (b3 << 16) | (b2 << 8) | b1
}

#[inline(always)]
fn hist_eq_slice(base: &[u8], cur: &[u8], match_pos: usize, target: &[u8]) -> bool {
    let len = target.len();
    let blen = base.len();
    if match_pos + len <= blen {
        &base[match_pos..match_pos + len] == target
    } else if match_pos >= blen {
        let s = match_pos - blen;
        &cur[s..s + len] == target
    } else {
        let split = blen - match_pos;
        base[match_pos..blen] == target[..split] && cur[..len - split] == target[split..]
    }
}

#[inline(always)]
fn hist_copy_to_out(base: &[u8], out: &mut Vec<u8>, match_pos: usize, len: usize) {
    let blen = base.len();
    if match_pos + len <= blen {
        out.extend_from_slice(&base[match_pos..match_pos + len]);
    } else if match_pos >= blen {
        let s = match_pos - blen;
        out.extend_from_within(s..s + len);
    } else {
        let split = blen - match_pos;
        out.extend_from_slice(&base[match_pos..blen]);
        out.extend_from_within(..len - split);
    }
}

#[inline(always)]
fn back_extend(
    base: &[u8],
    cur: &[u8],
    cp: usize,
    abs_pos: usize,
    base_len: usize,
    max_extra: usize,
) -> usize {
    let lim = cp.min(abs_pos).saturating_sub(base_len).min(max_extra);
    let mut k = 0usize;
    while k < lim
        && hist_byte(base, cur, cp - base_len - 1 - k)
            == hist_byte(base, cur, abs_pos - base_len - 1 - k)
    {
        k += 1;
    }
    base_len + k
}

#[inline(always)]
fn icm_index(b3: u32, b2: u32, b1: u32) -> usize {
    hash_u32((b3 << 16) | (b2 << 8) | b1) & ICM_MASK
}

/// Fast index-only update for sparse positions inside long burst gates (`gate4/16/64`).
#[inline(always)]
fn index_pos_fast(ws: &mut NcmWorkspace, base: &[u8], cur: &[u8], abs_pos: usize) {
    if abs_pos < base.len() + 8 {
        return;
    }
    let k4 = hist_u32_back(base, cur, abs_pos);
    let s4 = hash_u32(k4) & H4_MASK;
    push_way4(&mut ws.h4[s4], abs_pos as u32);
    let k4_hi = hist_u32_back(base, cur, abs_pos - 4);
    let k8 = k4 ^ (hash_u32(k4_hi) as u32);
    let s8 = hash_u32(k8) & H8_MASK;
    push_way4(&mut ws.h8[s8], abs_pos as u32);
}

#[inline(always)]
fn probe_match(
    ws: &mut NcmWorkspace,
    base: &[u8],
    cur: &[u8],
    abs_pos: usize,
    need_match: bool,
) -> (usize, usize) {
    let total_avail = base.len() + cur.len();
    let cur_pos = abs_pos - base.len();
    if cur_pos < 3 {
        return (0, 0);
    }

    let b1 = hist_byte(base, cur, abs_pos - 1) as u32;
    let b2 = hist_byte(base, cur, abs_pos - 2) as u32;
    let b3 = hist_byte(base, cur, abs_pos - 3) as u32;
    let k3 = (b3 << 16) | (b2 << 8) | b1;
    let s3 = hash_u32(k3) & H3_MASK;

    let mut found_pos = 0usize;
    let mut found_len = 0usize;

    if cur_pos >= 8 {
        let k4 = ((hist_byte(base, cur, abs_pos - 4) as u32) << 24) | k3;
        let k4_hi = hist_u32_back(base, cur, abs_pos - 4);
        let k8 = k4 ^ (hash_u32(k4_hi) as u32);
        let s8 = hash_u32(k8) & H8_MASK;
        if need_match {
            let cand8 = ws.h8[s8];
            for &c in &cand8 {
                let cp = c as usize;
                if cp >= 8
                    && cp < abs_pos
                    && cp < total_avail
                    && hist_u32_back(base, cur, cp) == k4
                    && hist_u32_back(base, cur, cp - 4) == k4_hi
                {
                    let len = back_extend(base, cur, cp, abs_pos, 8, 16);
                    if len > found_len {
                        found_pos = cp;
                        found_len = len;
                        if len >= 24 {
                            break;
                        }
                    }
                }
            }
        }
        push_way4(&mut ws.h8[s8], abs_pos as u32);
    }

    if cur_pos >= 6 {
        let k4 = ((hist_byte(base, cur, abs_pos - 4) as u32) << 24) | k3;
        let b5 = hist_byte(base, cur, abs_pos - 5) as u32;
        let b6 = hist_byte(base, cur, abs_pos - 6) as u32;
        let k2_hi = (b6 << 8) | b5;
        let k6 = k4 ^ (hash_u32(k2_hi) as u32);
        let s6 = hash_u32(k6) & H6_MASK;
        if need_match && found_len < 8 {
            let cand6 = ws.h6[s6];
            for &c in &cand6 {
                let cp = c as usize;
                if cp >= 6
                    && cp < abs_pos
                    && cp < total_avail
                    && hist_u32_back(base, cur, cp) == k4
                    && hist_byte(base, cur, cp - 5) as u32 == b5
                    && hist_byte(base, cur, cp - 6) as u32 == b6
                {
                    let len = back_extend(base, cur, cp, abs_pos, 6, 14);
                    if len > found_len {
                        found_pos = cp;
                        found_len = len;
                        if len >= 20 {
                            break;
                        }
                    }
                }
            }
        }
        push_way2(&mut ws.h6[s6], abs_pos as u32);
    }

    if cur_pos >= 4 {
        let k4 = ((hist_byte(base, cur, abs_pos - 4) as u32) << 24) | k3;
        let s4 = hash_u32(k4) & H4_MASK;
        if need_match && found_len < 6 {
            let cand4 = ws.h4[s4];
            for &c in &cand4 {
                let cp = c as usize;
                if cp >= 4 && cp < abs_pos && cp < total_avail && hist_u32_back(base, cur, cp) == k4
                {
                    let len = back_extend(base, cur, cp, abs_pos, 4, 12);
                    if len > found_len {
                        found_pos = cp;
                        found_len = len;
                        if len >= 16 {
                            break;
                        }
                    }
                }
            }
        }
        push_way4(&mut ws.h4[s4], abs_pos as u32);
    }

    if need_match && found_len == 0 {
        let cand3 = ws.h3[s3];
        for &c in &cand3 {
            let cp = c as usize;
            if cp >= 3
                && cp < abs_pos
                && abs_pos - cp <= 65_536
                && cp < total_avail
                && hist_byte(base, cur, cp - 1) as u32 == b1
                && hist_byte(base, cur, cp - 2) as u32 == b2
                && hist_byte(base, cur, cp - 3) as u32 == b3
            {
                found_pos = cp;
                found_len = 3;
                break;
            }
        }
    }
    push_way2(&mut ws.h3[s3], abs_pos as u32);

    (found_pos, found_len)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn process_nibble<const IS_LOW: bool>(
    ws: &mut NcmWorkspace,
    hi_nib: u8,
    pos8: usize,
    b1: u32,
    b2: u32,
    b3: u32,
    b4: u32,
    bs: u32,
    bs2: u32,
    stride_tag: u32,
    icm_guess: u32,
    mismatch: Option<u8>,
    mut code_bit: impl FnMut(usize, u32) -> u8,
) -> u8 {
    let low_flag = usize::from(IS_LOW);
    let hi = if IS_LOW { hi_nib as usize } else { 0 };
    let nib_mix = ((low_flag as u32) << 4) | (hi as u32);
    let align = pos8 & 3;

    // 8 orthogonal contiguous 16-byte row offsets computed ONCE per nibble:
    let r0 = ((pos8 << 5) | (low_flag << 4) | hi) << 4;
    let r1 = (((b1 as usize) << 5) | (low_flag << 4) | hi) << 4;
    let r2 = (hash_u32((b2 << 13) | (b1 << 5) | nib_mix) & HASH_MASK) << 4;
    let r3 = (hash_u32((b3 << 21) ^ (b2 << 13) ^ (b1 << 5) ^ nib_mix) & HASH_MASK) << 4;
    let r4 =
        ((hash_u32((b4 << 24) | (b3 << 16) | (b2 << 8) | b1) ^ hash_u32(nib_mix)) & HASH_MASK) << 4;
    // M5: Online Adaptive Auto-Stride 2D/Pixel Head (RGB565 / RGB888 / RGBA8 / ETC1 / ETC1A4 / 2D rows!)
    let ds = bs.wrapping_sub(bs2) & 0xFF;
    let r5 = (hash_u32((stride_tag << 26) ^ (bs << 16) ^ (bs2 << 8) ^ ds ^ (nib_mix << 21))
        & HASH_MASK)
        << 4;
    // M6: Order-3 indirect context model (icm[hash(b3,b2,b1)] + b1)
    let r6 = (hash_u32((icm_guess << 13) | (b1 << 5) | nib_mix) & HASH_MASK) << 4;
    // M7: Stride-2/4 + gradient
    let d12 = b1.wrapping_sub(b2) & 0xFF;
    let r7 = (hash_u32(((align as u32) << 29) ^ (b4 << 16) ^ (b2 << 8) ^ d12 ^ (nib_mix << 24))
        & HASH_MASK)
        << 4;

    let mut nib_ctx = 1usize;
    let mut mismatch_alive = mismatch.is_some();
    let mm_byte = mismatch.unwrap_or(0);
    if IS_LOW && mismatch_alive && (mm_byte >> 4) != hi_nib {
        mismatch_alive = false;
    }

    let use_simd = ws.use_simd;
    let b1_hi2 = (b1 as usize) >> 6;
    let b1_hi3 = (b1 as usize) >> 5;
    let b1_hi4 = (b1 as usize) >> 4;
    let b1_hi5 = (b1 as usize) >> 3;
    let base_bit = if IS_LOW { 4 } else { 0 };

    for local_bit in 0..4usize {
        let bit_pos = base_bit + local_bit;
        let s0 = ws.t0[r0 + nib_ctx];
        let s1 = ws.t1[r1 + nib_ctx];
        let s2 = ws.t2[r2 + nib_ctx];
        let s3 = ws.t3[r3 + nib_ctx];
        let s4 = ws.t4[r4 + nib_ctx];
        let s5 = ws.t5[r5 + nib_ctx];
        let s6 = ws.t6[r6 + nib_ctx];
        let s7 = ws.t7[r7 + nib_ctx];

        let in7 = if mismatch_alive {
            let mbit = (mm_byte >> (7 - bit_pos)) & 1;
            if mbit != 0 {
                560
            } else {
                -560
            }
        } else {
            ws.maps[7].predict_stretch(s7)
        };

        let inputs = [
            ws.maps[0].predict_stretch(s0),
            ws.maps[1].predict_stretch(s1),
            ws.maps[2].predict_stretch(s2),
            ws.maps[3].predict_stretch(s3),
            ws.maps[4].predict_stretch(s4),
            ws.maps[5].predict_stretch(s5),
            ws.maps[6].predict_stretch(s6),
            in7,
        ];

        // 2-Stage Parallel SIMD Logistic Mixer
        let head_a = (align << 6) | (b1_hi2 << 4) | (bit_pos << 1) | usize::from(mismatch_alive);
        let head_b = (b1_hi5 << 3) | bit_pos;
        let logit_a = ws.mix_a[head_a].forward(&inputs, use_simd);
        let logit_b = ws.mix_b[head_b].forward(&inputs, use_simd);
        let b_idx = (bit_pos << 3) | b1_hi3;
        let alpha = ws.blend_w[b_idx] as i32;
        let logit = (logit_a * alpha + logit_b * (256 - alpha) + 128) >> 8;
        let p_nn = sigmoid_q12(logit);

        // 128-context interpolated SSE calibration (75/25 blend)
        let sse_ctx = (bit_pos << 4) | b1_hi4;
        let (p_sse, sse_idx, sse_frac) = ws.sse.predict(sse_ctx, logit);
        let p_final = ((p_sse * 3 + p_nn + 2) >> 2).clamp(1, 4095);

        let bit = code_bit(bit_pos, p_final);

        // Adaptive online backpropagation (both mixers + 2nd-stage blend!)
        let target = (bit as i32) << 12;
        let err_a = target - (sigmoid_q12(logit_a) as i32);
        let err_b = target - (sigmoid_q12(logit_b) as i32);
        ws.mix_a[head_a].update(&inputs, err_a, use_simd);
        ws.mix_b[head_b].update(&inputs, err_b, use_simd);
        // Move 2nd-stage blend weight toward whichever mixer had lower error
        let d_err = err_b.abs() - err_a.abs();
        let step = if d_err > 128 {
            2
        } else if d_err < -128 {
            -2
        } else {
            0
        };
        ws.blend_w[b_idx] = clamp_i32(alpha + step, 24, 232) as i16;

        ws.sse.update(sse_idx, sse_frac, bit);

        ws.maps[0].update(s0, bit);
        ws.maps[1].update(s1, bit);
        ws.maps[2].update(s2, bit);
        ws.maps[3].update(s3, bit);
        ws.maps[4].update(s4, bit);
        ws.maps[5].update(s5, bit);
        ws.maps[6].update(s6, bit);
        if !mismatch_alive {
            ws.maps[7].update(s7, bit);
            ws.t7[r7 + nib_ctx] = STATE_NEXT[s7 as usize][bit as usize];
        } else if bit != ((mm_byte >> (7 - bit_pos)) & 1) {
            mismatch_alive = false;
        }

        ws.t0[r0 + nib_ctx] = STATE_NEXT[s0 as usize][bit as usize];
        ws.t1[r1 + nib_ctx] = STATE_NEXT[s1 as usize][bit as usize];
        ws.t2[r2 + nib_ctx] = STATE_NEXT[s2 as usize][bit as usize];
        ws.t3[r3 + nib_ctx] = STATE_NEXT[s3 as usize][bit as usize];
        ws.t4[r4 + nib_ctx] = STATE_NEXT[s4 as usize][bit as usize];
        ws.t5[r5 + nib_ctx] = STATE_NEXT[s5 as usize][bit as usize];
        ws.t6[r6 + nib_ctx] = STATE_NEXT[s6 as usize][bit as usize];

        nib_ctx = (nib_ctx << 1) | (bit as usize);
    }

    (nib_ctx - 16) as u8
}

/// Encode `x` (optionally conditioned on a reference `base` block via associative neural memory).
/// Returns an empty `Vec` if early-bailout triggers on an incompressible/encrypted block.
pub fn encode_with_base(ws: &mut NcmWorkspace, x: &[u8], base: &[u8]) -> Vec<u8> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    ws.reset();
    if !base.is_empty() {
        ws.preindex_base(base);
    }

    let mut enc = RangeEncoder::new(n / 2 + 64);
    let blen = base.len();
    let mut match_pos = 0usize;
    let mut match_len = 0usize;
    let mut streak = 0usize;
    let mut resume_pos = 0usize;
    let mut resume_len = 0usize;
    let mut last_dist = 0usize;
    let mut last_dist_hits = 0usize;
    let mut skip_burst64 = false;
    let mut skip_burst16 = false;
    let mut skip_burst4 = false;
    let mut bail1 = false;
    let mut bail2 = false;
    let mut pos = 0usize;

    while pos < n {
        if !bail1 && pos >= 16_384 && n >= 32_768 {
            bail1 = true;
            if enc.len() * 100 >= pos * 99 && crate::asset_filter::is_incompressible_fast(&x[pos..])
            {
                return Vec::new();
            }
        }
        if !bail2 && pos >= 65_536 && n >= 131_072 {
            bail2 = true;
            if enc.len() * 100 >= pos * 99 {
                return Vec::new();
            }
        }

        let abs_pos = blen + pos;
        let pos8 = pos & 7;
        let align = pos & 3;

        // 1. Hierarchical 4-Scale Neural Burst Gates (64B -> 16B -> 4B -> 1B)
        if match_len >= 3 && match_pos < abs_pos {
            // 1a. 64-byte Neural Burst Gate
            if !skip_burst64 && streak >= 96 && pos + 64 <= n && match_pos + 64 <= abs_pos {
                let g64 = ((streak >> 6).min(7) << 1) | usize::from(align == 0);
                let p64 = ws.gate64_predict(g64);
                let hit64 = u8::from(hist_eq_slice(base, x, match_pos, &x[pos..pos + 64]));
                enc.encode_bit(hit64, p64);
                ws.gate64_update(g64, hit64);
                if hit64 == 1 {
                    last_dist = abs_pos - match_pos;
                    last_dist_hits = 0;
                    match_pos += 64;
                    match_len = (match_len + 64).min(4096);
                    streak = (streak + 64).min(4096);
                    resume_pos = 0;
                    // Sparsely index every 16th byte so long matches remain searchable!
                    for step in (16..=64).step_by(16) {
                        index_pos_fast(ws, base, &x[..pos + step], abs_pos + step);
                    }
                    pos += 64;
                    if pos >= 4 {
                        let ii = icm_index(x[pos - 4] as u32, x[pos - 3] as u32, x[pos - 2] as u32);
                        ws.icm[ii] = x[pos - 1];
                    }
                    continue;
                } else {
                    skip_burst64 = true;
                }
            }

            // 1b. 16-byte Neural Burst Gate
            if !skip_burst16 && streak >= 32 && pos + 16 <= n && match_pos + 16 <= abs_pos {
                let g16 = ((streak >> 5).min(7) << 1) | usize::from(align == 0);
                let p16 = ws.gate16_predict(g16);
                let hit16 = u8::from(hist_eq_slice(base, x, match_pos, &x[pos..pos + 16]));
                enc.encode_bit(hit16, p16);
                ws.gate16_update(g16, hit16);
                if hit16 == 1 {
                    last_dist = abs_pos - match_pos;
                    last_dist_hits = 0;
                    match_pos += 16;
                    match_len = (match_len + 16).min(4096);
                    streak = (streak + 16).min(4096);
                    resume_pos = 0;
                    index_pos_fast(ws, base, &x[..pos + 8], abs_pos + 8);
                    index_pos_fast(ws, base, &x[..pos + 16], abs_pos + 16);
                    pos += 16;
                    if pos >= 4 {
                        let ii = icm_index(x[pos - 4] as u32, x[pos - 3] as u32, x[pos - 2] as u32);
                        ws.icm[ii] = x[pos - 1];
                    }
                    continue;
                } else {
                    skip_burst16 = true;
                }
            }

            // 1c. 4-byte Neural Burst Gate
            if !skip_burst4 && streak >= 8 && pos + 4 <= n && match_pos + 4 <= abs_pos {
                let g4 = ((streak >> 3).min(7) << 1) | usize::from(align == 0);
                let p4 = ws.gate4_predict(g4);
                let hit4 = u8::from(hist_eq_slice(base, x, match_pos, &x[pos..pos + 4]));
                enc.encode_bit(hit4, p4);
                ws.gate4_update(g4, hit4);
                if hit4 == 1 {
                    last_dist = abs_pos - match_pos;
                    last_dist_hits = 0;
                    match_pos += 4;
                    match_len = (match_len + 4).min(4096);
                    streak = (streak + 4).min(4096);
                    resume_pos = 0;
                    index_pos_fast(ws, base, &x[..pos + 4], abs_pos + 4);
                    pos += 4;
                    if pos >= 4 {
                        let ii = icm_index(x[pos - 4] as u32, x[pos - 3] as u32, x[pos - 2] as u32);
                        ws.icm[ii] = x[pos - 1];
                    }
                    continue;
                } else {
                    skip_burst4 = true;
                }
            }
        }

        let byte = x[pos];

        // 1d. 1-byte Neural Whole-Byte Match Gate (OR Instant 1-Bit Skip-1 Resume Gate!)
        let mut mismatch: Option<u8> = None;
        if match_len >= 3 && match_pos < abs_pos {
            let expected = hist_byte(base, x, match_pos);
            let gidx = NcmWorkspace::gate_index(match_len, streak, align);
            let p_hit = ws.gate_predict(gidx);
            let hit = u8::from(byte == expected);
            enc.encode_bit(hit, p_hit);
            ws.gate_update(gidx, hit);

            if hit == 1 {
                last_dist = abs_pos - match_pos;
                last_dist_hits = 0;
                match_pos += 1;
                match_len = (match_len + 1).min(4096);
                streak = (streak + 1).min(4096);
                resume_pos = 0;
                if pos >= 3 {
                    let ii = icm_index(x[pos - 3] as u32, x[pos - 2] as u32, x[pos - 1] as u32);
                    ws.icm[ii] = byte;
                }
                if streak <= 8 {
                    let _ = probe_match(ws, base, &x[..pos + 1], abs_pos + 1, false);
                }
                pos += 1;
                continue;
            } else {
                last_dist = abs_pos - match_pos;
                last_dist_hits = 0;
                mismatch = Some(expected);
                if match_len >= 4 && match_pos + 1 < abs_pos {
                    resume_pos = match_pos + 1;
                    resume_len = match_len.min(32);
                } else {
                    resume_pos = 0;
                }
                match_len = 0;
                streak = 0;
                skip_burst64 = false;
                skip_burst16 = false;
                skip_burst4 = false;
            }
        } else if resume_pos > 0 && resume_pos < abs_pos {
            // Instant 1-bit skip-1 neural resume gate! Re-syncs point edits in 1 bit instead of 8!
            let expected = hist_byte(base, x, resume_pos);
            let ridx = ((resume_len >> 2).min(7) << 1) | usize::from(align == 0);
            let p_res = ws.resume_predict(ridx);
            let hit = u8::from(byte == expected);
            enc.encode_bit(hit, p_res);
            ws.resume_update(ridx, hit);

            if hit == 1 {
                last_dist = abs_pos - resume_pos;
                last_dist_hits = 0;
                match_pos = resume_pos + 1;
                match_len = (resume_len + 1).min(4096);
                streak = 2;
                resume_pos = 0;
                skip_burst64 = false;
                skip_burst16 = false;
                skip_burst4 = false;
                if pos >= 3 {
                    let ii = icm_index(x[pos - 3] as u32, x[pos - 2] as u32, x[pos - 1] as u32);
                    ws.icm[ii] = byte;
                }
                let _ = probe_match(ws, base, &x[..pos + 1], abs_pos + 1, false);
                pos += 1;
                continue;
            } else {
                mismatch = Some(expected);
                resume_pos = 0;
            }
        }

        // 2. Full 8-input 2-Stage SIMD Neural Context Mixer + Auto-Stride + SSE
        let b1 = if pos >= 1 { x[pos - 1] as u32 } else { 0 };
        let b2 = if pos >= 2 { x[pos - 2] as u32 } else { 0 };
        let b3 = if pos >= 3 { x[pos - 3] as u32 } else { 0 };
        let b4 = if pos >= 4 { x[pos - 4] as u32 } else { 0 };
        let st = ws.stride.best_stride;
        let bs = if pos >= st { x[pos - st] as u32 } else { 0 };
        let bs2 = if pos >= st * 2 {
            x[pos - st * 2] as u32
        } else {
            0
        };
        let stride_tag = ((ws.stride.best_idx as u32) << 2) | ((pos % st) as u32 & 3);
        let ii = icm_index(b3, b2, b1);
        let icm_guess = ws.icm[ii] as u32;

        let hi_nib = process_nibble::<false>(
            ws,
            0,
            pos8,
            b1,
            b2,
            b3,
            b4,
            bs,
            bs2,
            stride_tag,
            icm_guess,
            mismatch,
            |bit_pos, p| {
                let bit = (byte >> (7 - bit_pos)) & 1;
                enc.encode_bit(bit, p);
                bit
            },
        );
        let _lo_nib = process_nibble::<true>(
            ws,
            hi_nib,
            pos8,
            b1,
            b2,
            b3,
            b4,
            bs,
            bs2,
            stride_tag,
            icm_guess,
            mismatch,
            |bit_pos, p| {
                let bit = (byte >> (7 - bit_pos)) & 1;
                enc.encode_bit(bit, p);
                bit
            },
        );

        if pos >= 3 {
            ws.icm[ii] = byte;
        }
        ws.stride.observe(x, pos, byte);

        // Update associative memory and acquire a match (only override pending resume_pos if nl >= 4!)
        let (np, nl) = probe_match(ws, base, &x[..pos + 1], abs_pos + 1, match_len < 3);
        if nl >= 4 || (nl >= 3 && resume_pos == 0) {
            match_pos = np;
            match_len = nl;
            streak = 0;
            resume_pos = 0;
            last_dist_hits = 0;
            skip_burst64 = false;
            skip_burst16 = false;
            skip_burst4 = false;
        } else if resume_pos == 0 && last_dist > 0 && abs_pos >= last_dist {
            if byte == hist_byte(base, x, abs_pos - last_dist) {
                last_dist_hits += 1;
                if last_dist_hits >= 2 {
                    match_pos = abs_pos + 1 - last_dist;
                    match_len = 4;
                    streak = 1;
                    last_dist_hits = 0;
                    skip_burst64 = false;
                    skip_burst16 = false;
                    skip_burst4 = false;
                }
            } else {
                last_dist_hits = 0;
            }
        }
        pos += 1;
    }

    enc.finish()
}

/// Encode a standalone block `x` with 100% pure-integer NCM.
pub fn encode_with(ws: &mut NcmWorkspace, x: &[u8]) -> Vec<u8> {
    encode_with_base(ws, x, &[])
}

/// Decode `n` bytes from an NCM stream (with optional reference `base` block).
pub fn decode_with_base(
    ws: &mut NcmWorkspace,
    src: &[u8],
    n: usize,
    base: &[u8],
) -> Result<Vec<u8>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if src.len() < 4 {
        return Err("short NCM stream".into());
    }
    ws.reset();
    if !base.is_empty() {
        ws.preindex_base(base);
    }

    let mut dec = RangeDecoder::new(src);
    let mut out = Vec::with_capacity(n);
    let blen = base.len();
    let mut match_pos = 0usize;
    let mut match_len = 0usize;
    let mut streak = 0usize;
    let mut resume_pos = 0usize;
    let mut resume_len = 0usize;
    let mut last_dist = 0usize;
    let mut last_dist_hits = 0usize;
    let mut skip_burst64 = false;
    let mut skip_burst16 = false;
    let mut skip_burst4 = false;
    let mut pos = 0usize;

    while pos < n {
        let abs_pos = blen + pos;
        let pos8 = pos & 7;
        let align = pos & 3;

        // 1. Hierarchical 4-Scale Neural Burst Gates (64B -> 16B -> 4B -> 1B)
        if match_len >= 3 && match_pos < abs_pos {
            if !skip_burst64 && streak >= 96 && pos + 64 <= n && match_pos + 64 <= abs_pos {
                let g64 = ((streak >> 6).min(7) << 1) | usize::from(align == 0);
                let p64 = ws.gate64_predict(g64);
                let hit64 = dec.decode_bit(p64);
                ws.gate64_update(g64, hit64);
                if hit64 == 1 {
                    hist_copy_to_out(base, &mut out, match_pos, 64);
                    last_dist = abs_pos - match_pos;
                    last_dist_hits = 0;
                    match_pos += 64;
                    match_len = (match_len + 64).min(4096);
                    streak = (streak + 64).min(4096);
                    resume_pos = 0;
                    for step in (16..=64).step_by(16) {
                        index_pos_fast(ws, base, &out[..pos + step], abs_pos + step);
                    }
                    pos += 64;
                    if pos >= 4 {
                        let ii = icm_index(
                            out[pos - 4] as u32,
                            out[pos - 3] as u32,
                            out[pos - 2] as u32,
                        );
                        ws.icm[ii] = out[pos - 1];
                    }
                    continue;
                } else {
                    skip_burst64 = true;
                }
            }

            if !skip_burst16 && streak >= 32 && pos + 16 <= n && match_pos + 16 <= abs_pos {
                let g16 = ((streak >> 5).min(7) << 1) | usize::from(align == 0);
                let p16 = ws.gate16_predict(g16);
                let hit16 = dec.decode_bit(p16);
                ws.gate16_update(g16, hit16);
                if hit16 == 1 {
                    hist_copy_to_out(base, &mut out, match_pos, 16);
                    last_dist = abs_pos - match_pos;
                    last_dist_hits = 0;
                    match_pos += 16;
                    match_len = (match_len + 16).min(4096);
                    streak = (streak + 16).min(4096);
                    resume_pos = 0;
                    index_pos_fast(ws, base, &out[..pos + 8], abs_pos + 8);
                    index_pos_fast(ws, base, &out[..pos + 16], abs_pos + 16);
                    pos += 16;
                    if pos >= 4 {
                        let ii = icm_index(
                            out[pos - 4] as u32,
                            out[pos - 3] as u32,
                            out[pos - 2] as u32,
                        );
                        ws.icm[ii] = out[pos - 1];
                    }
                    continue;
                } else {
                    skip_burst16 = true;
                }
            }

            if !skip_burst4 && streak >= 8 && pos + 4 <= n && match_pos + 4 <= abs_pos {
                let g4 = ((streak >> 3).min(7) << 1) | usize::from(align == 0);
                let p4 = ws.gate4_predict(g4);
                let hit4 = dec.decode_bit(p4);
                ws.gate4_update(g4, hit4);
                if hit4 == 1 {
                    hist_copy_to_out(base, &mut out, match_pos, 4);
                    last_dist = abs_pos - match_pos;
                    last_dist_hits = 0;
                    match_pos += 4;
                    match_len = (match_len + 4).min(4096);
                    streak = (streak + 4).min(4096);
                    resume_pos = 0;
                    index_pos_fast(ws, base, &out[..pos + 4], abs_pos + 4);
                    pos += 4;
                    if pos >= 4 {
                        let ii = icm_index(
                            out[pos - 4] as u32,
                            out[pos - 3] as u32,
                            out[pos - 2] as u32,
                        );
                        ws.icm[ii] = out[pos - 1];
                    }
                    continue;
                } else {
                    skip_burst4 = true;
                }
            }
        }

        let mut mismatch: Option<u8> = None;
        if match_len >= 3 && match_pos < abs_pos {
            let expected = hist_byte(base, &out, match_pos);
            let gidx = NcmWorkspace::gate_index(match_len, streak, align);
            let p_hit = ws.gate_predict(gidx);
            let hit = dec.decode_bit(p_hit);
            ws.gate_update(gidx, hit);

            if hit == 1 {
                out.push(expected);
                last_dist = abs_pos - match_pos;
                last_dist_hits = 0;
                match_pos += 1;
                match_len = (match_len + 1).min(4096);
                streak = (streak + 1).min(4096);
                resume_pos = 0;
                if pos >= 3 {
                    let ii = icm_index(
                        out[pos - 3] as u32,
                        out[pos - 2] as u32,
                        out[pos - 1] as u32,
                    );
                    ws.icm[ii] = expected;
                }
                if streak <= 8 {
                    let _ = probe_match(ws, base, &out, abs_pos + 1, false);
                }
                pos += 1;
                continue;
            } else {
                last_dist = abs_pos - match_pos;
                last_dist_hits = 0;
                mismatch = Some(expected);
                if match_len >= 4 && match_pos + 1 < abs_pos {
                    resume_pos = match_pos + 1;
                    resume_len = match_len.min(32);
                } else {
                    resume_pos = 0;
                }
                match_len = 0;
                streak = 0;
                skip_burst64 = false;
                skip_burst16 = false;
                skip_burst4 = false;
            }
        } else if resume_pos > 0 && resume_pos < abs_pos {
            let expected = hist_byte(base, &out, resume_pos);
            let ridx = ((resume_len >> 2).min(7) << 1) | usize::from(align == 0);
            let p_res = ws.resume_predict(ridx);
            let hit = dec.decode_bit(p_res);
            ws.resume_update(ridx, hit);

            if hit == 1 {
                out.push(expected);
                last_dist = abs_pos - resume_pos;
                last_dist_hits = 0;
                match_pos = resume_pos + 1;
                match_len = (resume_len + 1).min(4096);
                streak = 2;
                resume_pos = 0;
                skip_burst64 = false;
                skip_burst16 = false;
                skip_burst4 = false;
                if pos >= 3 {
                    let ii = icm_index(
                        out[pos - 3] as u32,
                        out[pos - 2] as u32,
                        out[pos - 1] as u32,
                    );
                    ws.icm[ii] = expected;
                }
                let _ = probe_match(ws, base, &out, abs_pos + 1, false);
                pos += 1;
                continue;
            } else {
                mismatch = Some(expected);
                resume_pos = 0;
            }
        }

        let b1 = if pos >= 1 { out[pos - 1] as u32 } else { 0 };
        let b2 = if pos >= 2 { out[pos - 2] as u32 } else { 0 };
        let b3 = if pos >= 3 { out[pos - 3] as u32 } else { 0 };
        let b4 = if pos >= 4 { out[pos - 4] as u32 } else { 0 };
        let st = ws.stride.best_stride;
        let bs = if pos >= st { out[pos - st] as u32 } else { 0 };
        let bs2 = if pos >= st * 2 {
            out[pos - st * 2] as u32
        } else {
            0
        };
        let stride_tag = ((ws.stride.best_idx as u32) << 2) | ((pos % st) as u32 & 3);
        let ii = icm_index(b3, b2, b1);
        let icm_guess = ws.icm[ii] as u32;

        let hi_nib = process_nibble::<false>(
            ws,
            0,
            pos8,
            b1,
            b2,
            b3,
            b4,
            bs,
            bs2,
            stride_tag,
            icm_guess,
            mismatch,
            |_, p| dec.decode_bit(p),
        );
        let lo_nib = process_nibble::<true>(
            ws,
            hi_nib,
            pos8,
            b1,
            b2,
            b3,
            b4,
            bs,
            bs2,
            stride_tag,
            icm_guess,
            mismatch,
            |_, p| dec.decode_bit(p),
        );
        let byte = (hi_nib << 4) | lo_nib;
        out.push(byte);

        if pos >= 3 {
            ws.icm[ii] = byte;
        }
        ws.stride.observe(&out, pos, byte);

        let (np, nl) = probe_match(ws, base, &out, abs_pos + 1, match_len < 3);
        if nl >= 4 || (nl >= 3 && resume_pos == 0) {
            match_pos = np;
            match_len = nl;
            streak = 0;
            resume_pos = 0;
            last_dist_hits = 0;
            skip_burst64 = false;
            skip_burst16 = false;
            skip_burst4 = false;
        } else if resume_pos == 0 && last_dist > 0 && abs_pos >= last_dist {
            if byte == hist_byte(base, &out, abs_pos - last_dist) {
                last_dist_hits += 1;
                if last_dist_hits >= 2 {
                    match_pos = abs_pos + 1 - last_dist;
                    match_len = 4;
                    streak = 1;
                    last_dist_hits = 0;
                    skip_burst64 = false;
                    skip_burst16 = false;
                    skip_burst4 = false;
                }
            } else {
                last_dist_hits = 0;
            }
        }
        pos += 1;
    }

    Ok(out)
}

/// Decode a standalone NCM block.
pub fn decode_with(ws: &mut NcmWorkspace, src: &[u8], n: usize) -> Result<Vec<u8>, String> {
    decode_with_base(ws, src, n, &[])
}

/// Compute 8 100%-shift-invariant Content-Defined Rolling Gear MinHash super-features
/// (step = 1 over EVERY byte, 16-byte window, anchored at `(fp >> 24) & 0x1F == 0`).
pub fn super_features(x: &[u8]) -> [u64; 8] {
    let mut mins = [u64::MAX; 8];
    if x.len() < 64 {
        return [0; 8];
    }
    const MULS: [u64; 8] = [
        0x9E37_79B9_7F4A_7C15,
        0x94D0_49BB_1331_11EB,
        0xD6E8_FEB8_6659_FD93,
        0xA076_1D64_78BD_642F,
        0xE703_7ED1_A0B4_28DB,
        0x8EBC_6AF0_9C88_C6E3,
        0x5899_65CC_7537_4CC3,
        0x1D8E_4E27_C47D_124F,
    ];
    let mask = if x.len() >= 2048 { 0x1Fu64 } else { 0u64 };
    let mut fp = 0u64;
    for (i, &b) in x.iter().enumerate() {
        fp = (fp << 4).wrapping_add(crate::dedup::GEAR[b as usize]);
        if i >= 16 && ((fp >> 24) & mask) == 0 {
            for k in 0..8 {
                let h = fp.wrapping_mul(MULS[k]);
                if h < mins[k] {
                    mins[k] = h;
                }
            }
        }
    }
    if mins[0] == u64::MAX {
        return [0; 8];
    }
    mins
}

/// Encode Record 19 (`[19, filter_id, ...ncm_payload]`), or Record 3 (uniform) / Record 0 (stored).
pub fn encode_record(ws: &mut NcmWorkspace, x: &[u8], ctr: bool) -> Vec<u8> {
    if x.is_empty() {
        return vec![0];
    }
    if x.iter().all(|&b| b == x[0]) {
        return vec![3, x[0]];
    }
    if x.len() < 128 || is_truly_random(x) {
        let mut s = Vec::with_capacity(x.len() + 1);
        s.push(0);
        s.extend_from_slice(x);
        return s;
    }
    let (filt_id, filt_buf) = crate::asset_filter::select_lzrange_filter(x, ctr);
    let src = filt_buf.as_deref().unwrap_or(x);
    let payload = encode_with(ws, src);
    if !payload.is_empty()
        && (payload.len() + 2 < x.len())
        && (x.len() < 32_768 || payload.len() * 100 < x.len() * 99)
    {
        let mut out = Vec::with_capacity(payload.len() + 2);
        out.push(19);
        out.push(filt_id);
        out.extend_from_slice(&payload);
        out
    } else {
        let mut s = Vec::with_capacity(x.len() + 1);
        s.push(0);
        s.extend_from_slice(x);
        s
    }
}

/// Encode Record 20 (`[20, base_id(u32 LE), filter_id, ...ncm_payload]`) conditioned on `base`.
/// Applies matching universal pre-filters to BOTH `x` and `base` (e.g., cross-edition ARM/PPC code!).
pub fn encode_base_record(
    ws: &mut NcmWorkspace,
    x: &[u8],
    base: &[u8],
    base_id: u32,
    ctr: bool,
) -> Option<Vec<u8>> {
    if x.len() < 256 || base.len() < 256 || x.len() > (2 << 20) || base.len() > (2 << 20) {
        return None;
    }
    let (filt_id, x_filt) = crate::asset_filter::select_lzrange_filter(x, ctr);
    let (actual_fid, x_owned, b_owned) = if filt_id != 0 {
        if let (Some(xf), Ok(bf)) = (
            x_filt,
            crate::asset_filter::apply_lzrange_filter(filt_id, base),
        ) {
            (filt_id, Some(xf), Some(bf))
        } else {
            (0, None, None)
        }
    } else {
        (0, None, None)
    };
    let x_ref = x_owned.as_deref().unwrap_or(x);
    let b_ref = b_owned.as_deref().unwrap_or(base);
    let payload = encode_with_base(ws, x_ref, b_ref);
    if payload.is_empty() || payload.len() + 6 >= x.len() {
        return None;
    }
    let mut out = Vec::with_capacity(payload.len() + 6);
    out.push(20);
    out.extend_from_slice(&base_id.to_le_bytes());
    out.push(actual_fid);
    out.extend_from_slice(&payload);
    Some(out)
}

/// Base of a Record 20 (v4) or 22 (v5): both store it right after the kind byte.
/// Largest block that a record of this kind may refer to.
pub fn base_limit(kind: u8) -> usize {
    if kind == 23 {
        crate::solid::MAX_BLOCK
    } else {
        2 << 20
    }
}

pub fn parse_base_ref(data: &[u8], rec_id: usize) -> Result<usize, String> {
    if data.len() < 7 || !matches!(data[0], 20 | 22 | 23) {
        return Err("invalid NCM base record".into());
    }
    let rid = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
    if rid >= rec_id {
        return Err("invalid NCM base reference".into());
    }
    Ok(rid)
}

pub fn decode_record(ws: &mut NcmWorkspace, data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if data.len() < 5 {
        return Err("short NCM record".into());
    }
    let filter_id = data[0];
    let raw = decode_with(ws, &data[1..], n)?;
    let out = crate::asset_filter::revert_lzrange_filter(filter_id, raw)?;
    if out.len() != n {
        return Err("bad NCM length".into());
    }
    Ok(out)
}

pub fn decode_base_record(
    ws: &mut NcmWorkspace,
    data: &[u8],
    base: &[u8],
    n: usize,
) -> Result<Vec<u8>, String> {
    if data.len() < 10 || data[0] != 20 {
        return Err("short NCM base record".into());
    }
    let filter_id = data[5];
    let base_filt = if filter_id != 0 {
        Some(crate::asset_filter::apply_lzrange_filter(filter_id, base)?)
    } else {
        None
    };
    let b_ref = base_filt.as_deref().unwrap_or(base);
    let raw = decode_with_base(ws, &data[6..], n, b_ref)?;
    let out = crate::asset_filter::revert_lzrange_filter(filter_id, raw)?;
    if out.len() != n {
        return Err("bad NCM base length".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ncm_standalone_and_cross_edition_base_roundtrip() {
        let mut ws = NcmWorkspace::new();
        // 1. Standalone structured game-like buffer (meshes, floats, repeated headers)
        let mut data = Vec::with_capacity(131_072);
        for i in 0..2048u32 {
            data.extend_from_slice(b"NCM_VTX_");
            data.extend_from_slice(&(i.wrapping_mul(19) & 0xFFFF).to_le_bytes());
            data.extend_from_slice(&(i / 16).to_le_bytes());
            for j in 0..12u32 {
                data.extend_from_slice(&((i + j * 5) & 0xFF).to_le_bytes());
            }
        }
        let packed = encode_with(&mut ws, &data);
        assert!(
            packed.len() * 12 < data.len(),
            "expected >12:1 pure-neural compression, got {} -> {}",
            data.len(),
            packed.len()
        );
        let restored = decode_with(&mut ws, &packed, data.len()).unwrap();
        assert_eq!(restored, data);

        // 2. Cross-edition regional variant conditioned on `base_real` as associative base
        //    (including byte insertions + point edits to verify MinHash + 1-bit resume_gate + 64B bursts!).
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let base_real: Vec<u8> = (0..65536)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if i % 4 == 0 {
                    ((seed >> 58) & 0x3F) as u8
                } else {
                    (seed >> 56) as u8
                }
            })
            .collect();
        let mut variant = Vec::with_capacity(base_real.len() + 32);
        variant.extend_from_slice(b"INSERTED_HEADER");
        variant.extend_from_slice(&base_real);
        for i in (100..variant.len()).step_by(251) {
            variant[i] ^= 0x5A;
        }
        let sf_b = super_features(&base_real);
        let sf_v = super_features(&variant);
        let sf_hits = sf_b.iter().zip(&sf_v).filter(|(a, b)| a == b).count();
        assert!(
            sf_hits >= 4,
            "expected >=4 shift-invariant MinHash hits despite byte insertion, got {sf_hits}"
        );

        let var_standalone = encode_with(&mut ws, &variant);
        let delta_packed = encode_with_base(&mut ws, &variant, &base_real);
        assert!(
            delta_packed.len() * 4 < var_standalone.len(),
            "expected cross-edition neural associative base to crush variant >4x, got {} vs standalone {}",
            delta_packed.len(),
            var_standalone.len()
        );
        let restored_var =
            decode_with_base(&mut ws, &delta_packed, variant.len(), &base_real).unwrap();
        assert_eq!(restored_var, variant);

        // 3. Bit-exact SIMD vs scalar parity check!
        ws.use_simd = false;
        let packed_scalar = encode_with(&mut ws, &data[..16384]);
        ws.use_simd = simd_enabled();
        let packed_simd = encode_with(&mut ws, &data[..16384]);
        assert_eq!(packed_scalar, packed_simd, "NCM SIMD vs scalar mismatch!");
    }
}
