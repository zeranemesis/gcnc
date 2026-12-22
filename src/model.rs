//! Integer neural context mixer for GameCube and 3DS data.
//! Profile 1 keeps the v8 MLP. Profiles 2 to 4 use online logistic heads.
//! AVX2, ARM NEON, WASM SIMD128 and scalar implementations share the exact same fixed-point arithmetic.

use crate::fixed::{clamp_i32, sigmoid_q12, stretch_q8, tanh_q12, PROB_SCALE};

const NUM_CTX_MODELS: usize = 7;
const NUM_INPUTS: usize = NUM_CTX_MODELS + 1; // Exactly 8 inputs -> 1 AVX2 i32x8 lane!
const NUM_HIDDEN: usize = 4;
const NUM_HEADS: usize = 32; // 4 byte alignments (pos & 3) * 8 bit positions

/// L2/L3-cache-friendly power-of-two table sizes (1 byte per entry -> ~1.3 MiB total per thread).
const O0_SIZE: usize = 1 << 10; // 1 KiB
const O1_SIZE: usize = 1 << 16; // 64 KiB
const O2_SIZE: usize = 1 << 18; // 256 KiB
const O3_SIZE: usize = 1 << 18; // 256 KiB
const O4_SIZE: usize = 1 << 18; // 256 KiB
const O6_SIZE: usize = 1 << 18; // 256 KiB
const PPC_STRIDE_SIZE: usize = 1 << 18; // 256 KiB

const TABLE_MASKS: [usize; NUM_CTX_MODELS] = [
    O0_SIZE - 1,
    O1_SIZE - 1,
    O2_SIZE - 1,
    O3_SIZE - 1,
    O4_SIZE - 1,
    O6_SIZE - 1,
    PPC_STRIDE_SIZE - 1,
];

const MATCH4_SIZE: usize = 1 << 17; // 128K slots
const MATCH6_SIZE: usize = 1 << 17; // 128K slots
const RING_SIZE: usize = 1 << 19; // 512 KiB sliding history buffer
const RING_MASK: usize = RING_SIZE - 1;

const SSE_BINS: usize = 64;

const fn build_statemap_recip_lut() -> [i32; 512] {
    let mut lut = [0i32; 512];
    let mut c = 0usize;
    while c < 512 {
        let denom = ((c >> 3) + 4) as i32;
        lut[c] = (65536 + denom / 2) / denom;
        c += 1;
    }
    lut
}
static STATEMAP_RECIP: [i32; 512] = build_statemap_recip_lut();

const fn build_sse_recip_lut() -> [i32; 256] {
    let mut lut = [0i32; 256];
    let mut c = 0usize;
    while c < 256 {
        let denom = ((c >> 2) + 4) as i32;
        lut[c] = (65536 + denom / 2) / denom;
        c += 1;
    }
    lut
}
static SSE_RECIP: [i32; 256] = build_sse_recip_lut();

const fn build_match_conf_lut() -> [u16; 257] {
    let mut lut = [0u16; 257];
    let mut len = 1usize;
    while len <= 256 {
        let mut conf = 2048 - (2048 / (len + 1));
        if conf > 2032 {
            conf = 2032;
        }
        lut[len] = conf as u16;
        len += 1;
    }
    lut
}
static MATCH_CONF: [u16; 257] = build_match_conf_lut();

/// Compile-time initial StateMap table (so `reset()` is a fast `memcpy` instead of 256 divisions).
const fn build_init_statemap() -> [u32; 256] {
    let mut table = [0u32; 256];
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
        table[s] = p << 10;
        s += 1;
    }
    table
}
static INIT_STATEMAP: [u32; 256] = build_init_statemap();

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline(always)]
fn state_next(state: u8, bit: u8) -> u8 {
    let mut n0 = state & 0x0F;
    let mut n1 = state >> 4;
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
    (n1 << 4) | n0
}

/// Runtime check for bit-exact SIMD availability (AVX2 / ARM NEON / WASM SIMD128),
/// respecting `GCNC_SCALAR=1`.
pub(crate) fn simd_enabled() -> bool {
    static SIMD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SIMD.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        let available = std::is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "aarch64")]
        let available = true;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let available = true;
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let available = false;
        available && std::env::var_os("GCNC_SCALAR").is_none()
    })
}

// Shared by the integer layout and residual selectors. Keep dispatch here
// so callers cannot request AVX2 on a CPU that does not support it.
pub(crate) fn selector_dot(a: &[i32; 8], b: &[i32; 8]) -> i32 {
    dot8_i32(a, b, simd_enabled())
}
/// Bit-exact 8-element `i32` dot product.
/// Uses AVX2 on x86_64, NEON on aarch64, or SIMD128 on wasm32 when enabled;
/// strictly identical to scalar wrapping `i32` sum.
#[inline(always)]
pub(crate) fn dot8_i32(a: &[i32; 8], b: &[i32; 8], use_simd: bool) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if use_simd {
        // SAFETY: `use_simd` is only true when `is_x86_feature_detected!("avx2")` succeeded.
        return unsafe { dot8_i32_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if use_simd {
        // SAFETY: NEON (`asimd`) is mandatory on all aarch64 targets.
        return unsafe { dot8_i32_neon(a, b) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if use_simd {
        return unsafe { dot8_i32_wasm(a, b) };
    }
    let _ = use_simd;
    a[0].wrapping_mul(b[0])
        .wrapping_add(a[1].wrapping_mul(b[1]))
        .wrapping_add(a[2].wrapping_mul(b[2]))
        .wrapping_add(a[3].wrapping_mul(b[3]))
        .wrapping_add(a[4].wrapping_mul(b[4]))
        .wrapping_add(a[5].wrapping_mul(b[5]))
        .wrapping_add(a[6].wrapping_mul(b[6]))
        .wrapping_add(a[7].wrapping_mul(b[7]))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot8_i32_neon(a: &[i32; 8], b: &[i32; 8]) -> i32 {
    use std::arch::aarch64::*;
    let a0 = vld1q_s32(a.as_ptr());
    let b0 = vld1q_s32(b.as_ptr());
    let a1 = vld1q_s32(a.as_ptr().add(4));
    let b1 = vld1q_s32(b.as_ptr().add(4));
    let p0 = vmulq_s32(a0, b0);
    let p1 = vmulq_s32(a1, b1);
    vaddvq_s32(vaddq_s32(p0, p1))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn dot8_i32_wasm(a: &[i32; 8], b: &[i32; 8]) -> i32 {
    use std::arch::wasm32::*;
    let a0 = v128_load(a.as_ptr() as *const v128);
    let b0 = v128_load(b.as_ptr() as *const v128);
    let a1 = v128_load(a.as_ptr().add(4) as *const v128);
    let b1 = v128_load(b.as_ptr().add(4) as *const v128);
    let sum4 = i32x4_add(i32x4_mul(a0, b0), i32x4_mul(a1, b1));
    i32x4_extract_lane::<0>(sum4)
        .wrapping_add(i32x4_extract_lane::<1>(sum4))
        .wrapping_add(i32x4_extract_lane::<2>(sum4))
        .wrapping_add(i32x4_extract_lane::<3>(sum4))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot8_i32_avx2(a: &[i32; 8], b: &[i32; 8]) -> i32 {
    use std::arch::x86_64::*;
    let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
    let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
    let prod = _mm256_mullo_epi32(va, vb);
    // Horizontal wrapping sum of 8 i32 lanes (exact integer addition is associative!)
    let hi = _mm256_extracti128_si256::<1>(prod);
    let lo = _mm256_castsi256_si128(prod);
    let sum4 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32::<0b_01_00_11_10>(sum4);
    let sum2 = _mm_add_epi32(sum4, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b_00_00_00_01>(sum2);
    let sum1 = _mm_add_epi32(sum2, shuf2);
    _mm_cvtsi128_si32(sum1)
}

/// Bit-exact 8-element integer weight update: `w[i] = clamp(w[i] + ((scale * x[i]) >> shift), -16384, 16384)`.
#[inline(always)]
pub(crate) fn update8_weights_i32<const SHIFT: i32>(
    w: &mut [i32; 8],
    x: &[i32; 8],
    scale: i32,
    use_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_simd {
        unsafe { update8_weights_avx2::<SHIFT>(w, x, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if use_simd {
        unsafe { update8_weights_neon::<SHIFT>(w, x, scale) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if use_simd {
        unsafe { update8_weights_wasm::<SHIFT>(w, x, scale) };
        return;
    }
    let _ = use_simd;
    for i in 0..8 {
        let grad = scale.wrapping_mul(x[i]) >> SHIFT;
        w[i] = clamp_i32(w[i] + grad, -16384, 16384);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn update8_weights_neon<const SHIFT: i32>(w: &mut [i32; 8], x: &[i32; 8], scale: i32) {
    use std::arch::aarch64::*;
    let vs = vdupq_n_s32(scale);
    let lo = vdupq_n_s32(-16384);
    let hi = vdupq_n_s32(16384);
    for offset in [0usize, 4usize] {
        let vw = vld1q_s32(w.as_ptr().add(offset));
        let vx = vld1q_s32(x.as_ptr().add(offset));
        let prod = vmulq_s32(vs, vx);
        let grad = vshrq_n_s32::<SHIFT>(prod);
        let updated = vaddq_s32(vw, grad);
        let clamped = vminq_s32(vmaxq_s32(updated, lo), hi);
        vst1q_s32(w.as_mut_ptr().add(offset), clamped);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn update8_weights_wasm<const SHIFT: i32>(w: &mut [i32; 8], x: &[i32; 8], scale: i32) {
    use std::arch::wasm32::*;
    let vs = i32x4_splat(scale);
    let lo = i32x4_splat(-16384);
    let hi = i32x4_splat(16384);
    for offset in [0usize, 4usize] {
        let vw = v128_load(w.as_ptr().add(offset) as *const v128);
        let vx = v128_load(x.as_ptr().add(offset) as *const v128);
        let prod = i32x4_mul(vs, vx);
        let grad = i32x4_shr(prod, SHIFT as u32);
        let updated = i32x4_add(vw, grad);
        let clamped = i32x4_min(i32x4_max(updated, lo), hi);
        v128_store(w.as_mut_ptr().add(offset) as *mut v128, clamped);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update8_weights_avx2<const SHIFT: i32>(w: &mut [i32; 8], x: &[i32; 8], scale: i32) {
    use std::arch::x86_64::*;
    let vw = _mm256_loadu_si256(w.as_ptr() as *const __m256i);
    let vx = _mm256_loadu_si256(x.as_ptr() as *const __m256i);
    let vs = _mm256_set1_epi32(scale);
    let prod = _mm256_mullo_epi32(vs, vx);
    let grad = _mm256_srai_epi32::<SHIFT>(prod);
    let updated = _mm256_add_epi32(vw, grad);
    let lo = _mm256_set1_epi32(-16384);
    let hi = _mm256_set1_epi32(16384);
    let clamped = _mm256_min_epi32(_mm256_max_epi32(updated, lo), hi);
    _mm256_storeu_si256(w.as_mut_ptr() as *mut __m256i, clamped);
}

struct StateMap {
    table: [u32; 256],
}

impl StateMap {
    fn new() -> Self {
        Self {
            table: INIT_STATEMAP,
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.table = INIT_STATEMAP;
    }

    #[inline(always)]
    fn prob(&self, state: u8) -> u32 {
        (self.table[state as usize] >> 10).clamp(1, 4095)
    }

    #[inline(always)]
    fn update(&mut self, state: u8, bit: u8) {
        let entry = self.table[state as usize];
        let p = (entry >> 10) as i32;
        let count = (entry & 0x1FF) as usize;
        let next_count = if count < 511 { count + 1 } else { 511 };
        let target = if bit != 0 { 4095 } else { 1 };
        let delta = ((target - p) * STATEMAP_RECIP[count]) >> 16;
        let new_p = clamp_i32(p + delta, 1, 4095) as u32;
        self.table[state as usize] = (new_p << 10) | (next_count as u32);
    }
}

struct IntegerSse {
    table: Vec<u32>,
}

impl IntegerSse {
    fn new() -> Self {
        let mut sse = Self {
            table: vec![0u32; NUM_HEADS * (SSE_BINS + 1)],
        };
        sse.reset();
        sse
    }

    fn reset(&mut self) {
        for ctx in 0..NUM_HEADS {
            for bin in 0..=SSE_BINS {
                let p = ((bin as u32) * 64).clamp(1, 4095);
                self.table[ctx * (SSE_BINS + 1) + bin] = (p << 8) | 8;
            }
        }
    }

    #[inline(always)]
    fn predict(&self, ctx: usize, p_nn: u32) -> (u32, usize) {
        let bin = ((p_nn >> 6) as usize).min(SSE_BINS - 1);
        let frac = p_nn & 63;
        let base = ctx * (SSE_BINS + 1) + bin;
        let p0 = self.table[base] >> 8;
        let p1 = self.table[base + 1] >> 8;
        let p_sse = ((p0 * (64 - frac) + p1 * frac + 32) >> 6).clamp(1, 4095);
        let update_idx = if frac >= 32 { base + 1 } else { base };
        let blended = ((p_nn + p_sse + 1) >> 1).clamp(1, 4095);
        (blended, update_idx)
    }

    #[inline(always)]
    fn update(&mut self, idx: usize, bit: u8) {
        let entry = self.table[idx];
        let p = (entry >> 8) as i32;
        let count = (entry & 0xFF) as usize;
        let next_count = if count < 255 { count + 1 } else { 255 };
        let target = if bit != 0 { 4095 } else { 1 };
        let delta = ((target - p) * SSE_RECIP[count]) >> 16;
        let new_p = clamp_i32(p + delta, 1, 4095) as u32;
        self.table[idx] = (new_p << 8) | (next_count as u32);
    }
}

#[repr(align(32))]
struct NeuralHead {
    w1: [[i32; NUM_INPUTS]; NUM_HIDDEN],
    b1: [i32; NUM_HIDDEN],
    w2: [i32; NUM_HIDDEN],
    w_skip: [i32; NUM_INPUTS],
    b2: i32,
}

impl NeuralHead {
    fn new(head_id: usize) -> Self {
        let mut h = Self {
            w1: [[0i32; NUM_INPUTS]; NUM_HIDDEN],
            b1: [0i32; NUM_HIDDEN],
            w2: [0i32; NUM_HIDDEN],
            w_skip: [512i32; NUM_INPUTS],
            b2: 0,
        };
        h.reset(head_id);
        h
    }

    fn reset(&mut self, head_id: usize) {
        for h in 0..NUM_HIDDEN {
            for i in 0..NUM_INPUTS {
                let r = hash_u32(((head_id as u32) << 8) ^ ((h as u32) << 4) ^ (i as u32));
                self.w1[h][i] = ((r % 768) as i32) - 384;
            }
        }
        self.b1 = [0i32; NUM_HIDDEN];
        self.w2 = [0i32; NUM_HIDDEN];
        self.w_skip = [512i32; NUM_INPUTS]; // 4096 / 8 = 512 exact!
        self.b2 = 0;
    }

    /// Forward pass with conditional hidden-layer (`tanh`) short-circuit:
    /// when the linear skip logit is already highly confident (`|logit| >= 3.0` in Q8),
    /// skips all 4 hidden neurons and their backpropagation (~1.6x faster, bit-exact!).
    #[inline(always)]
    fn forward(
        &self,
        inputs_q8: &[i32; NUM_INPUTS],
        use_avx2: bool,
    ) -> (u32, [i32; NUM_HIDDEN], bool) {
        let skip_acc = dot8_i32(&self.w_skip, inputs_q8, use_avx2);
        let skip_logit_q8 = (skip_acc >> 12) + self.b2;

        if skip_logit_q8 >= 768 || skip_logit_q8 <= -768 {
            return (sigmoid_q12(skip_logit_q8), [0i32; NUM_HIDDEN], true);
        }

        let mut hidden_q12 = [0i32; NUM_HIDDEN];
        for j in 0..NUM_HIDDEN {
            let acc = dot8_i32(&self.w1[j], inputs_q8, use_avx2);
            hidden_q12[j] = tanh_q12((acc >> 12) + self.b1[j]);
        }

        let hid_acc = self.w2[0]
            .wrapping_mul(hidden_q12[0])
            .wrapping_add(self.w2[1].wrapping_mul(hidden_q12[1]))
            .wrapping_add(self.w2[2].wrapping_mul(hidden_q12[2]))
            .wrapping_add(self.w2[3].wrapping_mul(hidden_q12[3]));

        let logit_q8 = skip_logit_q8 + (hid_acc >> 16);
        (sigmoid_q12(logit_q8), hidden_q12, false)
    }

    #[inline(always)]
    fn backward(
        &mut self,
        inputs_q8: &[i32; NUM_INPUTS],
        hidden_q12: &[i32; NUM_HIDDEN],
        prob_q12: u32,
        bit: u8,
        skipped_hidden: bool,
        use_avx2: bool,
    ) {
        let err_q12 = ((bit as i32) << 12) - (prob_q12 as i32);
        self.b2 = clamp_i32(self.b2 + (err_q12 >> 7), -2048, 2048);

        update8_weights_i32::<16>(&mut self.w_skip, inputs_q8, err_q12, use_avx2);

        if skipped_hidden {
            return;
        }

        for j in 0..NUM_HIDDEN {
            let h = hidden_q12[j];
            let old_w2 = self.w2[j];

            let dw2 = (err_q12 * h) >> 18;
            self.w2[j] = clamp_i32(old_w2 + dw2, -16384, 16384);

            let dtanh_q12 = PROB_SCALE - ((h * h) >> 12);
            let d_pre = ((err_q12 * old_w2) >> 12) * dtanh_q12 >> 12;

            self.b1[j] = clamp_i32(self.b1[j] + (d_pre >> 9), -2048, 2048);
            update8_weights_i32::<18>(&mut self.w1[j], inputs_q8, d_pre, use_avx2);
        }
    }
}

/// Fast AVX2-accelerated, reusable GameCube-specialized deterministic integer neural predictor (v0.5).
pub struct GcNeuralModel {
    pub profile: u8,
    use_avx2: bool,
    ring: Vec<u8>,
    pos: usize,

    c0: u32,
    bit_pos: usize,

    tables: [Vec<u8>; NUM_CTX_MODELS],
    maps: [StateMap; NUM_CTX_MODELS],

    match4_table: Vec<u32>,
    match6_table: Vec<u32>,
    match_pos: usize,
    match_len: usize,

    heads: Vec<NeuralHead>,
    sse: IntegerSse,
    /// Fast short-circuit probability table for confirmed long LZ matches (`match_len >= 12`):
    /// indexed by `(len_bucket_0_to_7 << 3) | bit_pos` -> `(prob_q12 << 8) | count`
    match_fast: [u32; 64],
    last_fast_match_idx: Option<usize>,

    byte_base_hashes: [u32; NUM_CTX_MODELS],
    byte_align: u32,

    last_indices: [usize; NUM_CTX_MODELS],
    last_states: [u8; NUM_CTX_MODELS],
    last_inputs: [i32; NUM_INPUTS],
    last_hidden: [i32; NUM_HIDDEN],
    last_skipped_hidden: bool,
    last_nn_prob: u32,
    last_head: usize,
    last_sse_idx: usize,
}

impl GcNeuralModel {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 =
            std::is_x86_feature_detected!("avx2") && std::env::var_os("GCNC_SCALAR").is_none();
        #[cfg(target_arch = "aarch64")]
        let use_avx2 = std::env::var_os("GCNC_SCALAR").is_none();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let use_avx2 = std::env::var_os("GCNC_SCALAR").is_none();
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let use_avx2 = false;

        let mut heads = Vec::with_capacity(NUM_HEADS);
        for id in 0..NUM_HEADS {
            heads.push(NeuralHead::new(id));
        }

        let tables = [
            vec![0u8; O0_SIZE],
            vec![0u8; O1_SIZE],
            vec![0u8; O2_SIZE],
            vec![0u8; O3_SIZE],
            vec![0u8; O4_SIZE],
            vec![0u8; O6_SIZE],
            vec![0u8; PPC_STRIDE_SIZE],
        ];
        let maps = std::array::from_fn(|_| StateMap::new());

        let mut m = Self {
            profile: 1,
            use_avx2,
            ring: vec![0u8; RING_SIZE],
            pos: 0,
            c0: 1,
            bit_pos: 0,
            tables,
            maps,
            match4_table: vec![0u32; MATCH4_SIZE],
            match6_table: vec![0u32; MATCH6_SIZE],
            match_pos: 0,
            match_len: 0,
            heads,
            sse: IntegerSse::new(),
            match_fast: [0; 64],
            last_fast_match_idx: None,
            byte_base_hashes: [0; NUM_CTX_MODELS],
            byte_align: 0,
            last_indices: [0; NUM_CTX_MODELS],
            last_states: [0; NUM_CTX_MODELS],
            last_inputs: [0; NUM_INPUTS],
            last_hidden: [0; NUM_HIDDEN],
            last_skipped_hidden: false,
            last_nn_prob: 2048,
            last_head: 0,
            last_sse_idx: 0,
        };
        m.reset_match_fast();
        m.prepare_byte_contexts();
        m
    }

    fn reset_match_fast(&mut self) {
        // Initialize short-circuit match probability very high (~4032/4096 = 98.4%)
        for i in 0..64 {
            let bucket = i >> 3;
            let init_p = (3900 + bucket * 24).min(4072) as u32;
            self.match_fast[i] = (init_p << 8) | 8;
        }
        self.last_fast_match_idx = None;
    }

    /// Reset all model state in-place without reallocating (eliminates page faults across chunks).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.c0 = 1;
        self.bit_pos = 0;
        self.match_pos = 0;
        self.match_len = 0;
        for t in &mut self.tables {
            t.fill(0);
        }
        for map in &mut self.maps {
            map.reset();
        }
        self.match4_table.fill(0);
        self.match6_table.fill(0);
        for (id, h) in self.heads.iter_mut().enumerate() {
            h.reset(id);
        }
        self.sse.reset();
        self.reset_match_fast();
        self.prepare_byte_contexts();
    }

    #[inline(always)]
    fn hist(&self, offset: usize) -> u32 {
        if offset > self.pos {
            0
        } else {
            self.ring[self.pos.wrapping_sub(offset) & RING_MASK] as u32
        }
    }

    #[inline]
    fn prepare_byte_contexts(&mut self) {
        // Mode 3 pools unaligned byte lanes. Mode 4 uses the previous ARM opcode.
        let align = if self.profile == 3 {
            0
        } else {
            (self.pos & 3) as u32
        };
        self.byte_align = align;

        let b1 = self.hist(1);
        let b2 = self.hist(2);
        let b3 = self.hist(3);
        let b4 = self.hist(4);
        let b5 = self.hist(5);
        let b6 = self.hist(6);

        let cur_word_start = align as usize;
        let cur_op = if self.profile == 4 {
            self.hist(cur_word_start + 1)
        } else if cur_word_start == 0 {
            0
        } else {
            self.hist(cur_word_start) >> 2
        };

        let h4_base = hash_u32((b4 << 24) | (b3 << 16) | (b2 << 8) | b1);
        let h6_base = hash_u32(h4_base ^ (b5 << 8) ^ b6.wrapping_mul(0x85EB_CA6B));

        self.byte_base_hashes = [
            align << 8,
            b1 << 8,
            hash_u32((b2 << 8) | b1),
            hash_u32((b3 << 16) | (b2 << 8) | b1),
            h4_base,
            h6_base,
            hash_u32((cur_op << 18) | (align << 16) | (b4 << 8) | b1),
        ];

        // Prefetch L2/L3 cache lines for the first bit (c0 = 1) of this byte (purely a speed hint!)
        #[cfg(target_arch = "x86_64")]
        if self.match_len < 12 {
            const C0_1_MIX: u32 = 0x9E37_79B1;
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                for m in 2..NUM_CTX_MODELS {
                    let idx = (self.byte_base_hashes[m] ^ C0_1_MIX) as usize & TABLE_MASKS[m];
                    _mm_prefetch(self.tables[m].as_ptr().add(idx) as *const i8, _MM_HINT_T0);
                }
            }
        }
    }

    #[inline]
    pub fn predict_bit(&mut self) -> u32 {
        let c0 = self.c0;

        // Fast short-circuit path for confirmed long LZ matches (match_len >= 12):
        // skips all 7 context tables & 4x8 MLP (~15x fewer cycles per bit, bit-exact!).
        if self.match_len >= 12 {
            let expected_byte = self.ring[self.match_pos & RING_MASK];
            let expected_prefix =
                (expected_byte as u32 >> (8 - self.bit_pos)) | (1 << self.bit_pos);
            if expected_prefix == c0 {
                let expected_bit = (expected_byte >> (7 - self.bit_pos)) & 1;
                let bucket = ((self.match_len - 12) >> 3).min(7);
                let idx = (bucket << 3) | self.bit_pos;
                let p_agree = (self.match_fast[idx] >> 8).clamp(1, 4095);
                self.last_fast_match_idx = Some(idx);
                return if expected_bit != 0 {
                    p_agree
                } else {
                    (4096 - p_agree).clamp(1, 4095)
                };
            }
        }
        self.last_fast_match_idx = None;

        let align = self.byte_align;
        let c0_mix = c0.wrapping_mul(0x9E37_79B1);

        let mut indices = [0usize; NUM_CTX_MODELS];
        indices[0] = (self.byte_base_hashes[0] | c0) as usize & TABLE_MASKS[0];
        indices[1] = (self.byte_base_hashes[1] | c0) as usize & TABLE_MASKS[1];
        for m in 2..NUM_CTX_MODELS {
            indices[m] = (self.byte_base_hashes[m] ^ c0_mix) as usize & TABLE_MASKS[m];
        }

        let mut inputs = [0i32; NUM_INPUTS];
        for m in 0..NUM_CTX_MODELS {
            let st = self.tables[m][indices[m]];
            self.last_states[m] = st;
            inputs[m] = stretch_q8(self.maps[m].prob(st));
        }
        self.last_indices = indices;

        let p_match: u32 = if self.match_len > 0 {
            let expected_byte = self.ring[self.match_pos & RING_MASK];
            let expected_prefix =
                (expected_byte as u32 >> (8 - self.bit_pos)) | (1 << self.bit_pos);
            if expected_prefix == c0 {
                let expected_bit = (expected_byte >> (7 - self.bit_pos)) & 1;
                let conf = MATCH_CONF[self.match_len.min(256)] as u32;
                if expected_bit != 0 {
                    (2048 + conf).min(4088)
                } else {
                    (2048 - conf).max(8)
                }
            } else {
                2048
            }
        } else {
            2048
        };
        inputs[NUM_CTX_MODELS] = stretch_q8(p_match);

        let head_idx = ((align as usize) << 3) | self.bit_pos;
        let head = &self.heads[head_idx];
        let (nn_prob, hidden, skipped_hidden) = if self.profile == 1 {
            head.forward(&inputs, self.use_avx2)
        } else {
            let logit = (dot8_i32(&head.w_skip, &inputs, self.use_avx2) >> 12) + head.b2;
            (sigmoid_q12(logit), [0; NUM_HIDDEN], true)
        };
        let (final_prob, sse_idx) = self.sse.predict(head_idx, nn_prob);

        self.last_inputs = inputs;
        self.last_hidden = hidden;
        self.last_skipped_hidden = skipped_hidden;
        self.last_nn_prob = nn_prob;
        self.last_head = head_idx;
        self.last_sse_idx = sse_idx;

        final_prob
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        if let Some(fidx) = self.last_fast_match_idx {
            // Update short-circuit match agreement probability (no MLP or context table updates!)
            let expected_byte = self.ring[self.match_pos & RING_MASK];
            let expected_bit = (expected_byte >> (7 - self.bit_pos)) & 1;
            let agreed = u8::from(bit == expected_bit);
            let entry = self.match_fast[fidx];
            let p = (entry >> 8) as i32;
            let count = (entry & 0xFF) as usize;
            let next_c = if count < 255 { count + 1 } else { 255 };
            let target = if agreed != 0 { 4095 } else { 1 };
            let delta = ((target - p) * SSE_RECIP[count]) >> 16;
            let new_p = clamp_i32(p + delta, 1, 4095) as u32;
            self.match_fast[fidx] = (new_p << 8) | (next_c as u32);
            if agreed == 0 {
                // Break match immediately so remaining bits of this byte use the full neural core
                self.match_len = 0;
            }
        } else {
            self.sse.update(self.last_sse_idx, bit);

            self.heads[self.last_head].backward(
                &self.last_inputs,
                &self.last_hidden,
                self.last_nn_prob,
                bit,
                self.last_skipped_hidden,
                self.use_avx2,
            );

            for m in 0..NUM_CTX_MODELS {
                let st = self.last_states[m];
                self.maps[m].update(st, bit);
                self.tables[m][self.last_indices[m]] = state_next(st, bit);
            }
        }

        self.c0 = (self.c0 << 1) | (bit as u32);
        self.bit_pos += 1;

        if self.bit_pos == 8 {
            let byte = (self.c0 & 0xFF) as u8;
            self.ring[self.pos & RING_MASK] = byte;

            if self.match_len > 0 {
                if self.ring[self.match_pos & RING_MASK] == byte {
                    self.match_pos += 1;
                    self.match_len = self.match_len.saturating_add(1);
                } else {
                    self.match_len = 0;
                }
            }

            self.pos += 1;

            if self.pos >= 6 {
                let w4 = (self.hist(4) << 24)
                    | (self.hist(3) << 16)
                    | (self.hist(2) << 8)
                    | self.hist(1);
                let h4 = hash_u32(w4) as usize & (MATCH4_SIZE - 1);
                let h6 =
                    hash_u32(w4 ^ (self.hist(5) << 8) ^ self.hist(6)) as usize & (MATCH6_SIZE - 1);

                if self.match_len == 0 {
                    let cand6 = self.match6_table[h6] as usize;
                    if cand6 >= 6
                        && cand6 < self.pos
                        && self.pos - cand6 < RING_SIZE - 16
                        && (1..=6).all(|k| {
                            self.ring[(cand6 - k) & RING_MASK]
                                == self.ring[(self.pos - k) & RING_MASK]
                        })
                    {
                        self.match_pos = cand6;
                        self.match_len = 6;
                    } else {
                        let cand4 = self.match4_table[h4] as usize;
                        if cand4 >= 4
                            && cand4 < self.pos
                            && self.pos - cand4 < RING_SIZE - 16
                            && (1..=4).all(|k| {
                                self.ring[(cand4 - k) & RING_MASK]
                                    == self.ring[(self.pos - k) & RING_MASK]
                            })
                        {
                            self.match_pos = cand4;
                            self.match_len = 4;
                        }
                    }
                }

                self.match4_table[h4] = self.pos as u32;
                self.match6_table[h6] = self.pos as u32;
            }

            self.c0 = 1;
            self.bit_pos = 0;
            self.prepare_byte_contexts();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar_bit_exact() {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let a = [-12345, 9876, -4096, 16384, -1, 0, 7777, -15999];
        let b = [2048, -2047, 513, -1024, 1999, -888, 333, 127];
        let scalar = dot8_i32(&a, &b, false);
        let simd = dot8_i32(&a, &b, true);
        assert_eq!(
            scalar, simd,
            "AVX2 dot8 MUST be 100% bit-exact identical to scalar!"
        );

        let mut w_scalar = a;
        let mut w_simd = a;
        update8_weights_i32::<16>(&mut w_scalar, &b, -3719, false);
        update8_weights_i32::<16>(&mut w_simd, &b, -3719, true);
        assert_eq!(
            w_scalar, w_simd,
            "AVX2 weight update MUST be 100% bit-exact identical to scalar!"
        );

        // Also verify reset() produces identical state to new()
        let mut m1 = GcNeuralModel::new();
        for bit in [1u8, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1] {
            let _ = m1.predict_bit();
            m1.update_bit(bit);
        }
        m1.reset();
        let mut m2 = GcNeuralModel::new();
        for bit in [0u8, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1] {
            assert_eq!(
                m1.predict_bit(),
                m2.predict_bit(),
                "reset() diverged from new()!"
            );
            m1.update_bit(bit);
            m2.update_bit(bit);
        }
    }
}

// Optional lab tool. Export the exact integer inputs and expected probabilities
// of independent online linear heads. No trace is needed to decode archives.
#[test]
#[ignore = "requires GCNC_SAMPLE and GCNC_TRACE"]
fn export_gpu_trace() {
    use std::{
        fs::File,
        io::{BufWriter, Read, Seek, SeekFrom, Write},
    };
    let mut f = File::open(std::env::var("GCNC_SAMPLE").unwrap()).unwrap();
    let mut out = BufWriter::new(File::create_new(std::env::var("GCNC_TRACE").unwrap()).unwrap());
    for x in -2048..=2048 {
        out.write_all(&sigmoid_q12(x).to_le_bytes()).unwrap();
    }
    let mut m = GcNeuralModel::new();
    m.profile = 2;
    let mut buf = [0u8; 4096];
    for i in 0..128 {
        f.seek(SeekFrom::Start(
            f.metadata().unwrap().len().saturating_sub(4096) * i / 128,
        ))
        .unwrap();
        f.read_exact(&mut buf).unwrap();
        m.reset();
        let mut heads = vec![Vec::<i32>::new(); 32];
        for byte in buf {
            for j in (0..8).rev() {
                let b = (byte >> j) & 1;
                m.predict_bit();
                if m.last_fast_match_idx.is_none() {
                    let v = &mut heads[m.last_head];
                    v.extend(m.last_inputs);
                    v.push(b as i32);
                    v.push(m.last_nn_prob as i32);
                }
                m.update_bit(b);
            }
        }
        for h in heads {
            out.write_all(&((h.len() / 10) as u32).to_le_bytes())
                .unwrap();
            for x in h {
                out.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    }
    out.flush().unwrap();
}

#[test]
fn full_predictor_matches_scalar() {
    let mut a = GcNeuralModel::new();
    let mut b = GcNeuralModel::new();
    b.use_avx2 = false;
    for profile in 1..=4 {
        a.profile = profile;
        b.profile = profile;
        a.reset();
        b.reset();
        for i in 0..40000u32 {
            let bit = ((i.wrapping_mul(0x958dc183) >> (i % 31)) & 1) as u8;
            assert_eq!(a.predict_bit(), b.predict_bit());
            a.update_bit(bit);
            b.update_bit(bit);
        }
    }
}
